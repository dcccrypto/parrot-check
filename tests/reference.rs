//! Random instructions, one step each, through the interpreter in `src/interpreter.rs`. Prints the
//! inputs and what happened, for `tests/isa.py`. `tests/run` builds this as an example of sbpf.
use rand::{rngs::SmallRng, Rng, SeedableRng};
use solana_sbpf::{
    aligned_memory::AlignedMemory,
    ebpf,
    elf::Executable,
    error::ProgramResult,
    interpreter::Interpreter,
    memory_region::MemoryRegion,
    program::{BuiltinFunctionDefinition, BuiltinProgram, FunctionRegistry, SBPFVersion},
    test_utils::{create_memory_mapping, TestContextObject},
    verifier::RequisiteVerifier,
    vm::{CallFrame, Config, EbpfVm},
};
use std::sync::Arc;

const EDGES: [u64; 16] = [
    0, 1, 2, 31, 32, 33, 63, 64, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 1 << 32, 1 << 63, (1 << 63) - 1, u64::MAX, u64::MAX - 1,
];
const FUNCTION: u32 = 0x1234_5678;
/// The instruction is the third of nine, the others are `exit`.
const PC: usize = 2;
const SLOTS: usize = 9;
const DEPTH: usize = 20;
/// How much of the input and of the end of the stack is printed.
const WINDOW: usize = 80;

struct Probe;

impl BuiltinFunctionDefinition<TestContextObject> for Probe {
    type Error = Box<dyn std::error::Error>;

    fn rust(_: &mut TestContextObject, a: u64, b: u64, c: u64, d: u64, e: u64) -> Result<u64, Self::Error> {
        if a & 7 == 7 {
            return Err("as asked".into());
        }
        let sum = [(b, 3), (c, 5), (d, 7), (e, 11)].iter().fold(a, |sum, (x, n)| sum.wrapping_add(x.wrapping_mul(*n)));
        Ok(sum)
    }
}

fn random(rng: &mut SmallRng) -> u64 {
    if rng.gen_bool(0.45) {
        EDGES[rng.gen_range(0..EDGES.len())]
    } else {
        rng.gen::<u64>() >> rng.gen_range(0..60)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn list(values: &[u64]) -> String {
    values.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
}

fn main() {
    let count: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let syscall = ebpf::hash_symbol_name(b"probe");
    for &version in SBPFVersion::ALL {
        let rng = &mut SmallRng::seed_from_u64(version as u64);
        let mut loader = BuiltinProgram::<TestContextObject>::new_loader(Config {
            enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V4,
            max_call_depth: DEPTH,
            ..Config::default()
        });
        loader.register_definition::<Probe>("probe").unwrap();
        let loader = Arc::new(loader);
        for i in 0..count {
            // Calls depend on more than the rest, so every eighth instruction is one.
            let op = if i % 8 == 0 { [0x85, 0x8d][rng.gen_range(0..2)] } else { rng.gen() };
            let (dst, src): (u8, u8) = (rng.gen_range(0..12), rng.gen_range(0..12));
            let imm = match op {
                0x85 => [syscall, FUNCTION, rng.gen_range(0..8), 1u32.wrapping_neg()][rng.gen_range(0..4)],
                0x8d => rng.gen_range(0..11),
                0xd4 | 0xdc => [16, 32, 64][rng.gen_range(0..3)],
                _ => random(rng) as u32,
            };
            let imm_high = random(rng) as u32;
            let off: i16 = rng.gen_range(-2..5);
            let mut text = [[0x95, 0, 0, 0, 0, 0, 0, 0]; SLOTS];
            text[PC][..2].copy_from_slice(&[op, dst | src << 4]);
            text[PC][2..4].copy_from_slice(&off.to_le_bytes());
            text[PC][4..].copy_from_slice(&imm.to_le_bytes());
            if op == 0x18 && !version.disable_lddw() {
                text[PC + 1] = [0; 8];
                text[PC + 1][4..].copy_from_slice(&imm_high.to_le_bytes());
            }
            let mut functions = FunctionRegistry::default();
            functions.register_function(FUNCTION, "function", 5).unwrap();
            let executable = Executable::new_from_text_bytes(text.as_flattened(), loader.clone(), version, functions).unwrap();
            let prefix = u16::from_le_bytes([op, dst | src << 4]);
            if let Err(error) = executable.verify::<RequisiteVerifier>() {
                println!("rejected|{} {prefix}|{error:?}", version as u8);
                continue;
            }

            let (budget, depth) = (rng.gen_range(0..4), if op == 0x95 { 0 } else { DEPTH - rng.gen_range(1..4) });
            let mut context = TestContextObject::new(budget);
            let mut stack = AlignedMemory::zero_filled(executable.get_config().stack_size());
            let mut heap = AlignedMemory::with_capacity(0);
            let mut input: Vec<u8> = (0..WINDOW).map(|_| rng.gen()).collect();
            let window = stack.len() - WINDOW;
            rng.fill(&mut stack.as_slice_mut()[window..]);
            let before = (hex(&input), hex(&stack.as_slice()[window..]));
            let region = MemoryRegion::new(&raw mut input[..], ebpf::MM_INPUT_START);
            context.memory_mapping = create_memory_mapping(&executable, &mut stack, &mut heap, vec![region]).unwrap();

            let memory = match version {
                SBPFVersion::V2 => matches!(op & 0xf7, 0x27 | 0x37 | 0x87 | 0x97) || matches!(op, 0x2c | 0x3c | 0x8c | 0x9c),
                _ => matches!(op & 7, 1..=3),
            };
            let mut registers = [0; 12];
            registers[..11].fill_with(|| random(rng));
            let (text_address, _) = executable.get_text_bytes();
            for i in [dst, src, if op == 0x8d { imm as u8 } else { dst }] {
                // Into the two windows and just out of them, or for calls around the program.
                let to = match op {
                    0x8d => text_address.wrapping_add(rng.gen_range(-8..80i64) as u64),
                    _ if rng.gen() => ebpf::MM_INPUT_START.wrapping_add(rng.gen_range(-4..WINDOW as i64 + 4) as u64),
                    _ => ebpf::MM_STACK_START + (window + rng.gen_range(8..WINDOW + 4)) as u64,
                };
                if memory || op == 0x8d && rng.gen_bool(0.8) {
                    registers[usize::from(i.min(10))] = to;
                }
            }
            registers[11] = PC as u64;

            let stack_len = stack.len();
            let mut vm = EbpfVm::new(loader.clone(), version, &mut context, stack_len);
            vm.previous_instruction_meter = budget;
            vm.call_depth = depth as u64;
            let mut frames = vec![CallFrame::default(); DEPTH];
            let mut interpreter = Interpreter::new(&mut vm, &executable, registers, &mut frames);
            let goes_on = interpreter.step();
            let after = interpreter.reg;
            let error = match &vm.program_result {
                _ if goes_on => "goes on".to_string(),
                ProgramResult::Ok(_) => "exit".to_string(),
                ProgramResult::Err(error) => {
                    let text = format!("{error:?}");
                    text.split(|c: char| !c.is_alphanumeric()).next().unwrap().trim_start_matches("Stack").to_string()
                }
            };
            let left = vm.previous_instruction_meter - vm.due_insn_count;
            println!(
                "{} {prefix} {} {imm} {imm_high} {budget} {} {text_address} {stack_len} {syscall} {FUNCTION}|{}|{error}|{}|{left}|{}|{}|{}|{}",
                version as u8, off as u16, DEPTH - depth, list(&registers[..11]), list(&after), before.0, before.1,
                hex(&input), hex(&stack.as_slice()[window..]),
            );
        }
    }
}
