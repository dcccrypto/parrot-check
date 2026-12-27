# parrot-check

Compares the x86-64 code that Parrot, the new JIT and interpreter of
[sbpf](https://github.com/anza-xyz/sbpf), generates for every BPF instruction with a separate
description of what that instruction should do. An SMT solver compares them for all register values,
immediates and offsets, not just for samples.

    ./check                 # sbpf at the commit pinned in the script
    ./check main            # or a commit, a branch, or pr/402
    ./check --interpreter   # the interpreter of Parrot as well
    tests/run               # tests of the checker itself
    programs/run            # whole random programs in all engines, needs x86-64, see below

It needs bash, git, Python 3.9 and Rust. The code is generated and examined, not run, so it does not
need an x86-64 machine; the results below are from an arm64 Mac. The first run downloads sbpf, Z3 and
Capstone. The JIT takes 3 to 5 minutes of CPU time and the interpreter another 35 (80 for #402),
spread over all cores.

If something is wrong, it says which instruction, with which values, and what the code did. This is
`callx r5` after I made the generator use r4 for it (shortened):

    MISMATCH V3 JIT, opcode 0x8d (first 16 bits 0x058d, 11 like it)
    rule: callx r5
    with: r4 = 0xffffffffffffffff, r5 = 0xfffffffffffffffe, budget left after this instruction = 0, ...
    exit code:
      machine code: CallOutsideTextSegment
      rule:         goes on

## Results

On 2026-12-29, SBPFv0 to v4. "Programs" is `programs/run`, 10 minutes on four cores, on
x86-64 Linux.

| sbpf | commit | JIT | interpreter | programs |
| --- | --- | --- | --- | --- |
| main | a8f6c34 | no mismatch | no mismatch | 2.1 million, no difference |
| #395 | 6f1b8e8 | no mismatch | not run | 2.4 million, no difference |
| #396 | 580bc22 | no mismatch | not run | 1.7 million, no difference |
| #400 | 2fb9340 | no mismatch | not run | 2.3 million, no difference |
| #402 | d0af7d9 | no mismatch | no mismatch | 1.7 million, no difference |

For each version these are all 65,536 combinations of opcode, `dst` and `src`. The 10,098 to 12,428
that are instructions must do what the rule says, the others must stop with `UnsupportedInstruction`.
#402 contains the commits of the other three. #313 and #325 are about other architectures. #265 and
#316 are based on an older main, which `dump/prepare.py` does not know; it says so and stops.

Planted faults, on main:

- 4,666 single flipped bits, in the JIT and in the interpreter: 4,620 found. `tests/run` prints the
  other 46. They make no difference to anything compared below, such as `shl rcx, 7` turned into
  `shl rcx, 0x47`.
- 40 bugs in the Rust code of the generator, such as a wrong register, a missing sign extension or a
  bound that is off by one, in the JIT of v0, v2 and v3: all found.
- 6 bugs in the Rust code around it (branch offsets, budget checkpoints, `translate_store`, the
  initial call depth, the reported pc, `pc_section`): none found. See "What is not covered".

## What is compared

- r0 to r10, memory written, the error, its pc and the budget left, for each instruction by itself;
- the registers and the stack of the host, as the next template expects them;
- branch targets, and what a template tells the linker: relocations, slots, budget check;
- calls into Rust and into other BPF functions: when, with which arguments, with which alignment;
- the shared code for calls, memory, division and errors, and the entry point;
- that x86 memory reads go only to where the instruction has to look.

## What is assumed

- `checker/isa.py` is right. `tests/run` compares it with `src/interpreter.rs` on random instructions.
- `checker/x86.py` is right about x86. `tests/run` compares it with QEMU, through Unicorn.
- The program passed the verifier.
- The memory regions and the stack stay where they are while a program runs.
- The Rust functions that the code calls are right, such as `translate_load` and the syscalls.
- Z3 and Capstone are right.

## Random programs

`programs/run` is for what the checker assumes: linking, calls into Rust, `translate_store`. It runs
random programs in `src/interpreter.rs`, the old JIT and both modes of Parrot and compares the
result, the budget, the pc and the memory. They have calls, `callx` through every register, loops, a
syscall and two input regions. With one minute on one core for each of the 46 bugs above it finds 35
of the 40 and 4 of the 6. So neither of the two replaces the other.

## What is not covered

- By the checker: all of Parrot that is Rust and runs for each program. That is placing the templates
  one after another, relocations, budget checkpoints, no-ops, `pc_section`, `enter` and
  `finish_execution`. Random programs run through it, which proves nothing.
- Registers after an error, and memory once the budget has run out. Parrot may differ there.
- The `tracer` feature, the old JIT, other architectures, speed.
- The bytes are those the generator emits on your machine, not those in a running validator.

[WRITEUP.md](WRITEUP.md) explains how it works. License: Apache-2.0.
