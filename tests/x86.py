"""Compares the x86-64 model in checker/x86.py with an emulator, one instruction at a time.

usage: x86.py DUMP_DIR

Takes the instructions from the generated code. Those that branch or use rsp, rbp or rip are left
out: they only move data between places that the model keeps by name.
"""
import collections
import random
import sys

import unicorn
from capstone import x86 as X
from unicorn import x86_const as U
from z3 import is_bv_value, is_false, is_true, simplify, substitute

from checker.__main__ import load
from checker.x86 import MEM, RAX, RDX, REGISTERS, RBP, RSP, Cpu, Segment, Unsupported, bv, decoder

CODE, DATA = 0x10_0000, 0x20_0000
UNICORN = [getattr(U, f"UC_X86_REG_{name}") for name in "RAX RCX RDX RBX RSP RBP RSI RDI R8 R9 R10 R11 R12 R13 R14 R15".split()]
EDGES = [0, 1, 2, 31, 32, 33, 63, 64, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 1 << 32, 1 << 63, (1 << 63) - 1, (1 << 64) - 1, (1 << 64) - 2]
CONDITIONS = "e ne b ae be a l ge le g s ns o no".split()
INSTANCES, INPUTS = 20, 12


def instructions(directory):
    """{(name, kinds and sizes of the operands): {bytes: instruction}}"""
    forms, seen = collections.defaultdict(dict), set()
    for version in range(5):
        dump = load(directory, version, True)
        codes = {code for code, *_ in dump.templates} | {bytes.fromhex(dump.supports["code"])}
        for code in codes - seen:
            for ins in decoder.disasm(code, 0):
                registers = {r for op in ins.operands for r in ([op.reg] if op.type == X.X86_OP_REG else [op.mem.base, op.mem.index] if op.type == X.X86_OP_MEM else []) if r}  # fmt: skip
                names = {ins.reg_name(r) for r in registers}
                if ins.mnemonic[0] == "j" or ins.mnemonic in ("call", "ret", "push", "pop", "leave", "int3", "nop", "rep movsq"):
                    continue
                if "rip" in names or any(REGISTERS[n][0] in (RSP, RBP) for n in names):
                    continue
                form = ins.mnemonic, tuple((op.type, op.size) for op in ins.operands)
                forms[form][bytes(ins.bytes)] = ins
        seen |= codes
    return forms


def conditions(cf, zf, sf, of):
    yes = {"e": zf, "b": cf, "be": cf or zf, "l": sf != of, "le": zf or sf != of, "s": sf, "o": of}
    opposite = {"ne": "e", "ae": "b", "a": "be", "ge": "l", "g": "le", "ns": "s", "no": "o"}
    return yes | {name: not yes[other] for name, other in opposite.items()}


def compare(emulator, ins):
    """None, or a description of the difference."""
    number = lambda: random.choice(EDGES) if random.random() < 0.5 else random.getrandbits(random.choice([8, 32, 64]))
    regs = [number() for _ in range(16)]
    width = ins.operands[0].size * 8 if ins.operands else 0
    for op in ins.operands:
        if op.type == X.X86_OP_MEM and ins.mnemonic != "lea":
            index = REGISTERS[ins.reg_name(op.mem.index)][0] if op.mem.index else None
            offset = op.mem.disp
            if index is not None:
                regs[index] = random.randrange(16)
                offset += regs[index] * op.mem.scale
            regs[REGISTERS[ins.reg_name(op.mem.base)][0]] = (DATA + 0x800 - offset) % 2**64
    if ins.mnemonic in ("div", "idiv"):
        # The model insists on this.
        negative = ins.mnemonic == "idiv" and regs[RAX] >> (width - 1) & 1
        regs[RDX] = 2**width - 1 if negative else 0
    if ins.mnemonic == "bzhi" and regs[REGISTERS[ins.reg_name(ins.operands[2].reg)][0]] & 0xFF >= width:
        return None  # QEMU, and so Unicorn, gets this case wrong

    # Start with the flags of `cmp a, b`, to see which instructions leave them alone.
    a, b = number(), number()
    signed = lambda x: x - (x >> 63 << 64)
    difference = signed(a) - signed(b)
    flags = conditions(a < b, a == b, (a - b) >> 63 & 1 == 1, not -(2**63) <= difference < 2**63)
    data = random.randbytes(0x1000)
    emulator.mem_write(CODE, bytes(ins.bytes))
    emulator.ctl_remove_cache(CODE, CODE + 16)
    emulator.mem_write(DATA, data)
    for i, value in enumerate(regs):
        emulator.reg_write(UNICORN[i], value)
    emulator.reg_write(U.UC_X86_REG_EFLAGS, 0x202 | flags["b"] | flags["e"] << 6 | flags["s"] << 7 | flags["o"] << 11)
    emulator.emu_start(CODE, CODE + ins.size, count=1)
    trapped = emulator.reg_read(U.UC_X86_REG_RIP) == CODE  # a division error

    cpu = Cpu([Segment(CODE, bytes(ins.bytes))], None, {}, {}, 0, True, {})
    p = cpu.start(CODE)
    p.reg, p.flags = [bv(x) for x in regs], ("sub", bv(a), bv(b))
    forks = cpu.step(p)

    def value(term):
        reads = [(MEM[w](at), bv(int.from_bytes(data[at.as_long() - DATA :][: w // 8], "little"), w)) for w, at in p.loads]
        term = simplify(substitute(term, *reads))
        assert is_bv_value(term) or is_true(term) or is_false(term), term
        return term.as_long() if is_bv_value(term) else is_true(term)

    if any(value(c) for fork in forks for c in fork.cond) != trapped:
        return f"the emulator {'traps' if trapped else 'does not trap'}"
    if trapped:
        return None
    for i in range(16):
        if value(p.reg[i]) != emulator.reg_read(UNICORN[i]):
            return f"register {i}: model {value(p.reg[i]):#x}, emulator {emulator.reg_read(UNICORN[i]):#x}, before {[hex(x) for x in regs]}"
    memory = bytearray(data)
    for at, stored in p.stores:
        memory[value(at) - DATA : value(at) - DATA + stored.size() // 8] = value(stored).to_bytes(stored.size() // 8, "little")
    if bytes(emulator.mem_read(DATA, len(data))) != memory:
        return "memory"
    f = emulator.reg_read(U.UC_X86_REG_EFLAGS)
    actual = conditions(f & 1 == 1, f >> 6 & 1 == 1, f >> 7 & 1 == 1, f >> 11 & 1 == 1)
    for cc in CONDITIONS:
        try:
            modelled = value(cpu.condition(p, cc))
        except Unsupported:
            continue  # the model refuses to use this flag
        if modelled != actual[cc]:
            return f"condition {cc}: model {modelled}, emulator {actual[cc]}, before {[hex(x) for x in regs]}"
    return None


def main():
    random.seed(1)
    emulator = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    emulator.ctl_set_cpu_model(U.UC_CPU_X86_HASWELL)
    emulator.mem_map(CODE, 0x1000)
    emulator.mem_map(DATA, 0x1000)
    emulator.hook_add(unicorn.UC_HOOK_INTR, lambda uc, number, _: uc.emu_stop())
    forms = instructions(sys.argv[1])
    compared, wrong, unknown = 0, 0, set()
    for (name, _), found in sorted(forms.items()):
        for ins in random.sample(list(found.values()), min(INSTANCES, len(found))):
            for _ in range(INPUTS):
                try:
                    text = compare(emulator, ins)
                except Unsupported as e:
                    unknown.add(f"{name} ({e})")
                    break
                compared += 1
                if text:
                    wrong += 1
                    if wrong <= 10:
                        print(f"`{ins.mnemonic} {ins.op_str}`: {text}")
                    break
    names = sorted({name for name, _ in forms})
    print(f"x86 model against the emulator: {len(forms)} forms of {len(names)} instructions, {compared} runs, {wrong} differences")
    if unknown:
        print("  not modelled, so the checker would stop at them:", ", ".join(sorted(unknown)))
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
