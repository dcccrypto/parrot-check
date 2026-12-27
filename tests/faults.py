"""Plants faults in the generated code and counts how many the checker finds.

usage: faults.py DUMP_DIR [--interpreter] [--count N] [--jobs N]

Each fault is one flipped bit in one x86 instruction that a random BPF instruction executes, in its
template or in the code it shares with others. The faults that are not found are printed, to see
if they matter: some flipped bits do not change what the code does.
"""
import argparse
import collections
import concurrent.futures
import copy
import random
import re
import sys

from checker import entry, isa
from checker.__main__ import load, run
from checker.x86 import ISLAND, TEMPLATE, Segment, Unsupported, decoder

VERSIONS = 0, 2, 3
CONDITION = re.compile(r"j(?!mp)")


def executed(cpu, start, end):
    """The x86 instructions on all paths, by address."""
    found = {}
    for p in cpu.run(cpu.start(start), end):
        trace = p.trace
        while trace:
            trace, ins = trace
            found[ins.address] = ins
    return found


def kind(old, new):
    """What a flipped bit turned `old` into."""
    if new is None or new.size != old.size:
        return "other length or no instruction"
    if old.mnemonic != new.mnemonic:
        return "condition of a jump" if CONDITION.match(old.mnemonic) and CONDITION.match(new.mnemonic) else "operation"
    if [op.type for op in old.operands] != [op.type for op in new.operands]:
        return "operation"
    if [op.size for op in old.operands] != [op.size for op in new.operands]:
        return "operand size"
    numbers = r"0x[0-9a-f]+|\b\d+\b"
    if re.sub(numbers, "", old.op_str) == re.sub(numbers, "", new.op_str):
        return "constant, offset or jump target" if old.op_str != new.op_str else "same instruction"
    return "register"


def one(job):
    """(kind, where, found?, text)"""
    directory, jit, seed = job
    rng = random.Random(seed)
    version = rng.choice(VERSIONS)
    dump = load(directory, version, jit)
    while (shape := isa.shape(version, prefix := rng.randrange(65536))) is None:
        pass
    rule = isa.rule(shape, dump.layout)
    _, start, end, slots, checks = dump.template(prefix)
    title = f"V{version} {rule.text}"
    if jit and seed % 10 == 0:
        # What the template tells the linker.
        code, _, _, relocations = dump.templates[prefix]
        which = rng.randrange(3)
        if which == 0:
            return "slots of the instruction", "template", run(dump.cpu, rule, start, end, slots + 1, checks) is not None, title
        if which == 1 and not checks and not rule.checks_budget:
            return "claims to check the budget", "template", run(dump.cpu, rule, start, end, slots, True) is not None, title
        if relocations:
            i = rng.randrange(len(relocations))
            field, name = relocations[i]
            other = rng.choice([r for r in ("InsnOffset", "TakenBranch", *dump.cpu.island) if r != name] + [None])
            changed = [r for r in relocations if r != (field, name)] + ([(field, other)] if other else [])
            cpu = copy.copy(dump.cpu)
            cpu.segments = [Segment(TEMPLATE, code, changed)] + cpu.segments[1:]
            return "relocation", "template", run(cpu, rule, start, end, slots, checks) is not None, f"{title}: {name} -> {other}"
    trace = executed(dump.cpu, start, end)
    if not trace:
        return "same instruction", "template", False, title  # a move to the same register, no code at all
    address = rng.choice(sorted(trace))
    old = trace[address]
    segment = next(s for s in dump.cpu.segments if s.base <= address < s.base + len(s.code))
    at = address - segment.base
    raw = bytearray(segment.code)
    raw[at + rng.randrange(old.size)] ^= 1 << rng.randrange(8)
    new = next(decoder.disasm(bytes(raw[at : at + 16]), address), None)
    cpu = copy.copy(dump.cpu)
    cpu.segments = [Segment(s.base, bytes(raw), s.relocations) if s is segment else s for s in cpu.segments]
    where = "template" if segment.base == TEMPLATE or not jit and segment is dump.cpu.segments[0] else "island" if segment.base == ISLAND else "shared code"
    text = f"{title}: `{old.mnemonic} {old.op_str}` -> `{new.mnemonic + ' ' + new.op_str if new else 'nothing'}`"
    return kind(old, new), where, run(cpu, rule, start, end, slots, checks) is not None, text


def entry_faults(directory):
    """Every bit of the entry point."""
    dump = load(directory, 3, True)
    base, code = dump.supports["base"], bytes.fromhex(dump.supports["code"])
    at, size = dump.supports["entry_point"] - base, 0
    for ins in decoder.disasm(code[at : at + 200], 0):
        size += ins.size
        if ins.mnemonic == "ret":
            break
    for bit in range(8 * size):
        changed = bytearray(code)
        changed[at + bit // 8] ^= 1 << bit % 8
        old = next(ins for ins in decoder.disasm(code[at : at + size], 0) if ins.address <= bit // 8 < ins.address + ins.size)
        new = next(decoder.disasm(bytes(changed[at + old.address :][:16]), old.address), None)
        try:
            found = bool(entry.check_entry(dump.data, dump.supports | {"code": changed.hex()}))
        except (KeyError, ValueError, IndexError, TypeError, AttributeError, Unsupported):
            found = True  # the checker stops with an error
        yield kind(old, new), "entry point", found, f"entry: `{old.mnemonic} {old.op_str}` -> `{new.mnemonic + ' ' + new.op_str if new else 'nothing'}`"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dump")
    parser.add_argument("--interpreter", action="store_true")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    planted, missed, texts = collections.Counter(), collections.Counter(), []
    jobs = [(args.dump, not args.interpreter, seed) for seed in range(args.count)]
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one, jobs, chunksize=20))
    if not args.interpreter:
        results += entry_faults(args.dump)
    for name, where, found, text in results:
        if name == "same instruction":
            continue
        planted[where, name] += 1
        if not found:
            missed[where, name] += 1
            texts.append(text)
    lines = [f"faults planted in the {'interpreter' if args.interpreter else 'JIT'}: {sum(planted.values())}, not found: {len(texts)}"]
    lines += [f"  {where}, {name}: {n - missed[where, name]} of {n} found" for (where, name), n in sorted(planted.items())]
    lines += [f"  not found: {text}" for text in sorted(set(texts))]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
