"""usage: python -m checker DUMP_DIR FAST_STACK_HASH SOURCE_HASH [--versions 0,1,2,3,4] [--interpreter] [--jobs N]"""
import argparse
import collections
import dataclasses
import hashlib
import json
import multiprocessing
import os
import sys
import time

import capstone
from z3 import BoolVal, is_true

from . import entry, isa, stack
from .compare import check
from .x86 import ISLAND, NEXT, TEMPLATE, Cpu, Segment, Unsupported, bv

STEP = 128
STEPS = 0x2000_0000  # as in dump/dump.rs
# The templates after the 65536 for instructions, `AuxTemplate` in src/codegen/templates.rs.
AUXILIARY = [
    isa.Rule("the end of the program", errors=[(BoolVal(True), isa.OVERRUN)], checks_budget=True),
    isa.Rule("no-op between instructions"),
    isa.Rule("budget checkpoint", checks_budget=True),
]


@dataclasses.dataclass(frozen=True)
class Layout:
    slot_bits: int
    region: tuple


class Dump:
    """The generated code of one SBPF version, for the JIT or for the interpreter."""

    def __init__(self, directory, version, jit, source=None):
        with open(f"{directory}/v{version}.json") as f:
            self.data = d = json.load(f)
        if source and d["source"] != source:
            sys.exit(f"{directory} was not generated from this source")
        self.version, self.jit, self.targets = version, jit, {}
        self.layout = Layout(d["slot_bits"], tuple(sorted(d["region"].items())))
        self.templates = [(bytes.fromhex(code), extra, checks, tuple(map(tuple, rel))) for code, extra, checks, rel in d["templates"]]
        self.supports = d["jit_supports" if jit else "interpreter_supports"]
        code = bytes.fromhex(self.supports["code"])
        supports = Segment(self.supports["base"], code)
        island_code, _, _, island_relocations = self.templates[-1]
        island = Segment(ISLAND, island_code, island_relocations)
        entries = {name: ISLAND + at for name, at in zip(d["island_names"], d["island"])}
        constants = {}
        if self.supports["callx"] is not None:
            constants["callx"] = bv(self.supports["callx"])
        if jit:
            segments = [island, supports]
            if "Support" in {kind for t in self.templates for _, kind in t[3]}:
                constants["code"] = bv(supports.base)  # the JIT output starts with the supporting code
        else:
            with open(f"{directory}/v{version}.steps", "rb") as f:
                self.steps = f.read()
            segments = [Segment(STEPS, self.steps), supports]
            constants |= {"code": bv(STEPS), "jit_pc_section": bv(0)}
        fields = {int(at): name for at, name in d["frame"].items()}
        self.cpu = Cpu(segments, supports, entries, fields, d["vm_registers"], jit, constants)
        # Everything besides the template itself that a proof depends on.
        shared = [d["frame"], d["vm_registers"], d["slot_bits"], sorted(d["region"].items()), self.supports, d["island"], d["island_names"]]
        self.id = hashlib.sha256(repr(shared + [island_code, island_relocations]).encode()).digest()

    def template(self, prefix):
        """(key, start, end, slots, does it check the budget?)"""
        if self.jit:
            code, extra, checks, relocations = self.templates[prefix]
            self.cpu.segments = [Segment(TEMPLATE, code, relocations)] + self.cpu.segments[-2:]
            return (code, extra, checks, relocations), TEMPLATE, TEMPLATE + len(code), extra + 1, checks
        at = prefix * STEP
        code, targets = portable(self.steps[at : at + STEP], STEPS + at)
        return (code, tuple(map(self.target, targets))), STEPS + at, None, None, False

    def target(self, address):
        """What a proof has to know about the target of a branch: its address, or its code.

        Steps often jump to the end of another step, which one of the many is a matter of distance.
        The code there is the same: straight on to `Frame::exit`, without any relative address.
        """
        if address not in self.targets:
            self.targets[address] = address
            at = address - STEPS
            for _, size, name, operands in light.disasm_lite(self.steps[at : at + STEP], 0) if 0 <= at < len(self.steps) else ():
                at += size
                if name == "jmp" and operands.startswith("qword ptr [rbp"):
                    self.targets[address] = self.steps[address - STEPS : at]
                if name[0] == "j" or name == "call" or "rip" in operands:
                    break
        return self.targets[address]


light = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)


# {positions of the 32-bit branch offsets: {code with zeros there}}
branches = {}


def portable(code, base):
    """`code` with the targets of the branches that leave the step taken out, to compare steps.

    Decoding does not depend on the value of a branch offset. So code that equals known code
    everywhere else has its branches in the same places, and need not be decoded again.
    """
    for places, known in branches.items():
        blank = blanked(code, places)
        if blank in known:
            break
    else:
        places, at = [], 0
        for _, size, name, target in light.disasm_lite(code, base):
            at += size
            if (name[0] == "j" or name == "call") and target.startswith("0x") and not base <= int(target, 16) < base + STEP:
                places.append(at - 4)
        places = tuple(places)
        blank = blanked(code, places)
        branches.setdefault(places, set()).add(blank)
    return blank, tuple(base + at + 4 + int.from_bytes(code[at : at + 4], "little", signed=True) for at in places)


def blanked(code, places):
    for at in places:
        code = code[:at] + bytes(4) + code[at + 4 :]
    return code


def work(job):
    """Check the instructions with opcode `op`, for all versions."""
    directory, versions, jit, op = job
    proofs, found, counts = {}, [], collections.Counter()
    for version in versions:
        dump = load(directory, version, jit)
        for prefix in range(op, 65536, 256):
            shape = isa.shape(version, prefix)
            key, start, end, slots, checks = dump.template(prefix)
            key = (shape, key, dump.id)
            if key not in proofs:
                rule = isa.rule(shape, dump.layout) if shape else isa.invalid(prefix)
                proofs[key] = run(dump.cpu, rule, start, end, slots, checks)
            counts[version, shape is not None] += 1
            if proofs[key]:
                found.append((version, prefix, proofs[key]))
    counts["proofs"] = len(proofs)
    return found, counts


def run(cpu, rule, start, end, slots, checks):
    """None, or what is wrong."""
    always_fails = rule.errors and is_true(rule.errors[0][0])
    if slots not in (None, rule.slots) and not always_fails:
        return f"rule: {rule.text}\nBPF slots:\n  machine code: {slots}\n  rule:         {rule.slots}"
    try:
        return check(cpu, rule, start, end, checks)
    except Unsupported as e:
        return f"rule: {rule.text}\ncannot follow the machine code: {e}"


loaded = {}


def load(directory, version, jit, source=None):
    if (directory, version, jit) not in loaded:
        loaded[directory, version, jit] = Dump(directory, version, jit, source)
    return loaded[directory, version, jit]


def shared_code(dump):
    """The code that is not tied to one instruction."""
    found = [("entry point", text) for text in entry.check_entry(dump.data, dump.supports)]
    if dump.jit:
        for i, rule in enumerate(AUXILIARY):
            key, start, end, slots, checks = dump.template(65536 + i)
            found.append((rule.text, run(dump.cpu, rule, start, end, slots, checks)))
        rule = isa.Rule("a branch or call into the middle of an instruction", errors=[(BoolVal(True), isa.INVALID)])
        dump.cpu.constants["next_insn"] = NEXT
        found.append((rule.text, run(dump.cpu, rule, dump.cpu.island["InvalidCallTarget"], None, None, True)))
        del dump.cpu.constants["next_insn"]
    return [(what, text) for what, text in found if text]


def report(where, text):
    print(f"{'NOT CHECKED' if 'UNDECIDED' in text or 'cannot follow' in text else 'MISMATCH'} {where}\n{text}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dump")
    parser.add_argument("stack_hash")
    parser.add_argument("source_hash")
    parser.add_argument("--versions", default="0,1,2,3,4")
    parser.add_argument("--interpreter", action="store_true", help="check the interpreter as well")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    versions = [int(v) for v in args.versions.split(",")]
    failed = 0

    for text in stack.check_stack(args.stack_hash):
        failed += 1
        report("in the r10 shortcut", text)
    for jit in (True, False) if args.interpreter else (True,):
        name, start = "JIT" if jit else "interpreter", time.time()
        for version in versions:
            for what, text in shared_code(load(args.dump, version, jit, args.source_hash)):
                failed += 1
                report(f"V{version} {name}, {what}", text)
        jobs = [(args.dump, versions, jit, op) for op in range(256)]
        counts, groups = collections.Counter(), {}
        with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
            for done, (found, n) in enumerate(pool.imap_unordered(work, jobs), 1):
                if done % 32 == 0:
                    print(f"{name}: {done} of {len(jobs)} opcodes after {time.time() - start:.0f} s", file=sys.stderr, flush=True)
                counts += n
                for version, prefix, text in found:
                    # One report per version, opcode and kind of difference.
                    kind = "".join(line for line in text.splitlines() if line.endswith(":") or "cannot" in line or "UNDECIDED" in line)
                    groups.setdefault((version, prefix & 0xFF, kind), []).append((prefix, text))
        for i, ((version, op, _), items) in enumerate(sorted(groups.items())):
            failed += len(items)
            prefix, text = min(items)
            if i < 10:
                report(f"V{version} {name}, opcode {op:#04x} (first 16 bits {prefix:#06x}, {len(items)} like it)", text)
        if len(groups) > 10:
            print(f"... and {len(groups) - 10} more kinds\n")
        for version in versions:
            good, bad = counts[version, True], counts[version, False]
            print(f"V{version} {name}: {good} instructions and {bad} invalid encodings compared")
        print(f"{name}: {counts['proofs']} distinct proofs in {time.time() - start:.0f} s")
    print(f"{failed} mismatches or not checked" if failed else "no mismatch")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
