"""Compares the rules in checker/isa.py with what the interpreter of sbpf did, see reference.rs.

usage: isa.py OUTPUT_OF_REFERENCE JOBS
"""
import collections
import concurrent.futures
import sys

from z3 import is_app, is_bv_value, is_false, is_true, simplify, substitute

from checker import isa
from checker.__main__ import Layout
from checker.compare import EXIT_CODES
from checker.x86 import HOST_METER, HOST_STATUS, HOST_VALUE, IMM, IMM_HIGH, METER, NEXT, OFF, R, SYSCALL_R0, bv, frame

MASK = (1 << 64) - 1
STACK, INPUT = 2, 4  # the regions, by the upper half of the address
TEXT, REGIONS, HOST = 0x1000_0000, 0x2000_0000, 0x3000_0000
WINDOW, PC, SLOTS = 80, 2, 9
LAYOUT = Layout(32, (("aligned_end", 160), ("host_addr", 0), ("len", 8), ("mutable_len", 16), ("size", 32), ("vm_addr", 24)))
# What the verifier may object to in an instruction that exists.
OPERANDS = {
    "DivisionByZero", "UnsupportedLEBEArgument", "JumpOutOfCode", "JumpToMiddleOfLDDW", "ShiftWithOverflow", "InvalidRegister",
    "InvalidFunction", "InvalidSyscall", "UnalignedImmediate",
}  # fmt: skip


def check(line):
    """(version, opcode, difference or None)"""
    parts = line.rstrip("\n").split("|")
    if parts[0] == "rejected":
        version, prefix = map(int, parts[1].split())
        error = parts[2].removeprefix("VerifierError(").split("(")[0]
        invalid = isa.shape(version, prefix) is None
        return version, prefix & 0xFF, None if invalid or error in OPERANDS else f"the verifier says {parts[2]}, there is a rule"
    version, prefix, off, imm, imm_high, budget, calls, text, stack_len, syscall, function = map(int, parts[0].split())
    before, after = ([int(x) for x in parts[i].split(",")] for i in (1, 3))
    error, left = parts[2], int(parts[4])
    input_before, stack_before, input_after, stack_after = map(bytes.fromhex, parts[5:])
    shape = isa.shape(version, prefix)
    # In v3 and v4 the verifier lets calls with a bad `src` pass, and they fail when executed.
    rule = isa.rule(shape, LAYOUT) if shape else isa.invalid(prefix)

    # The memory of the host, as (address, bytes).
    window = HOST + stack_len - WINDOW
    lengths = [0, 0, stack_len, 0, WINDOW]
    hosts = [0, 0, HOST, 0, HOST + (1 << 32)]
    table = b"".join(b"".join(x.to_bytes(8, "little") for x in (hosts[i], lengths[i], lengths[i], i << 32)) for i in range(5))
    memory = {REGIONS: table + (5 << 32).to_bytes(8, "little"), window: stack_before, hosts[INPUT]: input_before}

    def read(address, size):
        for start, data in memory.items():
            if start <= address and address + size <= start + len(data):
                return int.from_bytes(data[address - start :][:size], "little")
        return 0  # the rule has terms for memory that is not accessed in the end

    following, meter = TEXT + 8 * (PC + 1), TEXT + 8 * (PC + budget)
    inputs = {
        IMM: imm, IMM_HIGH: imm_high, OFF: off, NEXT: following, METER: meter, HOST_METER: meter, HOST_STATUS: 0, HOST_VALUE: 0,
        frame("text_section"): TEXT, frame("text_section_len"): 8 * SLOTS, frame("text_section_host_to_vm"): (text - TEXT) & MASK,
        frame("calls_remaining"): calls, frame("memory_regions"): REGIONS,
    }  # fmt: skip
    inputs |= dict(zip(R, before))
    host_error = None
    if prefix & 0xFF == 0x85:
        # What the dispatcher returns.
        a = before[1:6]
        inputs[SYSCALL_R0] = sum(x * n for x, n in zip(a, (1, 3, 5, 7, 11))) & MASK
        inputs[HOST_VALUE] = max(budget - 1, 0)
        if imm == function and version < 3:
            inputs[HOST_STATUS], inputs[HOST_VALUE] = 2, 5
        elif imm != syscall or a[0] & 7 == 7:
            inputs[HOST_STATUS], host_error = 1, "SyscallError" if imm == syscall else "UnsupportedInstruction"
    else:
        # What `translate_*` returns for an access, and the direct access to the stack.
        inputs[HOST_STATUS], host_error = 1, "AccessViolation"
        length, r10 = stack_len, (before[10] - (STACK << 32)) & MASK
        limit, reach = length - 7, 1 << 15
        k = (1 << 63) - limit
        far = r10 >= limit - reach + 1
        usable = r10 <= length
        inputs[frame("stack_check")] = (r10 + k if far else r10) if usable else (1 << 63) + reach
        inputs[frame("stack_base")] = (HOST - k if far else HOST) & MASK
    pairs = [(term, bv(value, term.size())) for term, value in inputs.items()]

    def value(term):
        term = simplify(substitute(term, *pairs)) if not isinstance(term, (bool, int)) else bv(int(term))
        while not (is_bv_value(term) or is_true(term) or is_false(term)):
            found, todo, seen = [], [term], set()
            while todo:
                t = todo.pop()
                if t.get_id() in seen:
                    continue
                seen.add(t.get_id())
                if is_app(t) and t.decl().name().startswith("mem") and is_bv_value(t.arg(0)):
                    found.append((t, bv(read(t.arg(0).as_long(), t.size() // 8), t.size())))
                todo += t.children()
            assert found, f"no value for {term}"
            term = simplify(substitute(term, *found))
        return term.as_long() if is_bv_value(term) else is_true(term)

    expected = "exit" if rule.exit else "goes on"
    for condition, code in reversed(rule.errors):
        if value(condition):
            expected = host_error if code == isa.FROM_HOST else EXIT_CODES[code]
    if budget == 0:
        expected = EXIT_CODES[isa.BUDGET]
    if error != expected:
        return version, prefix & 0xFF, f"{rule.text}: the interpreter says {error}, the rule {expected}"
    if error not in ("goes on", "exit"):
        return version, prefix & 0xFF, None if (input_before, stack_before) == (input_after, stack_after) else "stores before an error"

    if rule.callee is not None and value(rule.callee_if):
        want = before[:10] + [(before[10] + (4096 if version in (0, 3, 4) else 0)) & MASK, value(rule.callee) // 8]
        want_left = budget - 1
    else:
        pc = PC if rule.exit else PC + rule.slots + (off - (off >> 15 << 16) if rule.jump is not None and value(rule.jump) else 0)
        want = [value(term) for term in rule.regs] + [pc]
        want_left = (value(rule.meter) - following) // 8 - (rule.slots - 1)
    if rule.store is not None:
        at, data = value(rule.store[0]), value(rule.store[1]).to_bytes(rule.store[1].size() // 8, "little")
        for start, old in memory.items():
            if start <= at < start + len(old):
                memory[start] = old[: at - start] + data + old[at - start + len(data) :]
    for what, got, wanted in (
        ("registers and pc", after, want), ("budget left", left, want_left),
        ("input", input_after, memory[hosts[INPUT]]), ("stack", stack_after, memory[window]),
    ):  # fmt: skip
        if got != wanted:
            return version, prefix & 0xFF, f"{rule.text}: {what}\n  interpreter: {got}\n  rule:        {wanted}\n  {line[:400]}"
    return version, prefix & 0xFF, None


def main():
    lines = open(sys.argv[1]).readlines()
    executed, rejected, opcodes, wrong = 0, 0, collections.defaultdict(set), []
    with concurrent.futures.ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for line, (version, op, difference) in zip(lines, pool.map(check, lines, chunksize=200)):
            if line.startswith("rejected"):
                rejected += 1
            else:
                executed += 1
                opcodes[version].add(op)
            if difference:
                wrong.append(f"V{version} opcode {op:#04x}: {difference}")
    for text in sorted(set(wrong))[:20]:
        print(text)
    covered = ", ".join(f"V{v} {len(ops)}" for v, ops in sorted(opcodes.items()))
    print(f"rules against the interpreter: {executed} instructions executed, {rejected} rejected by the verifier, {len(wrong)} differences")
    print(f"  opcodes executed: {covered}")
    sys.exit(bool(wrong) or not executed)


if __name__ == "__main__":
    main()
