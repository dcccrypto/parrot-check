"""Compares one template, or one interpreter step, with the rule for its BPF instruction."""
import typing

from z3 import (
    And, BoolVal, If, LShR, Not, Or, SolverFor, UGE, UGT, ULT, is_bool, is_bv, is_bv_value, is_expr, is_true, sat,
    simplify, unsat, z3util,
)  # fmt: skip

from . import isa
from .x86 import MEM, METER, NEXT, OFF, R, RAX, RCX, RDX, GUEST, RINSN, bv, frame, low, sext, zext

EXIT_CODES = {
    0: "goes on", isa.INVALID: "UnsupportedInstruction", isa.BUDGET: "ExceededMaxInstructions",
    isa.DEPTH: "CallDepthExceeded", isa.DIVIDE_BY_ZERO: "DivideByZero", isa.OVERRUN: "ExecutionOverrun",
    isa.OUTSIDE_TEXT: "CallOutsideTextSegment", isa.FROM_HOST: "the error set by the host function",
    isa.DIVIDE_OVERFLOW: "DivideOverflow",
}  # fmt: skip


class Claim(typing.NamedTuple):
    """On this path the machine code has `got`, and the rule says `want`."""

    what: str
    got: typing.Any
    want: typing.Any


class Terms:
    """What the claims about the paths of one rule have in common."""

    def __init__(self, cpu, rule):
        self.error = bv(0, 8)
        for condition, code in reversed(rule.errors):
            self.error = If(condition, bv(code, 8), self.error)
        self.exceeded = UGT(NEXT, rule.meter_checked)
        self.left_on_error = rule.meter_checked - NEXT if rule.left_on_error is None else rule.left_on_error
        # Taking a branch moves the limit along with the instruction pointer.
        self.moved = BoolVal(False) if rule.jump is None else rule.jump
        distance = bv(0) if rule.jump is None else If(rule.jump, sext(OFF) << 3, bv(0))
        self.following = simplify(NEXT + 8 * (rule.slots - 1) + distance)
        self.meter = simplify(rule.meter + distance)
        # Host addresses that may be read: (address, width, condition)
        self.reads = [(simplify(address), width, condition) for address, width, condition in rule.reads]
        if not cpu.jit:
            self.reads.append((self.following, 16, BoolVal(True)))
        if rule.callee is not None and cpu.jit:
            self.reads.append((simplify(frame("jit_pc_section") + LShR(rule.callee, 1)), 32, BoolVal(True)))
        elif rule.callee is not None:
            self.reads.append((simplify(frame("text_section") + rule.callee), 16, BoolVal(True)))


def claims(cpu, rule, terms, p, checks_budget):
    """Everything that has to hold at the end of path `p`."""
    out = []
    same = lambda what, got, want: out.append(Claim(what, got, want))
    must = lambda what, holds: out.append(Claim(what, holds, True))
    error, exceeded, following, meter = terms.error, terms.exceeded, terms.following, terms.meter
    limit = frame("text_section_limit")

    if p.end == "trap":
        must("the CPU does not fault in a division", False)
        return out
    if p.end == "beyond the jump table":
        must("jumps within the table", False)
        return out

    for width, address in p.loads:
        places = [(a, condition) for a, w, condition in terms.reads if w == width]
        allowed = [condition for a, condition in places if a.eq(address)]
        allowed = allowed or [And(condition, address == a) for a, condition in places]
        must(f"reads {width // 8} bytes only where the instruction needs to", Or(*allowed))

    host = [c for c in p.calls if c["to"] != "BPF"]
    callee = [c for c in p.calls if c["to"] == "BPF"]
    must("calls at most one host and one BPF function", len(host) <= 1 and len(callee) <= 1)
    for c in host[:1]:
        if rule.host is None:
            must("calls no host function", False)
            continue
        must("calls a host function only if needed", rule.host_if)
        same("rsp modulo 16 at the call of the host function", c["sp"] % 16, 0)
        same("called host function", c["to"], rule.host["to"])
        for name, want in rule.host.items():
            if name == "args":
                for i, (a, b) in enumerate(zip(c["args"], want)):
                    same(f"argument r{i} of the host function", a, b)
            elif name != "to" and want is not None and name in c:
                same(f"argument `{name}` of the host function", c[name], want)
    for c in callee[:1]:
        if rule.callee is None:
            must("calls no BPF function", False)
            continue
        must("calls a BPF function only if needed", rule.callee_if)
        callee_claims(cpu, rule, c, same)

    if p.end == "ret":
        must("returns only for `exit`", rule.exit)
        same("exit code", low(p.reg[RAX], 8), If(exceeded, bv(isa.BUDGET, 8), bv(0, 8)))
        same("budget left, in bytes", p.reg[RDX], METER - NEXT)
        same("address after the last instruction", p.reg[RCX], NEXT)
        registers(rule, p, same)
        unchanged_frame(cpu, p, same)
        must("does not write memory", not p.stores)
        return out

    if p.end == "exit":
        code = low(p.reg[RAX], 8)
        at, left = NEXT, terms.left_on_error
        finished = BoolVal(False)
        if not cpu.jit:
            # A step also stops if the next instruction is beyond the budget or the program.
            finished = And(Not(exceeded), error == 0)
            late = If(UGE(following, meter), bv(isa.BUDGET, 8), If(UGE(following, limit), bv(isa.OVERRUN, 8), bv(0, 8)))
            at = If(finished, If(late == isa.BUDGET, meter + 8, following + 8), at)
            left = If(finished, meter - following - 8, left)
            error = If(error == 0, late, error)
        want = If(exceeded, bv(isa.BUDGET, 8), error)
        same("exit code", code, want)
        same("address after the last instruction", p.reg[RCX], If(exceeded, rule.meter_checked + 8, at))
        same("budget left, in bytes", If(code == isa.BUDGET, bv(0), p.reg[RDX]), If(want == isa.BUDGET, bv(0), left))
        # Out of budget, it does not matter whether the store still happened.
        stores(rule, p, same, must, finished, BoolVal(False) if cpu.jit else exceeded)
        return out

    must("ends only for `exit`", not rule.exit)
    if checks_budget or rule.checks_budget:
        error = If(exceeded, bv(isa.BUDGET, 8), error)
    same("exit code", bv(0, 8), error)
    must("calls the host function if needed", bool(host) or rule.host is None or Not(rule.host_if))
    must("calls the BPF function if needed", bool(callee) or rule.callee is None or Not(rule.callee_if))
    registers(rule, p, same)
    stores(rule, p, same, must, BoolVal(True))
    same("rsp, relative to the start", p.sp, 0)
    unchanged_frame(cpu, p, same)
    same("budget limit (rdx)", p.reg[RDX], meter)
    if cpu.jit:
        same("takes the branch", p.end == "taken", terms.moved)
        same("rax", p.reg[RAX], RINSN)
    else:
        same("rax, the next instruction", p.reg[RAX], following + 8)
        same("next step", p.target, cpu.constants["code"] + (zext(MEM[16](following)) << 7))
        must("stays within the budget", ULT(following, meter))
        must("stays within the program", ULT(following, limit))
    return out


def registers(rule, p, same):
    for i, host in enumerate(GUEST):
        same(f"r{i}", p.reg[host], rule.regs[i])


def unchanged_frame(cpu, p, same):
    for name, value in p.frame.items():
        # `next_insn` is only read right after a call has set it.
        start = cpu.constants.get(name, frame(name))
        if name != "next_insn" and not value.eq(start):
            same(f"`Frame::{name}`", value, start)


def stores(rule, p, same, must, finished, either=BoolVal(False)):
    exactly = finished if p.stores else BoolVal(True) if rule.store is None else Not(finished)
    must("writes memory exactly if the rule does", Or(either, exactly))
    if p.stores and (rule.store is None or len(p.stores) > 1):
        must("writes memory at most once, and only for a store", False)
    elif p.stores:
        (address, value), (want_address, want_value) = p.stores[0], rule.store
        same("bits written", value.size(), want_value.size())
        same("host address written to", address, want_address)
        if value.size() == want_value.size():
            same("value written", value, want_value)


def callee_claims(cpu, rule, c, same):
    """The state in which a BPF function is entered."""
    before = lambda name: cpu.constants.get(name, frame(name))
    first = before("text_section") + rule.callee
    same("rsp modulo 16 at the call", c["sp"] % 16, 8)
    if cpu.jit:
        same("call target", c["target"], before("code") + zext(MEM[32](before("jit_pc_section") + LShR(rule.callee, 1))))
        same("`Frame::next_insn` at the call", c["frame"]["next_insn"], first + 8)
        same("rax at the call", c["rinsn"], RINSN)
    else:
        same("call target", c["target"], before("code") + (zext(MEM[16](first)) << 7))
        same("rax at the call", c["rinsn"], first + 8)
    same("budget limit at the call", c["meter"], METER + first - NEXT)
    for i in range(10):
        same(f"r{i} at the call", c["regs"][i], R[i])
    same("r10 at the call", c["regs"][10], R[10] + before("stack_frame_bump"))
    # See `stack.py` for what these two are for.
    check = before("stack_check") + before("stack_frame_bump")
    switch = ULT(check - before("stack_check_switch"), before("stack_check_k"))
    changed = {
        "calls_remaining": before("calls_remaining") - 1,
        "stack_check": If(switch, check + before("stack_check_k"), check),
        "stack_base": If(switch, before("stack_base") - before("stack_check_k"), before("stack_base")),
    }
    for name, value in c["frame"].items():
        want = changed.get(name, before(name))
        if name != "next_insn" and not value.eq(want):
            same(f"`Frame::{name}` at the call", value, want)


def formula(claim):
    got, want = claim.got, claim.want
    if isinstance(got, (bool, int, str)) and isinstance(want, (bool, int, str)):
        return BoolVal(got == want)
    if want is True:
        return simplify(got)
    return simplify(got == want)


def identical(claim):
    """Both sides are the same term, so there is nothing to prove."""
    return claim.got is claim.want or (is_expr(claim.got) and is_expr(claim.want) and claim.got.eq(claim.want))


def solver(assume):
    s = SolverFor("QF_UFBV")
    s.set("timeout", 20_000)
    s.add(*assume)
    return s


def refute(assume, path_claims):
    """None if all claims hold, else (claim, model). The model is None if the solver gave up."""
    todo = [(c, f) for c in path_claims if not identical(c) and not is_true(f := formula(c))]
    if not todo:
        return None
    s = solver(assume)
    s.add(Not(And(*[f for _, f in todo])))
    if s.check() == unsat:
        return None
    undecided = None
    for c, f in todo:
        s = solver(assume)
        s.add(Not(f))
        result = s.check()
        if result == sat:
            return c, s.model()
        if result != unsat:
            undecided = c, None
    return undecided


def check(cpu, rule, start, end, checks_budget):
    """None, or a description of how the machine code differs from the rule."""
    if cpu.jit:
        cases = [[frame("jit_pc_section") != 0]]
    else:
        # Each interpreter step makes sure that the next one is within the budget. Only the first
        # instruction of a program or of a called function may run with no budget left at all.
        cases = [[UGE(METER, NEXT), (METER - NEXT) & 7 == 0], [METER == NEXT - 8, UGE(NEXT, 8)]]
    first, terms = cpu.start(start), Terms(cpu, rule)
    for p in cpu.run(first, end):
        path_claims = claims(cpu, rule, terms, p, checks_budget)
        for case in cases:
            failed = refute(rule.assume + case + p.cond, path_claims)
            if failed:
                return explain(rule, p, *failed)
    return None


def explain(rule, p, claim, model):
    lines = [f"rule: {rule.text}"]
    if model is None:
        return "\n".join([f"UNDECIDED: the solver gave up on `{claim.what}`"] + lines)
    value = lambda t: model.eval(t, model_completion=True)

    def show(t):
        if not is_bool(t) and not is_bv(t):
            return str(t)
        v = value(t)
        if claim.what == "exit code":
            return EXIT_CODES.get(v.as_signed_long(), str(v))
        return f"{v.as_long():#x}" if is_bv_value(v) else str(v).lower()

    used = {}
    for t in [claim.got, claim.want, *p.cond]:
        if is_bool(t) or is_bv(t):
            used.update({str(v): v for v in z3util.get_vars(t)})
    inputs = [f"{name} = {value(v).as_long():#x}" for name, v in sorted(used.items()) if name not in ("NEXT", "METER", "RINSN")]
    if "METER" in used:
        inputs.append(f"budget left after this instruction = {value(METER - NEXT).as_signed_long() // 8}")
    lines.append("with: " + (", ".join(inputs) or "any input"))
    lines.append(f"{claim.what}:")
    lines.append(f"  machine code: {show(claim.got)}")
    lines.append(f"  rule:         {show(claim.want)}")
    lines.append("executed:")
    trace, p_trace = [], p.trace
    while p_trace:
        p_trace, ins = p_trace
        trace.append(f"  {ins.mnemonic} {ins.op_str}".rstrip())
    return "\n".join(lines + trace[::-1])
