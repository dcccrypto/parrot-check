"""What every BPF instruction has to do, for SBPF versions 0 to 4.

Written from `src/interpreter.rs`, without looking at the generated code; `tests/isa.py` runs it
against that interpreter. `rule` gives the outcome of one instruction as terms over its inputs
(see `x86.py`): the errors in order of precedence, then the new registers and budget, the store,
and what is asked of the host.
"""
import dataclasses
import functools
import typing

from z3 import And, BoolVal, Concat, Extract, If, LShR, Not, Or, SRem, UDiv, UGE, UGT, ULE, ULT, URem

from .x86 import (
    CALLEE, CALLEE_LEFT, HOST_METER, HOST_STATUS, HOST_VALUE, IMM, IMM_HIGH, MEM, METER, NEXT, OFF, R, SYSCALL_R0,
    bv, frame, low, sext, zext,
)  # fmt: skip

# The exit codes of src/codegen/mod.rs.
INVALID, BUDGET, DEPTH, DIVIDE_BY_ZERO, OVERRUN, OUTSIDE_TEXT, FROM_HOST, DIVIDE_OVERFLOW = range(-1, -9, -1)

ALU = {0x0: "add", 0x1: "sub", 0x2: "mul", 0x3: "div", 0x4: "or", 0x5: "and", 0x6: "lsh", 0x7: "rsh", 0x9: "mod", 0xA: "xor", 0xB: "mov", 0xC: "arsh"}
PQR = {0x2: "uhmul", 0x4: "udiv", 0x6: "urem", 0x8: "lmul", 0xA: "shmul", 0xC: "sdiv", 0xE: "srem"}
JUMPS = {
    0x1: ("jeq", lambda a, b: a == b), 0x2: ("jgt", UGT), 0x3: ("jge", UGE), 0x4: ("jset", lambda a, b: a & b != 0),
    0x5: ("jne", lambda a, b: a != b), 0x6: ("jsgt", lambda a, b: a > b), 0x7: ("jsge", lambda a, b: a >= b),
    0xA: ("jlt", ULT), 0xB: ("jle", ULE), 0xC: ("jslt", lambda a, b: a < b), 0xD: ("jsle", lambda a, b: a <= b),
}  # fmt: skip
SIZES = {0x10: (1, "b"), 0x08: (2, "h"), 0x00: (4, "w"), 0x18: (8, "dw")}
# SBPFv2 moved loads and stores to these opcodes.
V2_SIZES = {0x2: (1, "b"), 0x3: (2, "h"), 0x8: (4, "w"), 0x9: (8, "dw")}


class Shape(typing.NamedTuple):
    """All that the rule of an instruction depends on. Instructions of equal shape share a proof."""

    semantics: int  # 0 for SBPFv0 and v1, 2 for v2, 3 for v3 and v4
    fixed_frames: bool  # calls move r10 and `r10`-relative accesses may skip the region lookup
    op: int
    dst: int
    src: int


@dataclasses.dataclass
class Rule:
    text: str
    regs: list = dataclasses.field(default_factory=lambda: list(R))
    # [(condition, exit code)], the first that holds wins. Running out of budget beats them all.
    errors: list = dataclasses.field(default_factory=list)
    # Preconditions, established by the verifier or by `MemoryMapping`.
    assume: list = dataclasses.field(default_factory=list)
    slots: int = 1
    jump: typing.Any = None  # condition for taking the branch
    exit: bool = False
    # Must the template itself stop when the budget is exceeded, rather than leave it to a later one?
    checks_budget: bool = False
    meter: typing.Any = METER  # afterwards, not counting a taken branch
    # The meter to check the budget with, and what is left of it if an error stops the program.
    meter_checked: typing.Any = METER
    left_on_error: typing.Any = None
    store: tuple = None  # (host address, value)
    reads: list = dataclasses.field(default_factory=list)  # host addresses the template may read
    host: dict = None  # the call to a Rust function, and the condition for making it
    host_if: typing.Any = None
    callee: typing.Any = None  # offset of the called BPF function in the text section
    callee_if: typing.Any = None
    fixed_frames: bool = False


def shape(version, prefix):
    """The shape of the instruction with these first 16 bits, or None if it is invalid."""
    op, dst, src = prefix & 0xFF, prefix >> 8 & 0xF, prefix >> 12
    if dst > 10 or src > 10:
        return None
    v2, static = version == 2, version >= 3
    fixed_frames = version not in (1, 2)
    kind, high, by_reg = op & 7, op >> 4, bool(op & 8)
    reads_src = by_reg
    memory = writes_r10 = False
    if v2 and op in (0x2C, 0x3C, 0x8C, 0x9C):  # ldx
        memory = reads_src = True
    elif v2 and kind == 7 and high in V2_SIZES:  # st, stx
        memory = writes_r10 = True
    elif not v2 and kind in (1, 2, 3) and op & 0xE0 == 0x60:  # ldx, st, stx
        memory, writes_r10, reads_src = True, kind != 1, kind != 2
    elif kind in (4, 7):
        if op in (0x84, 0x87):  # neg
            if v2:
                return None
        elif op in (0xD4, 0xDC):  # le, be
            if v2 and op == 0xD4:
                return None
            reads_src = False
        elif op == 0xF7:  # hor64
            if not v2:
                return None
        elif high not in ALU or (v2 and high in (2, 3, 9)):
            return None
    elif v2 and kind == 6:
        if high & 0xE not in PQR or (op & 0x10 == 0 and high & 0xE in (2, 0xA)):
            return None
    elif kind == 5 or (kind == 6 and static):
        if op == 0x85:
            if static and src > 1:
                return None
            reads_src = static
        elif op == 0x8D:
            reads_src = v2
        elif op not in (0x05, 0x95) and high not in JUMPS:
            return None
    elif op == 0x18 and not v2:  # lddw
        reads_src = False
    else:
        return None
    if dst == 10 and not writes_r10 and not (op == 0x07 and not fixed_frames):
        return None
    call = op in (0x85, 0x8D)
    through_r10 = memory and (dst if writes_r10 else src) == 10
    return Shape(
        2 if v2 else 3 if static and (call or kind == 6) else 0,
        fixed_frames and (call or through_r10),
        op,
        0 if op in (0x05, 0x95, 0x85) or (op == 0x8D and not static) else dst,
        src if reads_src else 0,
    )


@functools.lru_cache(maxsize=None)
def rule(s, layout):
    op, dst, src = s.op, s.dst, s.src
    v2, high, kind, by_reg = s.semantics == 2, s.op >> 4, s.op & 7, bool(s.op & 8)
    if op in (0x85, 0x8D):
        return call(s)
    if op == 0x95:
        return Rule("exit", exit=True, checks_budget=True)
    if op == 0x05:
        return Rule("ja off", jump=BoolVal(True))
    if op == 0x18 and not v2:
        return Rule(f"lddw r{dst}, imm", with_reg(dst, Concat(IMM_HIGH, IMM)), slots=2, meter=METER + 8)
    if v2 and op in (0x2C, 0x3C, 0x8C, 0x9C):
        return memory(s, layout, "ldx", dst, src, *V2_SIZES[high])
    if v2 and kind == 7 and high in V2_SIZES:
        return memory(s, layout, "stx" if by_reg else "st", dst, src, *V2_SIZES[high])
    if kind in (1, 2, 3):
        return memory(s, layout, {1: "ldx", 2: "st", 3: "stx"}[kind], dst, src, *SIZES[op & 0x18])
    if kind in (4, 7):
        return alu(s, 64 if kind == 7 else 32)
    if v2 and kind == 6:
        return pqr(s, 64 if op & 0x10 else 32)
    width = 64 if kind == 5 else 32
    name, condition = JUMPS[high]
    b = R[src] if by_reg else sext(IMM)
    text = f"{name}{'' if width == 64 else 32} r{dst}, {f'r{src}' if by_reg else 'imm'}, off"
    return Rule(text, jump=condition(low(R[dst], width), low(b, width)))


def with_reg(dst, value):
    return R[:dst] + [value] + R[dst + 1 :]


def alu(s, width):
    op, dst, high, by_reg, v2 = s.op, s.dst, s.op >> 4, bool(s.op & 8), s.semantics == 2
    a = low(R[dst], width)
    b = low(R[s.src] if by_reg else sext(IMM), width)
    text = f"{{}}{width} r{dst}, {f'r{s.src}' if by_reg else 'imm'}"
    if op in (0x84, 0x87):
        return Rule(f"neg{width} r{dst}", with_reg(dst, zext(-a)))
    if op in (0xD4, 0xDC):
        swap = lambda t: Concat(*[Extract(i + 7, i, t) for i in range(0, t.size(), 8)]) if op == 0xDC else t
        value = If(IMM == 16, zext(swap(low(a, 16))), If(IMM == 32, zext(swap(low(a, 32))), swap(R[dst])))
        return Rule(f"{'be' if op == 0xDC else 'le'} r{dst}, imm", with_reg(dst, value), assume=[Or(IMM == 16, IMM == 32, IMM == 64)])
    if op == 0xF7:
        return Rule(f"hor64 r{dst}, imm", with_reg(dst, a | zext(IMM) << 32))
    name = ALU[high]
    if name in ("div", "mod"):
        value = UDiv(a, b) if name == "div" else URem(a, b)
        return divide(text.format(name), dst, zext(value), b, by_reg)
    # 32-bit results of add, sub and mul are sign-extended, from v2 on zero-extended. For the move
    # of a register it is the other way round.
    signed = name in ("add", "sub", "mul") and not v2 or (name == "mov" and by_reg and v2)
    if name == "sub" and v2 and not by_reg:
        a, b = b, a
    count = b & (width - 1)
    value = {
        "add": a + b, "sub": a - b, "mul": a * b, "or": a | b, "and": a & b, "xor": a ^ b, "mov": b,
        "lsh": a << count, "rsh": LShR(a, count), "arsh": a >> count,
    }[name]  # fmt: skip
    return Rule(text.format(name), with_reg(dst, sext(value) if signed else zext(value)))


def pqr(s, width):
    name, dst, by_reg = PQR[s.op >> 4 & 0xE], s.dst, bool(s.op & 8)
    a = low(R[dst], width)
    # The unsigned operations zero-extend the immediate, the others sign-extend it.
    extend = zext if name[0] == "u" else sext
    b = low(R[s.src] if by_reg else extend(IMM), width)
    text = f"{name}{width} r{dst}, {f'r{s.src}' if by_reg else 'imm'}"
    if name == "lmul":
        return Rule(text, with_reg(dst, zext(a * b)))
    if name in ("uhmul", "shmul"):
        return Rule(text, with_reg(dst, Extract(127, 64, extend(a, 128) * extend(b, 128))))
    value = {"udiv": UDiv(a, b), "urem": URem(a, b), "sdiv": a / b, "srem": SRem(a, b)}[name]
    overflow = And(a == 1 << (width - 1), b == -1) if name[0] == "s" else None
    return divide(text, dst, zext(value), b, by_reg, overflow)


def divide(text, dst, value, divisor, by_reg, overflow=None):
    out = Rule(text, with_reg(dst, value))
    if by_reg:
        out.errors.append((divisor == 0, DIVIDE_BY_ZERO))
    else:
        out.assume.append(divisor != 0)
    if overflow is not None:
        out.errors.append((overflow, DIVIDE_OVERFLOW))
    return out


def memory(s, layout, name, dst, src, size, suffix):
    base = src if name == "ldx" else dst
    region = dict(layout.region)
    address = R[base] + sext(OFF)
    # The aligned regions are an array indexed by the upper bits of the address.
    slot = LShR(address, layout.slot_bits)
    offset = address & ((1 << layout.slot_bits) - 1)
    entry = frame("memory_regions") + slot * region["size"]
    field = lambda name: entry + region[name]
    length = field("len" if name == "ldx" else "mutable_len")
    end = frame("memory_regions") + region["aligned_end"]
    aligned = ULT(address, MEM[64](end))
    hit = And(aligned, ULE(offset + size, MEM[64](length)))
    host = MEM[64](field("host_addr")) + offset
    ask = Not(hit)
    allowed = [(end, 64, BoolVal(True))] + [(field(f), 64, aligned) for f in ("host_addr", "len", "mutable_len", "vm_addr")]
    if s.fixed_frames and base == 10:
        # `r10`-relative accesses may go straight to the stack. `stack.py` shows that this is the
        # same address.
        direct = sext(OFF) + frame("stack_check")
        host = If(direct >= 0, frame("stack_base") + direct, host)
        ask = And(direct < 0, ask)
    host = If(ask, HOST_VALUE, host)
    where = f"[r{base}+off]"
    out = Rule(
        "",
        fixed_frames=s.fixed_frames,
        assume=[
            Or(Not(aligned), MEM[64](field("vm_addr")) == slot << layout.slot_bits),
            # `translate_*` leaves the meter alone or sets it to what is left, see `MeterSlots`.
            Or(HOST_METER == METER, ULE(NEXT, HOST_METER)),
        ],
        errors=[(And(ask, HOST_STATUS != 0), FROM_HOST)],
        meter=If(ask, HOST_METER, METER),
        meter_checked=If(ask, HOST_METER, METER),
        host={
            "to": "translate_load" if name == "ldx" else "translate_store", "regions": frame("memory_regions"),
            "next": NEXT, "meter": METER, "address": address, "size": bv(size, 32), "vm": frame("vm"),
        },
        host_if=ask,
        reads=allowed,
    )  # fmt: skip
    if name == "ldx":
        out.text = f"ldx{suffix} r{dst}, {where}"
        out.regs = with_reg(dst, zext(MEM[8 * size](host)))
        out.reads.append((host, 8 * size, BoolVal(True)))
    else:
        out.text = f"{name}{suffix} {where}, {f'r{src}' if name == 'stx' else 'imm'}"
        out.store = host, low(R[src] if name == "stx" else sext(IMM), 8 * size)
    return out


def call(s):
    out = Rule("", checks_budget=True, fixed_frames=s.fixed_frames, regs=list(R))
    if not s.fixed_frames:
        # `enter` sets these for the versions in which the program moves r10 itself.
        out.assume = [frame("stack_frame_bump") == 0, frame("stack_check_k") == 0]
    text, text_len = frame("text_section"), frame("text_section_len")
    too_deep = (ULE(frame("calls_remaining"), 1), DEPTH)
    after_call = CALLEE[:6] + R[6:]
    if s.op == 0x85 and s.semantics == 3 and s.src == 1:
        out.text = "call function"
        out.callee, out.callee_if = NEXT + (sext(IMM) << 3) - text, BoolVal(True)
        out.errors = [(UGE(out.callee, text_len), INVALID), too_deep]
        out.regs, out.meter = after_call, CALLEE_LEFT + NEXT
    elif s.op == 0x85:
        # The dispatcher returns 0 and the budget left after a syscall, or, before v3, 2 and the
        # index of the function to call.
        static = s.semantics == 3
        out.text = "call syscall" if static else "call syscall or function"
        out.host = {
            "to": "dispatcher", "vm": frame("vm"), "key": IMM, "budget": LShR(METER - NEXT, 3), "args": R[:6],
            "functions": None if static else frame("function_registry"),
        }  # fmt: skip
        out.host_if = BoolVal(True)
        after_syscall, meter = [SYSCALL_R0] + R[1:], NEXT + (HOST_VALUE << 3)
        if static:
            out.errors = [(HOST_STATUS != 0, FROM_HOST)]
            out.regs, out.meter, out.left_on_error = after_syscall, meter, HOST_VALUE << 3
        else:
            internal = HOST_STATUS == 2
            out.callee, out.callee_if = HOST_VALUE << 3, internal
            out.errors = [
                (And(HOST_STATUS != 0, Not(internal)), FROM_HOST),
                (And(internal, too_deep[0]), DEPTH),
                (And(internal, UGE(out.callee, text_len)), OUTSIDE_TEXT),
            ]
            out.regs = [If(internal, a, b) for a, b in zip(after_call, after_syscall)]
            out.meter = If(internal, CALLEE_LEFT + NEXT, meter)
            out.left_on_error = If(internal, METER - NEXT, HOST_VALUE << 3)
    else:
        if s.semantics == 0:
            out.text, register = "callx, register in imm", R[0]
            for i in range(1, 11):
                register = If(IMM == i, R[i], register)
            out.errors = [(UGT(IMM, 10), INVALID)]
        else:
            number = s.src if s.semantics == 2 else s.dst
            out.text, register = f"callx r{number}", R[number]
        # The address is rounded down to an instruction.
        offset = register - frame("text_section_host_to_vm") - text
        out.errors += [too_deep, (UGE(offset, text_len), OUTSIDE_TEXT)]
        out.callee, out.callee_if = offset & ~7, BoolVal(True)
        out.regs, out.meter = after_call, CALLEE_LEFT + NEXT
    return out


def invalid(prefix):
    text = f"opcode {prefix & 0xFF:#04x} with register fields {prefix >> 8 & 0xF} and {prefix >> 12}, not an instruction"
    return Rule(text, errors=[(BoolVal(True), INVALID)])
