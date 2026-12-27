"""Symbolic execution of the x86-64 instructions that Parrot emits.

Registers hold z3 terms. `rsp` and `rbp` are tracked as plain offsets, so the machine stack and the
`Frame` below `rbp` are dictionaries. All other memory is the uninterpreted functions `MEM[width]`
of the address, and every access to it is recorded. Anything not modelled raises `Unsupported`,
which counts as a failure of the template, never as a pass.
"""
import functools

import capstone
from capstone import x86 as X
from z3 import (
    And, BitVec, BitVecSort, BitVecVal, BoolVal, Concat, Extract, Function, If, LShR, Not, Or, SignExt, SRem, UDiv,
    UGE, UGT, ULE, ULT, URem, Z3Exception, ZeroExt, is_bv_value, is_const, is_false, is_true, simplify, substitute,
)

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
# r0..r10 of the guest, `GPREG_MAP` in src/codegen/x64/mod.rs.
GUEST = [RSI, RDI, 8, 9, 10, 11, 12, 13, 14, 15, RBX]
# What a sysv64 callee may change.
CALLER_SAVED = [RAX, RCX, RDX, RSI, RDI, 8, 9, 10, 11]

# Where the pieces of code are placed. The addresses mean nothing, they only have to be apart.
TEMPLATE, ISLAND = 0x0, 0x4000_0000

REGISTERS = {}
for i, name in enumerate("ax cx dx bx sp bp si di".split()):
    low = name[0] + "l" if name[1] == "x" else name + "l"
    REGISTERS.update({"r" + name: (i, 64), "e" + name: (i, 32), name: (i, 16), low: (i, 8)})
for i in range(8, 16):
    REGISTERS.update({f"r{i}": (i, 64), f"r{i}d": (i, 32), f"r{i}w": (i, 16), f"r{i}b": (i, 8)})

MEM = {w: Function(f"mem{w}", BitVecSort(64), BitVecSort(w)) for w in (8, 16, 32, 64)}


@functools.lru_cache(maxsize=None)
def bv(value, width=64):
    return BitVecVal(value, width)


def low(term, width):
    return Extract(width - 1, 0, term) if term.size() > width else term


def zext(term, width=64):
    return ZeroExt(width - term.size(), term) if term.size() < width else term


def sext(term, width=64):
    return SignExt(width - term.size(), term) if term.size() < width else term


# The inputs of one BPF instruction. NEXT is the address of the instruction after it and METER the
# address of the last instruction within the budget, plus 8: the budget left is METER - NEXT.
R = [BitVec(f"r{i}", 64) for i in range(11)]
IMM, IMM_HIGH, OFF = BitVec("imm", 32), BitVec("imm of the second slot", 32), BitVec("off", 16)
NEXT, METER, RINSN = BitVec("NEXT", 64), BitVec("METER", 64), BitVec("RINSN", 64)
RSP_AT_START, RBP_AT_START = BitVec("rsp", 64), BitVec("rbp", 64)

# What the host functions and a called BPF function return.
HOST_VALUE, HOST_STATUS, HOST_METER = BitVec("host.value", 64), BitVec("host.status", 8), BitVec("host.meter", 64)
SYSCALL_R0 = BitVec("syscall.r0", 64)
CALLEE = [BitVec(f"callee.r{i}", 64) for i in range(11)]
CALLEE_LEFT = BitVec("callee.budget_left", 64)


@functools.lru_cache(maxsize=None)
def frame(name):
    """The value the field of `Frame` has when the instruction starts."""
    return BitVec("frame." + name, 64)


simplified = {}


def simplify_address(term):
    """`simplify`, but the same few addresses come up again and again."""
    known = simplified.get(term.get_id())
    if known is None:
        # Holding on to `term` keeps its id from being used again.
        known = simplified[term.get_id()] = term, simplify(term)
    return known[1]


class Unsupported(Exception):
    pass


class Path:
    """One path through the code: machine state, path condition and recorded effects."""

    __slots__ = ("pc", "reg", "flags", "sp", "stack", "frame", "vm_reg", "cond", "loads", "stores", "calls", "trace", "end", "target")

    def fork(self):
        new = Path()
        for slot in self.__slots__:
            value = getattr(self, slot, None)
            setattr(new, slot, value.copy() if isinstance(value, (list, dict)) else value)
        return new


class Segment:
    """Machine code at `base`, with the relocations {offset of the field: kind}."""

    def __init__(self, base, code, relocations=()):
        self.base, self.code, self.relocations = base, code, dict(relocations)
        self.decoded = {}


decoder = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
decoder.detail = True


class Cpu:
    def __init__(self, segments, supports, island, frame_fields, vm_registers, jit, constants):
        """`island`: {relocation kind: address}, `frame_fields`: {offset from rbp: name},
        `constants`: the fields of `Frame` with a known value."""
        self.segments, self.supports, self.island = segments, supports, island
        self.frame_fields, self.vm_registers, self.jit, self.constants = frame_fields, vm_registers, jit, constants

    def start(self, pc):
        p = Path()
        p.pc, p.flags, p.sp, p.stack, p.vm_reg = pc, None, 0, {}, {}
        p.reg = [None] * 16
        for guest, host in enumerate(GUEST):
            p.reg[host] = R[guest]
        p.reg[RAX], p.reg[RCX], p.reg[RDX] = RINSN if self.jit else NEXT, BitVec("rcx", 64), METER
        p.frame = {name: self.constants.get(name, frame(name)) for name in self.frame_fields.values()}
        p.cond, p.loads, p.stores, p.calls, p.trace, p.end, p.target = [], [], [], [], (), None, None
        return p

    def fetch(self, pc):
        for s in self.segments:
            at = pc - s.base
            if 0 <= at < len(s.code):
                if at not in s.decoded:
                    ins = next(decoder.disasm(s.code[at : at + 16], pc), None)
                    if ins is None:
                        raise Unsupported(f"undecodable bytes {s.code[at : at + 8].hex()}")
                    fields = [(f - at, kind) for f, kind in s.relocations.items() if at <= f < at + ins.size]
                    if len(fields) > 1:
                        raise Unsupported("two relocations in one instruction")
                    self.usual_form(ins)
                    s.decoded[at] = ins, fields[0] if fields else None
                return s.decoded[at]
        raise Unsupported(f"jump to {pc:#x}, outside of the generated code")

    def usual_form(self, ins):
        """Refuse prefixes and widths that the rest of the model does not look at."""
        plain = ins.prefix[0] == 0 and ins.prefix[1] in ((0, X.X86_PREFIX_GS) if ins.mnemonic == "nop" else (0,)) and ins.addr_size == 8
        for op in ins.operands:
            if op.type == X.X86_OP_MEM:
                plain = plain and op.mem.segment == 0
        if ins.mnemonic[0] == "j" or ins.mnemonic in ("call", "ret", "push", "pop"):
            far = ins.opcode[0] == 0xFF and ins.modrm >> 3 & 7 in (3, 5)
            plain = plain and ins.prefix[2] == 0 and not far
        if not plain:
            raise Unsupported(f"form of the instruction `{ins.mnemonic} {ins.op_str}`")

    def run(self, path, end=None):
        """Follow all paths to where they leave the template. `end` is the address right after it."""
        todo, done = [path], []
        while todo:
            p = todo.pop()
            for _ in range(200):
                if p.pc == end:
                    p.end = "next"
                    break
                forks = self.step(p)
                todo += forks
                if p.end:
                    break
            else:
                raise Unsupported("more than 200 instructions")
            done.append(p)
            if len(done) > 1000:
                raise Unsupported("more than 1000 paths")
        return done

    # Operands

    def address(self, p, ins, op, reloc):
        """("stack", offset), ("frame", field) or ("mem", term)."""
        base, index, disp = op.mem.base, op.mem.index, bv(op.mem.disp)
        if reloc:
            if reloc[1] != "InsnOffset" or reloc[0] != ins.disp_offset or ins.disp_size != 4:
                raise Unsupported(f"relocation {reloc[1]} in a memory operand")
            disp = disp + (NEXT - RINSN)
        if base:
            name = ins.reg_name(base)
            if name == "rip":
                return "mem", bv(ins.address + ins.size + op.mem.disp)
            reg = REGISTERS[name][0]
            if reg in (RSP, RBP):
                if index or reloc:
                    raise Unsupported("indexed stack access")
                if reg == RSP:
                    return "stack", p.sp + op.mem.disp
                if op.mem.disp not in self.frame_fields:
                    raise Unsupported(f"[rbp{op.mem.disp:+}] is not a field of `Frame`")
                return "frame", self.frame_fields[op.mem.disp]
            disp = p.reg[reg] + disp
        if index:
            disp = disp + p.reg[REGISTERS[ins.reg_name(index)][0]] * op.mem.scale
        return "mem", simplify_address(disp)

    def vm_slot(self, address, width):
        """The index if `address` is one of `EbpfVm::registers`."""
        at = simplify_address(address - frame("vm") - self.vm_registers)
        if width == 64 and is_bv_value(at) and at.as_long() < 88 and at.as_long() % 8 == 0:
            return at.as_long() // 8
        return None

    def instruction_field(self, address, width):
        """The immediate and offset of the BPF instruction, addressed relative to the next one."""
        at = simplify_address(address - NEXT)
        if not is_bv_value(at):
            return None
        fields = {(-4, 32): IMM, (-4, 8): low(IMM, 8), (-6, 16): OFF, (4, 32): IMM_HIGH}
        return fields.get((at.as_signed_long(), width))

    def read(self, p, ins, op, reloc=None, width=None):
        width = width or op.size * 8
        if op.type == X.X86_OP_IMM:
            return bv(op.imm, width)
        if op.type == X.X86_OP_REG:
            reg, w = REGISTERS[ins.reg_name(op.reg)]
            if reg in (RSP, RBP):
                raise Unsupported("rsp or rbp as data")
            return low(p.reg[reg], w)
        kind, at = self.address(p, ins, op, reloc)
        if kind == "mem":
            slot = self.vm_slot(at, width)
            if slot is not None and slot in p.vm_reg:
                return p.vm_reg[slot]
            field = self.instruction_field(at, width)
            if field is not None:
                return field
            p.loads.append((width, at))
            return MEM[width](at)
        value = p.frame[at] if kind == "frame" else p.stack.get(at)
        if width != 64 or value is None or isinstance(value, tuple):
            raise Unsupported(f"read of {width} bits from {kind} {at}")
        return value

    def write(self, p, ins, op, value):
        if op.type == X.X86_OP_REG:
            reg, w = REGISTERS[ins.reg_name(op.reg)]
            if reg in (RSP, RBP):
                raise Unsupported("write to rsp or rbp")
            assert value.size() == w
            p.reg[reg] = zext(value) if w >= 32 else Concat(Extract(63, w, p.reg[reg]), value)
            return
        kind, at = self.address(p, ins, op, None)
        if kind == "mem":
            slot = self.vm_slot(at, value.size())
            if slot is not None:
                p.vm_reg[slot] = value
            else:
                p.stores.append((at, value))
            return
        if value.size() != 64:
            raise Unsupported(f"write of {value.size()} bits to {kind} {at}")
        (p.frame if kind == "frame" else p.stack)[at] = value

    def push(self, p, value):
        p.sp -= 8
        p.stack[p.sp] = value

    def pop(self, p):
        if p.sp not in p.stack:
            raise Unsupported("pop below the start of the template")
        p.sp += 8
        return p.stack.pop(p.sp - 8)

    # Instructions

    def step(self, p):
        """Execute one instruction. Returns further paths if it branches."""
        ins, reloc = self.fetch(p.pc)
        p.trace = (p.trace, ins)
        p.pc += ins.size
        name, ops = ins.mnemonic, ins.operands
        if name in ("jmp", "call") or name[0] == "j":
            return self.jump(p, ins, ops[0], reloc)
        if name == "ret" and not ops:
            if p.sp == 0:
                p.end = "ret"
                return []
            to = self.pop(p)
            if not isinstance(to, tuple):
                raise Unsupported("ret to data")
            p.pc = to[1]
            return []
        if name == "push":
            self.push(p, self.read(p, ins, ops[0], reloc, 64))
        elif name == "pop":
            value = self.pop(p)
            if isinstance(value, tuple):
                raise Unsupported("return address as data")
            self.write(p, ins, ops[0], value)
        elif name in ("div", "idiv"):
            return self.divide(p, ins, name == "idiv", self.read(p, ins, ops[0], reloc))
        elif name == "nop":
            pass
        else:
            handler = getattr(self, "x_" + name, None)
            if handler is None:
                raise Unsupported(f"instruction `{name}`")
            width = ops[0].size * 8 if ops else 0
            try:
                args = [self.read(p, ins, op, reloc, width) for op in ops] if name in self.PLAIN else (ins, ops, reloc, width)
                result = handler(p, *args)
                if result is not None:
                    self.write(p, ins, ops[0], result)
            except (AssertionError, AttributeError, KeyError, TypeError, Z3Exception) as e:
                raise Unsupported(f"form of the instruction `{name} {ins.op_str}`") from e
        return []

    PLAIN = {"add", "sub", "and", "or", "xor", "cmp", "test", "neg", "bswap", "shl", "shr", "sar", "shlx", "shrx", "sarx", "bzhi"}

    def x_mov(self, p, ins, ops, reloc, width):
        return self.read(p, ins, ops[1], reloc, width)

    def x_movabs(self, p, ins, ops, reloc, width):
        return bv(ops[1].imm)

    def x_movzx(self, p, ins, ops, reloc, width):
        return zext(self.read(p, ins, ops[1], reloc), width)

    def x_movsx(self, p, ins, ops, reloc, width):
        return sext(self.read(p, ins, ops[1], reloc), width)

    x_movsxd = x_movsx

    def x_lea(self, p, ins, ops, reloc, width):
        kind, at = self.address(p, ins, ops[1], reloc)
        if kind == "frame":
            raise Unsupported("address of a `Frame` field")
        return low(RSP_AT_START + at if kind == "stack" else at, width)

    def x_add(self, p, a, b):
        p.flags = ("result", a + b)
        return a + b

    def x_sub(self, p, a, b):
        p.flags = ("sub", a, b)
        return a - b

    def x_cmp(self, p, a, b):
        p.flags = ("sub", a, b)

    def x_and(self, p, a, b):
        p.flags = ("logic", a & b)
        return a & b

    def x_or(self, p, a, b):
        p.flags = ("logic", a | b)
        return a | b

    def x_xor(self, p, a, b):
        value = bv(0, a.size()) if a.eq(b) else a ^ b
        p.flags = ("logic", value)
        return value

    def x_test(self, p, a, b):
        p.flags = ("logic", a if a.eq(b) else a & b)

    def x_neg(self, p, a):
        p.flags = ("neg", a)
        return -a

    def x_bswap(self, p, a):
        return Concat(*[Extract(i + 7, i, a) for i in range(0, a.size(), 8)])

    def shift(self, p, a, count, flags):
        # The count is taken modulo the width. The flags depend on the count, so they are not used.
        if flags:
            p.flags = None
        return low(zext(count, a.size()), a.size()) & (a.size() - 1)

    def x_shl(self, p, a, n):
        return a << self.shift(p, a, n, True)

    def x_shr(self, p, a, n):
        return LShR(a, self.shift(p, a, n, True))

    def x_sar(self, p, a, n):
        return a >> self.shift(p, a, n, True)

    def x_shlx(self, p, _, a, n):
        return a << self.shift(p, a, n, False)

    def x_shrx(self, p, _, a, n):
        return LShR(a, self.shift(p, a, n, False))

    def x_sarx(self, p, _, a, n):
        return a >> self.shift(p, a, n, False)

    def x_bzhi(self, p, _, a, n):
        p.flags = None
        w = a.size()
        n = zext(low(n, 8), w)
        return If(ULT(n, w), a & ((bv(1, w) << n) - 1), a)

    def x_mulx(self, p, ins, ops, reloc, width):
        product = zext(low(p.reg[RDX], width), 2 * width) * zext(self.read(p, ins, ops[2], reloc), 2 * width)
        self.write(p, ins, ops[1], low(product, width))
        return Extract(2 * width - 1, width, product)

    def x_imul(self, p, ins, ops, reloc, width):
        p.flags = None
        if len(ops) > 1:
            return self.read(p, ins, ops[-2], reloc) * self.read(p, ins, ops[-1], reloc, width)
        if width != 64:
            raise Unsupported("narrow one-operand imul")
        product = sext(p.reg[RAX], 128) * sext(self.read(p, ins, ops[0], reloc), 128)
        p.reg[RAX], p.reg[RDX] = low(product, 64), Extract(127, 64, product)
        return None

    def x_cqo(self, p, *_):
        p.reg[RDX] = p.reg[RAX] >> 63

    def x_cdq(self, p, *_):
        p.reg[RDX] = zext(low(p.reg[RAX], 32) >> 31)

    def divide(self, p, ins, signed, divisor):
        w = divisor.size()
        a, high = low(p.reg[RAX], w), low(p.reg[RDX], w)
        if not is_true(simplify(high == (a >> (w - 1) if signed else bv(0, w)))):
            raise Unsupported("dividend is not the extended rax")
        fault = divisor == 0
        if signed:
            fault = Or(fault, And(a == bv(1 << (w - 1), w), divisor == -1))
        trap = p.fork()
        trap.cond.append(fault)
        trap.end = "trap"
        p.cond.append(Not(fault))
        p.flags = None
        p.reg[RAX] = zext(a / divisor if signed else UDiv(a, divisor))
        p.reg[RDX] = zext(SRem(a, divisor) if signed else URem(a, divisor))
        return [trap]

    def condition(self, p, cc):
        kind, *v = p.flags or ("undefined",)
        a, b = v if kind == "sub" else (None, None)
        table = {
            "sub": lambda: {
                "e": a == b, "b": ULT(a, b), "be": ULE(a, b), "l": a < b, "le": a <= b, "s": a - b < 0,
                "ne": a != b, "ae": UGE(a, b), "a": UGT(a, b), "ge": a >= b, "g": a > b, "ns": a - b >= 0,
                "o": (a ^ b) & (a ^ (a - b)) < 0, "no": (a ^ b) & (a ^ (a - b)) >= 0,
            },
            "logic": lambda: {
                "e": v[0] == 0, "b": BoolVal(False), "be": v[0] == 0, "l": v[0] < 0, "le": v[0] <= 0, "s": v[0] < 0,
                "ne": v[0] != 0, "ae": BoolVal(True), "a": v[0] != 0, "ge": v[0] >= 0, "g": v[0] > 0, "ns": v[0] >= 0,
            },
            "result": lambda: {"e": v[0] == 0, "ne": v[0] != 0, "s": v[0] < 0, "ns": v[0] >= 0},
            "neg": lambda: {"o": v[0] == bv(1 << (v[0].size() - 1), v[0].size()), "no": v[0] != bv(1 << (v[0].size() - 1), v[0].size())},
        }.get(kind, dict)()  # fmt: skip
        if cc not in table:
            raise Unsupported(f"condition `{cc}` after {kind}")
        return simplify(table[cc])

    def branch_target(self, ins, op, reloc):
        """An address, or "taken" for the branch to the target of the BPF instruction."""
        if not reloc:
            return op.imm
        kind = reloc[1]
        # The linker adds the target to the addend in the field, so with the template at 0 the
        # decoded target is how far off the target the jump lands.
        if kind == "Support":
            return self.supports.base + op.imm
        if op.imm != TEMPLATE:
            raise Unsupported(f"relocation {kind} lands {op.imm:+} bytes off its target")
        if kind == "TakenBranch":
            return "taken"
        if kind not in self.island:
            raise Unsupported(f"branch to {kind}")
        return self.island[kind]

    def jump(self, p, ins, op, reloc):
        name = ins.mnemonic
        if op.type == X.X86_OP_IMM:
            to = self.branch_target(ins, op, reloc)
            if name == "call":
                self.push(p, ("return to", p.pc))
            elif name != "jmp":
                cc = name[1:]
                taken = self.condition(p, {"z": "e", "nz": "ne"}.get(cc, cc))
                if self.jit and taken.eq(simplify(frame("jit_pc_section") == 0)):
                    taken = BoolVal(False)
                if is_false(taken):
                    return []
                if not is_true(taken):
                    other = p.fork()
                    other.cond.append(Not(taken))
                    p.cond.append(taken)
                    self.go(p, to)
                    return [other]
            self.go(p, to)
            return []
        if op.type == X.X86_OP_MEM and self.address(p, ins, op, reloc) == ("frame", "exit"):
            p.end = "exit"
            return []
        to = simplify(self.read(p, ins, op, reloc))
        if name == "call":
            return self.call(p, to)
        if is_bv_value(to):
            p.pc = to.as_long()
            return []
        table = simplify(substitute(to, (IMM, bv(0, 32))))
        if is_bv_value(table):
            # `callx` of SBPFv0 and v1 has the register in the immediate and jumps through a table.
            # Whoever checks the paths must find `IMM <= 10` implied, see `compare.py`.
            forks = []
            for i in range(11):
                fork = p.fork()
                fork.cond.append(IMM == i)
                fork.pc = simplify(substitute(to, (IMM, bv(i, 32)))).as_long()
                forks.append(fork)
            p.end = "beyond the jump table"
            p.cond.append(UGT(IMM, 10))
            return forks
        p.end, p.target = "dispatch", to
        return []

    def go(self, p, to):
        if to == "taken":
            p.end = "taken"
        else:
            p.pc = to

    def call(self, p, to):
        name = to.decl().name() if is_const(to) and not is_bv_value(to) else ""
        if is_bv_value(to):
            self.push(p, ("return to", p.pc))
            p.pc = to.as_long()
            return []
        if name in ("frame.translate_load", "frame.translate_store"):
            slots = simplify(p.reg[RSI] - RSP_AT_START)
            slots = slots.as_signed_long() if is_bv_value(slots) else None
            if slots not in p.stack or slots + 8 not in p.stack:
                raise Unsupported("the meter passed to the host is not on the stack")
            p.calls.append({
                "to": name[6:], "sp": p.sp, "regions": p.reg[RDI], "next": p.stack[slots], "meter": p.stack[slots + 8],
                "address": p.reg[RDX], "size": low(p.reg[RCX], 32), "vm": p.reg[8],
            })  # fmt: skip
            self.clobber(p, "host")
            p.stack[slots + 8] = HOST_METER
        elif name == "frame.call_dispatcher":
            p.calls.append({
                "to": "dispatcher", "sp": p.sp, "vm": p.reg[RDI], "key": low(p.reg[RSI], 32), "budget": p.reg[RDX],
                "functions": p.reg[RCX], "args": [p.vm_reg.get(i, MEM[64](frame("vm") + self.vm_registers + 8 * i)) for i in range(6)],
            })  # fmt: skip
            self.clobber(p, "host")
            p.vm_reg[0] = If(HOST_STATUS == 0, SYSCALL_R0, p.vm_reg.get(0, bv(0)))
        else:
            # A BPF function, which is assumed to follow the same rules, see "calls" in WRITEUP.md.
            p.calls.append({
                "to": "BPF", "sp": p.sp, "target": to, "regs": [p.reg[h] for h in GUEST], "rinsn": p.reg[RAX],
                "meter": p.reg[RDX], "frame": dict(p.frame),
            })  # fmt: skip
            self.clobber(p, "callee")
            for guest, host in enumerate(GUEST):
                p.reg[host] = CALLEE[guest]
            p.reg[RDX] = CALLEE_LEFT
        return []

    def clobber(self, p, by):
        p.flags = None
        for reg in CALLER_SAVED:
            p.reg[reg] = BitVec(f"x{reg} after {by}", 64)
        if by == "host":
            p.reg[RAX], p.reg[RDX] = HOST_VALUE, Concat(BitVec("rdx after host", 56), HOST_STATUS)
