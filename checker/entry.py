"""The code that `enter` calls to start a program. It is straight-line, so it is simply executed."""
import capstone.x86 as X

from .x86 import GUEST, REGISTERS, decoder

RET, FRAME, RBX_SLOT = "return address", "Frame argument", "rbx of the caller"


def check_entry(dump, supports):
    """The failures, as a list of strings.

    Values are tuples: ("stack", offset from the rsp at the call), ("field", name) for the fields of
    the `Frame` passed in `rsi`, ("vm", offset) for what is loaded from the `EbpfVm`.
    """
    base, code = supports["base"], bytes.fromhex(supports["code"])
    fields = {int(at): name for at, name in dump["frame"].items()}
    size = dump["frame_size"]
    reg = {i: ("start", i) for i in range(16)}
    reg[6], stack, sp = ("Frame",), {0: RET}, 0
    failures, called = [], None

    def slot(ins, op):
        kind, at = reg[REGISTERS[ins.reg_name(op.mem.base)][0]]
        return kind, at + op.mem.disp

    at = supports["entry_point"] - base
    for ins in decoder.disasm(code[at : at + 200], supports["entry_point"]):
        name, ops = ins.mnemonic, ins.operands
        number = lambda op: REGISTERS[ins.reg_name(op.reg)][0]
        text = f"{name} {ins.op_str}"
        if any(op.size != 8 for op in ops) and not text.startswith("mov ecx, 0x"):
            return failures + [f"cannot follow `{text}`"]
        if name == "push":
            sp -= 8
            stack[sp] = reg[number(ops[0])]
        elif name == "pop":
            reg[number(ops[0])] = stack.pop(sp)
            sp += 8
        elif text == "mov rbp, rsp":
            reg[5] = ("stack", sp)
        elif text.startswith("sub rsp, "):
            sp -= ops[1].imm
        elif name == "lea" and ins.reg_name(ops[1].mem.base) == "rip":
            reg[number(ops[0])] = ("code", ins.address + ins.size + ops[1].mem.disp)
        elif name == "lea":
            reg[number(ops[0])] = slot(ins, ops[1])
        elif text.startswith("mov ecx, 0x"):
            reg[1] = ops[1].imm
        elif name == "rep movsq":
            if reg[6] != ("Frame",) or reg[7][0] != "stack" or reg[1] * 8 != size:
                failures.append("does not copy the whole `Frame`")
            for i in range(size // 8):
                stack[reg[7][1] + 8 * i] = ("field", fields[8 * i - size])
            reg[1] = reg[6] = reg[7] = ("after the copy",)
        elif name == "mov" and ops[0].type == X.X86_OP_MEM:
            stack[slot(ins, ops[0])[1]] = reg[number(ops[1])]
        elif name == "mov" and ops[1].type == X.X86_OP_MEM:
            source = reg[REGISTERS[ins.reg_name(ops[1].mem.base)][0]]
            reg[number(ops[0])] = ("vm", ops[1].mem.disp) if source == ("field", "vm") else stack[slot(ins, ops[1])[1]]
        elif name == "call":
            called = reg[number(ops[0])]
            after = ins.address + ins.size
            for guest, host in enumerate(GUEST):
                if reg[host] != ("vm", dump["vm_registers"] + 8 * guest):
                    failures.append(f"r{guest} starts as {reg[host]}")
            for disp, field in fields.items():
                want = ("code", after) if field == "exit" else ("field", field)
                if stack.get(reg[5][1] + disp) != want:
                    failures.append(f"`Frame::{field}` starts as {stack.get(reg[5][1] + disp)}")
            for i, what in ((0, "rax"), (2, "rdx")):
                if reg[i] != ("start", i):
                    failures.append(f"{what} is not passed on")
            # `enter` pushes rbx and calls, so rsp is a multiple of 16 here.
            if (sp - 8) % 16 != 0:
                failures.append(f"rsp is {(sp - 8) % 16} modulo 16 in the first template")
            if not -size - 64 <= sp <= min(stack):
                failures.append("rsp is not just below the `Frame`")
        elif name == "leave":
            sp = reg[5][1]
            reg[5] = stack[sp]
            sp += 8
        elif name == "ret" and not ops:
            if called != ("start", 1) or stack.get(sp) != RET or sp != 0 or reg[5] != ("start", 5):
                failures.append("does not call rcx and return to `enter` with its rsp and rbp")
            return failures
        else:
            return failures + [f"cannot follow `{text}`"]
    return failures + ["does not return"]
