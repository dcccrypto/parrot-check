"""The shortcut for accesses relative to r10.

Parrot does not look up the stack region for these. It keeps two numbers in `Frame` and accesses
`stack_base + off + stack_check` if the sum `off + stack_check` is not negative. The templates are
compared with that formula. Here is why it gives an address within the stack region, the same as a
lookup would, at every call depth.

`fast_stack_access` in src/codegen/x64/entry.rs is Rust, so it is restated here by hand. `SOURCE`
is a hash of the text this was written from; if it changes, the check stops until someone has
compared the two again.
"""
from z3 import And, BitVec, If, Not, Or, SolverFor, UGE, ULE, ULT, unsat

from .x86 import bv, sext

SOURCE = "0cc8f94084264b423031b8afee45119d97509d46411b7bbf97c249362e8eb333"
REACH = 1 << 15


def lemmas():
    length, host, r10, bump, frames = (BitVec(n, 64) for n in ("length", "host", "r10", "bump", "frames"))
    off = sext(BitVec("off", 16))
    limit = length - 7
    k = bv(1 << 63) - limit
    switch = limit - REACH + 1
    # `r10` is relative to the start of the region. This is what `fast_stack_access` returns.
    check = lambda at: If(ULT(at, switch), at, at + k)
    base = lambda at: If(ULT(at, switch), host, host - k)
    # A `Vec` cannot be longer than 2^63 - 1. Within 2^15 of that the scheme would break.
    region = [UGE(length, 2 * REACH + 7), ULT(length, (1 << 63) - REACH)]

    total = off + check(r10)
    yield "a direct access of up to 8 bytes is within the region, at the address of r10 + off", (
        region + [ULE(r10, length), total >= 0],
        And(r10 + off >= 0, ULE(r10 + off + 8, length), base(r10) + total == host + r10 + off),
    )
    moved = check(r10) + bump
    high = ULT(moved - switch, k)
    yield "a call moves both numbers to those of the new r10", (
        region + [ULE(r10, length), ULE(bump, length - r10)],
        And(If(high, moved + k, moved) == check(r10 + bump), If(high, base(r10) - k, base(r10)) == base(r10 + bump)),
    )
    yield "when switched off, no access is direct at any call depth, and calls keep it off", (
        [ULE(frames, (1 << 63) - 2 * REACH)],
        And(off + (1 << 63) + REACH + frames < 0, Not(ULT(bv(1 << 63) + REACH + frames, 0))),
    )


def check_stack(source):
    """The failures, as a list of strings."""
    if source != SOURCE:
        return ["`fast_stack_access` in src/codegen/x64/entry.rs has changed, compare it with checker/stack.py"]
    failures = []
    for text, (assume, goal) in lemmas():
        s = SolverFor("QF_BV")
        s.add(*assume, Not(goal))
        if s.check() != unsat:
            failures.append(f"not proved: {text}")
    return failures
