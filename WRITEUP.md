# How it works

The first 16 bits of a BPF instruction hold the opcode and both registers. For each of the 65,536
values Parrot generates a piece of x86-64 code once, a template. To compile a program it copies
templates and patches a few offsets. Its interpreter has one step of 128 bytes for each value. So
there is a finite amount of code, and it can be checked without a BPF program.

## Getting the code

`dump/prepare.py` edits a scratch copy of sbpf. It gives the generated code fixed addresses instead
of executable memory, makes a few fields visible and adds a program that writes everything to files.
Each edit must match an exact number of times, otherwise the script stops.

## The two sides

`checker/isa.py` says what an instruction does, as formulas over symbolic inputs: the registers, the
immediate, the offset, the budget. For `add64 r1, r2` it is "r1 becomes r1 + r2". It was written from
`src/interpreter.rs`, not from the generator.

`checker/x86.py` executes the machine code with the same symbolic inputs. Capstone decodes it. At a
conditional jump both sides are followed and the condition is remembered. An instruction or a flag
that is not modelled is reported, never skipped. The shared code outside the template is followed as
well.

For each path, `checker/compare.py` lists what has to hold at its end: every register, the store,
the budget, the exit code, the arguments of a host function. Z3 then looks for inputs that take this
path and break one of these. If there are none, the template is right for all inputs. If there are,
they are the example that gets printed. If Z3 gives up after 20 seconds, that is reported too.

## Memory

A BPF address is looked up in a table of regions. The rule contains that lookup for regions aligned
to 4 GiB, and otherwise asks `translate_load` or `translate_store`. Host memory is an unknown
function from addresses to values, so a load is right only if it reads the right address with the
right width. Each read must also be of an address the rule allows.

Accesses relative to `r10` take a shortcut that skips the table. The templates are compared with the
formula for the shortcut, and `checker/stack.py` proves separately that the formula gives the same
address as the table does, at every call depth.

## Calls

For a call to a BPF function the checker compares the state in which the function is entered:
target, registers, frame pointer, budget, call depth. It then assumes that the function returns to
the right place and leaves the machine stack as it found it. The template for `exit` is checked for
the other half. Together this is an induction over the length of the execution, done on paper.

Returns from Rust functions are arbitrary values, within what the sysv64 ABI lets them change.

## Can the checker be wrong?

Yes, in three ways, and `tests/run` has something for each:

- The rules could be wrong. Random instructions run through one step of `src/interpreter.rs`, and
  the rule must predict the result.
- The x86 model could be wrong. The forms of x86 instructions found in the templates, except jumps
  and stack operations, run in an emulator with the same inputs.
- The comparison could overlook something. The test flips single bits in the generated code and lists
  those that are not reported. This found real holes: at first the checker took a far jump for a
  near one, and `ret 8` for `ret`.

The largest gap is elsewhere: the checker relies on the Rust code that places and links the
templates. There only running programs helps, such as the tests and fuzz targets of sbpf, or
`programs/run` here. That in turn misses corners, for example `callx r10` in v0, or a call target one
instruction past the end of the program, which the checker finds.
