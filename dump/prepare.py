"""Make a scratch copy of sbpf able to write out the machine code that Parrot generates.

usage: prepare.py SBPF_CHECKOUT

Adds `dump.rs`, makes the fields it reads visible, and gives the generated code fixed addresses.
The rest is only needed to build the x86-64 generator on a host that is not x86-64. Nothing that
decides which bytes are generated is touched. Every edit must apply exactly as often as stated, so
a change in sbpf that this script does not know about stops it.
"""
import hashlib
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent


def edit(path, pattern, replacement, count=1):
    text, n = re.subn(pattern, replacement, path.read_text(), flags=re.S | re.M)
    if n != count:
        sys.exit(f"{path}: expected {count} of {pattern!r}, found {n}. dump/prepare.py needs an update for this commit.")
    path.write_text(text)


def main(root):
    codegen = root / "src/codegen"
    x64 = codegen / "x64"
    entry = (x64 / "entry.rs").read_text()
    interpreter = (codegen / "generate/interpreter.rs").read_text()
    supporting = (x64 / "supporting_code/mod.rs").read_text()
    # The supporting code is either mapped once for all versions, once per version, or part of the
    # JIT output and of the interpreter (#402).
    inline = "supports_code" in (codegen / "templates.rs").read_text()
    per_version = "fn get(version: SBPFVersion)" in supporting

    # Fixed addresses instead of executable memory.
    edit(codegen / "generate/interpreter.rs", r"use crate::memory_management::\{Mapping, ReadExecute\};\n", "")
    edit(codegen / "generate/interpreter.rs", r"\bMapping(<ReadExecute>)?(?=[,)])", "Vec<u8>", 2 if inline else 3)
    edit(codegen / "generate/interpreter.rs", r"arch::map_interpreter\((.*?)\)", r"vec![0u8; \1]")
    edit(codegen / "generate/interpreter.rs", r"(fn base\(&self\) -> \*const u8 \{\s*)self\.buffer\.as_ptr\(\)", r"\1arch::dump::STEPS as usize as *const u8")
    edit(codegen / "generate/interpreter.rs", r"generator\.buffer\.protect\(\)", "generator.buffer")
    if not inline:
        path = x64 / "supporting_code/mod.rs"
        edit(path, r"use crate::memory_management::\{Mapping, ReadExecute\};\n", "")
        if "fn assemble(mut mapping: Mapping)" in supporting:  # #265
            edit(path, r"let mapping = cfg_select! .*?\};\s*let supports = Self::assemble\(mapping\)", "let supports = Self::assemble()")
            edit(path, r"fn assemble\(mut mapping: Mapping\)", "fn assemble()")
            edit(path, r"let base = u32::try_from\(mapping.*?;", "let base = super::dump::SUPPORTS;")
        else:
            edit(path, r"let mut mapping = .*?let base = .*?;", "let base = super::dump::SUPPORTS;")
        edit(path, r"(_code|pub\(in crate::codegen\) code): Mapping<ReadExecute>", "pub(super) code: Vec<u8>")
        edit(path, r"mapping\s*\.get_mut\(.*?;", "")
        edit(path, r"_?code: mapping\.protect\(\)", "code: code.to_vec()")

    # Visibility.
    edit(x64 / "relocation.rs", r"^    (?:pub\(in crate::codegen\) )?(field: u8|kind: TemplateRelocationKind),$", r"    pub(super) \1,", 2)
    edit(x64 / "mod.rs", r"^mod entry;", "pub mod dump;\nmod entry;")
    edit(codegen / "mod.rs", r"^mod x64;", "mod x64;\npub use x64::dump::dump;")
    if inline:
        edit(codegen / "templates.rs", r"^    supports_code:", "    pub(super) supports_code:")

    # Building on other hosts: no BMI2 probe, no `sysv64`, no inline assembly to enter the code.
    edit(root / "src/lib.rs", r'#\[cfg\(all\(feature = "std", target_arch = "x86_64"\)\)\](\s*pub mod codegen;)', r'#[cfg(feature = "std")]\1')
    edit(x64 / "mod.rs", r'std::arch::is_x86_feature_detected!\("bmi2"\)', "false")
    edit(x64 / "mod.rs", r'#\[target_feature\(enable = "bmi2"\)\] ', "")
    edit(x64 / "mod.rs", r'extern "sysv64"', 'extern "C"', 2)
    edit(codegen / "host.rs", r'^extern "sysv64" fn', 'extern "C" fn')
    edit(x64 / "entry.rs", r"unsafe \{\s*std::arch::asm!\(.*?\);\s*\}", "{\n        let _ = (&raw mut frame, entry_point, insn, start_addr, meter);\n        (r0, exit_code, last_pc_address, remaining) = (0, 0, 0, 0);\n    }")

    # The dumper.
    frame = re.search(r"struct Frame \{(.*?)^\}", entry, re.S | re.M).group(1)
    fields = re.findall(r"pub\(super\) (\w+):", frame)
    islands = re.search(r"enum IslandEntry \{(.*?)^\}", (x64 / "mod.rs").read_text(), re.S | re.M).group(1)
    names = re.findall(r"^    (\w+),", islands, re.M)
    if inline:
        get = """let jit_supports = supports(jit.supports(), &jit.supports_code, SUPPORTS, SUPPORTS);
        let interpreter_supports = supports(&interpreter.supports, &interpreter.code[table..], STEPS + table as u32, STEPS);"""
    else:
        get = f"""let s = SupportingCode::get({"version" if per_version else ""});
        let jit_supports = supports(s, &s.code, SUPPORTS, 0);
        let interpreter_supports = supports(s, &s.code, SUPPORTS, 0);"""
    values = {
        "callx": "s.callx.to_string()" if "callx" in fields else '"null"',
        "frame_fields": " ".join(fields),
        "supports": get,
        "steps": "code" if "code: Mapping<ReadExecute>" in interpreter else "steps",
        "island_names": "[" + ",".join(f'\\"{name}\\"' for name in names) + "]",
    }
    # The dump carries this hash, so that a stale build cannot pass for this commit.
    source = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.rs")):
        source.update(path.read_bytes())
    values["source"] = source.hexdigest()
    dump = re.sub(r"\{\{(callx|frame_fields|supports|steps|island_names|source)\}\}", lambda m: values[m[1]], (HERE / "dump.rs").read_text())
    (x64 / "dump.rs").write_text(dump)
    (root / "src/bin").mkdir(exist_ok=True)
    (root / "src/bin/parrot_dump.rs").write_text(
        'fn main() {\n    let dir = std::env::args().nth(1).expect("usage: parrot_dump DIR");\n'
        "    solana_sbpf::codegen::dump(std::path::Path::new(&dir));\n}\n"
    )
    # `checker/stack.py` restates this function by hand, so it has to notice when it changes.
    fast_stack = re.search(r"^fn fast_stack_access.*?^\}", entry, re.S | re.M).group(0)
    print(values["source"], hashlib.sha256(" ".join(fast_stack.split()).encode()).hexdigest())


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
