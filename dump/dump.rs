//! Writes out the machine code Parrot generates. `prepare.py` adds this file to a scratch copy of
//! sbpf, as `src/codegen/x64/dump.rs`, and fills in the names in double braces.

use super::entry::Frame;
use super::supporting_code::SupportingCode;
use crate::codegen::generate::{self, InterpreterGenerator};
use crate::codegen::host::register_slot;
use crate::codegen::templates::NUM_TEMPLATES;
use crate::memory_region::{MappingHeader, MemoryRegion};
use crate::program::SBPFVersion;
use std::fmt::Write;
use std::mem::{offset_of, size_of};

/// Where the checker pretends that the supporting code and the interpreter are mapped.
pub(in crate::codegen) const SUPPORTS: u32 = 0x1000_0000;
pub(in crate::codegen) const STEPS: u32 = 0x2000_0000;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

fn supports(s: &SupportingCode, code: &[u8], code_at: u32, entries_from: u32) -> String {
    format!(
        r#"{{"base":{},"code":"{}","entry_point":{},"callx":{}}}"#,
        code_at,
        hex(code),
        entries_from + s.entry_point,
        {{callx}}
    )
}

/// One JSON file per SBPF version and one binary file with the interpreter steps.
pub fn dump(dir: &std::path::Path) {
    let frame = |offset: usize| offset as isize - size_of::<Frame>() as isize;
    let mut fields = String::new();
    macro_rules! fields {
        ($($field:ident)*) => { $(
            write!(fields, r#""{}":{},"#, frame(offset_of!(Frame, $field)), concat!('"', stringify!($field), '"')).unwrap();
        )* };
    }
    fields!({{frame_fields}});
    let layout = format!(
        r#""source":"{{source}}","frame":{{{}}},"frame_size":{},"vm_registers":{},"slot_bits":{},"region":{{"size":{},"host_addr":{},"len":{},"mutable_len":{},"vm_addr":{},"aligned_end":{}}}"#,
        fields.trim_end_matches(','),
        size_of::<Frame>(),
        register_slot(generate::Reg(0)),
        crate::ebpf::VIRTUAL_ADDRESS_BITS,
        size_of::<MemoryRegion>(),
        offset_of!(MemoryRegion, host_addr),
        offset_of!(MemoryRegion, len),
        offset_of!(MemoryRegion, mutable_len),
        offset_of!(MemoryRegion, vm_addr),
        offset_of!(MappingHeader, aligned_addr_end) as isize - MappingHeader::LAYOUT.size() as isize,
    );
    for &version in SBPFVersion::ALL {
        let jit = generate::jit_templates(version);
        let interpreter = generate::interpreter(version);
        let table = InterpreterGenerator::STEP_TABLE_SIZE;
        {{supports}}
        let mut out = format!("{{{layout},\n\"jit_supports\":{jit_supports},\n\"interpreter_supports\":{interpreter_supports},\n");
        write!(out, "\"island_names\":{{island_names}},\"island\":{:?},\n\"templates\":[", jit.island_entries).unwrap();
        for i in 0..NUM_TEMPLATES {
            let layout = jit.layouts[i];
            let relocations: Vec<String> = jit.relocations[i][..layout.num_relocations as usize]
                .iter()
                .map(|r| format!(r#"[{},"{:?}"]"#, r.field, r.kind))
                .collect();
            write!(
                out,
                "{}[\"{}\",{},{},[{}]]",
                if i == 0 { "\n" } else { ",\n" },
                hex(&jit.code[i][..layout.bytes as usize]),
                layout.extra_bpf_insns,
                layout.checks_meter,
                relocations.join(",")
            )
            .unwrap();
        }
        out.push_str("]}\n");
        std::fs::write(dir.join(format!("v{}.json", version as u8)), out).unwrap();
        std::fs::write(dir.join(format!("v{}.steps", version as u8)), &interpreter.{{steps}}[..table]).unwrap();
    }
}
