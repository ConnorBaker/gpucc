//! In-memory throughput and determinism checks, including in the pure sandbox.

mod common;

use common::elfkit::{Elf, ObjBuilder, rd64};
use gpucc_ld::elf::*;
use gpucc_ld::ingest::{ingest_input_specs, ingest_mapped_inputs};
use gpucc_ld::sym_resolve::{GlobalSymTable, resolve_symbols_to_fixed_point};
use gpucc_ld::{
    IngestOptions, InputSpec, LinkerConfig, MappedInput, OutputKind, SymResolution,
    link_mapped_inputs,
};
use rayon::ThreadPoolBuilder;
use std::time::Instant;

const UNITS: usize = 256;
const LOCALS: usize = 400;
const GLOBALS: usize = 200;
const TEMPLATES: usize = 128;
const CHAIN: usize = 24;

fn archive(name: &str, members: impl IntoIterator<Item = Vec<u8>>) -> MappedInput {
    let mut bytes = b"!<arch>\n".to_vec();
    for (idx, data) in members.into_iter().enumerate() {
        let file = format!("m{idx}.o/");
        let header = format!(
            "{file:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            0,
            0,
            0,
            "100644",
            data.len()
        );
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&data);
        if bytes.len() % 2 != 0 {
            bytes.push(b'\n');
        }
    }
    MappedInput::from_vec(name, bytes)
}

fn local_name(unit: usize, i: usize) -> String {
    format!("_ZZN5gpucc6kernelILi{unit}EEEvvE5cache_{i}")
}

fn unit_input(unit: usize) -> MappedInput {
    let mut obj = ObjBuilder::x86_64();
    let text = obj.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 16, &[0xc3; 512]);
    // Uneven slice lengths and filtered mapping symbols exercise both prefix sums.
    obj.def("$x.0", STB_LOCAL, STT_NOTYPE, text, 0, 0);
    for i in 0..LOCALS + unit % 13 {
        obj.def(&local_name(unit, i), STB_LOCAL, STT_FUNC, text, i as u64, 1);
    }
    for i in 0..GLOBALS {
        let name = format!("_ZN5gpucc6KernelILi{unit}EE5applyILi{i}EEEvv");
        obj.def(&name, STB_GLOBAL, STT_FUNC, text, i as u64, 1);
    }
    // The same weak template instantiations occur in every translation unit.
    for i in 0..TEMPLATES {
        let name = format!("_ZN5gpucc6launchILi{i}EEEvv");
        obj.def(&name, STB_WEAK, STT_FUNC, text, i as u64, 1);
    }
    if unit == 0 {
        obj.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 1);
        obj.undef("chain_0", STB_GLOBAL);
    }
    MappedInput::from_vec(format!("tu{unit}.o"), obj.build())
}

fn chain_member(i: usize) -> Vec<u8> {
    let mut obj = ObjBuilder::x86_64();
    let text = obj.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 1, &[0xc3]);
    obj.def(&format!("chain_{i}"), STB_GLOBAL, STT_FUNC, text, 0, 1);
    if i + 1 < CHAIN {
        obj.undef(&format!("chain_{}", i + 1), STB_GLOBAL);
    }
    obj.build()
}

#[test]
fn sharded_archive_chain_and_local_scatter_are_bit_exact() {
    let mut inputs: Vec<_> = (0..UNITS).map(unit_input).collect();
    // Two positional stages, each needing one extraction round per member and a final
    // fixed-point round. The extra member in the second archive must stay lazy.
    let mid = CHAIN / 2;
    inputs.push(archive("first.a", (0..mid).rev().map(chain_member)));
    inputs.push(archive("second.a", (mid..=CHAIN).rev().map(chain_member)));

    let link = |threads| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let start = Instant::now();
        let output =
            pool.install(|| link_mapped_inputs(&inputs, &LinkerConfig::default()).unwrap());
        let elapsed = start.elapsed();
        let stats = &output.stats;
        assert_eq!(stats.active_objects, UNITS + CHAIN);
        assert_eq!(stats.extracted_archive_members, CHAIN);
        assert_eq!(stats.archive_rounds, CHAIN + 2);
        eprintln!(
            "{threads} threads: {:.3} ms, {} symbols ({:.2} Msym/s), resolve {} us, layout+emit {} us",
            elapsed.as_secs_f64() * 1e3,
            stats.total_input_symbols,
            stats.total_input_symbols as f64 / elapsed.as_secs_f64() / 1e6,
            stats.resolve_us,
            stats.layout_emit_us,
        );
        output.bytes
    };
    let bytes = link(1);
    let parallel = link(8);
    assert!(bytes == parallel, "ELF64 bytes changed with thread count");
    eprintln!(
        "ELF64: {} bytes, BLAKE3 {}",
        bytes.len(),
        blake3::hash(&bytes)
    );

    let elf = Elf::parse(&bytes);
    let first_global = elf.sec(".symtab").unwrap().info as usize;
    let locals =
        (0..UNITS).flat_map(|unit| (0..LOCALS + unit % 13).map(move |i| local_name(unit, i)));
    assert!(first_global > 100_000);
    assert!(
        elf.symtab[1..first_global]
            .iter()
            .map(|s| s.name.as_str())
            .eq(locals)
    );
    assert_eq!(
        elf.symtab.len() - first_global,
        UNITS * GLOBALS + TEMPLATES + 1 + CHAIN
    );
    assert_eq!(elf.sym(&format!("chain_{}", CHAIN - 1)).bind(), STB_GLOBAL);
    assert!(elf.try_sym(&format!("chain_{CHAIN}")).is_none());
    let globals = &elf.symtab[first_global..];
    assert!(
        globals
            .iter()
            .map(|s| (hash128_bytes(s.name.as_bytes()), &s.name))
            .is_sorted()
    );
}

fn object(defs: &[&str], refs: &[&str]) -> ObjBuilder {
    let mut obj = ObjBuilder::x86_64();
    let text = obj.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 8, &[0xc3; 16]);
    for &name in defs {
        obj.def(name, STB_GLOBAL, STT_FUNC, text, 0, 1);
    }
    for &name in refs {
        obj.undef(name, STB_GLOBAL);
    }
    obj
}

fn in_group(inputs: Vec<MappedInput>) -> GlobalSymTable {
    let specs: Vec<_> = inputs
        .into_iter()
        .map(|input| InputSpec {
            input,
            as_needed: None,
            whole_archive: false,
        })
        .collect();
    let mut store = ingest_input_specs(
        &specs,
        &IngestOptions {
            input_groups: vec![Some(0); specs.len()],
            ..Default::default()
        },
    )
    .unwrap();
    resolve_symbols_to_fixed_point(&mut store, "_start").unwrap()
}

// Make the first section a COMDAT with the first symbol as its signature. The test
// builder serializes a plain section, so fill in the group header's link and info.
fn comdat(mut obj: ObjBuilder) -> Vec<u8> {
    obj.secs[0].sh_flags |= SHF_GROUP;
    let group = obj.sec(".group", 0, 4, &[1, 0, 0, 0, 1, 0, 0, 0]);
    obj.secs[group].sh_type = SHT_GROUP;
    let mut data = obj.build();
    let offset = rd64(&data, 40) as usize + (group + 1) * ELF64_SHDR_SIZE;
    let symtab = Elf::parse(&data).sec_index(".symtab").unwrap();
    write_u32_le(&mut data, offset + 40, symtab as u32);
    write_u32_le(&mut data, offset + 44, 1);
    write_u64_le(&mut data, offset + 56, 4);
    data
}

#[test]
fn late_comdat_winner_retracts_definitions_and_only_discarded_weak_references() {
    let mut loser = object(&["signature", "companion"], &[]);
    let kept = loser.sec(".data", SHF_ALLOC | SHF_WRITE, 8, &[0; 8]);
    let debug = loser.sec(".debug_info", 0, 8, &[0; 8]);
    for (name, sections) in [
        ("dead", &[0][..]),
        ("live", &[0, kept]),
        ("debug", &[debug]),
    ] {
        let weak = loser.undef(name, STB_WEAK);
        for &sec in sections {
            loser.reloc(sec, 0, weak, R_X86_64_64, 0);
        }
    }
    // In round 1 only trigger is unresolved. Extracting the earlier member discards
    // the eager group's companion, so the next round must now extract companion.
    let table = in_group(vec![
        MappedInput::from_vec(
            "main.o",
            object(&["_start"], &["trigger", "companion"]).build(),
        ),
        archive(
            "templates.a",
            [
                comdat(object(&["signature", "trigger"], &[])),
                object(&["companion"], &[]).build(),
                object(&["dead", "live", "debug"], &[]).build(),
            ],
        ),
        MappedInput::from_vec("eager.o", comdat(loser)),
    ]);
    assert_eq!(table.archive_rounds, 3);
    assert_eq!(table.extracted_archive_members, 2);
    assert_eq!(table.discarded_comdat_groups, 1);
    let resolution = |name: &str| table.entries[table.by_name[name]].resolution;
    assert!(matches!(resolution("signature"), SymResolution::StrongDef(d) if d.obj_id == 1));
    assert!(matches!(resolution("companion"), SymResolution::StrongDef(d) if d.obj_id == 2));
    assert!(matches!(
        resolution("live"),
        SymResolution::WeakUndefined { .. }
    ));
    assert!(!table.by_name.contains_key("dead"));
    assert!(!table.by_name.contains_key("debug"));
}

#[test]
fn extracted_comdat_loser_cannot_redirect_an_undefined_reference() {
    let mut loser = object(&["signature", "duplicate", "discarded", "api@@V1"], &[]);
    let weak = loser.undef("dead", STB_WEAK);
    loser.reloc(0, 0, weak, R_X86_64_64, 0);
    // This ungrouped section survives. Its reference must not take the unversioned
    // archive offer just because the discarded group contained a default version.
    let kept = loser.sec(".data", SHF_ALLOC | SHF_WRITE, 8, &[0; 8]);
    loser.def("step2", STB_GLOBAL, STT_OBJECT, kept, 0, 8);
    let api = loser.undef("api@V1", STB_GLOBAL);
    loser.reloc(kept, 0, api, R_X86_64_64, 0);
    let inputs = vec![
        MappedInput::from_vec("main.o", object(&["_start"], &["step1"]).build()),
        MappedInput::from_vec("winner.o", comdat(object(&["signature", "duplicate"], &[]))),
        archive(
            "steps.a",
            [
                object(&["step1"], &["step2"]).build(),
                comdat(loser),
                object(&["dead"], &[]).build(),
                object(&["api", "wrong_provider"], &[]).build(),
                object(&["api@V1", "right_provider"], &[]).build(),
            ],
        ),
    ];
    let table = in_group(inputs.clone());
    assert_eq!(table.archive_rounds, 4);
    assert_eq!(table.extracted_archive_members, 3);
    assert_eq!(table.discarded_comdat_groups, 1);
    for name in ["discarded", "dead", "api", "wrong_provider"] {
        assert!(!table.by_name.contains_key(name), "unexpected {name}");
    }
    let linked = link_mapped_inputs(&inputs, &LinkerConfig::default()).unwrap();
    let elf = Elf::parse(&linked.bytes);
    assert_eq!(
        elf.u64_at(elf.sym("step2").value),
        elf.sym("right_provider").value
    );
}

#[test]
fn displaced_comdat_default_restores_qualified_archive_demand() {
    // The eager default initially satisfies api@V1. The earlier archive's group
    // wins only after extracting trigger: retry api@V1, not the bare api.
    let table = in_group(vec![
        MappedInput::from_vec(
            "main.o",
            object(&["_start"], &["trigger", "api@V1"]).build(),
        ),
        archive(
            "earlier.a",
            [
                comdat(object(&["signature", "trigger"], &[])),
                object(&["api"], &[]).build(),
                object(&["api@V1"], &[]).build(),
            ],
        ),
        MappedInput::from_vec("eager.o", comdat(object(&["signature", "api@@V1"], &[]))),
    ]);
    assert_eq!(table.discarded_comdat_groups, 1);
    assert_eq!(table.extracted_archive_members, 2);
    assert_eq!(table.archive_rounds, 3);
    assert!(!table.by_name.contains_key("api"));
    assert!(matches!(
        table.entries[table.by_name["api@V1"]].resolution,
        SymResolution::StrongDef(d) if d.obj_id == 3
    ));
}

#[test]
fn extracted_default_version_redirects_old_and_new_undefined_references() {
    let mut store = ingest_mapped_inputs(&[
        MappedInput::from_vec("main.o", object(&["_start"], &["api@V1"]).build()),
        archive(
            "defaults.a",
            [
                object(&["api@@V1"], &["next"]).build(),
                object(&["next"], &["api@V1"]).build(),
            ],
        ),
        archive("other.a", [object(&["api@V1"], &[]).build()]),
    ])
    .unwrap();
    let table = resolve_symbols_to_fixed_point(&mut store, "_start").unwrap();
    assert_eq!(table.extracted_archive_members, 2);
    assert!(!table.by_name.contains_key("api@V1"));
    assert!(table.by_name.contains_key("api"));
    assert_eq!(store.syms.name.iter().filter(|s| *s == "api").count(), 3);
    for (si, name) in store.syms.name.iter().enumerate() {
        if name == "api" {
            assert_eq!(store.syms.name_hash_128[si], hash128_bytes(b"api"));
        }
    }
}

#[test]
fn grouped_dso_and_archive_follow_cli_order_even_for_late_demand() {
    let main = MappedInput::from_vec("main.o", object(&["_start"], &["trigger"]).build());
    let trigger = archive("trigger.a", [object(&["trigger"], &["api"]).build()]);
    let api = object(&["api"], &[]).build();
    let ar = archive("api.a", [api.clone()]);
    let so = link_mapped_inputs(
        &[MappedInput::from_vec("api.o", api)],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            ..Default::default()
        },
    )
    .unwrap();
    let so = MappedInput::from_vec("api.so", so.bytes);
    let shared = in_group(vec![main.clone(), so.clone(), ar.clone(), trigger.clone()]);
    assert_eq!(shared.extracted_archive_members, 1);
    assert!(matches!(
        shared.entries[shared.by_name["api"]].resolution,
        SymResolution::SharedDef(_)
    ));
    let local = in_group(vec![main, ar, so, trigger]);
    assert_eq!(local.extracted_archive_members, 2);
    assert!(matches!(
        local.entries[local.by_name["api"]].resolution,
        SymResolution::StrongDef(_)
    ));
}

#[test]
fn sharded_reduction_compares_names_even_on_a_full_hash_collision() {
    use gpucc_ld::{SymCandidate, segmented_reduce_candidates};
    let candidates = (0..9000)
        .rev()
        .map(|obj| SymCandidate {
            name_hash_128: 63,
            name: if obj % 2 == 0 { "even" } else { "odd" },
            candidate: SymResolution::Undefined { ref_obj: obj },
        })
        .collect();
    let entries = segmented_reduce_candidates(candidates);
    assert_eq!(entries.len(), 2);
    for (obj, name) in ["even", "odd"].into_iter().enumerate() {
        assert_eq!(entries[obj].name, name);
        assert_eq!(
            entries[obj].resolution,
            SymResolution::Undefined {
                ref_obj: obj as u32
            }
        );
    }
}
