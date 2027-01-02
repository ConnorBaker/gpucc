//! In-memory throughput and determinism checks, including in the pure sandbox.

mod common;

use common::elfkit::{Elf, ObjBuilder, rd64};
use gpucc_ld::elf::*;
use gpucc_ld::ingest::{ingest_input_specs, ingest_mapped_inputs};
use gpucc_ld::sym_resolve::{GlobalSymTable, resolve_symbols_to_fixed_point};
use gpucc_ld::{
    IngestOptions, InputSpec, LinkerConfig, MappedInput, OutputKind, SymResolution, VersionScript,
    link_mapped_inputs, parse_retain_symbols_file,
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

fn check_symtab_partition(elf: &Elf) -> usize {
    let symtab = elf.sec(".symtab").unwrap();
    let strtab = elf.sec(".strtab").unwrap();
    assert_eq!(symtab.link as usize, elf.sec_index(".strtab").unwrap());
    assert_eq!(symtab.entsize as usize, ELF64_SYM_SIZE);
    let start = symtab.offset as usize;
    assert_eq!(
        &elf.bytes[start..start + ELF64_SYM_SIZE],
        &[0; ELF64_SYM_SIZE]
    );
    assert_eq!(elf.bytes[strtab.offset as usize], 0);
    let first = symtab.info as usize;
    assert!(elf.symtab[..first].iter().all(|s| s.bind() == STB_LOCAL));
    assert!(
        elf.symtab[first..]
            .iter()
            .all(|s| matches!(s.bind(), STB_GLOBAL | STB_WEAK))
    );
    first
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
    let first_global = check_symtab_partition(&elf);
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

#[test]
fn empty_local_slices_and_version_demotions_preserve_symtab_partition() {
    let mut left = object(&["public"], &[]);
    left.def("first", STB_LOCAL, STT_FUNC, 0, 0, 1);
    let mut middle = object(&["hide_global"], &[]);
    middle.def("$d.0", STB_LOCAL, STT_NOTYPE, 0, 0, 0);
    let mut right = object(&[], &[]);
    right.def("second_longer", STB_LOCAL, STT_FUNC, 0, 0, 1);
    right.def("third", STB_LOCAL, STT_FUNC, 0, 1, 1);
    right.def("hide_weak", STB_WEAK, STT_FUNC, 0, 2, 1);
    right.def("public_weak", STB_WEAK, STT_FUNC, 0, 3, 1);
    let inputs = [
        MappedInput::from_vec("empty.o", object(&[], &[]).build()),
        MappedInput::from_vec("left.o", left.build()),
        MappedInput::from_vec("middle.o", middle.build()),
        MappedInput::from_vec("right.o", right.build()),
        MappedInput::from_vec("tail.o", object(&[], &[]).build()),
    ];
    for retain in [false, true] {
        let config = LinkerConfig {
            output_kind: OutputKind::SharedLib,
            version_script: Some(
                VersionScript::parse("test.map", b"{ global: public*; local: *; };").unwrap(),
            ),
            // In the retained case every prefix sum is identical before demotion.
            retain_symbols: retain
                .then(|| parse_retain_symbols_file(b"public public_weak hide_global hide_weak")),
            ..Default::default()
        };
        let link = |threads| {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let output = pool.install(|| link_mapped_inputs(&inputs, &config).unwrap());
            assert_eq!(output.stats.active_objects, inputs.len());
            output.bytes
        };
        let bytes = link(1);
        assert!(
            bytes == link(8),
            "ELF changed with thread count (retain={retain})"
        );
        let elf = Elf::parse(&bytes);
        let first_global = check_symtab_partition(&elf);
        let locals = if retain {
            &[][..]
        } else {
            &["first", "second_longer", "third"][..]
        };
        assert_eq!(first_global, 1 + locals.len() + 2);
        assert_eq!(elf.symtab.len(), first_global + 2);
        assert!(
            elf.symtab[1..]
                .iter()
                .take(locals.len())
                .map(|s| s.name.as_str())
                .eq(locals.iter().copied())
        );
        for name in ["hide_global", "hide_weak"] {
            assert_eq!(elf.sym(name).bind(), STB_LOCAL);
            assert!(elf.try_dynsym(name).is_none());
        }
        assert_eq!(elf.sym("public").bind(), STB_GLOBAL);
        assert_eq!(elf.sym("public_weak").bind(), STB_WEAK);
    }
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
fn late_strong_undef_upgrades_weak_demand_but_never_reopens_a_closed_stage() {
    for referenced in [false, true] {
        let mut main = object(&["_start"], &["step"]);
        let weak = main.undef("w_sym", STB_WEAK);
        if referenced {
            main.reloc(0, 0, weak, R_X86_64_64, 0);
        }
        let main = MappedInput::from_vec("main.o", main.build());
        let libw = archive("libw.a", [object(&["w_sym"], &[]).build()]);
        let step = archive("step.a", [object(&["step"], &["w_sym"]).build()]);

        let weak_only = in_group(vec![main.clone(), libw.clone()]);
        assert_eq!(weak_only.extracted_archive_members, 0);
        assert_eq!(
            weak_only
                .by_name
                .get("w_sym")
                .map(|&i| weak_only.entries[i].resolution),
            referenced.then_some(SymResolution::WeakUndefined { ref_obj: 0 })
        );

        let earlier = vec![main.clone(), libw.clone(), step.clone()];
        let mut store = ingest_mapped_inputs(&earlier).unwrap();
        let closed = resolve_symbols_to_fixed_point(&mut store, "_start").unwrap();
        assert_eq!(closed.extracted_archive_members, 1);
        assert_eq!(
            closed.entries[closed.by_name["w_sym"]].resolution,
            SymResolution::Undefined { ref_obj: 2 }
        );

        let grouped = in_group(earlier);
        assert_eq!(grouped.extracted_archive_members, 2);
        assert_eq!(grouped.archive_rounds, 3); // step, then w_sym, then fixed point
        assert!(matches!(
            grouped.entries[grouped.by_name["w_sym"]].resolution,
            SymResolution::StrongDef(d) if d.obj_id == 1
        ));

        let later = link_mapped_inputs(&[main, step, libw], &LinkerConfig::default()).unwrap();
        assert_eq!(later.stats.extracted_archive_members, 2);
        assert_eq!(later.stats.archive_rounds, 4);
        let elf = Elf::parse(&later.bytes);
        assert_eq!(elf.sym("w_sym").bind(), STB_GLOBAL);
        if referenced {
            assert_eq!(elf.u64_at(elf.entry()), elf.sym("w_sym").value);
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
    let direct = MappedInput::from_vec("direct.o", object(&["_start"], &["api"]).build());
    let chain = archive(
        "chain.a",
        [
            object(&["trigger"], &["next"]).build(),
            object(&["next"], &["api"]).build(),
        ],
    );
    let check = |table: GlobalSymTable, depth: usize, want_static: bool| {
        assert_eq!(
            table.extracted_archive_members,
            depth + usize::from(want_static)
        );
        let api = table.entries[table.by_name["api"]].resolution;
        if want_static {
            assert!(matches!(api, SymResolution::StrongDef(_)));
        } else {
            assert!(matches!(api, SymResolution::SharedDef(_)));
        }
    };
    for (first, second, want_static) in [(&so, &ar, false), (&ar, &so, true)] {
        // A single fixed-point stage compares provider order even if demand
        // arises only after one or two extractions later in the group.
        for (depth, source) in [None, Some(&trigger), Some(&chain)].into_iter().enumerate() {
            let root = if source.is_some() { &main } else { &direct };
            let mut inputs = vec![root.clone(), first.clone(), second.clone()];
            inputs.extend(source.cloned());
            let table = in_group(inputs);
            assert_eq!(table.archive_rounds, depth + usize::from(want_static) + 1);
            check(table, depth, want_static);
        }
        // Without grouping the archive must not be revisited after its stage.
        for (inputs, take_archive) in [
            ([&main, &chain, first, second], want_static),
            ([&main, first, second, &chain], false),
        ] {
            let mut store = ingest_mapped_inputs(&inputs.map(Clone::clone)).unwrap();
            check(
                resolve_symbols_to_fixed_point(&mut store, "_start").unwrap(),
                2,
                take_archive,
            );
        }
    }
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

#[test]
fn delta_join_compares_names_even_on_a_full_hash_collision() {
    let mut main = object(&["_start", "decoy"], &["trigger"]);
    // Cross the parallel fold threshold, then add a colliding name in a later delta.
    for i in 0..512 {
        main.def(&format!("f{i}"), STB_GLOBAL, STT_FUNC, 0, 0, 1);
    }
    let mut store = ingest_mapped_inputs(&[
        MappedInput::from_vec("main.o", main.build()),
        archive(
            "steps.a",
            [
                object(&["trigger"], &["late"]).build(),
                object(&["late"], &[]).build(),
            ],
        ),
    ])
    .unwrap();
    let decoy = store.syms.name.iter().position(|s| s == "decoy").unwrap();
    store.syms.name_hash_128[decoy] = hash128_bytes(b"late");
    let table = resolve_symbols_to_fixed_point(&mut store, "_start").unwrap();
    assert_eq!(table.extracted_archive_members, 2);
    for (name, obj) in [("decoy", 0), ("late", 2)] {
        let sym = &table.entries[table.by_name[name]];
        assert_eq!(sym.name_hash_128, hash128_bytes(b"late"));
        assert!(matches!(sym.resolution, SymResolution::StrongDef(d) if d.obj_id == obj));
    }
}
