//! Measure MIR -> machine code -> serialized ELF64, excluding MIR/pool construction and checks.
//! Run with `cargo test --release -p gpucc-codegen --test codegen_elf_throughput -- --nocapture`.
#![forbid(unsafe_code)]

use std::time::Instant;

use gpucc_algebra::SequentialBackend;
use gpucc_as::{Arch, Binding, assemble_module};
use gpucc_codegen::codegen_aarch64::emit_aarch64_elf_full;
use gpucc_codegen::codegen_ptx::emit_ptx_module;
use gpucc_codegen::codegen_x86_64::emit_x86_64_elf_full;
use gpucc_codegen::elf_obj::{Elf64ObjectBuilder, FuncSection};
use gpucc_codegen::host_inline_asm::{apply_asm_symbol_renames, lower_tu_host_asm_module};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_asm_and_backend};
use gpucc_ir::TargetArch;
use gpucc_ir::mir::{
    DataReloc, ExecSpace, GlobalSectionKind, HOST_INLINE_ASM_STUB_PREFIX, InitFiniEntry, MirBlock,
    MirFunc, MirGlobalVar, MirInst, MirModule, MirOp, MirStackSlot, MirType, NO_VREG, SymLinkage,
    SymVisibility, SymbolAlias,
};
use gpucc_preproc::{LangMode, PreprocTarget, norm::normalize_preprocessed_text};
use object::elf::{EM_AARCH64, EM_X86_64, R_AARCH64_CALL26, R_X86_64_PLT32};
use object::read::elf::{ElfFile64, FileHeader};
use object::{
    LittleEndian, Object, ObjectComdat, ObjectSection, ObjectSymbol, RelocationFlags,
    RelocationTarget,
};
use rayon::ThreadPoolBuilder;
use rustc_hash::FxHashSet;

const FUNCTIONS: usize = 2_000;
const GLOBALS: usize = FUNCTIONS / 4;

// gpucc::runtime::detail::BlockedMatrixProduct<long,1024,256,32>::VectorizedAccumulator<I>
fn specialization(i: usize) -> String {
    format!(
        "_ZN5gpucc7runtime6detail20BlockedMatrixProductIlLi1024ELi256ELi32EE21VectorizedAccumulatorILi{}EE",
        10_000 + i
    )
}

fn workload() -> MirModule {
    let mut funcs: Vec<MirFunc> = Vec::with_capacity(FUNCTIONS);
    let globals: Vec<_> = (0..GLOBALS)
        .map(|i| MirGlobalVar {
            name: format!("{}17reduction_weightsE", specialization(i)),
            linkage: if i % 2 == 0 {
                SymLinkage::Local
            } else {
                SymLinkage::Global
            },
            section: GlobalSectionKind::Data,
            size: 16,
            align: 8,
            init_bytes: (i as u64).to_le_bytes().to_vec(),
            relocs: vec![DataReloc {
                offset: 8,
                symbol: format!("{}16reduce_row_tilesEv", specialization(i)),
                addend: 0,
            }],
        })
        .collect();
    let inst = |op, ty, dst, src0, src1| MirInst {
        op,
        ty,
        aux: 0,
        dst,
        src0,
        src1,
    };
    for i in 0..FUNCTIONS {
        let name = format!("{}16reduce_row_tilesEv", specialization(i));
        assert_eq!(name.len(), 120);
        // Save a global value to a stack local, call the previous specialization, then
        // reload the local across the call. The first specialization ends the chain.
        let mut call_symbols = vec![globals[i % GLOBALS].name.clone()];
        let call = if let Some(prev) = funcs.last() {
            call_symbols.push(prev.name.clone());
            inst(MirOp::Call, MirType::I64, 3, 1, 0)
        } else {
            MirInst::const_int(3, MirType::I64, 0)
        };
        let insts = vec![
            inst(MirOp::SymbolAddr, MirType::Ptr, 0, 0, 0),
            inst(MirOp::Load, MirType::I64, 1, 0, 0),
            inst(MirOp::StackAddr, MirType::Ptr, 2, 0, 0),
            inst(MirOp::Store, MirType::I64, NO_VREG, 2, 1),
            call,
            inst(MirOp::Load, MirType::I64, 4, 2, 0),
            inst(MirOp::Add, MirType::I64, 5, 3, 4),
            inst(MirOp::Ret, MirType::I64, NO_VREG, 5, 0),
        ];
        funcs.push(MirFunc {
            name,
            exec_space: ExecSpace::Host,
            linkage: if i % 4 == 0 {
                SymLinkage::Local
            } else {
                SymLinkage::Weak
            },
            ret_ty: MirType::I64,
            param_tys: vec![],
            param_struct_layouts: vec![],
            vreg_types: vec![
                MirType::Ptr,
                MirType::I64,
                MirType::Ptr,
                MirType::I64,
                MirType::I64,
                MirType::I64,
            ],
            stack_slots: vec![MirStackSlot { size: 8, align: 8 }],
            shared_vars: vec![],
            inline_asms: vec![],
            blocks: vec![MirBlock {
                start_inst: 0,
                inst_len: insts.len() as u32,
                succs: vec![],
            }],
            insts,
            call_symbols,
            has_sret: false,
            ret_struct_desc: None,
            launch_bounds: None,
        });
    }
    MirModule {
        funcs,
        globals,
        data_sections: false,
        externs: vec![],
        rodata_strings: vec![],
        const_vars: vec![],
        has_cuda_launches: false,
        init_array_funcs: vec![],
        ctors: vec![],
        dtors: vec![],
        symbol_aliases: vec![],
        sym_visibilities: Default::default(),
        weak_externs: Default::default(),
        embedded_fatbin: None,
        unwind_tables: false,
    }
}

fn check_object(module: &MirModule, machine: u16, bytes: &[u8]) {
    let elf = ElfFile64::<LittleEndian>::parse(bytes).unwrap();
    assert_eq!(elf.elf_header().e_machine(LittleEndian), machine);
    let data = elf.section_by_name(".data").unwrap();
    assert_eq!(data.size(), (16 * GLOBALS) as u64);
    assert_eq!(data.relocations().count(), GLOBALS);
    let call_type = if machine == EM_AARCH64 {
        R_AARCH64_CALL26
    } else {
        R_X86_64_PLT32
    };
    let mut text = elf
        .sections()
        .filter(|s| s.name().unwrap().starts_with(".text."));
    for (i, func) in module.funcs.iter().enumerate() {
        let section = text.next().unwrap();
        assert_eq!(
            section.name().unwrap().strip_prefix(".text."),
            Some(func.name.as_str())
        );
        assert!(section.size() > 0);
        let mut calls = 0;
        let mut global_refs = 0;
        for (_, reloc) in section.relocations() {
            let RelocationTarget::Symbol(index) = reloc.target() else {
                panic!("expected symbol relocation")
            };
            let target = elf.symbol_by_index(index).unwrap();
            assert!(target.is_definition());
            let call = reloc.flags() == RelocationFlags::Elf { r_type: call_type };
            assert_eq!(target.name().unwrap(), func.call_symbols[usize::from(call)]);
            calls += usize::from(call);
            global_refs += usize::from(!call);
        }
        assert_eq!(calls, usize::from(i != 0));
        assert_eq!(global_refs, if machine == EM_AARCH64 { 2 } else { 1 });
    }
    assert!(text.next().is_none());
}

#[test]
fn mangled_elf_throughput_and_determinism() {
    let module = workload();
    for (arch, machine) in [("aarch64", EM_AARCH64), ("x86_64", EM_X86_64)] {
        let emit = || {
            match machine {
                EM_AARCH64 => emit_aarch64_elf_full(&module, false, true, &SequentialBackend),
                _ => emit_x86_64_elf_full(&module, false, true, &SequentialBackend),
            }
            .unwrap()
        };
        let mut reference = None;
        for threads in [1, 8] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let warmup = pool.install(emit);
            let expected = reference.get_or_insert_with(|| {
                check_object(&module, machine, &warmup);
                warmup.clone()
            });
            assert!(
                warmup == *expected,
                "{arch} output changed with {threads} threads"
            );
            let mut times = [0.0; 5];
            for time in &mut times {
                let start = Instant::now();
                let bytes = pool.install(emit);
                *time = start.elapsed().as_secs_f64();
                assert!(
                    bytes == *expected,
                    "{arch} nondeterminism with {threads} threads"
                );
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            eprintln!(
                "{arch} {threads} threads: {FUNCTIONS} funcs, {} bytes, median {:.3} ms, {:.0} funcs/sec, {:.2} MB/sec",
                expected.len(),
                median * 1e3,
                FUNCTIONS as f64 / median,
                expected.len() as f64 / 1e6 / median
            );
        }
    }
}

#[test]
fn symver_names_follow_definition_and_alias_resolution() {
    let mut builder = Elf64ObjectBuilder::new(EM_X86_64);
    builder.push_func(FuncSection {
        name: "implementation".into(),
        linkage: SymLinkage::Global,
        code: vec![0xc3],
        relocs: vec![],
    });
    builder.externs.push("import".into());
    for (alias, target, is_symver) in [
        ("api@@@V1", "implementation", true),
        ("also_api", "api@@V1", false),
        ("api@@V1", "implementation", false),
        ("external@@@V2", "import", true),
    ] {
        builder.symbol_aliases.push(SymbolAlias {
            alias_name: alias.to_owned(),
            target_name: target.to_owned(),
            linkage: None,
            visibility: SymVisibility::Default,
            is_symver,
        });
    }
    let bytes = builder.emit_bytes();
    let elf = ElfFile64::<LittleEndian>::parse(bytes.as_slice()).unwrap();
    let names: Vec<_> = elf
        .symbols()
        .filter(|s| !s.is_local())
        .map(|s| (s.name().unwrap(), s.is_undefined()))
        .collect();
    assert_eq!(
        names,
        [
            ("implementation", false),
            ("api@@V1", false),
            ("also_api", false),
            ("external@V2", true)
        ]
    );
}

#[test]
fn conflicting_asm_renames_cannot_choose_a_target_by_hash_order() {
    let source = "extern int imported(int); extern int other(int);
                  int invoke(int a) { return imported(a) + other(a); }";
    let mut pipeline = gpucc_fe::compile_pipeline(&[("renames.c", source)], &SequentialBackend)
        .unwrap()
        .into_mir_pipeline();
    let host = &mut pipeline.split.host;
    let before = emit_x86_64_elf_full(host, false, true, &SequentialBackend).unwrap();
    let key = "imported".to_string();
    let second = "invoke".to_string();
    let a = "other".to_string();
    let b = "separate".to_string();
    for capacity in [0, 8, 256] {
        let mut pairs = FxHashSet::default();
        pairs.reserve(capacity);
        pairs.insert((&key, &a));
        pairs.insert((&key, &b));
        pairs.insert((&second, &a));
        pairs.insert((&second, &b));
        let err = apply_asm_symbol_renames(host, pairs, &[]).unwrap_err();
        assert_eq!(err, "conflicting `__asm__` labels for `imported`");
        assert_eq!(
            before,
            emit_x86_64_elf_full(host, false, true, &SequentialBackend).unwrap()
        );
    }
    // Repeating the same label is unambiguous and should coalesce the two externs.
    apply_asm_symbol_renames(host, [(&key, &a), (&key, &a)], &[]).unwrap();
    assert_eq!(host.externs.len(), 1);
    assert_eq!(host.externs[0].name, "other");
}

#[test]
fn versioned_relocations_and_inline_asm_stubs_keep_mir_order() {
    let source = r#"
        extern void foo(void) __attribute__((weak, visibility("hidden")));
        asm(".symver foo, foo@VER");
        void target(void) {
            asm volatile("nop" ::: "memory");
            foo();
            asm volatile("nop" ::: "memory");
        }
        void weak_alias(void) __attribute__((weak, alias("target")));
        void strong_alias(void) __attribute__((alias("target"), visibility("protected")));
        asm(".symver weak_alias, api@V1");
        asm(".symver strong_alias, api@@V2");
    "#;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let target = if arch == TargetArch::AArch64 {
            PreprocTarget::AArch64Linux
        } else {
            PreprocTarget::X86_64Linux
        };
        let norm = normalize_preprocessed_text(source, "ordered.c", LangMode::C11, target).unwrap();
        let mut pipeline = gpucc_fe::compile_pipeline_for_target(
            &[("ordered.c", std::str::from_utf8(norm.as_bytes()).unwrap())],
            arch,
            &SequentialBackend,
        )
        .unwrap()
        .into_mir_pipeline();
        let module = &mut pipeline.split.host;
        let entry = |name: &str| InitFiniEntry {
            func_name: name.into(),
            priority: Some(101),
        };
        module.ctors = vec![entry("weak_alias"), entry("strong_alias")];
        module.dtors = vec![entry("strong_alias"), entry("weak_alias")];
        let mut asm = lower_tu_host_asm_module(module, &norm.top_level_asms, arch, "ordered.c")
            .unwrap()
            .unwrap();
        let opts = EmitOptions {
            pic: true,
            ..Default::default()
        };
        let emit = |pipeline: &gpucc_ir::MirPipeline, asm: &gpucc_as::Module| {
            emit_target_artifact_with_asm_and_backend(
                pipeline,
                arch,
                &opts,
                Some(asm),
                &SequentialBackend,
            )
            .unwrap()
        };
        let bytes = emit(&pipeline, &asm);
        // Even a global assembler binding must be internalized in the fused ELF.
        for symbol in &mut asm.symbols {
            if symbol.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX) {
                symbol.binding = Binding::Global;
            }
        }
        pipeline.split.host.sym_visibilities.reserve(128);
        pipeline.split.host.weak_externs.reserve(128);
        assert_eq!(bytes, emit(&pipeline, &asm));
        let elf = ElfFile64::<LittleEndian>::parse(bytes.as_slice()).unwrap();
        let target = elf.symbol_by_name("target").unwrap();
        for (name, weak) in [
            ("weak_alias", true),
            ("strong_alias", false),
            ("api@V1", true),
            ("api@@V2", false),
        ] {
            let alias = elf.symbol_by_name(name).unwrap();
            assert!(alias.is_global());
            assert_eq!(alias.is_weak(), weak, "{name}");
            assert_eq!(alias.section(), target.section());
            assert_eq!(alias.size(), target.size());
        }
        let strong = elf.symbol_by_name("strong_alias").unwrap();
        assert_eq!(
            strong.elf_symbol().st_visibility(),
            SymVisibility::Protected as u8
        );
        let import = elf.symbol_by_name("foo@VER").unwrap();
        assert!(import.is_undefined() && import.is_weak());
        assert_eq!(
            import.elf_symbol().st_visibility(),
            SymVisibility::Hidden as u8
        );
        assert!(elf.symbol_by_name("foo").is_none());
        let stubs: Vec<_> = elf
            .symbols()
            .filter(|s| s.name().unwrap().starts_with(HOST_INLINE_ASM_STUB_PREFIX))
            .collect();
        assert_eq!(stubs.len(), 2);
        for (i, stub) in stubs.iter().enumerate() {
            assert!(stub.is_local() && stub.is_definition());
            assert!(stub.name().unwrap().ends_with(&format!("_0_{i}")));
        }
        let refs = |section: &str| {
            elf.section_by_name(section)
                .unwrap()
                .relocations()
                .map(|(_, r)| {
                    let RelocationTarget::Symbol(id) = r.target() else {
                        panic!("expected symbol relocation")
                    };
                    elf.symbol_by_index(id).unwrap().name().unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            refs(".text.target"),
            [
                stubs[0].name().unwrap(),
                "foo@VER",
                stubs[1].name().unwrap()
            ]
        );
        assert_eq!(refs(".init_array.00101"), ["weak_alias", "strong_alias"]);
        assert_eq!(refs(".fini_array.00101"), ["strong_alias", "weak_alias"]);
    }
}

#[test]
fn comdat_members_and_relocations_keep_first_seen_order_per_module() {
    let mut builder = Elf64ObjectBuilder::new(EM_X86_64);
    for source in [
        r#"
            .section .data.z1,"awG",@progbits,z,comdat
            .quad imported
            .section .data.a,"awG",@progbits,a,comdat
            .quad 1
            .section .data.z2,"awG",@progbits,z,comdat
            .quad imported
        "#,
        r#"
            .section .data.other,"awG",@progbits,z,comdat
            .quad imported
        "#,
    ] {
        builder.add_asm_module(assemble_module(source, Arch::X86_64).unwrap());
    }
    let bytes = builder.emit_bytes();
    let elf = ElfFile64::<LittleEndian>::parse(bytes.as_slice()).unwrap();
    let groups: Vec<_> = elf
        .comdats()
        .map(|g| {
            let members: Vec<_> = g
                .sections()
                .map(|id| elf.section_by_index(id).unwrap().name().unwrap())
                .collect();
            (g.name().unwrap(), members)
        })
        .collect();
    assert_eq!(
        groups,
        [
            (
                "z",
                vec![".data.z1", ".rela.data.z1", ".data.z2", ".rela.data.z2"]
            ),
            ("a", vec![".data.a"]),
            ("z", vec![".data.other", ".rela.data.other"]),
        ]
    );
}

#[test]
fn ptx_externs_keep_mir_order_and_deduplicate_dynamic_shared_memory() {
    let source = r#"
        __constant__ int z_value;
        __constant__ int a_value;
        extern __device__ int zeta(int x);
        extern __device__ int alpha(int x);
        extern __device__ int unused(int x);
        __global__ void z_kernel(int *out) {
            extern __shared__ int scratch[];
            scratch[0] = alpha(1);
            out[0] = zeta(scratch[0]);
        }
        __global__ void a_kernel(int *out) {
            extern __shared__ int scratch[];
            scratch[0] = zeta(2);
            out[0] = scratch[0];
        }
    "#;
    let pipeline = gpucc_fe::compile_pipeline(&[("externs.cu", source)], &SequentialBackend)
        .unwrap()
        .into_mir_pipeline();
    let mut module = pipeline.split.device;
    // Exercise non-lexical declaration order regardless of frontend ordering.
    module.externs.sort_by(|a, b| b.name.cmp(&a.name));
    module.funcs.sort_by(|a, b| b.name.cmp(&a.name));
    module.const_vars.sort_by(|a, b| b.name.cmp(&a.name));
    let ptx = emit_ptx_module(&module).unwrap();
    assert_eq!(ptx, emit_ptx_module(&module).unwrap());
    assert_eq!(
        ptx.matches(".extern .shared .align 16 .b8 scratch[];")
            .count(),
        1
    );
    let prototypes: Vec<_> = ptx
        .lines()
        .filter(|line| line.starts_with(".extern .func"))
        .collect();
    assert_eq!(prototypes.len(), 2);
    assert!(prototypes[0].contains(" zeta("));
    assert!(prototypes[1].contains(" alpha("));
    let kernels: Vec<_> = ptx
        .lines()
        .filter_map(|s| s.strip_prefix(".visible .entry "))
        .map(|s| s.split_once('(').unwrap().0)
        .collect();
    assert_eq!(kernels, ["z_kernel", "a_kernel"]);
    let constants: Vec<_> = ptx
        .lines()
        .filter(|s| s.starts_with(".visible .const "))
        .collect();
    assert_eq!(constants.len(), 2);
    assert!(constants[0].contains(" z_value["));
    assert!(constants[1].contains(" a_value["));
}
