//! Measure MIR -> machine code -> serialized ELF64, excluding MIR/pool construction and checks.
//! Run with `cargo test --release -p gpucc-codegen --test codegen_elf_throughput -- --nocapture`.
#![forbid(unsafe_code)]

use std::time::Instant;

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::codegen_aarch64::emit_aarch64_elf_full;
use gpucc_codegen::codegen_ptx::emit_ptx_module;
use gpucc_codegen::codegen_x86_64::emit_x86_64_elf_full;
use gpucc_codegen::elf_obj::{Elf64ObjectBuilder, FuncSection};
use gpucc_ir::mir::{
    DataReloc, ExecSpace, GlobalSectionKind, MirBlock, MirFunc, MirGlobalVar, MirInst, MirModule,
    MirOp, MirStackSlot, MirType, NO_VREG, SymLinkage, SymVisibility, SymbolAlias,
};
use object::elf::{EM_AARCH64, EM_X86_64, R_AARCH64_CALL26, R_X86_64_PLT32};
use object::read::elf::{ElfFile64, FileHeader};
use object::{
    LittleEndian, Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget,
};
use rayon::ThreadPoolBuilder;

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
fn ptx_externs_keep_mir_order_and_deduplicate_dynamic_shared_memory() {
    let source = r#"
        extern __device__ int zeta(int x);
        extern __device__ int alpha(int x);
        extern __device__ int unused(int x);
        __global__ void k1(int *out) {
            extern __shared__ int scratch[];
            scratch[0] = alpha(1);
            out[0] = zeta(scratch[0]);
        }
        __global__ void k2(int *out) {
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
}
