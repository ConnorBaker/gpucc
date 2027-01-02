//! Exercise MIR-to-machine integration rather than only synthetic allocator inputs.
#![forbid(unsafe_code)]

mod common;

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::emit_target_artifact;
use gpucc_codegen::isa::{AARCH64_ISA, TargetIsa, X86_64Isa};
use gpucc_codegen::regalloc::{EhPadPolicy, PhysLoc, allocate_registers, analyze_mir_liveness};
use gpucc_ehframe::{lsda::ParsedLsda, parse_eh_frame};
use gpucc_fe::compile_pipeline;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::{
    HOST_INLINE_ASM_STUB_PREFIX, MirBlock, MirInst, MirOp, MirStackSlot, MirType, NO_VREG,
    compute_mir_liveness,
};
use rayon::ThreadPoolBuilder;

const TARGETS: [(TargetArch, &dyn TargetIsa); 2] = [
    (TargetArch::AArch64, &AARCH64_ISA),
    (TargetArch::X86_64, &X86_64Isa::callee_only_gprs()),
];

#[test]
fn loop_backedge_values_never_alias_temporaries() {
    let source = r#"
        int loop_accum(int n, int x) {
            int acc = 0;
            int i = 0;
            while (i < n) {
                int t1 = i * 3 + 1;
                int t2 = t1 * 2 - i;
                acc = acc + x + (t2 - t2);
                i = i + 1;
            }
            return acc;
        }
    "#;
    let p = compile_pipeline(&[("loop.c", source)], &SequentialBackend).unwrap().into_mir_pipeline();
    let f = &p.split.host.funcs[0];
    let live = analyze_mir_liveness(f, &SequentialBackend);
    let ir = compute_mir_liveness(f, &SequentialBackend);
    assert_eq!(live.block_live_in, ir.block_live_in);
    assert_eq!(live.block_live_out, ir.block_live_out);
    assert_eq!(live.inst_live_out, ir.inst_live_out);
    let body = &f.blocks[2];
    assert_eq!(body.succs, [1]);
    for (_, isa) in TARGETS {
        let plan = allocate_registers(isa, &live);
        plan.verify(isa, &live, EhPadPolicy::CalleeSavedOrSpill)
            .unwrap();
        let n = plan.loc_of(0).unwrap();
        let x = plan.loc_of(1).unwrap();
        assert_ne!(n, x);
        let range = body.start_inst as usize..(body.start_inst + body.inst_len) as usize;
        for inst in &f.insts[range] {
            if inst.dst != NO_VREG && inst.dst > 1 {
                let dst = plan.loc_of(inst.dst).unwrap();
                assert_ne!(dst, n);
                assert_ne!(dst, x);
            }
        }
    }
}

#[test]
fn vector_live_across_direct_or_indirect_call_must_spill() {
    let src = r#"
        typedef float V __attribute__((vector_size(16)));
        extern void helper(void);
        V direct(V v) { helper(); return v; }
        V indirect(V v, void (*f)(void)) { f(); return v; }
    "#;
    let p = compile_pipeline(&[("vectors.c", src)], &SequentialBackend).unwrap().into_mir_pipeline();
    for (name, op) in [("direct", MirOp::Call), ("indirect", MirOp::CallIndirect)] {
        let f = p.split.host.funcs.iter().find(|f| f.name == name).unwrap();
        assert!(f.insts.iter().any(|i| i.op == op));
        assert_eq!(f.vreg_types[0], MirType::V128);
        let live = analyze_mir_liveness(f, &SequentialBackend);
        let iv = live.intervals[0].unwrap();
        assert!(iv.crosses_call && !iv.live_into_eh_pad);
        for (_, isa) in TARGETS {
            let plan = allocate_registers(isa, &live);
            plan.verify(isa, &live, EhPadPolicy::CalleeSavedOrSpill)
                .unwrap();
            assert!(
                matches!(plan.loc_of(0), Some(PhysLoc::Spill { slot, words: 2 }) if slot % 2 == 0)
            );
        }
    }
    for (target, _) in TARGETS {
        emit_target_artifact(&p, target).unwrap();
    }
}

#[test]
fn unwind_only_vector_and_pointer_use_real_aligned_frame_slots() {
    // Force an odd number of callee-saved GPRs and one 16-byte vector spill.
    // Neither parameter is used on the normal path, which even overwrites the pointer.
    let source = "typedef float V __attribute__((vector_size(16)));\n\
        extern void may_throw(void); void guarded(V *out, V v) { may_throw(); *out = v; }";
    let mut p = compile_pipeline(&[("guarded.c", source)], &SequentialBackend).unwrap()
        .into_mir_pipeline();
    let module = &mut p.split.host;
    module.unwind_tables = true;
    let f = &mut module.funcs[0];
    assert_eq!(f.param_tys, [MirType::Ptr, MirType::V128]);
    f.vreg_types = f.param_tys.clone();
    f.stack_slots = vec![MirStackSlot { size: 8, align: 8 }; 2];
    f.call_symbols = vec!["may_throw".to_owned()];
    let inst = |op, ty, dst, src0, src1| MirInst {
        op,
        ty,
        aux: 0,
        dst,
        src0,
        src1,
    };
    let ret = inst(MirOp::Ret, MirType::Void, NO_VREG, NO_VREG, 0);
    f.insts = vec![
        inst(MirOp::Param, MirType::Ptr, 0, 0, 0),
        inst(MirOp::Param, MirType::V128, 1, 1, 0),
        inst(MirOp::Call, MirType::Void, NO_VREG, 0, 0),
        MirInst::const_int(0, MirType::Ptr, 0),
        ret,
        MirInst {
            aux: 1,
            ..inst(MirOp::EhPad, MirType::Void, NO_VREG, 0, 1)
        },
        inst(MirOp::Store, MirType::V128, NO_VREG, 0, 1),
        ret,
    ];
    f.blocks = vec![
        MirBlock {
            start_inst: 0,
            inst_len: 5,
            succs: vec![1],
        },
        MirBlock {
            start_inst: 5,
            inst_len: 3,
            succs: vec![],
        },
    ];
    let ir = compute_mir_liveness(f, &SequentialBackend);
    let live = analyze_mir_liveness(f, &SequentialBackend);
    assert_eq!(live.block_live_in, ir.block_live_in);
    for v in 0..2 {
        assert!(ir.inst_live_out[1].contains(v));
        let iv = live.intervals[v].unwrap();
        assert!(iv.live_into_eh_pad && iv.crosses_call);
    }
    for (target, isa) in TARGETS {
        let plan = allocate_registers(isa, &live);
        plan.verify(isa, &live, EhPadPolicy::CalleeSavedOrSpill)
            .unwrap();
        assert_eq!(plan.used_callee_gprs.len(), 1);
        assert_eq!(plan.loc_of(1), Some(PhysLoc::Spill { slot: 0, words: 2 }));
        let object = emit_target_artifact(&p, target).unwrap();
        let elf = common::parse_elf64(&object);
        let section = |name| {
            let s = elf.section(name).unwrap();
            &object[s.offset..s.offset + s.size]
        };
        let text = section(".text.guarded");
        let fdes = parse_eh_frame(section(".eh_frame"), 0, 1).unwrap().fdes;
        assert_eq!(fdes.len(), 1);
        assert_eq!(fdes[0].pc_range as usize, text.len());
        assert!(fdes[0].lsda_offset.is_some());
        let lsda = ParsedLsda::parse(section(".gcc_except_table")).unwrap();
        let pad = lsda.call_sites[0].landing_pad as usize;
        assert!((1..text.len()).contains(&pad));
        // Validate actual store and landing-pad reload addresses. In both layouts
        // the single saved GPR leaves an 8-byte gap before the aligned spill.
        match target {
            TargetArch::AArch64 => {
                let uses_spill = |bytes: &[u8], op: u32| {
                    bytes.chunks_exact(4).any(|word| {
                        u32::from_le_bytes(word.try_into().unwrap()) & !31
                            == op | (2 << 10) | (31 << 5)
                    })
                };
                assert!(uses_spill(&text[..pad], 0x3d80_0000)); // str qN, [sp,#32]
                assert!(uses_spill(&text[pad..], 0x3dc0_0000)); // ldr qN, [sp,#32]
            }
            TargetArch::X86_64 => {
                let uses_spill = |bytes: &[u8], op| {
                    bytes
                        .windows(4)
                        .any(|w| w[0] == 0x0f && w[1] == op && w[2] & 0xc7 == 0x45 && w[3] == 0xe0)
                };
                assert!(uses_spill(&text[..pad], 0x7f)); // movdqu %xmmN,-32(%rbp)
                assert!(uses_spill(&text[pad..], 0x6f)); // movdqu -32(%rbp),%xmmN
            }
            TargetArch::Ptx => unreachable!(),
        }
    }
}

#[test]
fn host_module_declaration_order_and_lowest_error_are_pool_independent() {
    let source = r#"
        extern int helper(int);
        int z(int x) { return helper(x); }
        int b(int x) { return helper(x+1); }
        int a(int x) { return helper(x+2); }
    "#;
    let mut p = compile_pipeline(&[("order.c", source)], &SequentialBackend).unwrap().into_mir_pipeline();
    p.split.host.unwind_tables = true;
    let one = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let many = ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for (target, _) in TARGETS {
        let emit = || emit_target_artifact(&p, target).unwrap();
        let bytes = one.install(emit);
        assert_eq!(bytes, many.install(emit));
        let elf = common::parse_elf64(&bytes);
        let names: Vec<_> = elf
            .sections
            .iter()
            .filter_map(|s| s.name.strip_prefix(".text."))
            .collect();
        assert_eq!(names, ["z", "b", "a"]);
        let symbols: Vec<_> = elf
            .symbols
            .iter()
            .filter(|s| s.sym_type == object::elf::STT_FUNC && s.shndx != common::SHN_UNDEF)
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(symbols, names);
        let calls: Vec<_> = elf
            .relocs
            .iter()
            .filter(|r| r.symbol == "helper")
            .map(|r| r.section.as_str())
            .collect();
        assert_eq!(calls, [".rela.text.z", ".rela.text.b", ".rela.text.a"]);
        let frames: Vec<_> = elf
            .relocs
            .iter()
            .filter(|r| r.section == ".rela.eh_frame")
            .map(|r| r.symbol.as_str())
            .collect();
        assert_eq!(frames, [".text.z", ".text.b", ".text.a"]);
    }
    // Exercise the parallel path with real C++ landing pads, LSDA relocations and RTTI slots.
    let exceptions = include_str!("cxx_fixtures/exceptions_and_rtti.cpp");
    let eh = compile_pipeline(&[("exceptions.cpp", exceptions)], &SequentialBackend).unwrap()
        .into_mir_pipeline();
    for (target, _) in TARGETS {
        let emit = || emit_target_artifact(&eh, target).unwrap();
        let bytes = one.install(emit);
        assert_eq!(bytes, many.install(emit));
        let elf = common::parse_elf64(&bytes);
        assert!(elf.has_section(".gcc_except_table"));
        assert!(elf.has_section(".rela.gcc_except_table"));
    }
    // Both later functions fail. An indexed error is required even if `a` finishes first.
    for func in &mut p.split.host.funcs[1..] {
        func.insts[0].op = MirOp::GpuReadReg;
    }
    for (target, _) in TARGETS {
        let emit = || emit_target_artifact(&p, target).unwrap_err();
        let error = one.install(emit);
        assert!(
            error.starts_with("function[1] codegen failed: GPU"),
            "{error}"
        );
        for _ in 0..8 {
            assert_eq!(error, many.install(emit));
        }
    }
}

#[test]
fn fused_branch_does_not_discard_other_definitions_of_its_destination() {
    let src = "int reset(int x, int n) { x = n > 0; if (x) return 1; return 0; }";
    let p = compile_pipeline(&[("reset.c", src)], &SequentialBackend).unwrap().into_mir_pipeline();
    let f = &p.split.host.funcs[0];
    assert!(
        f.insts
            .windows(2)
            .any(|i| i[0].op == MirOp::Cmp && i[0].dst == 0 && i[1].op == MirOp::BrCond),
        "{:?}",
        f.insts
    );
    for (target, _) in TARGETS {
        emit_target_artifact(&p, target).unwrap();
    }
}

#[test]
fn cmp_branch_fusion_materializes_the_result_only_when_live_in_a_successor() {
    let src = r#"
        int live(int n) { int x = n > 0; if (x) return x; return 7; }
        int dead(int n) { int x = n > 0; if (x) return 1; return 7; }
    "#;
    let p = compile_pipeline(&[("cmp.c", src)], &SequentialBackend).unwrap().into_mir_pipeline();
    for f in &p.split.host.funcs {
        let cmp = f
            .insts
            .windows(2)
            .position(|i| {
                i[0].op == MirOp::Cmp && i[1].op == MirOp::BrCond && i[0].dst == i[1].src0
            })
            .unwrap_or_else(|| panic!("missing Cmp + BrCond in {}: {:?}", f.name, f.insts));
        let live = analyze_mir_liveness(f, &SequentialBackend);
        assert_eq!(
            live.inst_live_out[cmp + 1].contains(f.insts[cmp].dst as usize),
            f.name == "live"
        );
    }
    for (target, _) in TARGETS {
        let bytes = emit_target_artifact(&p, target).unwrap();
        let elf = common::parse_elf64(&bytes);
        let materializes = |section| {
            let s = elf.section(section).unwrap();
            let code = &bytes[s.offset..s.offset + s.size];
            match target {
                // cset wN, gt (csinc wN, wzr, wzr, le)
                TargetArch::AArch64 => code
                    .chunks_exact(4)
                    .any(|word| u32::from_le_bytes(word.try_into().unwrap()) & !31 == 0x1a9f_d7e0),
                // setg %al
                TargetArch::X86_64 => code.windows(3).any(|w| w == [0x0f, 0x9f, 0xc0]),
                TargetArch::Ptx => unreachable!(),
            }
        };
        assert!(materializes(".text.live"), "{target:?}");
        assert!(!materializes(".text.dead"), "{target:?}");
    }
}

#[test]
fn mir_only_cuda_launch_and_inline_asm_share_one_host_object() {
    // No __constant__ declaration: only the launch flag can select CUDA host emission.
    let src = r#"
        __global__ void k(int *p) { *p = 1; }
        void launch(int *p, int grid, int block, void *stream) {
            asm volatile("nop" : "+&r"(grid) : "r"(block) : "memory", "cc");
            k<<<grid, block, 128, stream>>>(p);
        }
    "#;
    let p = compile_pipeline(&[("launch.cu", src)], &SequentialBackend)
        .unwrap()
        .into_mir_pipeline();
    assert!(p.split.host.has_cuda_launches);
    assert!(!p.split.device.has_cuda_launches);
    assert!(p.split.device.const_vars.is_empty());
    let asm = &p.split.host.funcs[0].inline_asms[0];
    assert_eq!(asm.output_constraints, ["+&r"]);
    assert_eq!(asm.output_is_readwrite, [true]);
    assert_eq!(asm.input_constraints, ["r"]);
    assert_eq!(asm.clobbers, ["memory", "cc"]);
    for (target, _) in TARGETS {
        let elf = common::parse_elf64(&emit_target_artifact(&p, target).unwrap());
        let helper = elf
            .symbols
            .iter()
            .find(|s| s.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX))
            .unwrap();
        assert_eq!(helper.bind, common::STB_LOCAL);
        assert_ne!(helper.shndx, common::SHN_UNDEF);
        assert!(elf.defined_symbol("k").is_some());
        for name in [
            "__cudaPushCallConfiguration",
            "__cudaPopCallConfiguration",
            "cudaLaunchKernel",
            "__cudaRegisterFunction",
            "atexit",
            "__cudaUnregisterFatBinary",
        ] {
            assert!(elf.has_reloc_against(name), "{target:?}: missing {name}");
        }
        assert!(
            elf.relocs
                .iter()
                .any(|r| r.section == ".rela.init_array"
                    && r.symbol.starts_with("__cuda_module_ctor"))
        );
        assert!(!elf.has_symbol("__cudaRegisterVar"));
    }
}

#[test]
fn mir_only_constant_registration_distinguishes_definitions_from_externs() {
    // No launches or kernels: only the device constant metadata can request registration.
    let src = "__constant__ int lut[2] = {7, -3}; extern __constant__ int remote[4];";
    let p = compile_pipeline(&[("lut.cu", src)], &SequentialBackend)
        .unwrap()
        .into_mir_pipeline();
    assert!(!p.split.host.has_cuda_launches);
    assert!(p.split.host.const_vars.is_empty());
    assert_eq!(p.split.device.const_vars.len(), 2);
    let cfg = gpucc_ir::cuda_abi::CudaAbiConfig {
        rdc: true,
        module_id: "_lut".into(),
        ..Default::default()
    };
    for (target, _) in TARGETS {
        let local = emit_target_artifact(&p, target).unwrap();
        let rdc =
            gpucc_codegen::emit_cuda_host_elf(&p, target, &cfg, false, &SequentialBackend).unwrap();
        for (obj, binding) in [(&local, common::STB_LOCAL), (&rdc, common::STB_GLOBAL)] {
            let elf = common::parse_elf64(obj);
            let shadow = elf.defined_symbol("lut").unwrap();
            assert_eq!(shadow.bind, binding);
            assert_eq!(shadow.size, 8);
            let offset = elf.sections[shadow.shndx as usize].offset + shadow.value as usize;
            let expected = [7_i32.to_le_bytes(), (-3_i32).to_le_bytes()].concat();
            assert_eq!(&obj[offset..offset + 8], expected);
            assert!(elf.defined_symbol("remote").is_none());
            assert_eq!(
                elf.relocs
                    .iter()
                    .filter(|r| r.symbol == "__cudaRegisterVar")
                    .count(),
                1
            );
            assert!(!elf.has_symbol("__cudaRegisterFunction"));
            assert_eq!(elf.has_section(".init_array"), binding == common::STB_LOCAL);
            assert_eq!(
                elf.defined_symbol("__gpucc_register_rdc_lut")
                    .map(|s| s.bind),
                (binding == common::STB_GLOBAL).then_some(common::STB_GLOBAL)
            );
        }
    }
}

#[test]
fn known_bits_reach_real_c_cxx_and_device_emission() {
    let host = "unsigned int masked(unsigned int x) { return ((x + 19u) - 19u) >> 24 & 255u; }";
    for path in ["bits.c", "bits.cpp", "bits.cu"] {
        let source = if path.ends_with(".cu") {
            format!("__device__ {host}")
        } else {
            host.to_string()
        };
        let p = compile_pipeline(&[(path, &source)], &SequentialBackend)
            .unwrap()
            .into_mir_pipeline();
        let (module, target) = if path.ends_with(".cu") {
            (&p.split.device, TargetArch::Ptx)
        } else {
            (&p.split.host, TargetArch::AArch64)
        };
        let f = &module.funcs[0];
        assert!(
            f.insts.iter().any(|i| i.op == MirOp::LShr),
            "{path} {:?}",
            f.insts
        );
        assert!(
            !f.insts
                .iter()
                .any(|i| matches!(i.op, MirOp::And | MirOp::Add | MirOp::Sub)),
            "{path} {:?}",
            f.insts
        );
        assert!(!emit_target_artifact(&p, target).unwrap().is_empty());
    }
}
