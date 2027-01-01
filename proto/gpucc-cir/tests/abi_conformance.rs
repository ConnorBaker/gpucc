#![forbid(unsafe_code)]

use gpucc_cir::*;
use gpucc_cir::{
    AbiArgPlan::{DirectReg, StackMemory},
    AbiRegClass as Reg, CirTypeTable as T, EightbyteClass as Eb, RecordMemberSpec as M,
    RecordSpec as R,
};

fn signature(ret_ty: CirTypeId, params: Vec<CirTypeId>) -> FuncSig {
    FuncSig {
        ret_ty,
        params,
        is_variadic: false,
    }
}

fn homogeneous(t: &T, ty: CirTypeId, expected: Reg, count: u8) {
    let plan = Aapcs64Abi.classify_function(t, &signature(ty, vec![ty, T::F32]));
    assert_eq!(plan.ret, AbiReturnPlan::DirectReg(expected));
    assert_eq!(plan.args[0], DirectReg(expected));
    assert_eq!(plan.arg_reg_indices, [Some(0), Some(count)]);
    assert_eq!(plan.total_stack_arg_bytes, 0);
}

#[test]
fn aapcs_nested_hfa_hva_count_leaves_not_top_level_members() {
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let v64 = t.intern_vector(T::F32, 2);
    let v128 = t.intern_vector(T::I32, 4);
    for elem in [T::F16, T::F32, T::F64, T::F128, v64, v128] {
        let bits = (t.size_of(elem) * 8) as u16;
        let class = |count| {
            if elem == v64 || elem == v128 {
                Reg::Hva {
                    elem_bits: bits,
                    count,
                }
            } else {
                Reg::Hfa {
                    elem_bits: bits,
                    count,
                }
            }
        };
        let (_, one) = t
            .register_record(R::c_struct(None, vec![M::field("x", elem)]))
            .unwrap();
        homogeneous(&t, one, class(1), 1);
        let row = t.intern_array(elem, Some(2));
        let matrix = t.intern_array(row, Some(2));
        let (_, mat) = t
            .register_record(R::c_struct(None, vec![M::field("rows", matrix)]))
            .unwrap();
        homogeneous(&t, mat, class(4), 4);
        let (_, nested) = t
            .register_record(R::c_struct(
                None,
                vec![M::field("row", row), M::field("last", one)],
            ))
            .unwrap();
        homogeneous(&t, nested, class(3), 3);
        let (_, u) = t
            .register_record(R::c_union(
                None,
                vec![M::field("one", one), M::field("row", row)],
            ))
            .unwrap();
        homogeneous(&t, u, class(2), 2);
        let five = t.intern_array(elem, Some(5));
        let (_, not_homogeneous) = t
            .register_record(R::c_struct(None, vec![M::field("x", five)]))
            .unwrap();
        let p =
            Aapcs64Abi.classify_function(&t, &signature(not_homogeneous, vec![not_homogeneous]));
        assert!(!matches!(
            p.args[0],
            DirectReg(Reg::Hfa { .. } | Reg::Hva { .. })
        ));
    }
}

#[test]
fn aapcs_base_type_is_fp_or_vector_width_not_source_format() {
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let v1 = t.intern_vector(T::I32, 2);
    let v2 = t.intern_vector(T::F32, 2);
    for (x, y, class) in [
        (
            T::F16,
            T::BF16,
            Reg::Hfa {
                elem_bits: 16,
                count: 2,
            },
        ),
        (
            v1,
            v2,
            Reg::Hva {
                elem_bits: 64,
                count: 2,
            },
        ),
    ] {
        let (_, ty) = t
            .register_record(R::c_struct(None, vec![M::field("x", x), M::field("y", y)]))
            .unwrap();
        homogeneous(&t, ty, class, 2);
    }
    let short = t.intern_vector(T::I16, 2);
    for members in [
        vec![M::field("d", T::F64), M::field("v", v1)],
        vec![M::field("tiny", short)],
        vec![M::field("a", T::F32), M::field("b", T::F64)],
    ] {
        let (_, ty) = t.register_record(R::c_struct(None, members)).unwrap();
        let p = Aapcs64Abi.classify_function(&t, &signature(ty, vec![ty]));
        assert!(matches!(p.args[0], DirectReg(Reg::Gpr | Reg::GprPair)));
    }
}

#[test]
fn aapcs_hfa_stack_copy_is_rounded_to_slots_and_uses_base_alignment() {
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let triple = t.intern_array(T::F32, Some(3));
    let (_, f3) = t
        .register_record(R::c_struct(None, vec![M::field("x", triple)]))
        .unwrap();
    let quad = t.intern_array(T::F64, Some(4));
    let mut spec = R::c_struct(None, vec![M::field("d", quad)]);
    spec.align = Some(AlignSpec::GnuAligned(32));
    let (_, d4) = t.register_record(spec).unwrap();
    let mut params = vec![T::F64; 6];
    params.extend([f3, T::F64, d4]);
    let p = Aapcs64Abi.classify_function(&t, &signature(T::VOID, params));
    assert_eq!(p.args[6], StackMemory { size: 16, align: 8 });
    assert_eq!(p.args[8], StackMemory { size: 32, align: 8 });
    assert_eq!(p.stack_arg_offsets[6..], [Some(0), Some(16), Some(24)]);
    assert_eq!(p.total_stack_arg_bytes, 64);
}

#[test]
fn sysv_padding_is_no_class_and_integer_can_cover_both_x87_halves() {
    let mut t = T::default();
    let (r, ty) = t
        .register_record(R::c_struct(
            None,
            vec![M::bitfield(None, T::I64, 64), M::field("d", T::F64)],
        ))
        .unwrap();
    assert_eq!(
        SysvAmd64Abi::classify_aggregate_eightbytes(&t, r),
        [Eb::NoClass, Eb::Sse]
    );
    let plan = SysvAmd64Abi.classify_function(&t, &signature(T::VOID, vec![T::F32, ty]));
    assert_eq!(plan.arg_reg_indices, [Some(0), Some(1)]);
    let longs = t.intern_array(T::I64, Some(2));
    let doubles = t.intern_array(T::F64, Some(2));
    for (types, expected) in [
        ([T::F80_X87, longs, doubles], [Eb::Integer, Eb::Integer]),
        ([longs, T::F80_X87, doubles], [Eb::Integer, Eb::Integer]),
        // MEMORY already formed by the first two fields is absorbing.
        ([T::F80_X87, doubles, longs], [Eb::Memory, Eb::NoClass]),
    ] {
        let (r, _) = t
            .register_record(R::c_union(
                None,
                types
                    .into_iter()
                    .enumerate()
                    .map(|(i, ty)| M::field(format!("v{i}"), ty))
                    .collect(),
            ))
            .unwrap();
        assert_eq!(SysvAmd64Abi::classify_aggregate_eightbytes(&t, r), expected);
    }
    let (r, _) = t
        .register_record(R::c_union(
            None,
            vec![M::field("x", T::F80_X87), M::field("y", T::I64)],
        ))
        .unwrap();
    assert_eq!(
        SysvAmd64Abi::classify_aggregate_eightbytes(&t, r),
        [Eb::Memory, Eb::NoClass]
    );
}

#[test]
fn linux_variadic_calls_continue_both_register_banks_after_named_parameters() {
    // void v(float f, int i, ...); v(1.f, 1, x, 2, ..., x, 9);
    let mut sig = signature(T::VOID, vec![T::F32, T::I32]);
    let unnamed = [T::F32, T::I16].repeat(8);
    let targets: [(&dyn TargetAbi, _, usize); 2] = [
        (&Aapcs64Abi, TargetLayoutConfig::aapcs64(), 8),
        (&SysvAmd64Abi, TargetLayoutConfig::sysv_amd64(), 6),
    ];
    for (abi, cfg, gp) in targets {
        let t = T::new(cfg);
        sig.is_variadic = false;
        assert!(abi.classify_call(&t, &sig, &unnamed).is_none());
        sig.is_variadic = true;
        let decl = abi.classify_function(&t, &sig);
        assert_eq!(
            decl.args,
            [DirectReg(Reg::FpScalar { bits: 32 }), DirectReg(Reg::Gpr)]
        );
        let p = abi.classify_call(&t, &sig, &unnamed).unwrap();
        assert_eq!(p.args[..2], decl.args);
        assert_eq!(p.args.len(), 18);
        for i in 0..8 {
            let fp = 2 * i;
            assert_eq!(p.arg_reg_indices[fp], Some(i as u8));
            if i != 0 {
                assert_eq!(p.args[fp], DirectReg(Reg::FpScalar { bits: 64 }));
            }
            if i < gp {
                assert_eq!(p.arg_reg_indices[fp + 1], Some(i as u8));
            }
        }
        let expected: Vec<_> = if gp == 8 {
            vec![0, 8]
        } else {
            vec![0, 8, 16, 24]
        };
        assert_eq!(
            p.stack_arg_offsets
                .iter()
                .copied()
                .flatten()
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(p.total_stack_arg_bytes, if gp == 8 { 16 } else { 32 });
        assert_eq!(p.sysv_variadic_xmm_count, (gp == 6).then_some(8));
        assert_eq!(p.args[16], StackMemory { size: 8, align: 8 });
        assert_eq!(p.args[17], StackMemory { size: 8, align: 8 });
    }
}

#[test]
fn sysv_mixed_eightbytes_are_atomic_in_either_order() {
    let mut t = T::default();
    for (first, second, classes) in [
        (T::I64, T::F64, [Eb::Integer, Eb::Sse]),
        (T::F64, T::I64, [Eb::Sse, Eb::Integer]),
    ] {
        let (rid, mixed) = t
            .register_record(R::c_struct(
                None,
                vec![M::field("x", first), M::field("y", second)],
            ))
            .unwrap();
        assert_eq!(
            SysvAmd64Abi::classify_aggregate_eightbytes(&t, rid),
            classes
        );
        for gp in [0u8, 5, 6] {
            for fp in [0u8, 7, 8] {
                let mut params = vec![T::I32; usize::from(gp)];
                params.extend(vec![T::F64; usize::from(fp)]);
                let index = params.len();
                let sig = FuncSig {
                    ret_ty: T::VOID,
                    params,
                    is_variadic: true,
                };
                let p = SysvAmd64Abi
                    .classify_call(&t, &sig, &[mixed, T::I64, T::F32])
                    .unwrap();
                let fits = gp < 6 && fp < 8;
                let consumed = u8::from(fits);
                if fits {
                    assert_eq!(p.args[index], DirectReg(Reg::SysvEightbytes(classes)));
                    assert_eq!(
                        p.sysv_eightbyte_reg_indices[index],
                        classes.map(|c| Some(if c == Eb::Sse { fp } else { gp }))
                    );
                    assert_eq!(p.stack_arg_offsets[index], None);
                } else {
                    assert_eq!(p.args[index], StackMemory { size: 16, align: 8 });
                    assert_eq!(p.sysv_eightbyte_reg_indices[index], [None; 2]);
                    assert_eq!(p.stack_arg_offsets[index], Some(0));
                    assert_eq!(p.arg_reg_indices[index], None);
                }
                // The following scalars prove there was no partial allocation or leak.
                assert_eq!(
                    p.arg_reg_indices[index + 1],
                    (gp + consumed < 6).then_some(gp + consumed)
                );
                assert_eq!(
                    p.arg_reg_indices[index + 2],
                    (fp + consumed < 8).then_some(fp + consumed)
                );
                assert_eq!(p.sysv_variadic_xmm_count, Some((fp + consumed + 1).min(8)));
            }
        }
    }
}

#[test]
fn sysv_sseup_shares_xmm_and_hidden_sret_reserves_a_gpr() {
    let mut t = T::default();
    let v = t.intern_vector(T::F32, 4);
    let (_, wrapper) = t
        .register_record(R::c_struct(None, vec![M::field("v", v)]))
        .unwrap();
    let longs = t.intern_array(T::I64, Some(3));
    let (_, big) = t
        .register_record(R::c_struct(None, vec![M::field("a", longs)]))
        .unwrap();
    let sig = FuncSig {
        ret_ty: big,
        params: vec![T::I32; 5],
        is_variadic: true,
    };
    let p = SysvAmd64Abi
        .classify_call(&t, &sig, &[wrapper, T::I32, T::F32])
        .unwrap();
    assert_eq!(
        p.arg_reg_indices,
        [
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(0),
            None,
            Some(1)
        ]
    );
    assert_eq!(p.sysv_eightbyte_reg_indices[5], [Some(0), Some(0)]);
    assert_eq!(p.sysv_variadic_xmm_count, Some(2));
    assert_eq!(p.stack_arg_offsets[6], Some(0));
}

#[test]
fn typechecked_variadic_call_and_declaration_keep_distinct_promotions() {
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let mut a = CirArena::new();
    let s = Span::DUMMY;
    let sig = FuncSig {
        ret_ty: T::VOID,
        params: vec![T::F32],
        is_variadic: true,
    };
    let (sid, func_ty) = t.intern_func(sig.clone());
    let name = a.intern_str("v");
    let decl = a.push_decl(CirDecl::Function {
        name,
        sig: sid,
        func_ty,
        params: vec![],
        body: None,
        exec_space: ExecSpace::Host,
        linkage: Linkage::External,
        span: s,
    });
    let callee = a.push_untyped_expr(CirExprKind::GlobalRef(decl), s);
    let (record, rt) = t
        .register_record(R::c_struct(None, vec![M::bitfield(Some("n"), T::U32, 5)]))
        .unwrap();
    let v = a.fresh_temp_var("bits", rt, s);
    let base = a.push_untyped_expr(CirExprKind::VarRef(v), s);
    let bf = a.push_untyped_expr(
        CirExprKind::BitfieldAccess {
            record,
            base,
            bitfield_idx: 0,
            is_arrow: false,
        },
        s,
    );
    let f = a.f32_lit(1.5, s);
    let half = a.push_expr(CirExpr {
        kind: CirExprKind::FloatLit(0),
        ty: T::F16,
        span: s,
        value_cat: ValueCat::PRValue,
    });
    let null = a.push_untyped_expr(CirExprKind::NullPtrLit, s);
    let args = a.push_expr_slice(&[f, f, bf, half, null]);
    let call = a.push_untyped_expr(CirExprKind::Call { callee, args }, s);
    TypeChecker::new(&mut t, false).synth(&mut a, call).unwrap();
    let CirExprKind::Call { args, .. } = a.expr(call).kind else {
        panic!()
    };
    let actual: Vec<_> = a
        .get_expr_slice(args)
        .iter()
        .map(|&id| a.expr(id).ty)
        .collect();
    assert_eq!(
        actual,
        [T::F32, T::F64, T::I32, T::F16, t.intern_ptr(T::VOID)]
    );
    let site = Aapcs64Abi.classify_call(&t, &sig, &actual[1..]).unwrap();
    assert_eq!(
        site.arg_reg_indices,
        [Some(0), Some(1), Some(0), Some(2), Some(1)]
    );
    assert_eq!(site.args[3], DirectReg(Reg::FpScalar { bits: 16 }));
    let va = Aapcs64Abi.register_va_list_type(&mut t);
    let layout = t.record_layout(t.as_record_id(va).unwrap()).unwrap();
    assert_eq!(
        layout
            .fields
            .iter()
            .map(|f| (f.name.as_deref().unwrap(), f.byte_offset))
            .collect::<Vec<_>>(),
        [
            ("__stack", 0),
            ("__gr_top", 8),
            ("__vr_top", 16),
            ("__gr_offs", 24),
            ("__vr_offs", 28)
        ]
    );
}

#[test]
fn aapcs_complex_is_a_two_register_hfa_including_quad_and_variadic_spills() {
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    for bits in [32, 64, 128] {
        let z = t.intern_complex(bits, FloatFormat::Ieee);
        let hfa = |count| Reg::Hfa {
            elem_bits: bits,
            count,
        };
        homogeneous(&t, z, hfa(2), 2);
        let pair = t.intern_array(z, Some(2));
        let (_, four) = t
            .register_record(R::c_struct(None, vec![M::field("pair", pair)]))
            .unwrap();
        homogeneous(&t, four, hfa(4), 4);
        let mut s = signature(z, vec![T::F32; 7]);
        s.is_variadic = true;
        let p = Aapcs64Abi
            .classify_call(&t, &s, &[z, T::F64, T::I32])
            .unwrap();
        assert_eq!(
            p.args[7],
            StackMemory {
                size: t.size_of(z),
                align: t.align_of(z).max(8)
            }
        );
        // An HFA spill uses no GPR, exhausts NSRN and does not split the pair.
        assert_eq!(&p.arg_reg_indices[7..], &[None, None, Some(0)]);
        assert_eq!(
            &p.stack_arg_offsets[7..],
            &[Some(0), Some(t.size_of(z)), None]
        );
    }
}

#[test]
fn sysv_complex_eightbytes_register_rollback_and_complex_x87_result() {
    let mut t = T::new(TargetLayoutConfig::sysv_amd64());
    let f = t.intern_complex(32, FloatFormat::Ieee);
    let d = t.intern_complex(64, FloatFormat::Ieee);
    let ld = t.intern_complex(80, FloatFormat::X87Extended);
    let s = Reg::SysvEightbytes([Eb::Sse, Eb::NoClass]);
    let ss = Reg::SysvEightbytes([Eb::Sse, Eb::Sse]);
    for (ty, cls) in [(f, s), (d, ss)] {
        let p = SysvAmd64Abi.classify_function(&t, &signature(ty, vec![f, d, T::F64]));
        assert_eq!(p.ret, AbiReturnPlan::DirectReg(cls));
        assert_eq!(&p.args[..2], &[DirectReg(s), DirectReg(ss)]);
        assert_eq!(p.arg_reg_indices, [Some(0), Some(1), Some(3)]);
        assert_eq!(p.sysv_eightbyte_reg_indices[0], [Some(0), None]);
        assert_eq!(p.sysv_eightbyte_reg_indices[1], [Some(1), Some(2)]);
    }
    let mut sig = signature(ld, vec![T::F64; 7]);
    sig.is_variadic = true;
    let p = SysvAmd64Abi
        .classify_call(&t, &sig, &[d, f, ld, T::I32])
        .unwrap();
    // GCC 16 / clang 22, `long double _Complex id(long double _Complex z)`:
    // fldt from 8(%rsp), 24(%rsp); return real in st(0), imaginary in st(1).
    assert_eq!(p.ret, AbiReturnPlan::DirectReg(Reg::ComplexX87));
    assert_eq!(p.args[7], StackMemory { size: 16, align: 8 });
    assert_eq!(p.args[8], DirectReg(s));
    assert_eq!(
        p.args[9],
        StackMemory {
            size: 32,
            align: 16
        }
    );
    assert_eq!(&p.arg_reg_indices[7..], &[None, Some(7), None, Some(0)]);
    assert_eq!(p.sysv_eightbyte_reg_indices[7], [None, None]);
    assert_eq!(p.sysv_eightbyte_reg_indices[8], [Some(7), None]);
    assert_eq!(&p.stack_arg_offsets[7..], &[Some(0), None, Some(16), None]);
    assert_eq!(p.total_stack_arg_bytes, 48);
    assert_eq!(p.sysv_variadic_xmm_count, Some(8));
    // A containing record is not itself COMPLEX_X87. A float complex
    // straddling two eightbytes contributes SSE to *both* of them.
    let (_, wrapper) = t
        .register_record(R::c_struct(None, vec![M::field("z", ld)]))
        .unwrap();
    assert_eq!(
        SysvAmd64Abi
            .classify_function(&t, &signature(wrapper, vec![]))
            .ret,
        AbiReturnPlan::IndirectSret { via_x8: false }
    );
    let (rid, _) = t
        .register_record(R::c_struct(
            None,
            vec![M::field("x", T::I32), M::field("z", f)],
        ))
        .unwrap();
    assert_eq!(
        SysvAmd64Abi::classify_aggregate_eightbytes(&t, rid),
        [Eb::Integer, Eb::Sse]
    );
}

#[test]
fn nvptx_complex_param_storage_uses_element_alignment_not_total_size() {
    let mut t = T::new(TargetLayoutConfig::nvptx64());
    for (bits, size, align) in [(32, 8, 4), (64, 16, 8)] {
        let z = t.intern_complex(bits, FloatFormat::Ieee);
        let p = NvptxAbi.classify_function(&t, &signature(z, vec![T::I32, z]));
        assert_eq!(p.ret, AbiReturnPlan::ParamMemory { size, align });
        assert_eq!(p.args[1], StackMemory { size, align });
        assert_eq!(p.stack_arg_offsets[1], Some(u64::from(align)));
        assert_eq!(p.arg_reg_indices[1], None);
    }
}

#[test]
fn complex_fields_flatten_into_sse_eightbytes_or_hfa_leaves() {
    for cfg in [
        TargetLayoutConfig::sysv_amd64(),
        TargetLayoutConfig::aapcs64(),
    ] {
        let mut t = T::new(cfg);
        let f = t.intern_complex(32, FloatFormat::Ieee);
        let pair = t.intern_array(f, Some(2));
        for (members, count) in [
            (vec![M::field("c", f)], 2),
            (vec![M::field("a", T::F32), M::field("b", f)], 3),
            (vec![M::field("a", f), M::field("b", f)], 4),
            (vec![M::field("pair", pair)], 4),
        ] {
            let (rid, ty) = t.register_record(R::c_struct(None, members)).unwrap();
            assert_eq!(t.size_of(ty), u64::from(count) * 4);
            if cfg == TargetLayoutConfig::aapcs64() {
                homogeneous(
                    &t,
                    ty,
                    Reg::Hfa {
                        elem_bits: 32,
                        count,
                    },
                    count,
                );
            } else {
                let classes = [Eb::Sse, if count == 2 { Eb::NoClass } else { Eb::Sse }];
                assert_eq!(
                    SysvAmd64Abi::classify_aggregate_eightbytes(&t, rid),
                    classes
                );
                let mut params = vec![T::F64; 7];
                params.extend([ty, f]);
                let plan = SysvAmd64Abi.classify_function(&t, &signature(ty, params));
                assert_eq!(
                    plan.ret,
                    AbiReturnPlan::DirectReg(Reg::SysvEightbytes(classes))
                );
                // A straddling field consumes two XMMs or none, never half.
                let (last_xmm, spilled) = if count == 2 { (7, 8) } else { (8, 7) };
                assert_eq!(plan.sysv_eightbyte_reg_indices[last_xmm], [Some(7), None]);
                assert_eq!(plan.sysv_eightbyte_reg_indices[spilled], [None, None]);
                assert_eq!(plan.stack_arg_offsets[spilled], Some(0));
                assert_eq!(plan.total_stack_arg_bytes, 16);
            }
        }
    }
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let d = t.intern_complex(64, FloatFormat::Ieee);
    let (_, five) = t
        .register_record(R::c_struct(
            None,
            vec![M::field("a", d), M::field("b", d), M::field("c", T::F64)],
        ))
        .unwrap();
    let plan = Aapcs64Abi.classify_function(&t, &signature(five, vec![five, T::F64, T::I32]));
    assert_eq!(plan.ret, AbiReturnPlan::IndirectSret { via_x8: true });
    assert_eq!(
        plan.args[0],
        AbiArgPlan::IndirectByRef { caller_copy: true }
    );
    assert_eq!(plan.arg_reg_indices, [Some(0), Some(0), Some(1)]);
}

#[test]
fn transparent_union_uses_first_member_for_parameters_not_results_or_layout() {
    for (config, abi) in [
        (TargetLayoutConfig::nvptx64(), &NvptxAbi as &dyn TargetAbi),
        (TargetLayoutConfig::aapcs64(), &Aapcs64Abi as &dyn TargetAbi),
        (
            TargetLayoutConfig::sysv_amd64(),
            &SysvAmd64Abi as &dyn TargetAbi,
        ),
    ] {
        let mut t = T::new(config);
        let z = t.intern_complex(64, FloatFormat::Ieee);
        let (bits, format) = config.long_double;
        let ld = t.intern_complex(bits, format);
        let words = t.intern_array(T::I64, Some(t.size_of(ld) / 8));
        for (first, second) in [
            // A wrapper loses the x87 special return convention or HFA,
            // so an indirect return may also affect argument registers.
            (ld, words),
            (z, T::I128),
            (T::I128, z),
            (T::F64, T::I64),
            (T::I64, T::F64),
        ] {
            let mut spec = R::c_union(
                None,
                vec![M::field("first", first), M::field("other", second)],
            );
            let (_, ordinary) = t.register_record(spec.clone()).unwrap();
            spec.is_transparent_union = true;
            let (_, u) = t.register_record(spec).unwrap();
            let expected_align = t.align_of(first).max(t.align_of(second));
            assert_eq!(t.align_of(u), expected_align);
            // Include register exhaustion and a preceding 8-byte spill: using
            // union alignment for the stack copy would change the offsets.
            let plan = |ret, ty| {
                let mut params = vec![T::F64; 9];
                params.extend([ty; 9]);
                params.extend([T::I32, T::F32]);
                abi.classify_function(&t, &signature(ret, params))
            };
            assert_eq!(plan(u, u), plan(ordinary, first));
            assert_eq!(
                abi.classify_function(&t, &signature(u, vec![u])),
                abi.classify_function(&t, &signature(ordinary, vec![first]))
            );
        }
    }
}

#[test]
fn transparent_union_parameters_use_the_first_member_as_stored_not_as_a_new_parameter() {
    // GCC 16 (AArch64) and Clang 22 (both): B id(B) takes d0:d1 / xmm0:xmm1
    // and returns x0:x1 / rax:rdx. Nested B is an ordinary union, not an HFA.
    for (cfg, abi, pair, floats) in [
        (
            TargetLayoutConfig::aapcs64(),
            &Aapcs64Abi as &dyn TargetAbi,
            Reg::GprPair,
            Reg::Hfa {
                elem_bits: 64,
                count: 2,
            },
        ),
        (
            TargetLayoutConfig::sysv_amd64(),
            &SysvAmd64Abi as &dyn TargetAbi,
            Reg::SysvEightbytes([Eb::Integer; 2]),
            Reg::SysvEightbytes([Eb::Sse; 2]),
        ),
    ] {
        let mut t = T::new(cfg);
        let doubles = t.intern_array(T::F64, Some(2));
        let longs = t.intern_array(T::I64, Some(2));
        let transparent = |t: &mut T, first| {
            let mut u = R::c_union(None, vec![M::field("x", first), M::field("y", longs)]);
            u.is_transparent_union = true;
            t.register_record(u).unwrap()
        };
        let (rid, b) = transparent(&mut t, doubles);
        let (_, nested) = transparent(&mut t, b);
        let (_, wrapper) = t
            .register_record(R::c_struct(None, vec![M::field("b", b)]))
            .unwrap();
        let plan = abi.classify_function(&t, &signature(b, vec![b, nested, wrapper, doubles]));
        assert_eq!(plan.ret, AbiReturnPlan::DirectReg(pair));
        assert_eq!(
            plan.args,
            [
                DirectReg(floats),
                DirectReg(pair),
                DirectReg(pair),
                DirectReg(Reg::Gpr)
            ]
        );
        if cfg == TargetLayoutConfig::sysv_amd64() {
            assert_eq!(
                SysvAmd64Abi::classify_aggregate_eightbytes(&t, rid),
                [Eb::Integer; 2]
            );
        }
    }
}
