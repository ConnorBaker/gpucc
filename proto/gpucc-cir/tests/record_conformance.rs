#![forbid(unsafe_code)]

use gpucc_cir::{
    AlignSpec, BaseSpec, CirTypeTable as T, LayoutError, RecordId, RecordKind,
    RecordMemberSpec as M, RecordSpec as R, TargetLayoutConfig,
};

fn base(record: RecordId) -> BaseSpec {
    BaseSpec {
        record,
        is_virtual: false,
    }
}

fn virtual_base(record: RecordId) -> BaseSpec {
    BaseSpec {
        record,
        is_virtual: true,
    }
}

#[test]
fn itanium_non_pod_tail_padding_is_available_but_pod_padding_is_not() {
    let mut t = T::default();
    let mut poly = R::cxx_class(None, vec![], vec![M::field("x", T::I32)]);
    // No manual correction of the constructor's default POD flag should be necessary.
    poly.declares_virtual = true;
    let (p, _) = t.register_record(poly).unwrap();
    let l = t.record_layout(p).unwrap();
    assert_eq!((l.vptr_offset, l.fields[0].byte_offset), (Some(0), 8));
    assert_eq!((l.data_size, l.total_size), (12, 16));
    assert!(t.record_def(p).has_nontrivial_copy_or_dtor);
    for ty in [T::I8, T::I32] {
        let (d, _) = t
            .register_record(R::cxx_class(None, vec![base(p)], vec![M::field("y", ty)]))
            .unwrap();
        let l = t.record_layout(d).unwrap();
        assert!(l.bases[0].is_primary && !l.introduces_own_vptr);
        assert_eq!(
            (
                l.bases[0].byte_offset,
                l.fields[0].byte_offset,
                l.total_size
            ),
            (0, 12, 16)
        );
    }
    let (d, _) = t
        .register_record(R::cxx_class(
            None,
            vec![base(p)],
            vec![M::bitfield(Some("b"), T::U32, 4)],
        ))
        .unwrap();
    assert_eq!(t.record_layout(d).unwrap().bitfields[0].lsb_byte_offset, 12);
    for (pod, offset) in [(true, 8), (false, 5)] {
        let mut spec = R::cxx_class(
            None,
            vec![],
            vec![M::field("i", T::I32), M::field("c", T::U8)],
        );
        spec.special_members.is_pod_for_layout = pod;
        let (b, _) = t.register_record(spec).unwrap();
        let (d, _) = t
            .register_record(R::cxx_class(
                None,
                vec![base(b)],
                vec![M::field("y", T::U8)],
            ))
            .unwrap();
        assert_eq!(t.field_offset(d, 0), Some(offset));
    }
}

#[test]
fn itanium_empty_bases_do_not_consume_data_or_alias_equal_subobjects() {
    let mut t = T::default();
    let (e, et) = t
        .register_record(R::cxx_class(None, vec![], vec![]))
        .unwrap();
    let (a, _) = t
        .register_record(R::cxx_class(None, vec![base(e)], vec![]))
        .unwrap();
    let (b, _) = t
        .register_record(R::cxx_class(None, vec![base(e)], vec![]))
        .unwrap();
    let (d, _) = t
        .register_record(R::cxx_class(
            None,
            vec![base(a), base(b)],
            vec![M::field("c", T::U8)],
        ))
        .unwrap();
    let l = t.record_layout(d).unwrap();
    assert_eq!(
        (
            l.bases[1].byte_offset,
            l.fields[0].byte_offset,
            l.total_size
        ),
        (1, 0, 2)
    );
    let (x, xt) = t
        .register_record(R::cxx_class(
            None,
            vec![base(e)],
            vec![M::field("x", T::I32)],
        ))
        .unwrap();
    let (y, _) = t
        .register_record(R::cxx_class(
            None,
            vec![base(a), base(x)],
            vec![M::field("c", T::U8)],
        ))
        .unwrap();
    assert_eq!(t.derived_to_base_offset(y, x), Some(4));
    assert_eq!(t.field_offset(y, 0), Some(8));
    assert_eq!(t.derived_to_base_offset(y, e), None); // ambiguous, not an implicit upcast
    let (wrapper, _) = t
        .register_record(R::cxx_class(None, vec![], vec![M::field("e", et)]))
        .unwrap();
    assert!(!t.record_layout(wrapper).unwrap().is_empty_cxx_record);
    let (_, nested) = t
        .register_record(R::cxx_class(None, vec![], vec![M::field("x", xt)]))
        .unwrap();
    let array = t.intern_array(et, Some(2));
    for (ty, off) in [(et, 1), (array, 1), (nested, 4)] {
        let (d, _) = t
            .register_record(R::cxx_class(
                None,
                vec![base(e)],
                vec![M::field("member", ty)],
            ))
            .unwrap();
        assert_eq!(t.field_offset(d, 0), Some(off));
    }
}

#[test]
fn itanium_diamond_uses_most_derived_virtual_base_after_non_virtual_parts() {
    let mut t = T::default();
    let (v, _) = t
        .register_record(R::cxx_class(None, vec![], vec![M::field("a", T::I32)]))
        .unwrap();
    let side = R::cxx_class(None, vec![virtual_base(v)], vec![M::field("c", T::I8)]);
    let (l, _) = t.register_record(side.clone()).unwrap();
    let (r, _) = t.register_record(side).unwrap();
    assert_eq!(t.record_layout(l).unwrap().vptr_offset, Some(0));
    assert_eq!(t.field_offset(l, 0), Some(8));
    assert_eq!(t.derived_to_base_offset(l, v), Some(12));
    let (d, _) = t
        .register_record(R::cxx_class(
            None,
            vec![base(l), base(r)],
            vec![M::field("i", T::I32)],
        ))
        .unwrap();
    assert_eq!(t.derived_to_base_offset(d, r), Some(16));
    assert_eq!(t.field_offset(d, 0), Some(28));
    assert_eq!(t.derived_to_base_offset(d, v), Some(32));
    assert_eq!(t.record_layout(d).unwrap().total_size, 40);

    // A nearly-empty dynamic virtual base can supply the primary vptr.
    let mut q = R::cxx_class(None, vec![], vec![]);
    q.declares_virtual = true;
    let (q, _) = t.register_record(q).unwrap();
    let (f, _) = t
        .register_record(R::cxx_class(
            None,
            vec![virtual_base(q)],
            vec![M::field("x", T::I32)],
        ))
        .unwrap();
    let fl = t.record_layout(f).unwrap();
    assert!(fl.bases[0].is_primary && fl.bases[0].is_virtual && !fl.introduces_own_vptr);
    assert_eq!(
        (
            fl.bases[0].byte_offset,
            fl.fields[0].byte_offset,
            fl.total_size
        ),
        (0, 8, 16)
    );
}

#[test]
fn storage_units_packing_and_zero_width_barriers_are_target_specific() {
    for (cfg, zero_align, zero_size) in [
        (TargetLayoutConfig::sysv_amd64(), 1, 5),
        (TargetLayoutConfig::aapcs64(), 4, 8),
    ] {
        let mut t = T::new(cfg);
        for (packed, size, offset, bit) in [(false, 8, 4, 0), (true, 5, 2, 4)] {
            let mut spec = R::c_struct(
                None,
                vec![
                    M::bitfield(Some("a"), T::U32, 20),
                    M::bitfield(Some("b"), T::U32, 20),
                ],
            );
            spec.packed = packed;
            let (rec, _) = t.register_record(spec.clone()).unwrap();
            let l = t.record_layout(rec).unwrap();
            assert_eq!(l.total_size, size);
            let b = &l.bitfields[1];
            assert_eq!((b.lsb_byte_offset, b.bit_offset_in_byte), (offset, bit));
            if packed {
                assert_eq!(b.packed_byte_span, 3);
                spec.align = Some(AlignSpec::GnuAligned(8));
                let (rec, _) = t.register_record(spec).unwrap();
                let l = t.record_layout(rec).unwrap();
                assert_eq!(
                    (l.align, l.total_size, l.bitfields[1].lsb_byte_offset),
                    (8, 8, 2)
                );
            }
            let mut spec = R::c_struct(
                None,
                vec![
                    M::field("x", T::I8),
                    M::bitfield(None, T::U32, 0),
                    M::field("c", T::I8),
                ],
            );
            spec.packed = packed;
            let (rec, _) = t.register_record(spec).unwrap();
            let l = t.record_layout(rec).unwrap();
            assert_eq!(
                (l.fields[1].byte_offset, l.align, l.total_size),
                (4, zero_align, zero_size)
            );
            assert!(l.bitfields.is_empty());
        }
        let u = t.apply_gnu_typedef_align(T::U32, 1).unwrap();
        let (rec, _) = t
            .register_record(R::c_struct(
                None,
                vec![M::field("c", T::I8), M::bitfield(Some("b"), u, 29)],
            ))
            .unwrap();
        let l = t.record_layout(rec).unwrap();
        assert_eq!((l.bitfields[0].lsb_byte_offset, l.total_size), (1, 5));
    }
}

#[test]
fn unions_overlay_bitfields_and_size_unnamed_padding_by_used_bytes() {
    for (cfg, unnamed, zero) in [
        (TargetLayoutConfig::sysv_amd64(), 3, 1),
        (TargetLayoutConfig::aapcs64(), 4, 4),
    ] {
        let mut t = T::new(cfg);
        for (width, name, packed, size) in [
            (20, Some("x"), false, 4),
            (20, None, false, unnamed),
            (9, Some("b"), true, 2),
            (0, None, true, zero),
        ] {
            let mut spec = R::c_union(
                None,
                vec![M::field("c", T::U8), M::bitfield(name, T::U32, width)],
            );
            spec.packed = packed;
            let (r, _) = t.register_record(spec).unwrap();
            let l = t.record_layout(r).unwrap();
            assert_eq!(l.total_size, size);
            assert_eq!(l.fields[0].byte_offset, 0);
            assert!(
                l.bitfields
                    .iter()
                    .all(|b| b.lsb_byte_offset == 0 && b.bit_offset_in_byte == 0)
            );
        }
    }
}

#[test]
fn reject_invalid_c_bitfields_and_flexible_members_on_both_layout_paths() {
    let mut t = T::default();
    for mk in [R::c_struct, R::c_union] {
        for (ty, width) in [(T::U32, 0), (T::BOOL, 2), (T::U32, 33)] {
            assert!(
                t.register_record(mk(None, vec![M::bitfield(Some("x"), ty, width)]))
                    .is_err()
            );
        }
    }
    let arr = t.intern_array(T::I32, None);
    let fam = M::field("data", arr);
    for members in [
        vec![fam.clone()],
        vec![fam.clone(), M::field("n", T::I32)],
        vec![M::bitfield(None, T::U32, 5), fam.clone()],
        vec![
            M::bitfield(Some("n"), T::U32, 5),
            fam.clone(),
            M::field("tail", T::U8),
        ],
    ] {
        assert_eq!(
            t.register_record(R::c_struct(None, members)),
            Err(LayoutError::FlexibleArrayNotLastMember)
        );
    }
    assert_eq!(
        t.register_record(R::c_union(None, vec![fam.clone()])),
        Err(LayoutError::FlexibleArrayInUnion)
    );
    let (_, incomplete) = t.declare_record(None, RecordKind::CStruct);
    let bad = t.intern_array(incomplete, None);
    assert!(
        t.register_record(R::c_struct(
            None,
            vec![M::field("n", T::I32), M::field("bad", bad)]
        ))
        .is_err()
    );
    let (valid, _) = t
        .register_record(R::c_struct(
            None,
            vec![M::bitfield(Some("n"), T::U32, 5), fam],
        ))
        .unwrap();
    assert_eq!(t.field_offset(valid, 0), Some(4));
}

#[test]
fn cxx_wide_bitfields_reserve_padding_and_zero_alignas_has_no_effect() {
    let mut t = T::default();
    assert_eq!(t.apply_iso_alignas(T::I32, 0).unwrap(), T::I32);
    let mut spec = R::cxx_class(
        None,
        vec![],
        vec![
            M::field("x", T::U8),
            M::bitfield(Some("pad"), T::U8, 20),
            M::field("y", T::U8),
        ],
    );
    spec.align = Some(AlignSpec::IsoAlignas(0));
    let (b, _) = t.register_record(spec).unwrap();
    assert!(!t.record_def(b).special_members.is_pod_for_layout);
    let l = t.record_layout(b).unwrap();
    assert_eq!(
        (
            l.bitfields[0].lsb_byte_offset,
            l.fields[1].byte_offset,
            l.total_size,
            l.align
        ),
        (2, 5, 6, 2)
    );
    assert_eq!(
        t.register_record(R::cxx_class(
            None,
            vec![virtual_base(b), virtual_base(b)],
            vec![]
        )),
        Err(LayoutError::DuplicateBaseRecord(b))
    );
}

#[test]
fn virtual_primary_can_precede_its_owner_in_graph_order() {
    // U, virtual Q, virtual B, G; both B and G use Q as their virtual primary.
    // B is allocated last but occurs first in graph order, so Q shares B, not G.
    let mut t = T::default();
    let mut dynamic = R::cxx_class(None, vec![], vec![]);
    dynamic.declares_virtual = true;
    let (q, _) = t.register_record(dynamic.clone()).unwrap();
    let (u, _) = t.register_record(dynamic).unwrap();
    let side = R::cxx_class(None, vec![virtual_base(q)], vec![M::field("x", T::I32)]);
    let (b, _) = t.register_record(side.clone()).unwrap();
    let (g, _) = t.register_record(side).unwrap();
    let (d, _) = t
        .register_record(R::cxx_class(
            None,
            vec![base(u), virtual_base(q), virtual_base(b), base(g)],
            vec![M::field("y", T::I32)],
        ))
        .unwrap();
    let l = t.record_layout(d).unwrap();
    assert_eq!(
        l.bases.iter().map(|b| b.byte_offset).collect::<Vec<_>>(),
        [0, 24, 24, 8]
    );
    assert_eq!(t.derived_to_base_offset(d, q), Some(24));
    assert_eq!(
        (
            l.fields[0].byte_offset,
            l.non_virtual_size,
            l.data_size,
            l.total_size
        ),
        (20, 24, 36, 40)
    );
}

#[test]
fn unions_propagate_flexible_array_constraints_and_empty_member_addresses() {
    let mut t = T::default();
    let tail = t.intern_array(T::I8, None);
    let (_, packet) = t
        .register_record(R::c_struct(
            None,
            vec![M::field("n", T::I32), M::field("data", tail)],
        ))
        .unwrap();
    let (_, union) = t
        .register_record(R::c_union(None, vec![M::field("packet", packet)]))
        .unwrap();
    for ty in [packet, union] {
        assert_eq!(
            t.try_intern_array(ty, Some(2)),
            Err(LayoutError::FlexibleArrayInAggregate(ty))
        );
        assert_eq!(
            t.register_record(R::c_struct(None, vec![M::field("x", ty)])),
            Err(LayoutError::FlexibleArrayInAggregate(ty))
        );
    }
    let (e, et) = t
        .register_record(R::cxx_class(None, vec![], vec![]))
        .unwrap();
    let mut u = R::c_union(None, vec![M::field("e", et), M::field("i", T::I32)]);
    u.kind = RecordKind::CxxUnion;
    let (_, ut) = t.register_record(u).unwrap();
    let (d, _) = t
        .register_record(R::cxx_class(None, vec![base(e)], vec![M::field("u", ut)]))
        .unwrap();
    assert_eq!(t.field_offset(d, 0), Some(4));
}

#[test]
fn transparent_union_requires_equal_sized_members_not_equal_alignment() {
    let mut t = T::default();
    for mut spec in [
        R::c_union(None, vec![]),
        R::c_struct(None, vec![M::field("x", T::I32)]),
        R::cxx_class(None, vec![], vec![M::field("x", T::I32)]),
    ] {
        spec.is_transparent_union = true;
        assert_eq!(
            t.register_record(spec),
            Err(LayoutError::TransparentUnionRequiresNonEmptyUnion)
        );
    }
    let mut spec = R::c_union(
        None,
        vec![
            M::field("x", T::I64),
            M::field("y", T::I64),
            M::field("z", T::F32),
        ],
    );
    let (_, ordinary) = t.register_record(spec.clone()).unwrap();
    assert!(t.transparent_union_layout(ordinary).is_none());
    spec.is_transparent_union = true;
    let (rid, u) = t.declare_record(None, RecordKind::CUnion);
    assert_eq!(
        t.complete_record(rid, spec.clone()),
        Err(LayoutError::TransparentUnionSizeMismatch {
            member_index: 2,
            expected: 8,
            actual: 4,
        })
    );
    assert!(!t.record_def(rid).is_complete());
    assert!(t.transparent_union_layout(u).is_none());
    let low = t.apply_gnu_typedef_align(T::I64, 1).unwrap();
    spec.members = vec![M::field("low", low), M::field("normal", T::F64)];
    t.complete_record(rid, spec).unwrap();
    let layout = t.transparent_union_layout(u).unwrap();
    assert_eq!(layout.member_type(0), Some(low));
    assert_eq!(layout.member_type(1), Some(T::F64));
    assert_eq!((layout.align, layout.total_size), (8, 8));
}
