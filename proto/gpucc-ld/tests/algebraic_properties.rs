//! Algebraic property tests for `SymResolution` (Bounded Join-Semilattice)
//! and `AffineAlign` (Power-of-Two Affine Alignment Monoid).

use gpucc_algebra::{AffineAlign, cpu_exclusive_scan};
use gpucc_ld::elf::{align_up, hash128_bytes, normalize_pow2_align};
use gpucc_ld::{
    segmented_reduce_candidates, DefInfo, SymCandidate,
    SymResolution,
};

fn sample_def(obj_id: u32, orig_shndx: u32, sec_id: Option<u32>, value: u64, size: u64) -> DefInfo {
    DefInfo {
        obj_id,
        orig_shndx,
        sec_id,
        value,
        size,
        st_type: 2,
        st_other: 0,
    }
}

fn representative_resolutions() -> Vec<SymResolution> {
    let d0 = sample_def(0, 1, Some(0), 0x0, 16);
    let d1 = sample_def(1, 1, Some(3), 0x20, 32);
    let d2 = sample_def(2, 4, Some(7), 0x40, 64);
    let d3 = sample_def(5, 2, None, 0x1000, 0);

    vec![
        SymResolution::Bottom,
        SymResolution::WeakUndefined { ref_obj: 0 },
        SymResolution::WeakUndefined { ref_obj: 4 },
        SymResolution::Undefined { ref_obj: 0 },
        SymResolution::Undefined { ref_obj: 2 },
        SymResolution::Undefined { ref_obj: 7 },
        SymResolution::LazyArchiveMember {
            archive_id: 0,
            member_id: 1,
            demanded_by: None,
        },
        SymResolution::LazyArchiveMember {
            archive_id: 0,
            member_id: 3,
            demanded_by: Some(2),
        },
        SymResolution::LazyArchiveMember {
            archive_id: 1,
            member_id: 0,
            demanded_by: None,
        },
        SymResolution::LazyArchiveMember {
            archive_id: 1,
            member_id: 2,
            demanded_by: Some(5),
        },
        SymResolution::WeakDef(d0),
        SymResolution::WeakDef(d1),
        SymResolution::WeakDef(d2),
        SymResolution::CommonDef {
            max_size: 4,
            max_align: 4,
            min_obj: 3,
        },
        SymResolution::CommonDef {
            max_size: 16,
            max_align: 8,
            min_obj: 1,
        },
        SymResolution::CommonDef {
            max_size: 8,
            max_align: 32,
            min_obj: 6,
        },
        SymResolution::StrongDef(d0),
        SymResolution::StrongDef(d1),
        SymResolution::StrongDef(d2),
        SymResolution::StrongDef(d3),
        SymResolution::duplicate(d0, d2),
        SymResolution::duplicate(d1, d3),
        SymResolution::duplicate(d2, d3),
    ]
}

#[test]
fn test_sym_resolution_semilattice_laws_exhaustive() {
    let elems = representative_resolutions();
    assert_eq!(elems.len(), 23);

    // 1. Identity & Idempotency
    for &a in &elems {
        assert_eq!(
            SymResolution::Bottom.join(&a),
            a,
            "left identity failed for {a:?}"
        );
        assert_eq!(
            a.join(&SymResolution::Bottom),
            a,
            "right identity failed for {a:?}"
        );
        assert_eq!(a.join(&a), a, "idempotency failed for {a:?}");
    }

    // 2. Commutativity across all 23 * 23 = 529 pairs
    for &a in &elems {
        for &b in &elems {
            assert_eq!(
                a.join(&b),
                b.join(&a),
                "commutativity failed for a={a:?}, b={b:?}"
            );
        }
    }

    // 3. Associativity across all 23^3 = 12,167 triples
    for &a in &elems {
        for &b in &elems {
            let ab = a.join(&b);
            for &c in &elems {
                let lhs = ab.join(&c);
                let rhs = a.join(&b.join(&c));
                assert_eq!(
                    lhs, rhs,
                    "associativity failed for a={a:?}, b={b:?}, c={c:?}"
                );
            }
        }
    }
}

#[test]
fn test_segmented_reduction_permutation_invariance() {
    let names = ["_start", "alpha", "beta_common", "gamma_weak", "delta_lazy", "dup_sym"];
    let d0 = sample_def(0, 1, Some(0), 0, 8);
    let d1 = sample_def(1, 1, Some(1), 16, 8);
    let d2 = sample_def(2, 1, Some(2), 32, 8);

    let raw_pairs: Vec<(&str, SymResolution)> = vec![
        ("_start", SymResolution::Undefined { ref_obj: 0 }),
        ("_start", SymResolution::StrongDef(d0)),
        ("alpha", SymResolution::WeakDef(d2)),
        ("alpha", SymResolution::StrongDef(d1)),
        ("alpha", SymResolution::Undefined { ref_obj: 0 }),
        (
            "beta_common",
            SymResolution::CommonDef {
                max_size: 8,
                max_align: 4,
                min_obj: 2,
            },
        ),
        (
            "beta_common",
            SymResolution::CommonDef {
                max_size: 32,
                max_align: 16,
                min_obj: 5,
            },
        ),
        ("beta_common", SymResolution::WeakDef(d0)),
        ("gamma_weak", SymResolution::WeakDef(d2)),
        ("gamma_weak", SymResolution::WeakDef(d1)),
        ("gamma_weak", SymResolution::WeakUndefined { ref_obj: 0 }),
        ("delta_lazy", SymResolution::Undefined { ref_obj: 3 }),
        (
            "delta_lazy",
            SymResolution::LazyArchiveMember {
                archive_id: 1,
                member_id: 4,
                demanded_by: None,
            },
        ),
        (
            "delta_lazy",
            SymResolution::LazyArchiveMember {
                archive_id: 0,
                member_id: 2,
                demanded_by: None,
            },
        ),
        ("dup_sym", SymResolution::StrongDef(d2)),
        ("dup_sym", SymResolution::StrongDef(d0)),
        ("dup_sym", SymResolution::StrongDef(d1)),
    ];

    let build_candidates = |order: &[usize]| -> Vec<SymCandidate<'_>> {
        order
            .iter()
            .map(|&idx| {
                let (nm, cand) = raw_pairs[idx];
                SymCandidate {
                    name_hash_128: hash128_bytes(nm.as_bytes()),
                    name: nm,
                    candidate: cand,
                }
            })
            .collect()
    };

    let base_order: Vec<usize> = (0..raw_pairs.len()).collect();
    let baseline = segmented_reduce_candidates(build_candidates(&base_order));
    assert_eq!(baseline.len(), names.len());

    // Deterministic Xorshift64 Fisher-Yates shuffles
    let mut seed = 0x1234_5678_9abc_def0u64;
    for _trial in 0..32 {
        let mut perm = base_order.clone();
        for i in (1..perm.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let j = (seed as usize) % (i + 1);
            perm.swap(i, j);
        }
        let reduced = segmented_reduce_candidates(build_candidates(&perm));
        assert_eq!(baseline.len(), reduced.len());
        for (a, b) in baseline.iter().zip(reduced.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.resolution, b.resolution);
        }
    }
}

#[test]
fn test_affine_align_monoid_laws_and_sequential_equivalence() {
    let raw_sections: &[(u32, u64)] = &[
        (1, 0),
        (1, 1),
        (1, 7),
        (2, 3),
        (4, 4),
        (4, 5),
        (8, 0),
        (8, 12),
        (16, 3),
        (16, 32),
        (32, 17),
        (64, 9),
        (256, 100),
        (4096, 200),
    ];

    let mut elems: Vec<AffineAlign> = vec![AffineAlign::IDENTITY];
    for &(al, sz) in raw_sections {
        elems.push(AffineAlign::field_u64(al, sz));
    }
    // Also include non-zero-bias composite elements!
    elems.push(
        AffineAlign::field_u64(4, 4).combine_const(AffineAlign::field_u64(8, 0)),
    );
    elems.push(
        AffineAlign::field_u64(2, 1).combine_const(AffineAlign::field_u64(16, 5)),
    );
    elems.push(
        AffineAlign::field_u64(8, 3).combine_const(AffineAlign::field_u64(64, 11)),
    );

    // 1. Identity & Associativity across all triples
    let id = AffineAlign::IDENTITY;
    for &a in &elems {
        assert_eq!(id.combine_const(a), a);
        assert_eq!(a.combine_const(id), a);
        for &b in &elems {
            let ab = a.combine_const(b);
            for &c in &elems {
                assert_eq!(
                    ab.combine_const(c),
                    a.combine_const(b.combine_const(c)),
                    "AffineAlign associativity failed for {a:?}, {b:?}, {c:?}"
                );
            }
        }
    }

    // 2. Exact equivalence between `cpu_exclusive_scan` and sequential `align_up` layout
    let affines: Vec<AffineAlign> = raw_sections
        .iter()
        .map(|&(al, sz)| AffineAlign::field_u64(al, sz))
        .collect();
    let (prefixes, total) = cpu_exclusive_scan(&affines);

    for base in [
        0u64, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 63, 0x400000, 0x400078, 0x400fff,
    ] {
        let mut seq_cursor = base;
        for (i, &(al, sz)) in raw_sections.iter().enumerate() {
            let scan_prev_end = prefixes[i].apply_u64(base);
            assert_eq!(
                scan_prev_end, seq_cursor,
                "prefix {i} mismatch at base {base:#x}"
            );
            let sec_start = align_up(scan_prev_end, al.into());
            let seq_start = align_up(seq_cursor, al.into());
            assert_eq!(sec_start, seq_start);
            seq_cursor = seq_start + sz;
        }
        assert_eq!(total.apply_u64(base), seq_cursor);
    }
}

#[test]
fn test_affine_align_uses_normalized_elf_alignment_and_full_width_sizes() {
    for raw_align in [0u64, 1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 1 << 31] {
        let align = normalize_pow2_align(raw_align) as u32;
        for bias in [0, 1, 3, 4, 7, 8, 15, 16, 33, 100] {
            for size in [0, 1, 5, 19, 1u64 << 33] {
                let m = AffineAlign::field_u64(1, bias)
                    .combine_const(AffineAlign::field_u64(align, size));
                assert!(m.is_valid());
                assert_eq!(AffineAlign::IDENTITY.combine_const(m), m);
                assert_eq!(m.combine_const(AffineAlign::IDENTITY), m);
                for x in [0u64, 1, 2, 3, 7, 16, 0x400003, 1 << 35] {
                    assert_eq!(m.apply_u64(x), align_up(x + bias, align.into()) + size);
                }
            }
        }
    }
}
