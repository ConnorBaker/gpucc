#![forbid(unsafe_code)]
//! Execute the actual lowered integer/ordinary memory operations. The oracle
//! addresses individual bits and deliberately knows nothing about the pass's
//! choice of word widths, fragments, temporaries or masks.

use gpucc_cir::*;
use gpucc_cir::{CirExprKind as E, CirTypeTable as T, RecordMemberSpec as M};

const S: Span = Span::new(7, 8, 9);

fn value(t: &T, ty: CirTypeId, raw: u128) -> u128 {
    let ty = t.unqualified(ty);
    let bits = (t.size_of(ty) * 8) as u32;
    match *t.get(ty) {
        CirType::Int { signed: true, .. } => {
            ((raw << (128 - bits)) as i128 >> (128 - bits)) as u128
        }
        CirType::Int { signed: false, .. } => raw & (u128::MAX >> (128 - bits)),
        CirType::Bool => u128::from(raw != 0),
        CirType::Ptr { .. } => raw,
        CirType::Enum(id) => value(t, t.enum_def(id).underlying_ty, raw),
        _ => panic!("unexpected result type {ty:?}"),
    }
}

struct Memory<'a> {
    bytes: &'a mut [u8],
    vars: Vec<u128>,
    calls: Vec<CirTypeId>,
    rhs: u128,
    reads: Vec<(usize, usize)>,
    writes: Vec<(usize, usize)>,
}

impl<'a> Memory<'a> {
    fn new(bytes: &'a mut [u8], a: &CirArena, rhs: u128) -> Self {
        Self {
            bytes,
            vars: vec![0; a.vars.len()],
            calls: vec![],
            rhs,
            reads: vec![],
            writes: vec![],
        }
    }

    fn location(&mut self, a: &CirArena, t: &T, id: ExprId) -> (usize, usize) {
        let e = a.expr(id);
        let size = t.size_of(e.ty) as usize;
        let offset = match e.kind {
            E::Subscript { base, index } => {
                self.eval(a, t, base) as usize + self.eval(a, t, index) as usize * size
            }
            E::Unary {
                op: UnaryOp::Deref,
                operand,
            } => self.eval(a, t, operand) as usize,
            _ => panic!("not ordinary storage: {e:?}"),
        };
        assert_eq!(offset % size, 0);
        assert!(
            offset + size <= self.bytes.len(),
            "out-of-bounds storage access"
        );
        (offset, size)
    }

    fn eval(&mut self, a: &CirArena, t: &T, id: ExprId) -> u128 {
        let e = a.expr(id);
        let raw = match e.kind {
            E::IntLit(v) => v,
            E::BoolLit(b) => b.into(),
            E::Call { .. } => {
                self.calls.push(e.ty);
                if t.is_pointer(e.ty) { 0 } else { self.rhs }
            }
            E::Unary {
                op: UnaryOp::AddrOf,
                operand,
            } => {
                assert!(matches!(a.expr(operand).kind, E::VarRef(_)));
                0
            }
            E::Cast {
                kind: CastKind::LValueToRValue,
                src,
                ..
            } => match a.expr(src).kind {
                E::VarRef(v) => self.vars[v.0 as usize],
                _ => {
                    let (at, n) = self.location(a, t, src);
                    self.reads.push((at, n));
                    let mut le = [0; 16];
                    le[..n].copy_from_slice(&self.bytes[at..at + n]);
                    u128::from_le_bytes(le)
                }
            },
            E::Cast { src, .. } => self.eval(a, t, src),
            E::LetTmp {
                tmp_var,
                init,
                body,
            } => {
                let v = self.eval(a, t, init);
                self.vars[tmp_var.0 as usize] = v;
                self.eval(a, t, body)
            }
            E::Binary { op, lhs, rhs } => {
                let x = self.eval(a, t, lhs);
                let y = self.eval(a, t, rhs);
                if matches!(op, BinOp::Shr | BinOp::Shl) {
                    assert!(y < u128::from(t.size_of(a.expr(lhs).ty)) * 8);
                }
                match op {
                    BinOp::Shl => {
                        assert!(matches!(t.get(e.ty), CirType::Int { signed: false, .. }));
                        x << y
                    }
                    BinOp::Shr if matches!(t.get(e.ty), CirType::Int { signed: true, .. }) => {
                        ((x as i128) >> y) as u128
                    }
                    BinOp::Shr => x >> y,
                    BinOp::BitAnd => x & y,
                    BinOp::BitOr => x | y,
                    BinOp::Add => x.wrapping_add(y),
                    BinOp::Comma => y,
                    _ => panic!("unexpected binary {op:?}"),
                }
            }
            E::Assign {
                op: AssignOp::Assign,
                lhs,
                rhs,
            } => {
                let v = self.eval(a, t, rhs);
                let (at, n) = self.location(a, t, lhs);
                self.writes.push((at, n));
                self.bytes[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
                v
            }
            _ => panic!("unexpected node {e:?}"),
        };
        value(t, e.ty, raw)
    }
}

fn call(a: &mut CirArena, t: &mut T, ret_ty: CirTypeId) -> ExprId {
    let (_, f) = t.intern_func(FuncSig {
        ret_ty,
        params: vec![],
        is_variadic: false,
    });
    let var = a.fresh_temp_var("function", t.intern_ptr(f), S);
    let callee = a.push_untyped_expr(E::VarRef(var), S);
    a.push_untyped_expr(
        E::Call {
            callee,
            args: ExprSlice::EMPTY,
        },
        S,
    )
}

fn lower(a: &mut CirArena, t: &mut T, id: ExprId) -> ExprId {
    let ty = TypeChecker::new(t, false).synth(a, id).unwrap();
    let out = DesugarCompoundOpPass::new(t).run_expr(a, id);
    let out = DesugarBitfieldPass::new(t).run_expr(a, out);
    let out = ConstFoldPass::new(t).fold_expr(a, out);
    assert_eq!(a.expr(out).ty, t.unqualified(ty));
    assert_eq!(a.expr(out).value_cat, ValueCat::PRValue);
    assert_eq!(
        TypeChecker::new(t, false).synth(a, out).unwrap(),
        t.unqualified(ty)
    );
    out
}

fn access(
    a: &mut CirArena,
    base: ExprId,
    record: RecordId,
    bitfield_idx: u32,
    is_arrow: bool,
) -> ExprId {
    a.push_untyped_expr(
        E::BitfieldAccess {
            base,
            record,
            bitfield_idx,
            is_arrow,
        },
        S,
    )
}

#[test]
fn gcc16_assignment_results_compound_post_and_neighbor_bits() {
    // gcc 16.2.0 -std=c11 -O2: struct { unsigned a:3; signed b:3;
    // signed c:1; signed long long d:64; unsigned long long e:64; } s={0};
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let (record, ty) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![
                M::bitfield(Some("a"), T::U32, 3),
                M::bitfield(Some("b"), T::I32, 3),
                M::bitfield(Some("c"), T::I32, 1),
                M::bitfield(Some("d"), T::I64, 64),
                M::bitfield(Some("e"), T::U64, 64),
            ],
        ))
        .unwrap();
    let mut a = CirArena::new();
    let var = a.fresh_temp_var("s", ty, S);
    let base = a.push_untyped_expr(E::VarRef(var), S);
    let mut bytes = [0; 24];
    for (index, op, input, arg_ty, expected) in [
        (0, AssignOp::Assign, 255, T::I32, 7),
        (1, AssignOp::Assign, 255, T::I32, -1),
        (2, AssignOp::Assign, 1, T::I32, -1),
        (2, AssignOp::Assign, 255, T::I32, -1),
        (
            3,
            AssignOp::Assign,
            i128::from(i64::MIN),
            T::I64,
            i128::from(i64::MIN),
        ),
        (
            4,
            AssignOp::Assign,
            i128::from(u64::MAX),
            T::U64,
            i128::from(u64::MAX),
        ),
        (0, AssignOp::AddAssign, 2, T::I32, 1),
        (1, AssignOp::AddAssign, 6, T::I32, -3),
    ] {
        let lhs = access(&mut a, base, record, index, false);
        let rhs = a.int_lit(input, arg_ty, S);
        let id = a.push_untyped_expr(E::Assign { op, lhs, rhs }, S);
        let root = lower(&mut a, &mut t, id);
        let mem = &mut Memory::new(&mut bytes, &a, 0);
        assert_eq!(mem.eval(&a, &t, root) as i128, expected);
        assert_eq!(
            mem.writes,
            if index < 3 {
                vec![(0, 4)]
            } else {
                vec![((index as usize - 2) * 8, 8)]
            }
        );
        let read = access(&mut a, base, record, index, false);
        let root = lower(&mut a, &mut t, read);
        assert_eq!(
            Memory::new(&mut bytes, &a, 0).eval(&a, &t, root) as i128,
            expected
        );
        if index == 4 {
            assert_eq!(bytes[0], 0x7f);
            assert_eq!(bytes[1..15], [0; 14]);
            assert_eq!(bytes[15], 0x80);
            assert_eq!(bytes[16..], [0xff; 8]);
        }
    }
    let operand = access(&mut a, base, record, 2, false);
    let post = a.push_untyped_expr(
        E::Unary {
            op: UnaryOp::PostInc,
            operand,
        },
        S,
    );
    let post = lower(&mut a, &mut t, post);
    assert_eq!(
        Memory::new(&mut bytes, &a, 0).eval(&a, &t, post) as i128,
        -1
    );
    assert_eq!(bytes[0], 1 | (5 << 3));
}

#[test]
fn packed_straddles_exact_bytes_and_evaluates_each_call_once() {
    // gcc 16.2.0: memset(...,0xa5,...), then assign to the middle field.
    for (prefix, width, ty, old, input, expected) in [
        (5, 14, T::I32, -4819, -1234, vec![0xc5, 0x65, 0xa7]),
        (
            7,
            64,
            T::I64,
            5425512962855750475,
            i128::from(i64::MIN),
            vec![0x25, 0, 0, 0, 0, 0, 0, 0, 0xc0],
        ),
    ] {
        let mut t = T::new(TargetLayoutConfig::aapcs64());
        let mut spec = RecordSpec::c_struct(
            None,
            vec![
                M::bitfield(Some("a"), T::U32, prefix),
                M::bitfield(Some("b"), ty, width),
                M::bitfield(Some("c"), T::U32, 8 - ((width + prefix) % 8)),
            ],
        );
        spec.packed = true;
        let (record, obj) = t.register_record(spec).unwrap();
        let obj = t.intern_qualified(obj, TypeQuals::VOLATILE);
        let ptr = t.intern_ptr_ext(obj, AddrSpace::Shared, TypeQuals::NONE);
        let mut a = CirArena::new();
        for op in [None, Some(AssignOp::Assign), Some(AssignOp::AddAssign)] {
            let mut bytes = vec![0xa5; t.size_of(obj) as usize];
            let base = call(&mut a, &mut t, ptr);
            let lhs = access(&mut a, base, record, 1, true);
            let id = match op {
                Some(op) => {
                    let rhs = call(&mut a, &mut t, ty);
                    a.push_untyped_expr(E::Assign { op, lhs, rhs }, S)
                }
                None => lhs,
            };
            let root = lower(&mut a, &mut t, id);
            assert!(expr_has_side_effects(&a, &t, root));
            let mut mem = Memory::new(&mut bytes, &a, input as u128);
            let out = mem.eval(&a, &t, root) as i128;
            assert_eq!(
                mem.calls,
                if op.is_some() {
                    vec![ptr, ty]
                } else {
                    vec![ptr]
                }
            );
            match op {
                None => {
                    assert_eq!(out, old);
                    assert!(mem.writes.is_empty());
                    assert_eq!(mem.reads.len(), expected.len());
                }
                Some(AssignOp::Assign) => {
                    assert_eq!(out, input);
                    assert_eq!(*mem.bytes, expected);
                    assert_eq!(mem.reads, [(0, 1), (expected.len() - 1, 1)]);
                }
                _ => assert_eq!(out, old + input),
            }
            if op.is_some() {
                assert_eq!(
                    mem.writes,
                    (0..expected.len()).map(|i| (i, 1)).collect::<Vec<_>>()
                );
            }
            for e in &a.exprs {
                if let E::Subscript { base, .. } = e.kind {
                    assert!(t.top_quals(e.ty).is_volatile());
                    assert!(matches!(
                        t.get(a.expr(base).ty),
                        CirType::Ptr {
                            addr_space: AddrSpace::Shared,
                            ..
                        }
                    ));
                }
            }
        }
    }
}

#[test]
fn bit_by_bit_reference_across_offsets_signs_and_storage_widths() {
    for (ty, width) in [
        (T::BOOL, 1),
        (T::I8, 1),
        (T::U8, 7),
        (T::I8, 8),
        (T::I16, 9),
        (T::U16, 16),
        (T::I32, 17),
        (T::U32, 31),
        (T::I32, 32),
        (T::U64, 33),
        (T::I64, 63),
        (T::U64, 64),
        (T::I128, 95),
        (T::U128, 127),
        (T::I128, 128),
    ] {
        for offset in 0..8 {
            let mut t = T::default();
            let mut fields = vec![M::field("head", T::U8)];
            if offset != 0 {
                fields.push(M::bitfield(None, T::U8, offset));
            }
            fields.push(M::bitfield(Some("field"), ty, width));
            let mut spec = RecordSpec::c_struct(None, fields);
            spec.packed = true;
            let (record, obj) = t.register_record(spec).unwrap();
            let mut a = CirArena::new();
            let var = a.fresh_temp_var("s", obj, S);
            let base = a.push_untyped_expr(E::VarRef(var), S);
            for input in [0, 2, u128::MAX, 0x1234_5678_90ab_cdef_0123_4567_89ab_cdef] {
                let mut bytes = vec![0x5a; t.size_of(obj) as usize];
                let mut expected = bytes.clone();
                let n = if ty == T::BOOL {
                    u128::from(input != 0)
                } else {
                    input
                };
                for i in 0..width {
                    let at = 8 + usize::from(offset + i);
                    let mask = 1u8 << (at % 8);
                    expected[at / 8] &= !mask;
                    if (n >> i) & 1 != 0 {
                        expected[at / 8] |= mask;
                    }
                }
                let result = if matches!(t.get(ty), CirType::Int { signed: true, .. }) {
                    ((n << (128 - width)) as i128 >> (128 - width)) as u128
                } else {
                    n & (u128::MAX >> (128 - width))
                };
                let lhs = access(&mut a, base, record, u32::from(offset != 0), false);
                let rhs = a.uint_lit(input, T::U128, S);
                let write = a.push_untyped_expr(
                    E::Assign {
                        op: AssignOp::Assign,
                        lhs,
                        rhs,
                    },
                    S,
                );
                let write = lower(&mut a, &mut t, write);
                let read = lower(&mut a, &mut t, lhs);
                for root in [write, read] {
                    let mut mem = Memory::new(&mut bytes, &a, 0);
                    assert_eq!(mem.eval(&a, &t, root), result, "{ty:?}:{width} at {offset}");
                    assert_eq!(bytes, expected, "{ty:?}:{width} at {offset}");
                }
            }
        }
    }
}

#[test]
fn underaligned_normal_unit_uses_only_live_bytes_and_unevaluated_reads_stay_untouched() {
    let mut t = T::default();
    let ty = t.apply_gnu_typedef_align(T::U32, 1).unwrap();
    let (record, obj) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![M::field("head", T::U8), M::bitfield(Some("bf"), ty, 9)],
        ))
        .unwrap();
    let mut a = CirArena::new();
    let var = a.fresh_temp_var("s", obj, S);
    let base = a.push_untyped_expr(E::VarRef(var), S);
    let lhs = access(&mut a, base, record, 0, false);
    let rhs = a.int_lit(0x55, T::I32, S);
    let write = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::Assign,
            lhs,
            rhs,
        },
        S,
    );
    let root = lower(&mut a, &mut t, write);
    let mut bytes = [0xff; 3];
    assert_eq!(t.size_of(obj), bytes.len() as u64);
    let mut mem = Memory::new(&mut bytes, &a, 0);
    assert_eq!(mem.eval(&a, &t, root), 0x55);
    assert_eq!(mem.writes, [(1, 1), (2, 1)]);
    assert_eq!(mem.reads, [(2, 1)]);
    assert_eq!(bytes, [0xff, 0x55, 0xfe]);
    let query = a.push_untyped_expr(E::SizeOfExpr(write), S);
    let before = a.clone();
    assert_eq!(
        DesugarBitfieldPass::new(&mut t).run_expr(&mut a, query),
        query
    );
    assert_eq!(a, before);
}

#[test]
fn signed_middle_store_masks_before_shifting_into_a_64_bit_unit() {
    let mut t = T::default();
    let (record, obj) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![
                M::bitfield(Some("a"), T::U64, 3),
                M::bitfield(Some("b"), T::I64, 5),
                M::bitfield(Some("c"), T::U64, 56),
            ],
        ))
        .unwrap();
    assert_eq!(t.size_of(obj), 8);
    let mut a = CirArena::new();
    let var = a.fresh_temp_var("s", obj, S);
    let base = a.push_untyped_expr(E::VarRef(var), S);
    let lhs = access(&mut a, base, record, 1, false);
    let rhs = a.int_lit(-7, T::I32, S);
    let store = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::Assign,
            lhs,
            rhs,
        },
        S,
    );
    let store = lower(&mut a, &mut t, store);
    let reads = [0, 1, 2].map(|index| {
        let f = access(&mut a, base, record, index, false);
        lower(&mut a, &mut t, f)
    });
    for fill in [0, 0xa5, 0xff] {
        let mut bytes = [fill; 8];
        let original = u64::from_le_bytes(bytes);
        let mut mem = Memory::new(&mut bytes, &a, 0);
        assert_eq!(mem.eval(&a, &t, store) as i128, -7);
        assert_eq!(mem.writes, [(0, 8)]);
        assert_eq!(
            reads.map(|e| mem.eval(&a, &t, e) as i128),
            [i128::from(original & 7), -7, i128::from(original >> 8)]
        );
        assert_eq!(bytes[0], (fill & 7) | (25 << 3));
        assert_eq!(bytes[1..], [fill; 7]);
    }
}

#[test]
fn zero_width_separator_and_ordinary_field_are_distinct_memory_locations() {
    // C11 3.14: masking back the old neighbors is insufficient. A wider
    // read-modify-write could lose concurrent changes to another location.
    for (separated, ordinary) in [(true, false), (false, true), (true, true)] {
        let mut t = T::default();
        let mut members = vec![M::bitfield(Some("a"), T::U64, 32)];
        if separated {
            // Deliberately no padding gap: the zero-width separator still matters.
            members.push(M::bitfield(None, T::I32, 0));
        }
        members.push(M::bitfield(Some("b"), T::I64, 5));
        if ordinary {
            members.push(M::field("c", T::U8));
        }
        let (record, obj) = t
            .register_record(RecordSpec::c_struct(None, members))
            .unwrap();
        let l = t.record_layout(record).unwrap();
        assert_eq!((l.bitfields.len(), l.bitfields[1].lsb_byte_offset), (2, 4));
        assert_eq!(
            l.fields.first().map(|f| f.byte_offset),
            ordinary.then_some(5)
        );
        let mut a = CirArena::new();
        let var = a.fresh_temp_var("s", obj, S);
        let base = a.push_untyped_expr(E::VarRef(var), S);
        for (index, input) in [(0, 0x1234), (1, -7)] {
            let lhs = access(&mut a, base, record, index, false);
            let rhs = a.int_lit(input, T::I32, S);
            let write = a.push_untyped_expr(
                E::Assign {
                    op: AssignOp::Assign,
                    lhs,
                    rhs,
                },
                S,
            );
            let write = lower(&mut a, &mut t, write);
            let read = lower(&mut a, &mut t, lhs);
            let mut bytes = [0xa5; 8];
            let mut mem = Memory::new(&mut bytes, &a, 0);
            for e in [write, read] {
                assert_eq!(mem.eval(&a, &t, e) as i128, input);
            }
            let live = if !separated {
                0..5
            } else if index == 0 {
                0..4
            } else if ordinary {
                4..5
            } else {
                4..8
            };
            for &(at, n) in mem.reads.iter().chain(&mem.writes) {
                assert!(
                    at >= live.start && at + n <= live.end,
                    "{at}+{n} crosses {live:?}"
                );
            }
        }
    }
}

#[test]
fn owned_compound_then_bitfield_evaluates_pointer_to_pointer_once_at_bytes_7_to_9() {
    // gcc 16.2.0 -std=c23 -O2: (*next_ptr())->b += 3, after memset(...,0xa5,...).
    let mut t = T::new(TargetLayoutConfig::aapcs64());
    let head = t.intern_array(T::U8, Some(7));
    let mut spec = RecordSpec::c_struct(
        None,
        vec![
            M::field("head", head),
            M::bitfield(Some("a"), T::U32, 5),
            M::bitfield(Some("b"), T::I32, 14),
            M::bitfield(Some("c"), T::U32, 5),
            M::field("tail", T::U8),
        ],
    );
    spec.packed = true;
    let (record, obj) = t.register_record(spec).unwrap();
    assert_eq!(t.size_of(obj), 11);
    let ptr = t.intern_ptr(obj);
    let ptr_ptr = t.intern_ptr(ptr);
    let mut a = CirArena::new();
    let (sig, func_ty) = t.intern_func(FuncSig {
        ret_ty: ptr_ptr,
        params: vec![],
        is_variadic: false,
    });
    let name = a.intern_str("next_ptr");
    let next = a.push_decl(CirDecl::Function {
        name,
        sig,
        func_ty,
        params: vec![],
        body: None,
        exec_space: ExecSpace::Host,
        linkage: Linkage::External,
        span: S,
    });
    let callee = a.push_untyped_expr(E::GlobalRef(next), S);
    let operand = a.push_untyped_expr(
        E::Call {
            callee,
            args: ExprSlice::EMPTY,
        },
        S,
    );
    let base = a.push_untyped_expr(
        E::Unary {
            op: UnaryOp::Deref,
            operand,
        },
        S,
    );
    let lhs = access(&mut a, base, record, 1, true);
    let rhs = a.int_lit(3, T::I32, S);
    let update = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::AddAssign,
            lhs,
            rhs,
        },
        S,
    );
    let (sig, func_ty) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![],
        is_variadic: false,
    });
    let name = a.intern_str("update");
    let body = a.push_stmt(CirStmtKind::Return(Some(update)), S);
    let f = a.push_decl(CirDecl::Function {
        name,
        sig,
        func_ty,
        params: vec![],
        body: Some(body),
        exec_space: ExecSpace::Host,
        linkage: Linkage::Internal,
        span: S,
    });
    TypeChecker::new(&mut t, false)
        .check_module(&mut a)
        .unwrap();
    let mut p = NanopassPipeline::new();
    p.add_pass(OwnedDesugarCompoundOpPass)
        .add_pass(OwnedDesugarBitfieldPass);
    let (a, roots) = p
        .run_module_parallel(&t, &a, &[f], &gpucc_algebra::SequentialBackend)
        .unwrap();
    let CirDecl::Function {
        body: Some(body), ..
    } = *a.decl(roots[0])
    else {
        panic!()
    };
    let CirStmtKind::Return(Some(root)) = a.stmt(body).kind else {
        panic!()
    };
    // next_ptr() returns address zero; the pointer there points just past itself.
    let mut bytes = [0xa5; 8 + 11];
    bytes[..8].copy_from_slice(&8u64.to_le_bytes());
    let mut mem = Memory::new(&mut bytes, &a, 0);
    assert_eq!(mem.eval(&a, &t, root) as i128, -4816);
    assert_eq!(mem.calls, [ptr_ptr]);
    assert_eq!(mem.reads.iter().filter(|&&(at, _)| at == 0).count(), 1);
    assert_eq!(mem.writes, [(8 + 7, 1), (8 + 8, 1), (8 + 9, 1)]);
    assert_eq!(
        bytes[8..],
        [
            0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0x05, 0xa6, 0xa5, 0xa5
        ]
    );
}

#[test]
fn bitfield_queries_diagnose_direct_operands_without_emitting_runtime_code() {
    let mut t = T::default();
    let (record, obj) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![M::bitfield(Some("flag"), T::I32, 1)],
        ))
        .unwrap();
    let mut a = CirArena::new();
    let var = a.fresh_temp_var("s", obj, S);
    let base = a.push_untyped_expr(E::VarRef(var), S);
    let flag = access(&mut a, base, record, 0, false);
    let size = a.push_untyped_expr(E::SizeOfExpr(flag), S);
    let align = a.push_untyped_expr(E::AlignOfExpr(flag), S);
    let nested = a.push_untyped_expr(E::SizeOfExpr(size), S);
    let addr = a.push_untyped_expr(
        E::Unary {
            op: UnaryOp::AddrOf,
            operand: flag,
        },
        S,
    );
    let addr_size = a.push_untyped_expr(E::SizeOfExpr(addr), S);
    let const_obj = t.intern_qualified(obj, TypeQuals::CONST);
    let const_ptr = a.fresh_temp_var("p", t.intern_ptr(const_obj), S);
    let p = a.push_untyped_expr(E::VarRef(const_ptr), S);
    let const_flag = access(&mut a, p, record, 0, true);
    let update = a.push_untyped_expr(
        E::Unary {
            op: UnaryOp::PostInc,
            operand: const_flag,
        },
        S,
    );
    let bad_size = a.push_untyped_expr(E::SizeOfExpr(update), S);
    let mut tc = TypeChecker::new(&mut t, false);
    let before = a.clone();
    let error = TypeError::InvalidBitfieldQuery {
        expr: flag,
        span: S,
    };
    for query in [size, align, nested] {
        assert_eq!(tc.synth(&mut a, query), Err(error.clone()));
        assert_eq!(tc.synth_unevaluated(&a, query), Err(error.clone()));
    }
    assert_eq!(
        tc.synth(&mut a, addr_size),
        Err(TypeError::CannotTakeAddressOfBitfield {
            expr: flag,
            span: S
        })
    );
    // C23 typeof and GNU __typeof__ reject the designator itself. Its type
    // can still be synthesized as a subexpression (e.g. in typeof(+s.flag)).
    assert_eq!(tc.typeof_expr(&a, flag), Err(error));
    assert_eq!(
        tc.synth(&mut a, bad_size),
        Err(TypeError::AssignToConstLValue {
            expr: const_flag,
            span: S
        })
    );
    assert!(!tc.is_var_odr_used(const_ptr));
    assert_eq!(
        tc.synth_unevaluated(&a, flag),
        Ok((T::I32, ValueCat::LValue))
    );
    assert_eq!(a, before);
    let plus = a.push_untyped_expr(
        E::Unary {
            op: UnaryOp::Plus,
            operand: flag,
        },
        S,
    );
    let inc = a.push_untyped_expr(
        E::Unary {
            op: UnaryOp::PostInc,
            operand: flag,
        },
        S,
    );
    let size = a.push_untyped_expr(E::SizeOfExpr(inc), S);
    let align = a.push_untyped_expr(E::AlignOfExpr(plus), S);
    assert_eq!(tc.typeof_expr(&a, plus), Ok(T::I32));
    for query in [size, align] {
        assert_eq!(tc.synth(&mut a, query), Ok(T::U64));
    }
    assert!(!tc.is_var_odr_used(var));
    assert_eq!(tc.eval_mode(), EvalMode::PotentiallyEvaluated);
    let before = a.clone();
    // GNU C++ permits the direct type query, still with zero runtime emission.
    let const_int = t.intern_qualified(T::I32, TypeQuals::CONST);
    assert_eq!(
        TypeChecker::new(&mut t, true).typeof_expr(&a, const_flag),
        Ok(const_int)
    );
    for query in [size, align] {
        assert_eq!(
            DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, query),
            query
        );
        assert_eq!(
            DesugarBitfieldPass::new(&mut t).run_expr(&mut a, query),
            query
        );
    }
    assert_eq!(a, before);
}
