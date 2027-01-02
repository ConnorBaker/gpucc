//! GNU atomic operations. The size-specialized libatomic ABI is representable
//! as an ordinary impure builtin even on CIR implementations without atomic
//! nodes. Specialize those calls to the native MIR atomic ops before emission.
use super::*;
use gpucc_ir::mir::*;

impl<B: ComputeBackend> Parser<'_, B> {
    /// C11 6.5.16.2 and 6.5.2.4 require one seq_cst read-modify-write,
    /// not an atomic load followed by an independent atomic store.
    pub(super) fn atomic_update(
        &mut self,
        lhs: ExprId,
        op: Op,
        rhs: Option<ExprId>,
        post: bool,
        at: usize,
    ) -> Result<Option<ExprId>> {
        let ty = self.ty(lhs)?;
        if !self.t.top_quals(ty).is_atomic() {
            return Ok(None);
        }
        self.synth(lhs)?;
        if !self.a.expr(lhs).value_cat.is_glvalue()
            || self.t.top_quals(ty).is_const()
            || self.t.is_bool(ty)
        {
            return Err(self.err(at, "expected modifiable atomic integer or pointer"));
        }
        let op = match op {
            Op::Add => "add",
            Op::Sub => "sub",
            Op::BitAnd => "and",
            Op::BitOr => "or",
            Op::BitXor => "xor",
            _ => return Err(self.err(at, "unsupported atomic compound assignment")),
        };
        let name = if post {
            format!("__atomic_fetch_{op}")
        } else {
            format!("__atomic_{op}_fetch")
        };
        let mut value = rhs.unwrap_or_else(|| self.int(1, at));
        if let T::Ptr { pointee, .. } = self.kind(ty) {
            if !matches!(op, "add" | "sub") || !self.t.is_complete(pointee) {
                return Err(self.err(at, "invalid atomic pointer update"));
            }
            // C pointer increments scale; the GNU RMW primitive takes bytes.
            let stride = if let Some((v, level)) = self.vla_stride(lhs) {
                self.raw(E::VarRef(self.vla_sizes[&v][level]), at)
            } else {
                self.a
                    .uint_lit(self.t.size_of(pointee).into(), Types::U64, self.span(at))
            };
            value = self.bin(Op::Mul, value, stride, at);
        }
        let addr = self.raw(
            E::Unary {
                op: U::AddrOf,
                operand: lhs,
            },
            at,
        );
        let addr = self.synth(addr)?;
        let order = self.int(5, at);
        Ok(Some(self.atomic(&name, &[addr, value, order], at)?))
    }
    fn atomic_alignment(&self, ptr: ExprId) -> u32 {
        let expr = self.a.expr(ptr);
        if let E::Unary {
            op: U::AddrOf,
            operand,
        } = expr.kind
            && let Some(align) = self.object_alignment(operand)
        {
            return align;
        }
        self.pointee(expr.ty)
            .map_or(1, |elem| self.t.align_of(elem))
    }
    pub(super) fn atomic(&mut self, name: &str, args: &[ExprId], at: usize) -> Result<ExprId> {
        let sync = name.starts_with("__sync_");
        let op = name
            .trim_start_matches("__atomic_")
            .trim_start_matches("__sync_")
            .trim_end_matches("_n");
        if matches!(op, "synchronize" | "thread_fence" | "signal_fence") {
            let fence = self.custom("__sync_synchronize", &[], Types::VOID, at);
            if op == "synchronize" {
                return Ok(fence);
            }
            let &[order] = args else {
                return Err(self.err(at, "expected memory order"));
            };
            return Ok(self.bin(Op::Comma, order, fence, at));
        }
        if matches!(op, "is_lock_free" | "always_lock_free") {
            let &[size, ptr] = args else {
                return Err(self.err(at, "expected size and pointer"));
            };
            let n = CirConstEval::new(&self.t, &self.a)
                .eval_expr(size)
                .ok()
                .and_then(|n| n.as_i128());
            if op == "always_lock_free" && n.is_none() {
                return Err(self.err(at, "expected constant size"));
            }
            let null = matches!(
                CirConstEval::new(&self.t, &self.a).eval_expr(ptr),
                Ok(CirConstVal::NullPtr | CirConstVal::Int { raw: 0, .. })
            );
            let native = matches!(n, Some(bytes @ (1 | 2 | 4 | 8)) if null || self.atomic_alignment(ptr) >= bytes as u32);
            if op == "is_lock_free" && (!native || expr_has_side_effects(&self.a, &self.t, size)) {
                let size = self.check(size, Types::U64)?;
                return Ok(self.custom("__atomic_is_lock_free", &[size, ptr], Types::BOOL, at));
            }
            let yes = self.a.bool_lit(native, self.span(at));
            return Ok(
                if op == "is_lock_free" && expr_has_side_effects(&self.a, &self.t, ptr) {
                    self.bin(Op::Comma, ptr, yes, at)
                } else {
                    yes
                },
            );
        }
        let ptr = *args
            .first()
            .ok_or_else(|| self.err(at, "missing atomic pointer"))?;
        let pt = self.ty(ptr)?;
        let elem = self
            .pointee(pt)
            .ok_or_else(|| self.err(at, "atomic pointer expected"))?;
        // test_and_set and clear always access a single byte, regardless
        // of the supplied pointer's target type (which may even be void).
        let ty = if matches!(op, "test_and_set" | "clear") {
            Types::U8
        } else {
            self.t.unqualified(elem)
        };
        let size = self.t.size_of(ty);
        // Validate before indexing: __sync has optional trailing operands,
        // but there is no __sync_compare_exchange / __sync_load_n family.
        if sync
            && !matches!(
                op,
                "lock_release"
                    | "lock_test_and_set"
                    | "val_compare_and_swap"
                    | "bool_compare_and_swap"
            )
            && !op.starts_with("fetch_and_")
            && !op.ends_with("_and_fetch")
        {
            return Err(self.err(at, "unsupported __sync builtin"));
        }
        let min = match op {
            "lock_release" => 1,
            "load" if name.ends_with("_n") => 2,
            "clear" | "test_and_set" => 2,
            "compare_exchange" => 6,
            "val_compare_and_swap" | "bool_compare_and_swap" => 3,
            "exchange" if name == "__atomic_exchange" => 4,
            _ if sync => 2,
            _ => 3,
        };
        if args.len() < min || !sync && args.len() != min {
            return Err(self.err(at, "wrong number of atomic operands"));
        }
        let generic = !sync && !name.ends_with("_n");
        let integer = self.t.is_integer(ty) || self.t.is_pointer(ty);
        let naturally_aligned =
            matches!(size, 1 | 2 | 4 | 8) && self.atomic_alignment(ptr) >= size as u32;
        // Generic GNU operations transport object representations, including
        // padding and floating NaN payloads. Reinterpret the *pointers* only,
        // never convert the values or pass aggregates through a scalar ABI.
        let mut operands;
        let mut args = args;
        let mut ty = ty;
        if generic && matches!(op, "load" | "store" | "exchange" | "compare_exchange") {
            if !self.t.is_complete(ty) || size == 0 {
                return Err(self.err(at, "invalid atomic object"));
            }
            let ptrs = if matches!(op, "load" | "store") { 2 } else { 3 };
            for &arg in &args[1..ptrs] {
                let pt = self.ty(arg)?;
                if self.pointee(pt).is_none_or(|t| self.t.size_of(t) != size) {
                    return Err(self.err(at, "atomic operand size mismatch"));
                }
            }
            if !naturally_aligned {
                // The unspecialized libatomic ABI inserts size_t and removes
                // the weak flag. Do not issue misaligned native atomics.
                let mut values = vec![self.a.uint_lit(size.into(), Types::U64, self.span(at))];
                values.extend_from_slice(&args[..ptrs]);
                let cas = op == "compare_exchange";
                values.extend_from_slice(&args[ptrs + usize::from(cas)..]);
                let call = self.custom(
                    name,
                    &values,
                    if cas { Types::BOOL } else { Types::VOID },
                    at,
                );
                return Ok(if cas {
                    self.bin(Op::Comma, args[3], call, at)
                } else {
                    call
                });
            }
            ty = self.t.intern_int(size as u16 * 8, false);
            let bits_ptr = self.t.intern_ptr(ty);
            operands = args.to_vec();
            for arg in &mut operands[1..ptrs] {
                *arg = self.cast(*arg, bits_ptr, at)?;
            }
            args = &operands;
        } else if !integer || !naturally_aligned {
            return Err(self.err(at, "unsupported atomic object type or alignment"));
        }
        let seq = self.int(5, at);
        let order = if sync { seq } else { *args.last().unwrap() };
        let symbol = |op: &str| format!("__atomic_{op}_{size}");
        let mut values = vec![ptr];
        let (op, result) = match op {
            "load" => ("load", ty),
            "lock_release" | "clear" => {
                let z = self.int(0, at);
                values.push(self.check(z, ty)?);
                ("store", Types::VOID)
            }
            "test_and_set" => {
                let one = self.int(1, at);
                values.push(self.check(one, ty)?);
                ("exchange", ty)
            }
            "store" | "exchange" | "lock_test_and_set" => {
                let mut value = args[1];
                if generic {
                    value = self.raw(
                        E::Unary {
                            op: U::Deref,
                            operand: value,
                        },
                        at,
                    );
                }
                values.push(self.check(value, ty)?);
                if op == "store" {
                    ("store", Types::VOID)
                } else {
                    ("exchange", ty)
                }
            }
            "val_compare_and_swap" | "bool_compare_and_swap" | "compare_exchange" => {
                let mut desired = args[2];
                if generic {
                    desired = self.raw(
                        E::Unary {
                            op: U::Deref,
                            operand: desired,
                        },
                        at,
                    );
                }
                let desired = self.check(desired, ty)?;
                let expected = args[1];
                // The MIR CAS instruction returns the old value. Capture both
                // the expected value and its address exactly once and update
                // *expected only on failure, as required by __atomic.
                let mut addr_tmp = None;
                let init = if sync {
                    self.check(expected, ty)?
                } else {
                    let mut expected_ty = self.ty(expected)?;
                    if self
                        .pointee(expected_ty)
                        .is_none_or(|t| self.t.size_of(t) != size)
                    {
                        return Err(self.err(at, "atomic expected operand size mismatch"));
                    }
                    if let T::Array { elem, .. } = self.kind(expected_ty) {
                        expected_ty = self.t.intern_ptr(elem);
                    }
                    let p = self
                        .a
                        .fresh_temp_var("expected_addr", expected_ty, self.span(at));
                    let addr = self.raw(E::VarRef(p), at);
                    let pointed = self.raw(
                        E::Unary {
                            op: U::Deref,
                            operand: addr,
                        },
                        at,
                    );
                    addr_tmp = Some((p, pointed));
                    pointed
                };
                let tmp = self.a.fresh_temp_var("expected", ty, self.span(at));
                let read = self.raw(E::VarRef(tmp), at);
                let cas = self.custom(
                    &format!("__sync_val_compare_and_swap_{size}"),
                    &[ptr, read, desired],
                    ty,
                    at,
                );
                let body = if op == "val_compare_and_swap" {
                    cas
                } else {
                    let old = self.a.fresh_temp_var("old", ty, self.span(at));
                    let actual = self.raw(E::VarRef(old), at);
                    let eq = self.bin(Op::Eq, actual, read, at);
                    let cond = if let Some((_, lhs)) = addr_tmp {
                        let fail = self.raw(
                            E::Assign {
                                op: AssignOp::Assign,
                                lhs,
                                rhs: actual,
                            },
                            at,
                        );
                        let no = self.int(0, at);
                        let yes = self.int(1, at);
                        let else_expr = self.bin(Op::Comma, fail, no, at);
                        self.raw(
                            E::Select {
                                cond: eq,
                                then_expr: yes,
                                else_expr,
                            },
                            at,
                        )
                    } else {
                        eq
                    };
                    let body = self.cast(cond, Types::BOOL, at)?;
                    self.raw(
                        E::LetTmp {
                            tmp_var: old,
                            init: cas,
                            body,
                        },
                        at,
                    )
                };
                let result = self.raw(
                    E::LetTmp {
                        tmp_var: tmp,
                        init,
                        body,
                    },
                    at,
                );
                return Ok(if let Some((tmp_var, _)) = addr_tmp {
                    let init = self.check(expected, self.a.var(tmp_var).ty)?;
                    let mut result = self.raw(
                        E::LetTmp {
                            tmp_var,
                            init,
                            body: result,
                        },
                        at,
                    );
                    // A strong seq_cst CAS implements weak and weaker orders,
                    // but all three trailing expressions must still run once.
                    for &extra in args[3..].iter().rev() {
                        result = self.bin(Op::Comma, extra, result, at);
                    }
                    result
                } else {
                    result
                });
            }
            _ => {
                let op = op
                    .strip_prefix("fetch_and_")
                    .or_else(|| op.strip_prefix("fetch_"))
                    .or_else(|| op.strip_suffix("_and_fetch"))
                    .or_else(|| op.strip_suffix("_fetch"))
                    .ok_or_else(|| self.err(at, "unsupported atomic builtin"))?;
                let (fetch, bin) = match op {
                    "add" => ("fetch_add", Op::Add),
                    "sub" => ("fetch_sub", Op::Sub),
                    "or" => ("fetch_or", Op::BitOr),
                    "and" | "nand" => (
                        if op == "nand" {
                            "fetch_nand"
                        } else {
                            "fetch_and"
                        },
                        Op::BitAnd,
                    ),
                    "xor" => ("fetch_xor", Op::BitXor),
                    _ => return Err(self.err(at, "unsupported atomic operation")),
                };
                // GNU pointer RMW inputs are byte offsets, not scaled C
                // pointer arithmetic. The old value still has pointer type.
                let ptr_value = self.t.is_pointer(ty);
                let operand_ty = if ptr_value { Types::U64 } else { ty };
                let value = self.check(args[1], operand_ty)?;
                if name.ends_with("_fetch") {
                    let tmp_var = self.a.fresh_temp_var("operand", operand_ty, self.span(at));
                    let input = self.raw(E::VarRef(tmp_var), at);
                    let old = self.custom(&symbol(fetch), &[ptr, input, order], ty, at);
                    // RMW addition/subtraction wraps even for signed objects.
                    let bits = self.t.intern_int((size as u16 * 8).max(32), false);
                    let old = self.cast(old, bits, at)?;
                    let input = self.cast(input, bits, at)?;
                    let mut body = self.bin(bin, old, input, at);
                    if op == "nand" {
                        body = self.raw(
                            E::Unary {
                                op: U::BitNot,
                                operand: body,
                            },
                            at,
                        );
                    }
                    let body = self.cast(body, ty, at)?;
                    return Ok(self.raw(
                        E::LetTmp {
                            tmp_var,
                            init: value,
                            body,
                        },
                        at,
                    ));
                }
                values.push(value);
                (fetch, ty)
            }
        };
        values.push(order);
        let call = self.custom(&symbol(op), &values, result, at);
        if generic && matches!(op, "load" | "exchange") && !name.ends_with("test_and_set") {
            let out = args[if op == "load" { 1 } else { 2 }];
            let lhs = self.raw(
                E::Unary {
                    op: U::Deref,
                    operand: out,
                },
                at,
            );
            let store = self.raw(
                E::Assign {
                    op: AssignOp::Assign,
                    lhs,
                    rhs: call,
                },
                at,
            );
            return self.cast(store, Types::VOID, at);
        }
        if name == "__atomic_test_and_set" {
            return self.cast(call, Types::BOOL, at);
        }
        Ok(call)
    }
}

/// CallArg staging is contiguous and ordered in the scalar builtin ABI. Keep
/// instruction ranges and the result vreg stable; remove only staging, not
/// argument evaluation. Both code generators implement these as seq_cst.
pub(super) fn specialize(f: &mut MirFunc) -> Result<()> {
    if !f
        .call_symbols
        .iter()
        .any(|s| s.starts_with("__atomic_") || s.starts_with("__sync_"))
    {
        return Ok(());
    }
    for i in 0..f.insts.len() {
        let call = f.insts[i];
        if call.op != MirOp::Call {
            continue;
        }
        let sym = &f.call_symbols[call.src0 as usize];
        if matches!(
            sym.strip_prefix("__sync_val_compare_and_swap_"),
            Some("1" | "2" | "4" | "8")
        ) && call.aux == 3
            && i >= 3
        {
            let [ptr, expected, desired] = [f.insts[i - 3], f.insts[i - 2], f.insts[i - 1]];
            if [ptr, expected, desired]
                .iter()
                .any(|a| a.op != MirOp::CallArg)
            {
                return Err("non-contiguous CAS operands".into());
            }
            f.insts[i - 3].op = MirOp::Nop;
            f.insts[i - 2].op = MirOp::Nop;
            f.insts[i - 1] = MirInst {
                op: MirOp::Copy,
                src0: expected.src0,
                src1: 0,
                aux: 0,
                ..call
            };
            f.insts[i] = MirInst {
                op: MirOp::AtomicFetchAdd,
                aux: ATOMIC_RMW_CAS,
                src0: ptr.src0,
                src1: desired.src0,
                ..call
            };
            continue;
        }
        let op = if sym == "__sync_synchronize" {
            "fence"
        } else if let Some((op, "1" | "2" | "4" | "8")) = sym
            .strip_prefix("__atomic_")
            .and_then(|s| s.rsplit_once('_'))
        {
            op
        } else {
            continue;
        };
        let (code, aux, arity) = match op {
            "fence" => (MirOp::Fence, 0, 0),
            "load" => (MirOp::AtomicLoad, 0, 2),
            "store" => (MirOp::AtomicStore, 0, 3),
            "exchange" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_XCHG, 3),
            "fetch_add" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_ADD, 3),
            "fetch_sub" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_SUB, 3),
            "fetch_and" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_AND, 3),
            "fetch_or" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_OR, 3),
            "fetch_xor" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_XOR, 3),
            "fetch_nand" => (MirOp::AtomicFetchAdd, ATOMIC_RMW_NAND, 3),
            _ => continue,
        };
        if call.aux as usize != arity || i < arity {
            continue;
        }
        let args = &mut f.insts[i - arity..i];
        if !args.iter().all(|a| a.op == MirOp::CallArg) {
            return Err("non-contiguous atomic operands".into());
        }
        let src0 = args.first().map_or(0, |a| a.src0);
        let src1 = if arity == 3 { args[1].src0 } else { 0 };
        let (ty, dst) = if code == MirOp::AtomicStore {
            (args[1].ty, NO_VREG)
        } else if code == MirOp::Fence {
            (MirType::Void, NO_VREG)
        } else {
            (call.ty, call.dst)
        };
        for a in args {
            a.op = MirOp::Nop;
        }
        f.insts[i] = MirInst {
            op: code,
            ty,
            dst,
            src0,
            src1,
            aux,
        };
    }
    Ok(())
}
