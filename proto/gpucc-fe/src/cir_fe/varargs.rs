//! Lower variadic cursor operations into ordinary typed CIR. `va_start`
//! uses the existing register-save prologue intrinsic in both host emitters.
use super::*;

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn va_list_type(&mut self) -> Ty {
        *self.va_list.get_or_insert_with(|| match self.opts.target {
            TargetArch::AArch64 => Aapcs64Abi.register_va_list_type(&mut self.t),
            TargetArch::X86_64 => SysvAmd64Abi.register_va_list_type(&mut self.t),
            TargetArch::Ptx => NvptxAbi.register_va_list_type(&mut self.t),
        })
    }
    pub(super) fn va_pointer(&mut self, list: ExprId, at: usize) -> Result<ExprId> {
        let ty = self.ty(list)?;
        let expected = self.va_list_type();
        let adjusted = matches!(self.kind(expected), T::Array { elem, .. }
            if matches!(self.kind(ty), T::Ptr { pointee, .. } if elem == pointee));
        if self.t.unqualified(ty) != expected && !adjusted {
            return Err(self.err(at, "expected va_list"));
        }
        match self.kind(ty) {
            T::Record(_) => Ok(self.raw(
                E::Unary {
                    op: U::AddrOf,
                    operand: list,
                },
                at,
            )),
            T::Array { elem, .. } => {
                let ptr = self.t.intern_ptr(elem);
                self.check(list, ptr)
            }
            T::Ptr { .. } => Ok(list),
            _ => Err(self.err(at, "expected va_list")),
        }
    }
    pub(super) fn va_arg(&mut self, list: ExprId, ty: Ty, at: usize) -> Result<ExprId> {
        if !self.t.is_complete(ty) || matches!(self.kind(ty), T::Func(_) | T::Array { .. }) {
            return Err(self.err(at, "invalid va_arg type"));
        }
        let ptr = self.va_pointer(list, at)?;
        let pt = self.ty(ptr)?;
        let record = self
            .pointee(pt)
            .and_then(|t| self.t.as_record_id(t))
            .ok_or_else(|| self.err(at, "invalid va_list"))?;
        let tmp = self.a.fresh_temp_var("va_list", pt, self.span(at));
        let ap = self.raw(E::VarRef(tmp), at);
        let arm = self.opts.target == TargetArch::AArch64;
        let sig = FuncSig {
            ret_ty: Types::VOID,
            params: vec![ty],
            is_variadic: true,
        };
        let plan = if arm {
            Aapcs64Abi.classify_function(&self.t, &sig)
        } else {
            SysvAmd64Abi.classify_function(&self.t, &sig)
        };
        let mut indirect = false;
        let mut fp = false;
        let mut count = 1;
        let mut elem_bytes = 0;
        let mut stack_only = false;
        let mut mixed = None;
        let mut pad_slot = None;
        match plan.args[0] {
            AbiArgPlan::IndirectByRef { .. } => indirect = true,
            AbiArgPlan::StackMemory { .. } => stack_only = true,
            AbiArgPlan::DirectReg(class) => match class {
                AbiRegClass::Gpr => {}
                AbiRegClass::GprPair => count = 2,
                AbiRegClass::Hfa {
                    elem_bits,
                    count: n,
                }
                | AbiRegClass::Hva {
                    elem_bits,
                    count: n,
                } => {
                    fp = true;
                    count = n;
                    elem_bytes = elem_bits / 8;
                }
                AbiRegClass::SysvEightbytes(classes) => {
                    use EightbyteClass::*;
                    if classes == [NoClass, NoClass] {
                        // GNU empty records consume neither bank and do not
                        // even advance the overflow cursor. Evaluate ap once.
                        let empty = self.value(
                            E::InitList {
                                elems: InitElemSlice::EMPTY,
                            },
                            ty,
                            at,
                        );
                        return Ok(self.raw(
                            E::LetTmp {
                                tmp_var: tmp,
                                init: ptr,
                                body: empty,
                            },
                            at,
                        ));
                    }
                    if classes.contains(&NoClass) && self.t.size_of(ty) > 8 {
                        pad_slot = Some(u8::from(classes[0] == NoClass));
                    }
                    if classes.contains(&Sse) && classes.contains(&Integer) {
                        mixed = Some(classes[0] == Integer);
                    } else {
                        fp = classes.contains(&Sse);
                        count = if matches!(classes, [Sse, Sse] | [Integer, Integer]) {
                            2
                        } else {
                            1
                        };
                        elem_bytes = 8;
                    }
                }
                _ => fp = true,
            },
        }
        let bytes = if indirect { 8 } else { self.t.size_of(ty) };
        // AAPCS64 B.6 uses the *member* alignment before a record-wide
        // aligned attribute. Match the caller even after bank exhaustion.
        let align = if indirect {
            8
        } else if arm {
            self.t
                .as_record_id(ty)
                .and_then(|r| self.t.record_layout(r))
                .map_or_else(|| self.t.natural_align_of(ty), |l| l.member_align)
                .clamp(8, 16)
        } else {
            self.t.align_of(ty)
        };
        let slot = if fp { 16 } else { 8 };
        let gr = if fp { 1 } else { 0 };
        let (stack, top, offset) = if arm { (0, 1 + gr, 3 + gr) } else { (2, 3, gr) };
        if self
            .t
            .record_layout(record)
            .is_none_or(|l| l.fields.len() <= offset as usize)
        {
            return Err(self.err(at, "invalid va_list layout"));
        }
        let overflow = self.access(ap, record, Member::Field(stack), true, at);
        let save = self.access(ap, record, Member::Field(top), true, at);
        let offs = self.access(ap, record, Member::Field(offset), true, at);
        let reg_bytes = i128::from(count) * slot;
        let addr_ty = self.t.intern_ptr(Types::U8);
        let saved = self.cast(save, addr_ty, at)?;
        let start = if arm && !fp && align > 8 {
            let bias = self.int(15, at);
            let mask = self.int(-16, at);
            let biased = self.bin(Op::Add, offs, bias, at);
            self.bin(Op::BitAnd, biased, mask, at)
        } else {
            offs
        };
        let reg = self.bin(Op::Add, saved, start, at);
        let step = self.int(reg_bytes, at);
        let new_offset = self.bin(Op::Add, start, step, at);
        let update = self.raw(
            E::Assign {
                op: AssignOp::Assign,
                lhs: offs,
                rhs: new_offset,
            },
            at,
        );
        let addr = self.cast(overflow, Types::U64, at)?;
        let addr = if align > 8 {
            let mask = self.a.int_lit(align as i128 - 1, Types::U64, self.span(at));
            let up = self.bin(Op::Add, addr, mask, at);
            let inv = self.raw(
                E::Unary {
                    op: U::BitNot,
                    operand: mask,
                },
                at,
            );
            self.bin(Op::BitAnd, up, inv, at)
        } else {
            addr
        };
        let bump = self.int(bytes.next_multiple_of(8).into(), at);
        let next = self.bin(Op::Add, addr, bump, at);
        let vp = self.t.intern_ptr(Types::VOID);
        let next = self.cast(next, vp, at)?;
        let advance = self.raw(
            E::Assign {
                op: AssignOp::Assign,
                lhs: overflow,
                rhs: next,
            },
            at,
        );
        let addr = self.cast(addr, addr_ty, at)?;
        let mut from_stack = self.saved_then(addr, addr_ty, advance, at);
        let mut from_reg = self.saved_then(reg, addr_ty, update, at);
        if fp && count > 1 && elem_bytes < 16 || pad_slot.is_some() {
            // HFA/HVA and SysV SSE pairs occupy separate 16-byte slots in
            // the save area; gather their low lanes into one contiguous value.
            // A 12-byte SysV {float,float,float} still copies *two* full
            // eightbytes. Never write the trailing four bytes past the slot.
            // A padded SysV record instead consumes just one register:
            // place that word in its classified slot without reading the next.
            let storage = if arm {
                ty
            } else {
                self.t.intern_array(Types::U64, Some(2))
            };
            let packed = self.a.fresh_temp_var("va_pack", storage, self.span(at));
            let slot = self.raw(E::VarRef(packed), at);
            let dest = self.raw(
                E::Unary {
                    op: U::AddrOf,
                    operand: slot,
                },
                at,
            );
            let dest = self.cast(dest, addr_ty, at)?;
            let src = self.a.fresh_temp_var("va_src", addr_ty, self.span(at));
            let saved = self.raw(E::VarRef(src), at);
            let mut body = dest;
            for n in (0..count).rev() {
                let idx = self.int(i128::from(n) * 16, at);
                let s = self.bin(Op::Add, saved, idx, at);
                let idx = self.int(
                    i128::from(n + pad_slot.unwrap_or(0)) * i128::from(elem_bytes),
                    at,
                );
                let d = self.bin(Op::Add, dest, idx, at);
                let unit = self.t.intern_int(elem_bytes * 8, false);
                let ptr_ty = self.t.intern_ptr(unit);
                let src = self.cast(s, ptr_ty, at)?;
                let dst = self.cast(d, ptr_ty, at)?;
                let rhs = self.raw(
                    E::Unary {
                        op: U::Deref,
                        operand: src,
                    },
                    at,
                );
                let lhs = self.raw(
                    E::Unary {
                        op: U::Deref,
                        operand: dst,
                    },
                    at,
                );
                let copy = self.raw(
                    E::Assign {
                        op: AssignOp::Assign,
                        lhs,
                        rhs,
                    },
                    at,
                );
                body = self.bin(Op::Comma, copy, body, at);
            }
            let init = pad_slot.map(|_| {
                self.value(
                    E::InitList {
                        elems: InitElemSlice::EMPTY,
                    },
                    storage,
                    at,
                )
            });
            let decl = self
                .a
                .push_stmt(S::VarDecl { var: packed, init }, self.span(at));
            let local = self.raw(
                E::StmtExpr {
                    body: decl,
                    result: Some(body),
                },
                at,
            );
            from_reg = self.raw(
                E::LetTmp {
                    tmp_var: src,
                    init: from_reg,
                    body: local,
                },
                at,
            );
        }
        if let Some(gp_first) = mixed {
            // SysV §3.5.7: both banks must have a slot available. Reserve
            // neither in the spill path; in the register path gather in
            // declaration order, not register-bank order.
            let fp_off = self.access(ap, record, Member::Field(1), true, at);
            let limit = self.int(160, at);
            let f_ok = self.bin(Op::Le, fp_off, limit, at);
            let limit = self.int(40, at);
            let g_ok = self.bin(Op::Le, offs, limit, at);
            let cond = self.bin(Op::LogicalAnd, g_ok, f_ok, at);
            let fp_addr = self.bin(Op::Add, saved, fp_off, at);
            let step = self.int(16, at);
            let inc = self.raw(
                E::Assign {
                    op: AssignOp::AddAssign,
                    lhs: fp_off,
                    rhs: step,
                },
                at,
            );
            let fp_reg = self.saved_then(fp_addr, addr_ty, inc, at);
            let pair = self.t.intern_array(Types::U64, Some(2));
            let packed = self.a.fresh_temp_var("va_pair", pair, self.span(at));
            let mut fields = vec![];
            let pt = self.t.intern_ptr(Types::U64);
            for ptr in if gp_first {
                [from_reg, fp_reg]
            } else {
                [fp_reg, from_reg]
            } {
                let operand = self.cast(ptr, pt, at)?;
                let value = self.raw(
                    E::Unary {
                        op: U::Deref,
                        operand,
                    },
                    at,
                );
                fields.push(InitElem {
                    designator: InitDesignator::Positional,
                    value,
                });
            }
            let elems = self.a.push_init_elems(&fields);
            let init = self.value(E::InitList { elems }, pair, at);
            let decl = self.a.push_stmt(
                S::VarDecl {
                    var: packed,
                    init: Some(init),
                },
                self.span(at),
            );
            let v = self.raw(E::VarRef(packed), at);
            let addr = self.cast(v, addr_ty, at)?;
            from_reg = self.raw(
                E::StmtExpr {
                    body: decl,
                    result: Some(addr),
                },
                at,
            );
            from_stack = self.raw(
                E::Select {
                    cond,
                    then_expr: from_reg,
                    else_expr: from_stack,
                },
                at,
            );
        } else if !stack_only {
            let limit = self.int(
                if arm {
                    -reg_bytes
                } else if fp {
                    176 - reg_bytes
                } else {
                    48 - reg_bytes
                },
                at,
            );
            let cond = self.bin(Op::Le, start, limit, at);
            if arm && count > 1 {
                let zero = self.int(0, at);
                let exhausted = self.raw(
                    E::Assign {
                        op: AssignOp::Assign,
                        lhs: offs,
                        rhs: zero,
                    },
                    at,
                );
                from_stack = self.bin(Op::Comma, exhausted, from_stack, at);
            }
            from_stack = self.raw(
                E::Select {
                    cond,
                    then_expr: from_reg,
                    else_expr: from_stack,
                },
                at,
            );
        }
        let result_ty = self.t.intern_ptr(ty);
        let dest = if indirect {
            self.t.intern_ptr(result_ty)
        } else {
            result_ty
        };
        let p = self.cast(from_stack, dest, at)?;
        let p = self.raw(
            E::Unary {
                op: U::Deref,
                operand: p,
            },
            at,
        );
        let body = if indirect {
            self.raw(
                E::Unary {
                    op: U::Deref,
                    operand: p,
                },
                at,
            )
        } else {
            p
        };
        Ok(self.raw(
            E::LetTmp {
                tmp_var: tmp,
                init: ptr,
                body,
            },
            at,
        ))
    }
    fn saved_then(&mut self, init: ExprId, ty: Ty, effect: ExprId, at: usize) -> ExprId {
        let tmp_var = self.a.fresh_temp_var("va_slot", ty, self.span(at));
        let read = self.raw(E::VarRef(tmp_var), at);
        let body = self.bin(Op::Comma, effect, read, at);
        self.raw(
            E::LetTmp {
                tmp_var,
                init,
                body,
            },
            at,
        )
    }
}
