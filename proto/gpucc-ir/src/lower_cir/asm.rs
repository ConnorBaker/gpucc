//! Both native emitters and PTX represent inline asm as a descriptor and a
//! call to a function-local intrinsic. `CallArg`s must be contiguous even
//! when computing an operand invokes another function.
use super::*;
use gpucc_cir::AsmOperand;

impl Builder<'_, '_> {
    pub(super) fn asm_call(&mut self, desc: MirInlineAsm, args: &[Reg]) -> Result<Reg> {
        let count = narrow_index(args.len())?;
        let ret = if desc.num_outputs == 1 {
            desc.output_tys[0]
        } else {
            MirType::Void
        };
        let sym = self.f.call_symbols.len() as u32;
        self.f.call_symbols.push(format!(
            "{}{}",
            crate::cuda_abi::PTX_INLINE_ASM_PREFIX,
            self.f.inline_asms.len()
        ));
        self.f.inline_asms.push(desc);
        for (i, &v) in args.iter().enumerate() {
            if v == NO_VREG {
                return Err("void inline asm operand".into());
            }
            self.emit(Self::argument(v, self.ty(v), i as u16, false));
        }
        Ok(self.value(MirOp::Call, ret, sym, 0, count))
    }

    pub(super) fn inline_asm(
        &mut self,
        template: StrId,
        is_volatile: bool,
        outputs: &[AsmOperand],
        inputs: &[AsmOperand],
        clobbers: &[StrId],
    ) -> Result<()> {
        let num_outputs = narrow_index(outputs.len())?;
        let output_via_ptrs = num_outputs > 1;
        let mut places = Vec::with_capacity(outputs.len());
        let mut args = Vec::with_capacity(outputs.len() + inputs.len());
        let mut desc = MirInlineAsm {
            template: self.a.get_str(template).into(),
            is_volatile,
            num_outputs,
            output_via_ptrs,
            output_is_readwrite: Vec::new(),
            output_tys: Vec::new(),
            output_constraints: Vec::new(),
            input_constraints: Vec::new(),
            clobbers: clobbers.iter().map(|&c| self.a.get_str(c).into()).collect(),
        };
        for op in outputs {
            let constraint = self.a.get_str(op.constraint).trim();
            let rw = constraint.starts_with('+');
            if !rw && !constraint.starts_with('=') {
                return Err(format!("invalid asm output constraint {constraint}"));
            }
            // Save the address once. In particular, `+r` with *p++ must not
            // compute the address again when writing the result back.
            let place = self.place(op.expr)?;
            let ty = self.cx.reg(place.ty)?;
            if self.cx.aggregate(place.ty)
                || self.cx.types.top_quals(place.ty).is_const()
                || ty == MirType::Void
            {
                return Err("expected a modifiable scalar asm output".into());
            }
            desc.output_tys.push(ty);
            desc.output_is_readwrite.push(rw);
            desc.output_constraints.push(constraint.into());
            if output_via_ptrs {
                // Multiple results are returned via private stack slots.
                // The stubs store at least 32 bits even for narrow operands.
                let size = ty.byte_size().max(4);
                let slot = self.stack(size, size, false)?;
                let ptr = self.addr(slot);
                if rw {
                    let init = self.load(place)?;
                    let storage_ty = if ty.byte_size() < 4 { MirType::U32 } else { ty };
                    let init = self.cast(init, storage_ty)?;
                    self.store(ptr, init, storage_ty);
                }
                args.push(ptr);
            } else if rw {
                args.push(self.load(place)?);
            }
            places.push((place, ty));
        }
        for op in inputs {
            desc.input_constraints
                .push(self.a.get_str(op.constraint).into());
            args.push(self.expr(op.expr)?);
        }
        let result = self.asm_call(desc, &args)?;
        for (i, (place, ty)) in places.into_iter().enumerate() {
            let value = if output_via_ptrs {
                self.op(MirOp::Load, ty, args[i], 0)
            } else {
                result
            };
            self.write(place, value)?;
        }
        Ok(())
    }
}
