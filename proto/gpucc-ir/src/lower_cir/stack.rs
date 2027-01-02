//! Native dynamic stack storage without changing the fixed-width MIR. Use the
//! same private assembly-call ABI as other target intrinsics. SysV uses rbp for
//! locals and spills. AAPCS64 uses SP-relative spills, so move the prefix below
//! the first named slot (outgoing arguments, frame record and spills) with SP.
//! Keep the original frame and all address-taken objects at stable addresses.
use super::*;

const BOUNDARY: u32 = u32::MAX;

impl Builder<'_, '_> {
    fn stack_op(&mut self, arm: &str, x86: &str, args: &[Reg], output: bool) -> Reg {
        let n = usize::from(output);
        let desc = MirInlineAsm {
            template: if self.cx.target == TargetArch::AArch64 {
                arm
            } else {
                x86
            }
            .into(),
            is_volatile: true,
            num_outputs: n as u16,
            output_via_ptrs: false,
            output_is_readwrite: vec![false; n],
            output_tys: vec![MirType::Ptr; n],
            output_constraints: vec!["=r".into(); n],
            input_constraints: vec!["r".into(); args.len()],
            clobbers: vec!["memory".into(), "cc".into()],
        };
        self.asm_call(desc, args)
            .expect("fixed scalar stack intrinsic signature")
    }
    pub(super) fn stack_save(&mut self) -> Reg {
        self.stack_op("mov x0, sp", "leaq 8(%%rsp), %%rax", &[], true)
    }
    pub(super) fn stack_restore(&mut self, mark: Reg) {
        // Restore in reverse address order (memmove up). A conditional
        // alloca may not have run, or its mark can overlap the live prefix.
        let arm = "mov x2, sp
         sub x3, x1, x2
         add x3, x0, x3
        1: ldr x4, [x1, #-8]!
         str x4, [x3, #-8]!
         cmp x1, x2
         b.hi 1b
         mov sp, x0";
        // A call pushed the return address onto the old stack; transfer it
        // to the new stack before the stub's ret.
        let x86 = "popq %%r11
         movq %%rdi, %%rsp
         pushq %%r11";
        if self.cx.target == TargetArch::AArch64 {
            let boundary = self.op(MirOp::StackAddr, MirType::Ptr, BOUNDARY, 0);
            self.stack_op(arm, x86, &[mark, boundary], false);
        } else {
            self.stack_op(arm, x86, &[mark], false);
        }
    }
    pub(super) fn stack_alloc(
        &mut self,
        amount: ExprId,
        align: u32,
        scoped: bool,
        zeroed: bool,
    ) -> Result<Reg> {
        if self.cx.target == TargetArch::Ptx || !align.is_power_of_two() {
            return Err("invalid host stack allocation".into());
        }
        self.dynamic_stack = true;
        if (!scoped || self.cx.target == TargetArch::X86_64) && self.function_stack.is_none() {
            // All paths, including conditional allocas, share one mark at
            // function entry *after* incoming argument registers are saved.
            let old = self.current;
            self.current = 0;
            let tail = self.blocks[0].split_off(self.param_end);
            self.function_stack = Some(self.stack_save());
            self.blocks[0].extend(tail);
            self.current = old;
        }
        let bytes = self.expr(amount)?;
        let bytes = self.cast(bytes, MirType::U64)?;
        let boundary = self.op(MirOp::StackAddr, MirType::Ptr, BOUNDARY, 0);
        // On SysV the last named slot is RBP-relative. Measure from
        // the *original* SP, not the moving one, to reserve only the fixed
        // outgoing-argument area even after many consecutive allocations.
        let boundary = if self.cx.target == TargetArch::X86_64 {
            self.op(
                MirOp::Sub,
                MirType::U64,
                boundary,
                self.function_stack.unwrap(),
            )
        } else {
            boundary
        };
        let mask = self.int(MirType::I64, -i64::from(align.max(16)));
        let arm = "mov x3, sp
         sub x0, x3, x0
         and x0, x0, x2
         sub x4, x1, x3
         sub x4, x0, x4
         mov sp, x4
        1: ldr x5, [x3], #8
         str x5, [x4], #8
         cmp x3, x1
         b.lo 1b";
        let x86 = "popq %%r11
         movq %%rsp, %%rax
         subq %%rdi, %%rax
         andq %%rdx, %%rax
         movq %%rax, %%rsp
         subq %%rsi, %%rsp
         pushq %%r11";
        let addr = self.stack_op(arm, x86, &[bytes, boundary, mask], true);
        if zeroed {
            // C23 6.7.11: `{}` zeroes all elements. Avoid a libc call even
            // in freestanding mode and tolerate GNU zero-length allocations.
            let init = self.block();
            let done = self.block();
            let nonempty = self.truth(bytes, false)?;
            self.branch(nonempty, init, done)?;
            self.current = init;
            self.memory_loop(addr, None, bytes, false)?;
            self.br(done);
            self.current = done;
        }
        if !scoped
            && self
                .live
                .iter()
                .any(|m| matches!(m, ActiveCleanup::RestoreStack(_)))
        {
            // A function-lifetime alloca inside a VLA scope pins its address
            // until function exit. Advance every enclosing lexical mark on
            // this path only: no inner cleanup can pop past the pinned SP.
            let sp = self.stack_save();
            for i in 0..self.live.len() {
                if let ActiveCleanup::RestoreStack(mark) = self.live[i] {
                    self.store(mark, sp, MirType::Ptr);
                }
            }
        }
        Ok(addr)
    }
    /// Two AAPCS64 operations have implicit SP-relative operands in the
    /// native emitter, rather than explicit StackAddr instructions:
    ///
    /// * __gpucc_va_start computes the stack argument and register save area
    ///   addresses. Initialize a pristine va_list once before SP can move.
    /// * Call.src1 names a scratch slot in which the emitter captures small
    ///   aggregate returns. Put that slot in the moving prefix, and immediately
    ///   snapshot the result at its original, stable address. The caller may
    ///   still be using that address across another dynamic allocation.
    fn arm_implicit_slots(&mut self) -> Result<u32> {
        let capture = self
            .blocks
            .iter()
            .flatten()
            .any(|inst| inst.is_call() && inst.src1 != 0);
        let va = self
            .f
            .call_symbols
            .iter()
            .position(|s| s == "__gpucc_va_start");
        if !capture && va.is_none() {
            return Ok(0);
        }
        let seed = if let Some(symbol) = va {
            self.current = 0;
            let tail = self.blocks[0].split_off(self.param_end);
            let storage = self.stack(32, 8, false)?;
            let ptr = self.addr(storage);
            self.emit(Self::argument(ptr, MirType::Ptr, 0, false));
            self.effect(MirOp::Call, MirType::Void, symbol as u32, 0, 1);
            self.param_end = self.blocks[0].len();
            self.blocks[0].extend(tail);
            Some(ptr)
        } else {
            None
        };
        for idx in 0..self.blocks.len() {
            self.current = idx;
            let old = self.blocks[idx].split_off(if idx == 0 { self.param_end } else { 0 });
            for mut inst in old {
                if inst.op == MirOp::Call && va == Some(inst.src0 as usize) {
                    let arg = self.blocks[idx].pop().ok_or("missing va_start operand")?;
                    if arg.op != MirOp::CallArg {
                        return Err("invalid va_start operand".into());
                    }
                    self.memory(arg.src0, seed, 32, false)?;
                } else if inst.is_call() && inst.src1 != 0 {
                    let slot = inst.src1 >> 16;
                    let bytes = self.f.stack_slots[slot as usize].size;
                    let dest = inst.dst;
                    inst.src1 &= 0xffff;
                    inst.dst = self.reg(MirType::Ptr);
                    self.emit(inst);
                    self.emit(MirInst {
                        op: MirOp::StackAddr,
                        ty: MirType::Ptr,
                        dst: dest,
                        src0: slot,
                        src1: 0,
                        aux: 0,
                    });
                    self.memory(dest, Some(inst.dst), bytes, false)?;
                } else {
                    self.emit(inst);
                }
            }
        }
        if capture {
            // The largest native small result is a four-double HFA.
            self.f.stack_slots.insert(
                0,
                MirStackSlot {
                    size: 32,
                    align: 16,
                },
            );
        }
        Ok(u32::from(capture))
    }
    pub(super) fn finish_stack(&mut self) -> Result<()> {
        if !self.dynamic_stack {
            return Ok(());
        }
        if let Some(mark) = self.function_stack {
            for idx in 0..self.blocks.len() {
                if self.blocks[idx].last().is_some_and(|i| i.op == MirOp::Ret) {
                    let ret = self.blocks[idx].pop().unwrap();
                    self.current = idx;
                    self.stack_restore(mark);
                    self.emit(ret);
                }
            }
        }
        let arm = self.cx.target == TargetArch::AArch64;
        if !arm || self.f.stack_slots.is_empty() {
            self.stack(16, 16, false)?;
        }
        let marker = if arm {
            self.arm_implicit_slots()? as usize
        } else {
            self.f.stack_slots.len() - 1
        };
        self.f.stack_slots[marker].align = 16;
        // Capture the stable address once per referenced named slot. The
        // only SP-relative addresses left in the body are the moving boundary
        // itself. Slot IDs are still the native frame planner's, not offsets.
        let mut addresses = FxHashMap::default();
        let mut prefix = Vec::new();
        for block in &mut self.blocks {
            for inst in block {
                if inst.op != MirOp::StackAddr || inst.aux != 0 {
                    continue;
                }
                if inst.src0 == BOUNDARY {
                    inst.src0 = marker as u32;
                    continue;
                }
                if arm {
                    let reg = *addresses.entry(inst.src0).or_insert_with(|| {
                        let dst = self.f.vreg_types.len() as u32;
                        self.f.vreg_types.push(MirType::Ptr);
                        prefix.push(MirInst {
                            dst,
                            src0: inst.src0 + marker as u32,
                            ..*inst
                        });
                        dst
                    });
                    inst.op = MirOp::Copy;
                    inst.src0 = reg;
                }
            }
        }
        prefix.append(&mut self.blocks[0]);
        self.blocks[0] = prefix;
        Ok(())
    }
}
