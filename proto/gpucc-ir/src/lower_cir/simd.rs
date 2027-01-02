//! Short (D) vectors occupy one 64-bit FP register in the host ABI. Expand
//! only around 128-bit instructions, never loading or storing a phantom half.
use super::*;
use crate::mir::simd::SimdTernaryOp;
use gpucc_cir::SimdOp;

impl Builder<'_, '_> {
    /// Transfer homogeneous aggregates beyond SmallStructRetDesc's 16B
    /// representation in the reserved, caller-saved d0..3 / q0..3 bank.
    pub(super) fn transfer_group(
        &mut self,
        addr: Reg,
        ty: MirType,
        count: u8,
        capture: bool,
    ) -> Result<()> {
        use std::fmt::Write;
        let op = if capture { "str" } else { "ldr" };
        let reg = if ty == MirType::V128 { 'q' } else { 'd' };
        let mut template = String::new();
        for i in 0..count {
            writeln!(
                template,
                "{op} {reg}{i}, [%0, #{}]",
                u32::from(i) * ty.byte_size()
            )
            .unwrap();
        }
        self.asm_call(
            MirInlineAsm {
                template,
                is_volatile: true,
                num_outputs: 0,
                output_via_ptrs: false,
                output_is_readwrite: vec![],
                output_tys: vec![],
                output_constraints: vec![],
                input_constraints: vec!["r".into()],
                clobbers: vec!["memory".into()],
            },
            &[addr],
        )?;
        Ok(())
    }
    // Baseline hosts have no MIR register wider than a Q/XMM. Keep
    // wider GNU vectors in ABI-aligned objects and operate on Q-sized chunks.
    pub(super) fn vector_chunk(&mut self, v: Reg, offset: u64) -> Reg {
        if self.ty(v) != MirType::Ptr {
            return v;
        }
        let addr = self.offset(v, offset);
        self.op(MirOp::Load, MirType::V128, addr, 0)
    }
    pub(super) fn map_vector(
        &mut self,
        ty: Ty,
        mut f: impl FnMut(&mut Self, u64) -> Result<Reg>,
    ) -> Result<Reg> {
        if !self.cx.wide_vector(ty) {
            let v = f(self, 0)?;
            return Ok(self.narrow_vector(v, ty));
        }
        let result = self.temp(ty)?;
        for off in (0..self.cx.types.size_of(ty)).step_by(16) {
            let v = f(self, off)?;
            let ptr = self.offset(result, off);
            self.store(ptr, v, MirType::V128);
        }
        Ok(result)
    }
    pub(super) fn expand_vector(&mut self, v: Reg) -> Reg {
        if self.ty(v) == MirType::F64 {
            self.value(
                MirOp::SimdSplat,
                MirType::V128,
                v,
                0,
                SimdLaneKind::F64x2 as u16,
            )
        } else {
            v
        }
    }
    pub(super) fn narrow_vector(&mut self, v: Reg, ty: Ty) -> Reg {
        if self.cx.types.size_of(ty) == 8 && self.ty(v) == MirType::V128 {
            self.value(
                MirOp::SimdExtractLane,
                MirType::F64,
                v,
                0,
                pack_simd_lane_idx(0, SimdLaneKind::F64x2),
            )
        } else {
            v
        }
    }
    fn low_halves(&mut self, x: Reg, y: Reg) -> Reg {
        self.value(
            MirOp::SimdShuffle32,
            MirType::V128,
            x,
            y,
            pack_shuffle32([0, 1, 4, 5]),
        )
    }
    pub(super) fn simd(&mut self, op: SimdOp, args: &[ExprId], result: Ty) -> Result<Reg> {
        use MirType::*;
        use SimdBinOp as V;
        use SimdOp::*;
        use SimdTernaryOp as T;
        use SimdUnaryOp as U;
        if op == Zero {
            return Ok(self.zero(self.cx.reg(result)?));
        }
        if self.cx.wide_vector(result)
            || args
                .iter()
                .any(|&id| self.cx.wide_vector(self.a.expr(id).ty))
        {
            return Err("resource-header operation requires a 64- or 128-bit vector".into());
        }
        let Some(&first) = args.first() else {
            return Err("missing vector operand".into());
        };
        let ty = self.a.expr(first).ty;
        let short = self.cx.types.size_of(ty) == 8;
        let kind = self.cx.lane(ty)?;
        let mut values = [NO_VREG; 3];
        if args.len() > 3 {
            return Err("too many vector operands".into());
        }
        for (&id, slot) in args.iter().zip(&mut values) {
            let v = self.expr(id)?;
            *slot = if self.cx.types.is_vector(self.a.expr(id).ty) {
                self.expand_vector(v)
            } else {
                v
            };
        }
        let [mut x, mut y, z] = values;
        let v = match op {
            Zero => unreachable!(),
            Half(high) => {
                return Ok(self.value(
                    MirOp::SimdExtractLane,
                    F64,
                    x,
                    0,
                    pack_simd_lane_idx(high as u8, SimdLaneKind::F64x2),
                ));
            }
            Combine => self.low_halves(x, y),
            Shuffle => {
                // GNU __builtin_shuffle takes a runtime integer mask. Each
                // lane selects modulo N or 2*N, including negative indices.
                // Stage both inputs at their *logical* width before gathering.
                let dual = args.len() == 3;
                let bytes = self.cx.types.size_of(ty);
                let width = kind.lane_bytes();
                let lanes = bytes / u64::from(width);
                let mask_ty = self.a.expr(*args.last().unwrap()).ty;
                let mask_kind = self.cx.lane(mask_ty)?;
                let mask = if dual { z } else { y };
                let (CirType::Vector { elem, .. }, CirType::Vector { elem: m, .. }) =
                    (self.cx.kind(ty), self.cx.kind(mask_ty))
                else {
                    return Err("invalid shuffle types".into());
                };
                let slot = self.stack(32, 16, false)?;
                let table = self.addr(slot);
                self.store(table, x, V128);
                if dual {
                    let second = self.offset(table, bytes);
                    self.store(second, y, V128);
                }
                let limit = self.int(U64, (lanes as i64 * if dual { 2 } else { 1 }) - 1);
                let mut result = self.zero(V128);
                for i in 0..lanes as u8 {
                    let idx = self.value(
                        MirOp::SimdExtractLane,
                        self.cx.reg(m)?,
                        mask,
                        0,
                        pack_simd_lane_idx(i, mask_kind),
                    );
                    let idx = self.cast(idx, U64)?;
                    let idx = self.op(MirOp::And, U64, idx, limit);
                    let p = self.indexed(table, idx, width.into(), false)?;
                    let val = self.op(MirOp::Load, self.cx.reg(elem)?, p, 0);
                    result = self.value(
                        MirOp::SimdInsertLane,
                        V128,
                        result,
                        val,
                        pack_simd_lane_idx(i, kind),
                    );
                }
                result
            }
            Shuffle32(mask) => self.value(
                MirOp::SimdShuffle32,
                V128,
                x,
                if args.len() == 1 { x } else { y },
                pack_shuffle32(mask),
            ),
            ExtBytes(n) => {
                if n == self.cx.types.size_of(ty) as u8 {
                    y
                } else {
                    if short {
                        x = self.low_halves(x, y);
                        y = x;
                    }
                    self.value(MirOp::SimdExtBytes, V128, x, y, n.into())
                }
            }
            Convert => {
                let out = self.cx.lane(result)?;
                let conv = match (kind, out) {
                    (SimdLaneKind::I32x4, SimdLaneKind::F32x4) => Some(U::CvtS32ToF32),
                    (SimdLaneKind::U32x4, SimdLaneKind::F32x4) => Some(U::CvtU32ToF32),
                    (SimdLaneKind::F32x4, SimdLaneKind::I32x4) => Some(U::CvtF32ToS32),
                    (SimdLaneKind::F32x4, SimdLaneKind::U32x4) => Some(U::CvtF32ToU32),
                    _ => None,
                };
                if let Some(conv) = conv {
                    self.value(MirOp::SimdUnary, V128, x, 0, pack_simd_op(conv as u8, kind))
                } else {
                    let (CirType::Vector { elem: src, lanes }, CirType::Vector { elem: dst, .. }) =
                        (self.cx.kind(ty), self.cx.kind(result))
                    else {
                        return Err("invalid convertvector types".into());
                    };
                    let mut value = self.zero(V128);
                    for i in 0..lanes as u8 {
                        let raw = self.value(
                            MirOp::SimdExtractLane,
                            self.cx.reg(src)?,
                            x,
                            0,
                            pack_simd_lane_idx(i, kind),
                        );
                        let val = self.cast(raw, self.cx.reg(dst)?)?;
                        value = self.value(
                            MirOp::SimdInsertLane,
                            V128,
                            value,
                            val,
                            pack_simd_lane_idx(i, out),
                        );
                    }
                    value
                }
            }
            Fma | Fms | BitSelect | Blend8 | Blend32 | Blend64 => {
                let code = match op {
                    Fma => T::Fma,
                    Fms => T::Fms,
                    BitSelect => T::BitSelect,
                    Blend8 => T::Blendv8,
                    Blend32 => T::Blendv32,
                    _ => T::Blendv64,
                };
                let dst = self.reg(V128);
                self.copy_to(dst, x);
                self.emit(MirInst {
                    op: MirOp::SimdTernaryAcc,
                    ty: V128,
                    dst,
                    src0: y,
                    src1: z,
                    aux: pack_simd_op(code as u8, kind),
                });
                dst
            }
            Abs | Sqrt | HorizontalAdd | Mask8 | Mask32 => {
                let code = match op {
                    Abs => U::Abs,
                    Sqrt => U::Sqrt,
                    HorizontalAdd => U::HAddAll,
                    Mask8 => U::MoveMask8,
                    _ => U::MoveMaskPs,
                };
                if short && op == HorizontalAdd {
                    let zero = self.zero(V128);
                    x = self.low_halves(x, zero);
                }
                let dst = if self.cx.types.is_vector(result) {
                    V128
                } else {
                    self.cx.reg(result)?
                };
                self.value(MirOp::SimdUnary, dst, x, 0, pack_simd_op(code as u8, kind))
            }
            AndNot | Min | Max | QAdd | QSub | PairwiseAdd | Shl | Shr => {
                let code = match op {
                    AndNot => V::AndNot,
                    Min => V::Min,
                    Max => V::Max,
                    QAdd => V::QAdd,
                    QSub => V::QSub,
                    Shl => V::ShlScalar,
                    Shr => V::ShrScalar,
                    _ => V::PairwiseAdd,
                };
                if short && op == PairwiseAdd {
                    x = self.low_halves(x, y);
                    y = x;
                }
                self.value(
                    MirOp::SimdBinary,
                    V128,
                    x,
                    y,
                    pack_simd_op(code as u8, kind),
                )
            }
        };
        Ok(self.narrow_vector(v, result))
    }

    // The ACLE CRC intrinsics must also compile on baseline ARMv8.0 without
    // the optional CRC extension, and on the cross-host reference target.
    pub(super) fn crc32(&mut self, args: &[ExprId], bits: u8, castagnoli: bool) -> Result<Reg> {
        let &[crc, data] = args else {
            return Err("invalid CRC operands".into());
        };
        let crc = self.expr(crc)?;
        let data = self.expr(data)?;
        let crc = self.cast(crc, MirType::U64)?;
        let mut v = self.op(MirOp::Xor, MirType::U64, crc, data);
        let poly = self.int(
            MirType::U64,
            if castagnoli { 0x82f63b78 } else { 0xedb88320 },
        );
        let one = self.int(MirType::U64, 1);
        for _ in 0..bits {
            let bit = self.op(MirOp::And, MirType::U64, v, one);
            let mask = self.op(MirOp::Neg, MirType::U64, bit, 0);
            let p = self.op(MirOp::And, MirType::U64, mask, poly);
            let shr = self.op(MirOp::LShr, MirType::U64, v, one);
            v = self.op(MirOp::Xor, MirType::U64, shr, p);
        }
        self.cast(v, MirType::U32)
    }
}
