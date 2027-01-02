//! Lower bitfields before CIR -> MIR. All current layouts number bits from
//! the least significant bit of the lowest-addressed byte.

use super::{
    CirFolder, CirMapper, ConstVal, DesugarCompoundOpPass, Nanopass, ensure_rvalue,
    expr_has_side_effects, object_address, walk_fold_expr,
};
use crate::bidir::convert_arithmetic;
use crate::dialect::{
    AssignOp, BinOp, CastKind, CirArena, CirExpr, CirExprKind as E, ExprId, Span, StmtId, ValueCat,
};
use crate::types::{BitfieldLayout, CirType, CirTypeId, CirTypeTable as T};

fn cast(types: &T, arena: &mut CirArena, id: ExprId, ty: CirTypeId, span: Span) -> ExprId {
    convert_arithmetic(types, arena, id, types.non_ref_unqualified(ty), span)
        .expect("bitfield storage and value types are arithmetic")
}

fn binary(arena: &mut CirArena, op: BinOp, lhs: ExprId, rhs: ExprId, span: Span) -> ExprId {
    arena.prvalue(E::Binary { op, lhs, rhs }, arena.expr(lhs).ty, span)
}

fn shift(arena: &mut CirArena, op: BinOp, lhs: ExprId, bits: u16, span: Span) -> ExprId {
    if bits == 0 {
        return lhs;
    }
    let count = arena.int_lit(i128::from(bits), T::I32, span);
    binary(arena, op, lhs, count, span)
}

fn mask(arena: &mut CirArena, value: ExprId, bits: u128, span: Span) -> ExprId {
    let constant = arena.uint_lit(bits, arena.expr(value).ty, span);
    binary(arena, BinOp::BitAnd, value, constant, span)
}

/// Do arithmetic on unsigned words of at least `int` width, so a re-check
/// never promotes a narrow unsigned operand to signed `int` before a shift.
fn word_types(types: &T, bf: &BitfieldLayout) -> (CirTypeId, CirTypeId, u16) {
    match types.size_of(bf.storage_ty) {
        1..=4 => (T::U32, T::I32, 32),
        5..=8 => (T::U64, T::I64, 64),
        9..=16 => (T::U128, T::I128, 128),
        _ => unreachable!("invalid bitfield storage type"),
    }
}

/// Convert a low-justified value to the field's value, not merely its
/// declared type. Shared with compound updates (including the post-op snapshot).
pub(super) fn normalize(
    types: &T,
    arena: &mut CirArena,
    value: ExprId,
    bf: &BitfieldLayout,
    span: Span,
) -> ExprId {
    let ty = types.unqualified(bf.storage_ty);
    if bf.is_bool {
        return cast(types, arena, value, ty, span);
    }
    let (unsigned, signed, bits) = word_types(types, bf);
    // C++ permits padding beyond the width of the declared type.
    if u64::from(bf.bit_width) >= types.size_of(ty) * 8 {
        return cast(types, arena, value, ty, span);
    }
    let word = cast(types, arena, value, unsigned, span);
    let result = if bf.is_signed {
        // Place the sign bit at the MSB using an unsigned left shift. A
        // one-bit signed field then gives either 0 or -1, not 0 or +1.
        let count = bits - bf.bit_width;
        let top = shift(arena, BinOp::Shl, word, count, span);
        let signed = cast(types, arena, top, signed, span);
        shift(arena, BinOp::Shr, signed, count, span)
    } else {
        mask(arena, word, ConstVal::mask_for_bits(bf.bit_width), span)
    };
    cast(types, arena, result, ty, span)
}

/// Storage and arithmetic types for one access. A packed field is a series
/// of byte fragments; a naturally aligned field needs just one fragment.
/// Even a packed 128-bit field spanning 17 bytes never needs a 136-bit value.
struct Storage<'a> {
    types: &'a T,
    span: Span,
    object_ty: CirTypeId,
    word_ty: CirTypeId,
    unit_bits: u16,
}

struct Fragment {
    lv: ExprId,
    unit_bit: u16,
    value_bit: u16,
    width: u16,
}

impl Storage<'_> {
    fn load(&self, arena: &mut CirArena, lv: ExprId) -> ExprId {
        let rv = ensure_rvalue(self.types, arena, lv);
        cast(self.types, arena, rv, self.word_ty, self.span)
    }

    fn read(&self, arena: &mut CirArena, part: Fragment, mask_fragment: bool) -> ExprId {
        let word = self.load(arena, part.lv);
        let shifted = shift(arena, BinOp::Shr, word, part.unit_bit, self.span);
        let bits = if part.width < self.unit_bits && mask_fragment {
            mask(
                arena,
                shifted,
                ConstVal::mask_for_bits(part.width),
                self.span,
            )
        } else {
            shifted // normalize performs the final truncation.
        };
        shift(arena, BinOp::Shl, bits, part.value_bit, self.span)
    }

    fn write(&self, arena: &mut CirArena, part: Fragment, word: ExprId) -> ExprId {
        let span = self.span;
        let piece = shift(arena, BinOp::Shr, word, part.value_bit, span);
        let piece = if part.width == self.unit_bits {
            piece // No read needed to overwrite an entire unit.
        } else {
            let low_mask = ConstVal::mask_for_bits(part.width);
            let bits = mask(arena, piece, low_mask, span);
            let bits = shift(arena, BinOp::Shl, bits, part.unit_bit, span);
            let keep = ConstVal::mask_for_bits(self.unit_bits) & !(low_mask << part.unit_bit);
            let old = self.load(arena, part.lv);
            let neighbors = mask(arena, old, keep, span);
            binary(arena, BinOp::BitOr, neighbors, bits, span)
        };
        let unit_ty = self.types.unqualified(self.object_ty);
        let rhs = cast(self.types, arena, piece, unit_ty, span);
        arena.prvalue(
            E::Assign {
                op: AssignOp::Assign,
                lhs: part.lv,
                rhs,
            },
            unit_ty,
            span,
        )
    }

    fn access(
        &self,
        arena: &mut CirArena,
        ptr: ExprId,
        bf: &BitfieldLayout,
        word: Option<ExprId>,
    ) -> ExprId {
        let width = bf.bit_width.min(if bf.is_bool {
            1
        } else {
            (self.types.size_of(bf.storage_ty) * 8) as u16
        });
        let unit_bits = self.unit_bits;
        let (index, offset) = if unit_bits == 8 {
            (bf.lsb_byte_offset, u16::from(bf.bit_offset_in_byte))
        } else {
            (
                bf.byte_offset / u64::from(unit_bits / 8),
                bf.bit_offset_in_unit,
            )
        };
        let count = (offset + width).div_ceil(unit_bits);
        let join = if word.is_some() {
            BinOp::Comma
        } else {
            BinOp::BitOr
        };
        let mut combined = None;
        for i in 0..count {
            // The pointed-to storage retains the original address space and
            // object qualifiers, especially for volatile loads and stores.
            let index = arena.uint_lit(u128::from(index) + u128::from(i), T::I64, self.span);
            let lv = arena.push_expr(CirExpr {
                kind: E::Subscript { base: ptr, index },
                ty: self.object_ty,
                value_cat: ValueCat::LValue,
                span: self.span,
            });
            let start = i * unit_bits;
            let part = Fragment {
                lv,
                unit_bit: offset.saturating_sub(start),
                value_bit: start.saturating_sub(offset),
                width: (start + unit_bits).min(offset + width) - start.max(offset),
            };
            let piece = match word {
                Some(word) => self.write(arena, part, word),
                None => self.read(arena, part, count > 1 || bf.is_bool),
            };
            combined =
                Some(combined.map_or(piece, |prev| binary(arena, join, prev, piece, self.span)));
        }
        combined.expect("zero-width separators are not bitfields")
    }
}

/// Desugar bitfield reads and assignments into typed loads, integer
/// operations and stores. Use a folder, not a bottom-up mapper: an assignment
/// must claim its bitfield lvalue *before* it can be rewritten as a read.
pub struct DesugarBitfieldPass<'a> {
    pub types: &'a mut T,
}

impl<'a> DesugarBitfieldPass<'a> {
    pub fn new(types: &'a mut T) -> Self {
        Self { types }
    }

    pub fn run_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        self.fold_expr(arena, id)
    }

    pub fn run_stmt(&mut self, arena: &mut CirArena, id: StmtId) -> StmtId {
        self.fold_stmt(arena, id)
    }

    pub fn run_module(&mut self, arena: &mut CirArena) {
        self.fold_module(arena);
    }

    fn lower(
        &mut self,
        arena: &mut CirArena,
        field: CirExpr,
        rhs: Option<ExprId>,
        result: CirExpr,
    ) -> ExprId {
        let E::BitfieldAccess {
            base,
            record,
            bitfield_idx,
            is_arrow,
        } = field.kind
        else {
            unreachable!()
        };
        let span = result.span;
        let base = self.fold_expr(arena, base);
        let rhs = rhs.map(|id| self.fold_expr(arena, id));
        let object = arena.expr(base);
        // C also permits `make_record().field`. Materialize its prvalue
        // before taking the address of the containing object.
        let materialized = (!is_arrow && !object.value_cat.is_glvalue())
            .then(|| arena.fresh_temp_var("bf_object", object.ty, span));
        let addressable = materialized.map_or(base, |v| {
            arena.push_expr(CirExpr {
                kind: E::VarRef(v),
                value_cat: ValueCat::LValue,
                ..object
            })
        });
        let address = object_address(self.types, arena, addressable, is_arrow, span);
        let target_ty =
            self.types
                .bitfield_storage_pointer(record, bitfield_idx, arena.expr(address).ty);
        let CirType::Ptr {
            pointee: object_ty, ..
        } = *self.types.get(target_ty)
        else {
            unreachable!()
        };
        let address = arena.prvalue(
            E::Cast {
                kind: CastKind::BitCast,
                src: address,
                target_ty,
            },
            target_ty,
            span,
        );
        let bf = &self.types.record_layout(record).unwrap().bitfields[bitfield_idx as usize];
        let (word_ty, _, _) = word_types(self.types, bf);
        let storage = Storage {
            types: self.types,
            span,
            object_ty,
            word_ty,
            unit_bits: (8 * self.types.size_of(object_ty)) as u16,
        };
        let save_ptr = rhs.is_some()
            || (bf.packed_byte_span > 1 && storage.unit_bits == 8)
            || expr_has_side_effects(arena, self.types, address);
        let ptr_tmp = save_ptr.then(|| arena.fresh_temp_var("bf_ptr", target_ty, span));
        let ptr = ptr_tmp.map_or(address, |tmp| arena.temp_value(tmp, span));
        let ty = if result.ty.is_known() {
            result.ty
        } else {
            bf.storage_ty
        };
        let mut body = if let Some(rhs) = rhs {
            // Always snapshot a store value before reading the unit. Even a
            // nonvolatile read could alias the store and change its yielded value.
            let rv = ensure_rvalue(self.types, arena, rhs);
            let converted = cast(self.types, arena, rv, bf.storage_ty, span);
            let init = normalize(self.types, arena, converted, bf, span);
            let tmp = arena.fresh_temp_var("bf_value", arena.expr(init).ty, span);
            let saved = arena.temp_value(tmp, span);
            let word = cast(self.types, arena, saved, word_ty, span);
            let stores = storage.access(arena, ptr, bf, Some(word));
            let rhs = cast(self.types, arena, saved, ty, span);
            let comma = arena.prvalue(
                E::Binary {
                    op: BinOp::Comma,
                    lhs: stores,
                    rhs,
                },
                arena.expr(rhs).ty,
                span,
            );
            arena.let_tmp(tmp, init, comma, span)
        } else {
            let loaded = storage.access(arena, ptr, bf, None);
            let normalized = normalize(self.types, arena, loaded, bf, span);
            cast(self.types, arena, normalized, ty, span)
        };
        if let Some(tmp) = ptr_tmp {
            body = arena.let_tmp(tmp, address, body, span);
        }
        if let Some(tmp) = materialized {
            body = arena.let_tmp(tmp, base, body, span);
        }
        body
    }
}

impl CirFolder for DesugarBitfieldPass<'_> {
    fn fold_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        let expr = arena.expr(id);
        match expr.kind {
            E::Assign {
                op: AssignOp::Assign,
                lhs,
                rhs,
            } if matches!(arena.expr(lhs).kind, E::BitfieldAccess { .. }) => {
                self.lower(arena, arena.expr(lhs), Some(rhs), expr)
            }
            E::Cast {
                kind: CastKind::LValueToRValue,
                src,
                ..
            } if matches!(arena.expr(src).kind, E::BitfieldAccess { .. }) => {
                self.lower(arena, arena.expr(src), None, expr)
            }
            E::BitfieldAccess { .. } => self.lower(arena, expr, None, expr),
            // Also accept direct use without a preceding compound-op pass.
            E::Assign { lhs, .. } if matches!(arena.expr(lhs).kind, E::BitfieldAccess { .. }) => {
                let update = DesugarCompoundOpPass::new(self.types).map_expr(arena, id);
                self.fold_expr(arena, update)
            }
            E::Unary { op, operand }
                if op.is_inc_dec()
                    && matches!(arena.expr(operand).kind, E::BitfieldAccess { .. }) =>
            {
                let update = DesugarCompoundOpPass::new(self.types).map_expr(arena, id);
                self.fold_expr(arena, update)
            }
            _ => walk_fold_expr(self, arena, id),
        }
    }
}

/// Owned [`Nanopass`] wrapper around [`DesugarBitfieldPass`].
#[derive(Clone, Copy, Default)]
pub struct OwnedDesugarBitfieldPass;

impl Nanopass for OwnedDesugarBitfieldPass {
    fn isolated_runner(&self) -> Option<crate::nanopass::IsolatedRunner<'_>> {
        Some(Box::new(|arena, types| Self.run_module(arena, types)))
    }

    fn name(&self) -> &'static str {
        "cir-desugar-bitfield"
    }

    fn run_module(&mut self, arena: &mut CirArena, types: &mut T) {
        DesugarBitfieldPass::new(types).run_module(arena);
    }
}
