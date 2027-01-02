//! C++17/20 Semantic Type System, Concrete Entities & Template Substitution Environment.

use crate::hir::{
    HirConstantVar, HirExternFunc, HirFnSig, HirFunc, HirGlobalVar, HirTypeTable, StructId, TypeId,
};
use crate::itanium_mangle::{BuiltinType, FnRefQual, MangleTemplateArg, MangleType, NameSegment};
use gpucc_algebra::{ComputeBackend, SequentialBackend};
use gpucc_ir::constexpr_eval::{ConstEnv, ConstIntKind, ConstVal};
use gpucc_ir::mir::{ExecSpace, InitFiniEntry, SymLinkage};
use rustc_hash::{FxHashMap, FxHashSet};

use super::ast::*;
use super::cursor::join_ns_name;
use super::parser_type::fallback_std_alias_builtin;

pub(super) const MAX_TEMPLATE_INSTANTIATION_DEPTH: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ClassId(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct EnumId(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct FuncInstanceId(pub(super) u32);

#[derive(Clone, Debug)]
pub(super) struct ConcreteEnum {
    pub(super) ns_path: Vec<String>,
    pub(super) enclosing_class: Option<ClassId>,
    pub(super) name: String,
    pub(super) canonical_key: String,
    pub(super) is_scoped: bool,
    pub(super) underlying_ty: BuiltinType,
    pub(super) enumerators: FxHashMap<String, ConstVal>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum ConcreteTemplateArg {
    Type(CxxType),
    Int { ty: BuiltinType, val: i128 },
}

impl ConcreteTemplateArg {
    pub(super) fn to_mangle_arg(
        &self,
        classes: &[ConcreteClass],
        enums: &[ConcreteEnum],
    ) -> MangleTemplateArg {
        match self {
            Self::Type(t) => MangleTemplateArg::Type(t.to_mangle_type(classes, enums)),
            Self::Int { ty, val } => MangleTemplateArg::Integral {
                ty: *ty,
                value: *val,
            },
        }
    }

    pub(super) fn display_key(
        &self,
        classes: &[ConcreteClass],
        enums: &[ConcreteEnum],
    ) -> String {
        match self {
            Self::Type(t) => t.display_key(classes, enums),
            Self::Int { val, .. } => format!("{val}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct CxxFnType {
    pub(super) ret: Box<CxxType>,
    pub(super) params: Vec<CxxType>,
    pub(super) is_variadic: bool,
    pub(super) is_const: bool,
    pub(super) is_volatile: bool,
    pub(super) ref_qual: FnRefQual,
    pub(super) is_noexcept: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum CxxType {
    Builtin(BuiltinType),
    Class(ClassId),
    Enum(EnumId),
    Const(Box<CxxType>),
    Volatile(Box<CxxType>),
    Ptr(Box<CxxType>),
    LValueRef(Box<CxxType>),
    RValueRef(Box<CxxType>),
    Array(Box<CxxType>, u32),
    /// Bare function type `R(Args...) [cv] [ref] [noexcept]`.
    Function(CxxFnType),
    /// Pointer-to-member data (`T C::*`) or member function (`R (C::*)(Args...) [cv] [ref] [noexcept]`).
    MemberPtr {
        class_ty: Box<CxxType>,
        member_ty: Box<CxxType>,
    },
    /// 128-bit SIMD vector (`__attribute__((vector_size(16)))` / `[[gnu::vector_size(16)]]`).
    Vector {
        elem: BuiltinType,
        lanes: u8,
    },
}

/// Rewrite synthetic length-prefixed `\x01Dv<lanes>_<code>\x02` markers emitted through
/// `MangleType::Named` into exact Itanium C++ ABI `<vector-type> ::= Dv <lanes> _ <elem-type>`
/// encodings while preserving `S_` / `S0_` substitution table entries 1:1.
pub(super) fn postprocess_vector_mangling(raw: String) -> String {
    if !raw.as_bytes().contains(&1) {
        return raw;
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 1
            && let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == 2)
        {
            let payload = &raw[i + 1..i + 1 + rel_end];
            let seg_len_str = (payload.len() + 2).to_string();
            if out.ends_with(&seg_len_str) {
                let new_len = out.len() - seg_len_str.len();
                out.truncate(new_len);
            }
            out.push_str(payload);
            i += rel_end + 2;
            continue;
        }
        let ch = raw[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

impl CxxType {
    pub(super) fn void() -> Self {
        Self::Builtin(BuiltinType::Void)
    }

    pub(super) fn bool_ty() -> Self {
        Self::Builtin(BuiltinType::Bool)
    }

    pub(super) fn i32_ty() -> Self {
        Self::Builtin(BuiltinType::Int)
    }

    pub(super) fn vector_info(&self) -> Option<(BuiltinType, u8)> {
        match *self.non_ref().unqualified() {
            CxxType::Vector { elem, lanes } => Some((elem, lanes)),
            _ => None,
        }
    }

    pub(super) fn from_simd_lane_kind(kind: gpucc_ir::mir::simd::SimdLaneKind) -> Self {
        use gpucc_ir::mir::simd::SimdLaneKind;
        match kind {
            SimdLaneKind::I8x16 => Self::Vector {
                elem: BuiltinType::SChar,
                lanes: 16,
            },
            SimdLaneKind::U8x16 => Self::Vector {
                elem: BuiltinType::UChar,
                lanes: 16,
            },
            SimdLaneKind::I16x8 => Self::Vector {
                elem: BuiltinType::Short,
                lanes: 8,
            },
            SimdLaneKind::U16x8 => Self::Vector {
                elem: BuiltinType::UShort,
                lanes: 8,
            },
            SimdLaneKind::I32x4 => Self::Vector {
                elem: BuiltinType::Int,
                lanes: 4,
            },
            SimdLaneKind::U32x4 => Self::Vector {
                elem: BuiltinType::UInt,
                lanes: 4,
            },
            SimdLaneKind::I64x2 => Self::Vector {
                elem: BuiltinType::Long,
                lanes: 2,
            },
            SimdLaneKind::U64x2 => Self::Vector {
                elem: BuiltinType::ULong,
                lanes: 2,
            },
            SimdLaneKind::F32x4 => Self::Vector {
                elem: BuiltinType::Float,
                lanes: 4,
            },
            SimdLaneKind::F64x2 => Self::Vector {
                elem: BuiltinType::Double,
                lanes: 2,
            },
        }
    }

    pub(super) fn simd_lane_kind(&self, char_is_unsigned: bool) -> Option<gpucc_ir::mir::simd::SimdLaneKind> {
        use gpucc_ir::mir::simd::SimdLaneKind;
        let (elem, lanes) = self.vector_info()?;
        match (elem, lanes) {
            (BuiltinType::SChar, 16) => Some(SimdLaneKind::I8x16),
            (BuiltinType::UChar, 16) => Some(SimdLaneKind::U8x16),
            (BuiltinType::Char, 16) => Some(if char_is_unsigned {
                SimdLaneKind::U8x16
            } else {
                SimdLaneKind::I8x16
            }),
            (BuiltinType::Short, 8) => Some(SimdLaneKind::I16x8),
            (BuiltinType::UShort | BuiltinType::Char16, 8) => Some(SimdLaneKind::U16x8),
            (BuiltinType::Int | BuiltinType::WChar, 4) => Some(SimdLaneKind::I32x4),
            (BuiltinType::UInt | BuiltinType::Char32, 4) => Some(SimdLaneKind::U32x4),
            (BuiltinType::Long | BuiltinType::LongLong, 2) => Some(SimdLaneKind::I64x2),
            (BuiltinType::ULong | BuiltinType::ULongLong, 2) => Some(SimdLaneKind::U64x2),
            (BuiltinType::Float, 4) => Some(SimdLaneKind::F32x4),
            (BuiltinType::Double, 2) => Some(SimdLaneKind::F64x2),
            _ => None,
        }
    }

    /// GCC C++ vector relational comparison mask type: signed integer vector of identical lane width & count.
    pub(super) fn vector_cmp_mask_type(&self) -> Option<Self> {
        let (elem, lanes) = self.vector_info()?;
        let mask_elem = match lanes {
            16 => BuiltinType::SChar,
            8 => BuiltinType::Short,
            4 => BuiltinType::Int,
            2 => {
                if matches!(elem, BuiltinType::LongLong | BuiltinType::ULongLong) {
                    BuiltinType::LongLong
                } else {
                    BuiltinType::Long
                }
            }
            _ => return None,
        };
        Some(Self::Vector {
            elem: mask_elem,
            lanes,
        })
    }

    pub(super) fn unqualified(&self) -> &CxxType {
        let mut cur = self;
        while let CxxType::Const(inner) | CxxType::Volatile(inner) = cur {
            cur = inner;
        }
        cur
    }

    pub(super) fn non_ref(&self) -> &CxxType {
        match self {
            CxxType::LValueRef(inner) | CxxType::RValueRef(inner) => inner,
            other => other,
        }
    }

    pub(super) fn decay(&self) -> CxxType {
        match self.non_ref().unqualified() {
            CxxType::Array(elem, _) => CxxType::Ptr(elem.clone()),
            f @ CxxType::Function(_) => CxxType::Ptr(Box::new(f.clone())),
            other => other.clone(),
        }
    }

    pub(super) fn is_member_ptr(&self) -> bool {
        matches!(self.unqualified(), CxxType::MemberPtr { .. })
    }

    pub(super) fn is_member_fn_ptr(&self) -> bool {
        matches!(
            self.unqualified(),
            CxxType::MemberPtr { member_ty, .. } if matches!(member_ty.as_ref(), CxxType::Function(_))
        )
    }

    pub(super) fn is_member_data_ptr(&self) -> bool {
        matches!(
            self.unqualified(),
            CxxType::MemberPtr { member_ty, .. } if !matches!(member_ty.as_ref(), CxxType::Function(_))
        )
    }

    /// True if `self` can have an lvalue/rvalue reference formed to it (`[defns.referenceable]`).
    pub(super) fn is_referenceable(&self) -> bool {
        if self.is_void() {
            return false;
        }
        if let CxxType::Function(ft) = self {
            return !ft.is_const && !ft.is_volatile && ft.ref_qual == FnRefQual::None;
        }
        true
    }

    pub(super) fn is_ref(&self) -> bool {
        matches!(self, CxxType::LValueRef(_) | CxxType::RValueRef(_))
    }

    pub(super) fn is_lvalue_ref(&self) -> bool {
        matches!(self, CxxType::LValueRef(_))
    }

    pub(super) fn is_rvalue_ref(&self) -> bool {
        matches!(self, CxxType::RValueRef(_))
    }

    pub(super) fn is_lvalue_nonconst_ref(&self) -> bool {
        matches!(self, CxxType::LValueRef(inner) if !inner.is_const_qualified())
    }

    pub(super) fn is_const_qualified(&self) -> bool {
        match self {
            CxxType::Const(_) => true,
            CxxType::Volatile(inner) => inner.is_const_qualified(),
            CxxType::Array(elem, _) => elem.is_const_qualified(),
            _ => false,
        }
    }

    pub(super) fn is_volatile_qualified(&self) -> bool {
        match self {
            CxxType::Volatile(_) => true,
            CxxType::Const(inner) => inner.is_volatile_qualified(),
            CxxType::Array(elem, _) => elem.is_volatile_qualified(),
            _ => false,
        }
    }

    /// Apply top-level `const` in canonical form (`Const(Volatile(T))`, propagating into `Array(elem, N)`
    /// per ISO C++17 `[dcl.array]/5`, ignoring `cv` on references per `[dcl.ref]/1`, and ignoring
    /// `cv` on function types per `[dcl.fct]/7`).
    pub(super) fn with_const(self) -> Self {
        if self.is_ref() || self.is_const_qualified() || matches!(self, CxxType::Function(_)) {
            return self;
        }
        match self {
            CxxType::Array(elem, len) => CxxType::Array(Box::new(elem.with_const()), len),
            other => CxxType::Const(Box::new(other)),
        }
    }

    /// Apply top-level `volatile` in canonical form (`Const(Volatile(T))`, propagating into `Array(elem, N)`
    /// per ISO C++17 `[dcl.array]/5`, ignoring `cv` on references per `[dcl.ref]/1`, and ignoring
    /// `cv` on function types per `[dcl.fct]/7`).
    pub(super) fn with_volatile(self) -> Self {
        if self.is_ref() || self.is_volatile_qualified() || matches!(self, CxxType::Function(_)) {
            return self;
        }
        match self {
            CxxType::Array(elem, len) => CxxType::Array(Box::new(elem.with_volatile()), len),
            CxxType::Const(inner) => CxxType::Const(Box::new(inner.with_volatile())),
            other => CxxType::Volatile(Box::new(other)),
        }
    }

    pub(super) fn strip_top_const(&self) -> Option<Self> {
        match self {
            CxxType::Const(inner) => Some((**inner).clone()),
            CxxType::Volatile(inner) => inner
                .strip_top_const()
                .map(|s| CxxType::Volatile(Box::new(s))),
            CxxType::Array(elem, len) => elem
                .strip_top_const()
                .map(|e| CxxType::Array(Box::new(e), *len)),
            _ => None,
        }
    }

    pub(super) fn strip_top_volatile(&self) -> Option<Self> {
        match self {
            CxxType::Volatile(inner) => Some((**inner).clone()),
            CxxType::Const(inner) => inner
                .strip_top_volatile()
                .map(|s| CxxType::Const(Box::new(s))),
            CxxType::Array(elem, len) => elem
                .strip_top_volatile()
                .map(|e| CxxType::Array(Box::new(e), *len)),
            _ => None,
        }
    }

    pub(super) fn is_void(&self) -> bool {
        matches!(self.unqualified(), CxxType::Builtin(BuiltinType::Void))
    }

    pub(super) fn is_bool(&self) -> bool {
        matches!(
            self.non_ref().unqualified(),
            CxxType::Builtin(BuiltinType::Bool)
        )
    }

    pub(super) fn is_float(&self) -> bool {
        matches!(
            self.non_ref().unqualified(),
            CxxType::Builtin(BuiltinType::Float | BuiltinType::Double | BuiltinType::LongDouble)
        )
    }

    pub(super) fn is_double(&self) -> bool {
        matches!(
            self.non_ref().unqualified(),
            CxxType::Builtin(BuiltinType::Double | BuiltinType::LongDouble)
        )
    }

    pub(super) fn is_unsigned_32(&self) -> bool {
        matches!(
            self.non_ref().unqualified(),
            CxxType::Builtin(BuiltinType::UInt | BuiltinType::Char32)
        )
    }

    pub(super) fn is_unsigned_small(&self) -> Option<u32> {
        match self.non_ref().unqualified() {
            CxxType::Builtin(BuiltinType::Bool) => Some(1),
            CxxType::Builtin(BuiltinType::UChar) => Some(8),
            CxxType::Builtin(BuiltinType::UShort | BuiltinType::Char16) => Some(16),
            _ => None,
        }
    }

    pub(super) fn const_int_kind(&self) -> Option<ConstIntKind> {
        Self::const_int_kind_for_target(self, &[], false)
    }

    pub(super) fn const_int_kind_with_enums(&self, enums: &[ConcreteEnum]) -> Option<ConstIntKind> {
        Self::const_int_kind_for_target(self, enums, false)
    }

    pub(super) fn const_int_kind_for_target(
        &self,
        enums: &[ConcreteEnum],
        char_is_unsigned: bool,
    ) -> Option<ConstIntKind> {
        match self.non_ref().unqualified() {
            CxxType::Enum(eid) => enums.get(eid.0 as usize).and_then(|e| {
                CxxType::Builtin(e.underlying_ty).const_int_kind_for_target(&[], char_is_unsigned)
            }),
            CxxType::Builtin(b) => match b {
                BuiltinType::Bool => Some(ConstIntKind::Bool),
                BuiltinType::Char => Some(if char_is_unsigned {
                    ConstIntKind::U8
                } else {
                    ConstIntKind::I8
                }),
                BuiltinType::SChar => Some(ConstIntKind::I8),
                BuiltinType::UChar => Some(ConstIntKind::U8),
                BuiltinType::Short => Some(ConstIntKind::I16),
                BuiltinType::UShort | BuiltinType::Char16 => Some(ConstIntKind::U16),
                BuiltinType::Int | BuiltinType::WChar => Some(ConstIntKind::I32),
                BuiltinType::UInt | BuiltinType::Char32 => Some(ConstIntKind::U32),
                BuiltinType::Long | BuiltinType::LongLong | BuiltinType::Int128 => {
                    Some(ConstIntKind::I64)
                }
                BuiltinType::ULong | BuiltinType::ULongLong | BuiltinType::UInt128 => {
                    Some(ConstIntKind::U64)
                }
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn pmf_hir_type(types: &mut HirTypeTable) -> TypeId {
        types.register_struct(
            "__cxx_pmf16".to_string(),
            vec![
                ("__ptr".to_string(), HirTypeTable::I64),
                ("__adj".to_string(), HirTypeTable::I64),
            ],
            &SequentialBackend,
        )
    }

    pub(super) fn to_hir_type(
        &self,
        types: &mut HirTypeTable,
        classes: &[ConcreteClass],
        enums: &[ConcreteEnum],
    ) -> TypeId {
        match self {
            CxxType::Const(inner) | CxxType::Volatile(inner) => {
                inner.to_hir_type(types, classes, enums)
            }
            CxxType::Ptr(inner) | CxxType::LValueRef(inner) | CxxType::RValueRef(inner) => {
                if let CxxType::Function(ft) = inner.unqualified() {
                    let ret = ft.ret.to_hir_type(types, classes, enums);
                    let params = ft
                        .params
                        .iter()
                        .map(|p| p.to_hir_type(types, classes, enums))
                        .collect();
                    return types.intern_fn_ptr(HirFnSig {
                        ret,
                        params,
                        variadic: ft.is_variadic,
                    });
                }
                let inner_hir = if inner.is_void() {
                    HirTypeTable::I8
                } else {
                    inner.to_hir_type(types, classes, enums)
                };
                types.intern_ptr(inner_hir)
            }
            CxxType::Function(ft) => {
                let ret = ft.ret.to_hir_type(types, classes, enums);
                let params = ft
                    .params
                    .iter()
                    .map(|p| p.to_hir_type(types, classes, enums))
                    .collect();
                types.intern_fn_ptr(HirFnSig {
                    ret,
                    params,
                    variadic: ft.is_variadic,
                })
            }
            CxxType::MemberPtr { member_ty, .. } => {
                if matches!(member_ty.as_ref(), CxxType::Function(_)) {
                    Self::pmf_hir_type(types)
                } else {
                    HirTypeTable::I64
                }
            }
            CxxType::Array(elem, len) => {
                let eh = elem.to_hir_type(types, classes, enums);
                types.intern_array(eh, (*len).max(1))
            }
            CxxType::Vector { elem, lanes } => {
                let eh = CxxType::Builtin(*elem).to_hir_type(types, classes, enums);
                types.intern_vector(eh, *lanes)
            }
            CxxType::Class(cid) => classes[cid.0 as usize].hir_ty,
            CxxType::Enum(eid) => {
                CxxType::Builtin(enums[eid.0 as usize].underlying_ty).to_hir_type(types, classes, enums)
            }
            CxxType::Builtin(b) => match b {
                BuiltinType::Void => HirTypeTable::VOID,
                BuiltinType::Bool | BuiltinType::Char | BuiltinType::SChar => HirTypeTable::I8,
                BuiltinType::UChar => HirTypeTable::U8,
                BuiltinType::Short => HirTypeTable::I16,
                BuiltinType::UShort | BuiltinType::Char16 => HirTypeTable::U16,
                BuiltinType::Int | BuiltinType::WChar => HirTypeTable::I32,
                BuiltinType::UInt | BuiltinType::Char32 => HirTypeTable::U32,
                BuiltinType::Long | BuiltinType::LongLong | BuiltinType::Int128 => {
                    HirTypeTable::I64
                }
                BuiltinType::ULong | BuiltinType::ULongLong | BuiltinType::UInt128 => {
                    HirTypeTable::U64
                }
                BuiltinType::Float => HirTypeTable::F32,
                BuiltinType::Double | BuiltinType::LongDouble => HirTypeTable::F64,
                BuiltinType::Nullptr => types.intern_ptr(HirTypeTable::I8),
                BuiltinType::Auto => HirTypeTable::I32,
            },
        }
    }

    pub(super) fn to_mangle_type(
        &self,
        classes: &[ConcreteClass],
        enums: &[ConcreteEnum],
    ) -> MangleType {
        match self {
            CxxType::Builtin(b) => MangleType::Builtin(*b),
            CxxType::Const(inner) => {
                MangleType::Const(Box::new(inner.to_mangle_type(classes, enums)))
            }
            CxxType::Volatile(inner) => {
                MangleType::Volatile(Box::new(inner.to_mangle_type(classes, enums)))
            }
            CxxType::Ptr(inner) => {
                MangleType::Ptr(Box::new(inner.to_mangle_type(classes, enums)))
            }
            CxxType::Array(inner, len) => MangleType::Array {
                len: (*len > 0).then_some(*len),
                elem: Box::new(inner.to_mangle_type(classes, enums)),
            },
            CxxType::Function(ft) => MangleType::Function {
                ret: Box::new(ft.ret.to_mangle_type(classes, enums)),
                params: ft
                    .params
                    .iter()
                    .map(|p| p.to_mangle_type(classes, enums))
                    .collect(),
                is_variadic: ft.is_variadic,
                is_const: ft.is_const,
                is_volatile: ft.is_volatile,
                ref_qual: ft.ref_qual,
                is_noexcept: ft.is_noexcept,
            },
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => MangleType::MemberPtr {
                class_ty: Box::new(class_ty.to_mangle_type(classes, enums)),
                member_ty: Box::new(member_ty.to_mangle_type(classes, enums)),
            },
            CxxType::LValueRef(inner) => {
                MangleType::LValueRef(Box::new(inner.to_mangle_type(classes, enums)))
            }
            CxxType::RValueRef(inner) => {
                MangleType::RValueRef(Box::new(inner.to_mangle_type(classes, enums)))
            }
            CxxType::Class(cid) => {
                MangleType::Named(classes[cid.0 as usize].mangle_segments(classes, enums))
            }
            CxxType::Enum(eid) => {
                let en = &enums[eid.0 as usize];
                let mut segs: Vec<NameSegment> = if let Some(cid) = en.enclosing_class {
                    classes[cid.0 as usize].mangle_segments(classes, enums)
                } else {
                    en.ns_path
                        .iter()
                        .map(|s| NameSegment::ident(s.clone()))
                        .collect()
                };
                segs.push(NameSegment::ident(en.name.clone()));
                MangleType::Named(segs)
            }
            CxxType::Vector { elem, lanes } => MangleType::Named(vec![NameSegment::ident(
                format!("\x01Dv{lanes}_{}\x02", elem.mangle_code()),
            )]),
        }
    }

    pub(super) fn display_key(
        &self,
        classes: &[ConcreteClass],
        enums: &[ConcreteEnum],
    ) -> String {
        match self {
            CxxType::Builtin(b) => b.mangle_code().to_string(),
            CxxType::Class(cid) => classes[cid.0 as usize].canonical_key.clone(),
            CxxType::Enum(eid) => enums[eid.0 as usize].canonical_key.clone(),
            CxxType::Const(inner) => format!("const {}", inner.display_key(classes, enums)),
            CxxType::Volatile(inner) => format!("volatile {}", inner.display_key(classes, enums)),
            CxxType::Ptr(inner) => format!("{}*", inner.display_key(classes, enums)),
            CxxType::LValueRef(inner) => format!("{}&", inner.display_key(classes, enums)),
            CxxType::RValueRef(inner) => format!("{}&&", inner.display_key(classes, enums)),
            CxxType::Array(inner, len) => format!("{}[{len}]", inner.display_key(classes, enums)),
            CxxType::Function(ft) => {
                let ps: Vec<String> = ft
                    .params
                    .iter()
                    .map(|p| p.display_key(classes, enums))
                    .collect();
                let var = if ft.is_variadic { ",..." } else { "" };
                let c = if ft.is_const { " const" } else { "" };
                let v = if ft.is_volatile { " volatile" } else { "" };
                let rq = match ft.ref_qual {
                    FnRefQual::None => "",
                    FnRefQual::LValue => " &",
                    FnRefQual::RValue => " &&",
                };
                let ne = if ft.is_noexcept { " noexcept" } else { "" };
                format!(
                    "{}({}{var}){c}{v}{rq}{ne}",
                    ft.ret.display_key(classes, enums),
                    ps.join(",")
                )
            }
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => format!(
                "{} {}::*",
                member_ty.display_key(classes, enums),
                class_ty.display_key(classes, enums)
            ),
            CxxType::Vector { elem, lanes } => format!("__vec<{lanes},{}>", elem.mangle_code()),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct TemplateSubstEnv {
    pub(super) types: FxHashMap<String, CxxType>,
    pub(super) nttps: FxHashMap<String, (BuiltinType, i128)>,
    pub(super) type_packs: FxHashMap<String, Vec<CxxType>>,
    pub(super) nttp_packs: FxHashMap<String, Vec<(BuiltinType, i128)>>,
    pub(super) pack_vars: FxHashMap<String, Vec<String>>,
}

impl TemplateSubstEnv {
    pub(super) fn to_constexpr_locals(&self) -> FxHashMap<String, ConstVal> {
        let mut map = FxHashMap::default();
        for (k, &(bty, val)) in &self.nttps {
            let ck = CxxType::Builtin(bty)
                .const_int_kind()
                .unwrap_or(ConstIntKind::I64);
            map.insert(k.clone(), ConstVal::typed_int(val, ck));
        }
        map
    }
}

/// One virtual function slot in a polymorphic class's primary Itanium `_ZTV...` vtable
/// (relative to `vptr == &_ZTV... + 16`).
#[derive(Clone, Debug)]
pub(super) struct VirtualSlot {
    pub(super) method_name: String,
    pub(super) is_dtor: bool,
    pub(super) is_deleting_dtor_slot: bool,
    pub(super) is_const_method: bool,
    pub(super) is_pure: bool,
    pub(super) is_final: bool,
    pub(super) ret_cxx_ty: CxxType,
    pub(super) param_cxx_tys: Vec<CxxType>,
    pub(super) target_mangled_sym: Option<String>,
    pub(super) target_inst: Option<FuncInstanceId>,
}

/// Location of a possibly injected member within its declaring class. The
/// final HIR field index (including the bitfield tag) belongs to `record`,
/// not necessarily to the outer class used for lookup and member pointers.
#[derive(Clone, Copy)]
pub(super) struct FieldLocation {
    pub(super) record: ClassId,
    pub(super) record_offset: u32,
    pub(super) index: u16,
}

impl FieldLocation {
    pub(super) fn is_bitfield(self) -> bool {
        self.index & crate::hir::BITFIELD_MEMBER_FLAG != 0
    }
}

#[derive(Clone, Debug)]
pub(super) struct ConcreteClass {
    pub(super) ns_path: Vec<String>,
    pub(super) enclosing_class: Option<ClassId>,
    pub(super) name: String,
    pub(super) is_union: bool,
    pub(super) is_final: bool,
    /// Non-primary direct base subobjects in declaration order, with byte
    /// offsets. Dynamic multiple inheritance needs secondary vtables and is
    /// diagnosed before layout. Empty bases need no HIR storage.
    pub(super) secondary_bases: Vec<(ClassId, u32)>,
    pub(super) nonpublic_bases: Vec<ClassId>,
    /// The virtual bases of an imported specialization are placed once,
    /// after the non-virtual portion of the complete object (Itanium §2.4).
    pub(super) virtual_bases: Vec<(ClassId, u32)>,
    pub(super) base_class: Option<ClassId>,
    /// Byte offset of `base_class` inside `hir_ty` (`0` under EBO or shared `vptr`, `8` when
    /// `Derived` introduces the first `vptr` at offset `0` above a non-empty non-polymorphic `Base`).
    pub(super) base_byte_offset: u32,
    /// First `HirStructDef` field index of this class's own `fields` (after optional `__vptr` and `__base`).
    pub(super) first_own_hir_field_idx: u16,
    pub(super) is_polymorphic: bool,
    pub(super) has_virtual_dtor: bool,
    pub(super) has_user_dtor: bool,
    pub(super) has_deleted_dtor: bool,
    pub(super) vtable_symbol: Option<String>,
    pub(super) vtable_slots: Vec<VirtualSlot>,
    pub(super) targs: Option<Vec<ConcreteTemplateArg>>,
    pub(super) canonical_key: String,
    pub(super) hir_ty: TypeId,
    pub(super) struct_id: StructId,
    pub(super) fields: Vec<(String, CxxType, Option<CxxExpr>)>,
    /// Encoded HIR field / bitfield index for each entry in `fields`
    /// (regular `HirStructDef.fields` index or `BITFIELD_MEMBER_FLAG | bf_idx`).
    pub(super) field_hir_indices: Vec<u16>,
    pub(super) is_packed: bool,
    pub(super) has_bitfields: bool,
    pub(super) static_consts: FxHashMap<String, (CxxType, ConstVal)>,
    pub(super) type_aliases: FxHashMap<String, CxxType>,
    pub(super) deferred_aliases: FxHashMap<String, CxxTypeExpr>,
    pub(super) member_alias_alignments: FxHashMap<String, (u32, bool)>,
    pub(super) alias_templates: Vec<(Vec<CxxTemplateParam>, String, CxxTypeExpr)>,
    pub(super) member_enums: FxHashMap<String, EnumId>,
    pub(super) dtor_inst: Option<FuncInstanceId>,
    pub(super) dtor_mangled_d1: Option<String>,
    pub(super) dtor_mangled_d2: Option<String>,
    pub(super) using_members: Vec<String>,
    pub(super) method_ast_ids: Vec<usize>,
    pub(super) subst_env: TemplateSubstEnv,
    /// Members and methods are fully registered (special-member facts may be cached).
    pub(super) is_complete: bool,
    /// Cached copy / move constructor facts (see `CxxCompiler::class_copy_info`).
    pub(super) copy_info: Option<ClassCopyInfo>,
}

/// Which user-provided copy / move constructors a class has (`func_asts` indices), and whether
/// copying it runs user code at all (its own constructor or a by-value member's / base's).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ClassCopyInfo {
    pub(super) copy_ctor: Option<usize>,
    pub(super) move_ctor: Option<usize>,
    pub(super) copy_deleted: bool,
    pub(super) move_deleted: bool,
    pub(super) nontrivial: bool,
}

impl ConcreteClass {
    pub(super) fn direct_base_offsets(&self) -> impl DoubleEndedIterator<Item = (ClassId, u32)> + '_ {
        self.base_class.into_iter().map(|id| (id, self.base_byte_offset))
            .chain(self.secondary_bases.iter().copied())
    }

    pub(super) fn direct_bases(&self) -> impl DoubleEndedIterator<Item = ClassId> + '_ {
        self.direct_base_offsets().map(|(id, _)| id)
    }

    pub(super) fn mangle_segments(
        &self,
        classes: &[ConcreteClass],
        enums: &[ConcreteEnum],
    ) -> Vec<NameSegment> {
        // Itanium §5.1.8 standard substitutions for concrete narrow streams.
        // Use the same escaped ABI token as for the vector type spelling.
        if self.ns_path == ["std"]
            && let Some([ConcreteTemplateArg::Type(CxxType::Builtin(BuiltinType::Char)),
                ConcreteTemplateArg::Type(CxxType::Class(traits))]) = self.targs.as_deref()
            && let traits = &classes[traits.0 as usize]
            && traits.name == "char_traits" && traits.ns_path == ["std"]
            && matches!(traits.targs.as_deref(), Some([ConcreteTemplateArg::Type(
                CxxType::Builtin(BuiltinType::Char))]))
        {
            let short = match self.name.as_str() {
                "basic_ostream" => Some("So"),
                "basic_istream" => Some("Si"),
                "basic_iostream" => Some("Sd"),
                _ => None,
            };
            if let Some(code) = short {
                return vec![NameSegment::ident(format!("\x01{code}\x02"))];
            }
        }
        let mut segs: Vec<NameSegment> = if let Some(ecid) = self.enclosing_class {
            classes[ecid.0 as usize].mangle_segments(classes, enums)
        } else {
            self.ns_path
                .iter()
                .map(|s| NameSegment::ident(s.clone()))
                .collect()
        };
        if let Some(targs) = &self.targs {
            let margs = targs
                .iter()
                .map(|a| a.to_mangle_arg(classes, enums))
                .collect();
            if self.ns_path == ["std"] && self.name == "allocator" && targs.len() == 1 {
                if let ConcreteTemplateArg::Type(CxxType::Builtin(elem)) = targs[0] {
                    // The standard abbreviation `Sa` is not itself a
                    // substitution candidate. Register just the complete type.
                    let code = elem.mangle_code();
                    return vec![NameSegment::ident(format!("\x01SaI{code}E\x02"))];
                }
                return vec![NameSegment::ident_with_targs("\x01Sa\x02", margs)];
            }
            segs.push(NameSegment::ident_with_targs(self.name.clone(), margs));
        } else {
            segs.push(NameSegment::ident(self.name.clone()));
        }
        segs
    }

    /// A destructor exists: user-provided, or implicit because a base/member has one.
    pub(super) fn has_nontrivial_dtor(&self) -> bool {
        self.dtor_mangled_d1.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParamAbi {
    Scalar(TypeId),
    /// Trivially-copyable struct passed directly by the target's native struct ABI
    /// (`CallArgStruct` / `ParamStructCopy` on AArch64, x86-64, and PTX).
    TrivialByValStruct(TypeId),
    /// Non-trivial C++ class (Itanium C++ ABI §3.1.1): passed by invisible reference
    /// (pointer to caller-owned temporary copy destroyed by caller).
    IndirectStruct { struct_ty: TypeId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RetAbi {
    Void,
    Scalar(TypeId),
    /// Trivially-copyable struct of `1..=16` bytes returned in target ABI registers
    /// (AAPCS64 `x0`+`x1` or HFA `s0..s3`/`d0..d1`; SysV `%rax`+`%rdx`/`%xmm0`+`%xmm1`; PTX `.param .b8[]`).
    RegStruct { struct_ty: TypeId },
    /// Non-trivial C++ class (any size) OR `> 16`-byte trivial struct: hidden `sret` pointer
    /// (`x8` on AAPCS64, `%rdi`+`%rax` on SysV AMD64).
    SretPtr { struct_ty: TypeId },
}

#[derive(Clone, Debug)]
pub(super) struct FuncInstance {
    pub(super) ast_idx: usize,
    pub(super) enclosing_class: Option<ClassId>,
    pub(super) mangled_name: String,
    pub(super) secondary_alias_name: Option<String>, // `C2` for constructors, `D2` for destructors!
    pub(super) exec_space: ExecSpace,
    pub(super) has_explicit_exec_space: bool,
    pub(super) launch_bounds: Option<(u32, Option<u32>)>,
    pub(super) linkage: SymLinkage,
    pub(super) has_this: bool,
    pub(super) is_const_method: bool,
    pub(super) vtable_slot_idx: Option<u16>,
    pub(super) ret_cxx_ty: CxxType,
    pub(super) param_cxx_tys: Vec<CxxType>, // user-level params (excluding `this` and `__sret`)
    pub(super) expanded_param_names: Vec<String>,
    pub(super) ret_abi: RetAbi,
    pub(super) this_hir_ty: Option<TypeId>,
    pub(super) param_abis: Vec<ParamAbi>,
    pub(super) subst_env: TemplateSubstEnv,
    pub(super) has_body: bool,
    /// Length of the chain of instantiations that first requested this instance while lowering
    /// function bodies (`0` for everything queued up front).
    pub(super) inst_depth: u32,
}

pub(super) struct CxxCompiler<B: ComputeBackend> {
    pub(super) backend: B,
    pub(super) substitutions: Vec<super::substitution::Checkpoint>,
    pub(super) undo: Vec<super::substitution::Undo>,
    /// Target C++ ABI flag (`true` on `aarch64-linux` IHI0059 + unsigned `char`; `false` on `x86_64-linux` SysV + signed `char`).
    pub(super) is_aarch64: bool,
    pub(super) types: HirTypeTable,
    pub(super) const_env: ConstEnv,
    pub(super) rodata_strings: Vec<String>,
    pub(super) globals: Vec<HirGlobalVar>,
    pub(super) ctors: Vec<InitFiniEntry>,
    pub(super) dtors: Vec<InitFiniEntry>,
    pub(super) cxx_global_vars: Vec<(String, CxxType, TypeId)>,
    pub(super) cxx_global_var_by_fq: FxHashMap<String, u32>,
    pub(super) pending_extern_vars: FxHashMap<String, CxxGlobalVarAst>,
    pub(super) constant_vars: Vec<HirConstantVar>,
    pub(super) constant_var_cxx_tys: Vec<CxxType>,
    pub(super) constant_var_by_fq: FxHashMap<String, u32>,
    pub(super) has_cuda_launches: bool,

    // Parsed AST repositories
    pub(super) class_asts: Vec<CxxClassAst>,
    pub(super) class_groups: FxHashMap<String, Vec<usize>>, // fq_name -> indices in `class_asts`
    // Nested class templates are scoped to an enclosing *specialization*.
    pub(super) class_template_owners: FxHashMap<String, ClassId>,
    pub(super) func_specializations: FxHashMap<String, Vec<(usize, Option<Vec<CxxTemplateArgExpr>>)>>,
    pub(super) extern_functions: FxHashMap<String, Vec<ExplicitFuncInstAst>>,
    pub(super) extern_classes: Vec<(Vec<String>, CxxQualName)>,
    pub(super) func_asts: Vec<CxxFuncAst>,
    pub(super) func_by_short_name: FxHashMap<String, Vec<usize>>,
    pub(super) func_friend_class: FxHashMap<usize, ClassId>,
    pub(super) alias_asts: FxHashMap<String, CxxAliasAst>,
    pub(super) resolved_aliases: FxHashMap<String, CxxType>,
    /// Explicit alignment override `(align_bytes, allow_underalign)` attached to a `typedef` / `using` alias.
    pub(super) alias_alignments: FxHashMap<String, (u32, bool)>,
    pub(super) concept_asts: FxHashMap<String, CxxConceptAst>,
    pub(super) var_template_asts: Vec<CxxVarTemplateAst>,
    pub(super) var_template_groups: FxHashMap<String, Vec<usize>>,
    pub(super) var_template_cache: FxHashMap<(String, Vec<ConcreteTemplateArg>), (CxxType, ConstVal)>,
    pub(super) using_namespaces: FxHashMap<String, Vec<Vec<String>>>,
    pub(super) using_funcs: FxHashMap<String, Vec<(Vec<String>, String)>>,
    /// Namespace-scope `constexpr` objects of class type: fq name -> (type, initializer).
    pub(super) global_class_consts: FxHashMap<String, (CxxType, CxxExpr)>,
    /// Return type of the constexpr function body currently being bridged (`return {};`).
    pub(super) constexpr_ret_ty: Option<CxxType>,
    /// Declared type of `const_env` constants whose type is not implied by their value
    /// (enumerators keep their enumeration type for overload resolution).
    pub(super) const_decl_tys: FxHashMap<String, CxxType>,
    /// Classes with no linkage (lambda closure types): anything instantiated over them is
    /// TU-local, because another TU can hold a different type under the same internal name.
    pub(super) tu_local_classes: FxHashSet<ClassId>,
    /// Parameters of the function whose declared return type is being substituted
    /// (`auto f(T a, U b) -> decltype(a + b)`), with the class context they belong to.
    pub(super) fn_param_scope: Option<(Option<ClassId>, FxHashMap<String, CxxType>)>,

    // Concrete monomorphized entities
    pub(super) classes: Vec<ConcreteClass>,
    /// Imported virtual-base classes named through pointers by a base while
    /// that base is still incomplete. Finish their layout when it completes.
    pub(super) pending_base_layouts: FxHashMap<ClassId, Vec<(ClassId, Vec<crate::hir::HirAggMemberSpec>)>>,
    pub(super) class_cache: FxHashMap<(String, Option<Vec<ConcreteTemplateArg>>), ClassId>,
    pub(super) enums: Vec<ConcreteEnum>,
    pub(super) enum_by_fq: FxHashMap<String, EnumId>,
    pub(super) func_instances: Vec<FuncInstance>,
    pub(super) func_inst_by_key: FxHashMap<String, FuncInstanceId>,
    pub(super) pending_func_queue: Vec<FuncInstanceId>,
    pub(super) lowered_funcs: Vec<HirFunc>,
    pub(super) extern_funcs: Vec<HirExternFunc>,
    pub(super) seen_externs: FxHashSet<String>,
    pub(super) emitted_vtables: FxHashSet<String>,
    pub(super) emitted_rtti: FxHashSet<String>,

    // Monomorphization & lambda counters
    pub(super) total_template_calls: usize,
    pub(super) unique_template_insts: Vec<String>,
    pub(super) lambda_counter: u32,

    /// Instantiations currently in progress on the compiler's call stack.
    pub(super) inst_nest_depth: u32,
    /// `inst_depth` of the function instance whose body the worklist is lowering right now.
    pub(super) lowering_inst_depth: Option<u32>,
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    pub(super) fn new_with_target(backend: B, is_aarch64: bool) -> Self {
        let mut types = HirTypeTable::new();
        types.char_is_unsigned = is_aarch64;
        let mut this = Self {
            backend,
            substitutions: Vec::new(),
            undo: Vec::new(),
            is_aarch64,
            types,
            const_env: ConstEnv::new(),
            rodata_strings: Vec::new(),
            globals: Vec::new(),
            ctors: Vec::new(),
            dtors: Vec::new(),
            cxx_global_vars: Vec::new(),
            cxx_global_var_by_fq: FxHashMap::default(),
            pending_extern_vars: FxHashMap::default(),
            constant_vars: Vec::new(),
            constant_var_cxx_tys: Vec::new(),
            constant_var_by_fq: FxHashMap::default(),
            has_cuda_launches: false,
            class_asts: Vec::new(),
            class_groups: FxHashMap::default(),
            class_template_owners: FxHashMap::default(),
            func_specializations: FxHashMap::default(),
            extern_functions: FxHashMap::default(),
            extern_classes: Vec::new(),
            func_asts: Vec::new(),
            func_by_short_name: FxHashMap::default(),
            func_friend_class: FxHashMap::default(),
            alias_asts: FxHashMap::default(),
            resolved_aliases: FxHashMap::default(),
            alias_alignments: FxHashMap::default(),
            concept_asts: FxHashMap::default(),
            var_template_asts: Vec::new(),
            var_template_groups: FxHashMap::default(),
            var_template_cache: FxHashMap::default(),
            using_namespaces: FxHashMap::default(),
            using_funcs: FxHashMap::default(),
            global_class_consts: FxHashMap::default(),
            constexpr_ret_ty: None,
            const_decl_tys: FxHashMap::default(),
            tu_local_classes: FxHashSet::default(),
            fn_param_scope: None,
            classes: Vec::new(),
            pending_base_layouts: FxHashMap::default(),
            class_cache: FxHashMap::default(),
            enums: Vec::new(),
            enum_by_fq: FxHashMap::default(),
            func_instances: Vec::new(),
            func_inst_by_key: FxHashMap::default(),
            pending_func_queue: Vec::new(),
            lowered_funcs: Vec::new(),
            extern_funcs: Vec::new(),
            seen_externs: FxHashSet::default(),
            emitted_vtables: FxHashSet::default(),
            emitted_rtti: FxHashSet::default(),
            total_template_calls: 0,
            unique_template_insts: Vec::new(),
            lambda_counter: 0,
            inst_nest_depth: 0,
            lowering_inst_depth: None,
        };
        if is_aarch64 {
            this.register_builtin_aarch64_neon_cxx_types();
        }
        this
    }

    fn register_builtin_aarch64_neon_cxx_types(&mut self) {
        use gpucc_ir::mir::simd::SimdLaneKind;
        crate::simd::register_builtin_neon_types(&mut self.types);

        let q_specs: &[(&str, BuiltinType, u8)] = &[
            ("int8x16_t", BuiltinType::SChar, 16),
            ("poly8x16_t", BuiltinType::UChar, 16),
            ("uint8x16_t", BuiltinType::UChar, 16),
            ("int16x8_t", BuiltinType::Short, 8),
            ("poly16x8_t", BuiltinType::UShort, 8),
            ("uint16x8_t", BuiltinType::UShort, 8),
            ("int32x4_t", BuiltinType::Int, 4),
            ("uint32x4_t", BuiltinType::UInt, 4),
            ("int64x2_t", BuiltinType::Long, 2),
            ("poly64x2_t", BuiltinType::ULong, 2),
            ("uint64x2_t", BuiltinType::ULong, 2),
            ("float32x4_t", BuiltinType::Float, 4),
            ("float64x2_t", BuiltinType::Double, 2),
        ];
        let mut q_cxx: FxHashMap<&str, CxxType> = FxHashMap::default();
        for &(nm, elem, lanes) in q_specs {
            let vty = CxxType::Vector { elem, lanes };
            self.cache_alias(nm.to_string(), vty.clone());
            q_cxx.insert(nm, vty);
        }

        for dname in [
            "int8x8_t",
            "poly8x8_t",
            "uint8x8_t",
            "int16x4_t",
            "poly16x4_t",
            "uint16x4_t",
            "int32x2_t",
            "uint32x2_t",
            "int64x1_t",
            "poly64x1_t",
            "uint64x1_t",
            "float32x2_t",
            "float64x1_t",
        ] {
            self.cache_alias(dname.to_string(), CxxType::Builtin(BuiltinType::ULong));
        }

        for &(base_name, base_q, lkind) in &[
            ("int8x16", "int8x16_t", SimdLaneKind::I8x16),
            ("uint8x16", "uint8x16_t", SimdLaneKind::U8x16),
            ("int16x8", "int16x8_t", SimdLaneKind::I16x8),
            ("uint16x8", "uint16x8_t", SimdLaneKind::U16x8),
            ("int32x4", "int32x4_t", SimdLaneKind::I32x4),
            ("uint32x4", "uint32x4_t", SimdLaneKind::U32x4),
            ("int64x2", "int64x2_t", SimdLaneKind::I64x2),
            ("uint64x2", "uint64x2_t", SimdLaneKind::U64x2),
            ("float32x4", "float32x4_t", SimdLaneKind::F32x4),
            ("float64x2", "float64x2_t", SimdLaneKind::F64x2),
        ] {
            let elem_vty = q_cxx[base_q].clone();
            let hir_vty = crate::simd::intern_hir_type(lkind, &mut self.types);
            for count in [2u32, 3, 4] {
                let tuple_td = format!("{base_name}x{count}_t");
                let hir_ty = self
                    .types
                    .typedefs
                    .get(&tuple_td)
                    .copied()
                    .unwrap_or_else(|| {
                        let arr_ty = self.types.intern_array(hir_vty, count);
                        self.types.register_struct_with_members(
                            format!("__neon_{tuple_td}"),
                            vec![crate::hir::HirAggMemberSpec::Regular(
                                "val".to_string(),
                                arr_ty,
                            )],
                            &SequentialBackend,
                        )
                    });
                let crate::hir::HirType::Struct(sid) = *self.types.get(hir_ty) else {
                    continue;
                };
                let cid = ClassId(self.classes.len() as u32);
                self.classes.push(ConcreteClass {
                    ns_path: Vec::new(),
                    enclosing_class: None,
                    name: tuple_td.clone(),
                    is_union: false,
                    is_final: false,
                    secondary_bases: Vec::new(),
                    nonpublic_bases: Vec::new(),
                    virtual_bases: Vec::new(),
                    base_class: None,
                    base_byte_offset: 0,
                    first_own_hir_field_idx: 0,
                    is_polymorphic: false,
                    has_virtual_dtor: false,
                    has_user_dtor: false,
                    has_deleted_dtor: false,
                    vtable_symbol: None,
                    vtable_slots: Vec::new(),
                    targs: None,
                    canonical_key: tuple_td.clone(),
                    hir_ty,
                    struct_id: sid,
                    fields: vec![(
                        "val".to_string(),
                        CxxType::Array(Box::new(elem_vty.clone()), count),
                        None,
                    )],
                    field_hir_indices: vec![0],
                    is_packed: false,
                    has_bitfields: false,
                    static_consts: FxHashMap::default(),
                    type_aliases: FxHashMap::default(),
                    deferred_aliases: FxHashMap::default(),
                    member_alias_alignments: FxHashMap::default(),
                    alias_templates: Vec::new(),
                    member_enums: FxHashMap::default(),
                    dtor_inst: None,
                    dtor_mangled_d1: None,
                    dtor_mangled_d2: None,
                    using_members: Vec::new(),
                    method_ast_ids: Vec::new(),
                    subst_env: TemplateSubstEnv::default(),
                    is_complete: true,
                    copy_info: Some(ClassCopyInfo::default()),
                });
                self.cache_alias(tuple_td.clone(), CxxType::Class(cid));
                self.cache_class((tuple_td, None), cid);
            }
        }
    }

    /// Ensure the builtin 12-byte CUDA `dim3 { uint32_t x = 1, y = 1, z = 1; }` `ConcreteClass`
    /// is available whenever the TU itself did not define a custom `struct dim3`.
    pub(super) fn ensure_builtin_dim3_class(&mut self) {
        if self.class_groups.contains_key("dim3") || self.class_cache.contains_key(&("dim3".to_string(), None)) {
            return;
        }
        let Some((dim3_sid, dim3_tid)) = self.types.dim3_struct_and_type() else {
            return;
        };
        let one_u32 = Some(CxxExpr::IntLit {
            val: 1,
            builtin: BuiltinType::UInt,
        });
        let u32_cxx = CxxType::Builtin(BuiltinType::UInt);
        let cid = ClassId(self.classes.len() as u32);
        self.classes.push(ConcreteClass {
            ns_path: Vec::new(),
            enclosing_class: None,
            name: "dim3".to_string(),
            is_union: false,
            is_final: false,
            secondary_bases: Vec::new(),
            nonpublic_bases: Vec::new(),
            virtual_bases: Vec::new(),
            base_class: None,
            base_byte_offset: 0,
            first_own_hir_field_idx: 0,
            is_polymorphic: false,
            has_virtual_dtor: false,
            has_user_dtor: false,
            has_deleted_dtor: false,
            vtable_symbol: None,
            vtable_slots: Vec::new(),
            targs: None,
            canonical_key: "dim3".to_string(),
            hir_ty: dim3_tid,
            struct_id: dim3_sid,
            fields: vec![
                ("x".to_string(), u32_cxx.clone(), one_u32.clone()),
                ("y".to_string(), u32_cxx.clone(), one_u32.clone()),
                ("z".to_string(), u32_cxx, one_u32),
            ],
            field_hir_indices: vec![0, 1, 2],
            is_packed: false,
            has_bitfields: false,
            static_consts: FxHashMap::default(),
            type_aliases: FxHashMap::default(),
            deferred_aliases: FxHashMap::default(),
            member_alias_alignments: FxHashMap::default(),
            alias_templates: Vec::new(),
            member_enums: FxHashMap::default(),
            dtor_inst: None,
            dtor_mangled_d1: None,
            dtor_mangled_d2: None,
            using_members: Vec::new(),
            method_ast_ids: Vec::new(),
            subst_env: TemplateSubstEnv::default(),
            is_complete: true,
            copy_info: Some(ClassCopyInfo::default()),
        });
        self.cache_class(("dim3".to_string(), None), cid);
    }

    /// Enter one level of template instantiation, failing cleanly at the depth limit.
    pub(super) fn enter_instantiation(&mut self, what: &str) -> Result<(), String> {
        if self.inst_nest_depth >= MAX_TEMPLATE_INSTANTIATION_DEPTH {
            return Err(format!(
                "template instantiation depth exceeds maximum of {MAX_TEMPLATE_INSTANTIATION_DEPTH} while instantiating `{what}`"
            ));
        }
        self.inst_nest_depth += 1;
        Ok(())
    }

    /// Candidate namespace prefixes to search from `ns` outwards (`a::b` -> `a::b`, `a`, `""` + `using namespace`).
    pub(super) fn search_namespaces(&self, ns: &[String]) -> Vec<Vec<String>> {
        let mut prefixes = Vec::new();
        for len in (0..=ns.len()).rev() {
            let p = ns[..len].to_vec();
            let key = p.join("::");
            prefixes.push(p);
            if let Some(imported) = self.using_namespaces.get(&key) {
                for imp in imported {
                    if !prefixes.contains(imp) {
                        prefixes.push(imp.clone());
                    }
                }
            }
        }
        prefixes
    }

    pub(super) fn resolve_class_group_fq(
        &self,
        ns: &[String],
        qname: &CxxQualName,
        class_part_len: usize,
    ) -> Option<String> {
        let rel_parts: Vec<&str> = qname.segments[..class_part_len]
            .iter()
            .map(|(s, _)| s.as_str())
            .collect();
        let rel = rel_parts.join("::");
        let searched = if qname.global_root { vec![Vec::new()] } else { self.search_namespaces(ns) };
        for pfx in &searched {
            let cand = join_ns_name(pfx, &rel);
            if self.class_groups.contains_key(&cand) {
                return Some(cand);
            }
            if let Some((parent, member)) = cand.rsplit_once("::")
                && let Some(imports) = self.using_namespaces.get(parent)
            {
                for imported in imports {
                    let candidate = join_ns_name(imported, member);
                    if self.class_groups.contains_key(&candidate) {
                        return Some(candidate);
                    }
                }
            }
        }
        // Using-declarations naming a class template (`using std::pair;` then `pair<int, int>`).
        let first = rel_parts.first().copied().unwrap_or("");
        for pfx in &searched {
            let Some(decls) = self.using_funcs.get(&pfx.join("::")) else {
                continue;
            };
            for (target_ns, name) in decls {
                if name != first {
                    continue;
                }
                for outer in self.search_namespaces(pfx) {
                    let mut full = outer;
                    full.extend(target_ns.iter().cloned());
                    let cand = join_ns_name(&full, &rel);
                    if self.class_groups.contains_key(&cand) {
                        return Some(cand);
                    }
                }
            }
        }
        None
    }

    pub(super) fn resolve_enum_fq(
        &self,
        ns: &[String],
        rel: &str,
        global_root: bool,
    ) -> Option<EnumId> {
        if global_root {
            return self.enum_by_fq.get(rel).copied();
        }
        for pfx in self.search_namespaces(ns) {
            let cand = join_ns_name(&pfx, rel);
            if let Some(&eid) = self.enum_by_fq.get(&cand) {
                return Some(eid);
            }
        }
        None
    }

    pub(super) fn resolve_constant_var_fq(
        &self,
        ns: &[String],
        rel: &str,
        global_root: bool,
    ) -> Option<u32> {
        if global_root {
            return self.constant_var_by_fq.get(rel).copied();
        }
        for pfx in self.search_namespaces(ns) {
            let cand = join_ns_name(&pfx, rel);
            if let Some(&idx) = self.constant_var_by_fq.get(&cand) {
                return Some(idx);
            }
        }
        None
    }

    pub(super) fn resolve_cxx_global_var_fq(
        &mut self,
        ns: &[String],
        rel: &str,
        global_root: bool,
    ) -> Result<Option<u32>, String> {
        let search = if global_root { vec![Vec::new()] } else { self.search_namespaces(ns) };
        for pfx in search {
            let cand = join_ns_name(&pfx, rel);
            if let Some(&idx) = self.cxx_global_var_by_fq.get(&cand) {
                return Ok(Some(idx));
            }
            if let Some(var) = self.take_pending_extern(&cand) {
                self.before_declaration();
                let result = super::register_cxx_global_var(
                    self, &var, &TemplateSubstEnv::default(), &mut 0, &mut Vec::new(),
                );
                if let Err(e) = result {
                    self.defer_extern(cand.clone(), var);
                    return Err(format!("in extern declaration `{cand}`: {e}"));
                }
                return Ok(self.cxx_global_var_by_fq.get(&cand).copied());
            }
        }
        Ok(None)
    }

    /// True when `base_cid == derived_cid` or `base_cid` is an ancestor base of `derived_cid`.
    /// `true` when `cid` is a closure type or a template instance over TU-local arguments.
    pub(super) fn class_is_tu_local(&self, cid: ClassId) -> bool {
        self.tu_local_classes.contains(&cid)
            || self.classes[cid.0 as usize]
                .targs
                .as_deref()
                .is_some_and(|ta| self.targs_are_tu_local(ta))
    }

    pub(super) fn targs_are_tu_local(&self, targs: &[ConcreteTemplateArg]) -> bool {
        targs.iter().any(|a| match a {
            ConcreteTemplateArg::Type(t) => self.type_is_tu_local(t),
            ConcreteTemplateArg::Int { .. } => false,
        })
    }

    pub(super) fn type_is_tu_local(&self, ty: &CxxType) -> bool {
        match ty {
            CxxType::Builtin(_) | CxxType::Enum(_) | CxxType::Vector { .. } => false,
            CxxType::Class(cid) => self.class_is_tu_local(*cid),
            CxxType::Const(i)
            | CxxType::Volatile(i)
            | CxxType::Ptr(i)
            | CxxType::LValueRef(i)
            | CxxType::RValueRef(i)
            | CxxType::Array(i, _) => self.type_is_tu_local(i),
            CxxType::Function(f) => {
                self.type_is_tu_local(&f.ret) || f.params.iter().any(|p| self.type_is_tu_local(p))
            }
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => self.type_is_tu_local(class_ty) || self.type_is_tu_local(member_ty),
        }
    }

    pub(super) fn class_lookup_order(&self, cid: ClassId) -> Vec<ClassId> {
        let mut pending = vec![cid];
        let mut result = Vec::new();
        while let Some(id) = pending.pop() {
            if result.contains(&id) {
                continue;
            }
            result.push(id);
            let cls = &self.classes[id.0 as usize];
            pending.extend(cls.virtual_bases.iter().rev().map(|b| b.0));
            pending.extend(cls.direct_bases().rev());
        }
        result
    }

    /// [basic.lookup.classref] In `obj.C::f()` the injected class name is
    /// visible through the object, even outside C's namespace. Keep explicit
    /// template arguments intact and resolve them in the caller's context.
    pub(super) fn resolve_member_type(
        &mut self,
        cid: ClassId,
        q: &CxxQualName,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        let mut name = q.clone();
        if !q.global_root
            && let [(ident, args)] = q.segments.as_slice()
            && let Some(owner) = self
                .class_lookup_order(cid)
                .into_iter()
                .find(|c| self.classes[c.0 as usize].name == *ident)
        {
            if args.is_none() {
                return Ok(CxxType::Class(owner));
            }
            let CxxTypeExpr::Named(mut injected) = self.cxx_type_to_expr(&CxxType::Class(owner))
            else {
                unreachable!()
            };
            injected.segments.last_mut().unwrap().1 = args.clone();
            name = injected;
        }
        self.resolve_type_expr(&CxxTypeExpr::Named(name), ns, cur_class, env)
    }

    pub(super) fn resolve_member_qualifier(
        &mut self,
        cid: ClassId,
        qualifier: Option<&CxxQualName>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<ClassId, String> {
        let Some(q) = qualifier else { return Ok(cid) };
        let ty = self.resolve_member_type(cid, q, ns, cur_class, env)?;
        let CxxType::Class(owner) = *ty.unqualified() else {
            return Err("member qualifier does not name a class".into());
        };
        if !self.is_same_or_base_of(owner, cid) {
            return Err(format!(
                "`{}` is not a base of `{}`",
                self.classes[owner.0 as usize].canonical_key,
                self.classes[cid.0 as usize].canonical_key
            ));
        }
        Ok(owner)
    }

    pub(super) fn is_same_or_base_of(&self, base_cid: ClassId, derived_cid: ClassId) -> bool {
        self.cumulative_base_offset(derived_cid, base_cid).is_some()
    }

    /// Byte offset of ancestor `base_cid` inside `derived_cid` (`None` if not a base).
    pub(super) fn cumulative_base_offset(
        &self,
        derived_cid: ClassId,
        base_cid: ClassId,
    ) -> Option<u32> {
        if derived_cid == base_cid {
            return Some(0);
        }
        let cls = &self.classes[derived_cid.0 as usize];
        for &(vbase, offset) in &cls.virtual_bases {
            if let Some(off) = self.cumulative_base_offset(vbase, base_cid) {
                return Some(offset + off);
            }
        }
        if let Some(primary) = cls.base_class
            && let Some(off) = self.cumulative_base_offset(primary, base_cid)
        {
            return Some(cls.base_byte_offset + off);
        }
        cls.secondary_bases.iter().find_map(|&(id, offset)| {
            self.cumulative_base_offset(id, base_cid).map(|off| offset + off)
        })
    }

    /// Look up a member type alias, alias template, or member enum on `cid` or any of its base classes.
    pub(super) fn lookup_class_member_type(
        &mut self,
        cid: ClassId,
        member_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        let mut cur = Some(cid);
        while let Some(c) = cur {
            if raw_targs.is_none() {
                if let Some(ty) = self.classes[c.0 as usize].type_aliases.get(member_name) {
                    return Ok(Some(ty.clone()));
                }
                if self.classes[c.0 as usize].deferred_aliases.contains_key(member_name) {
                    self.before_class_change(c);
                    let expr = self.classes[c.0 as usize].deferred_aliases.remove(member_name).unwrap();
                    let ns = self.classes[c.0 as usize].ns_path.clone();
                    let env = self.classes[c.0 as usize].subst_env.clone();
                    let result = self.resolve_type_expr(&expr, &ns, Some(c), &env);
                    let cls = &mut self.classes[c.0 as usize];
                    match result {
                        Ok(ty) => {
                            cls.type_aliases.insert(member_name.to_string(), ty.clone());
                            return Ok(Some(ty));
                        }
                        Err(e) => {
                            cls.deferred_aliases.insert(member_name.to_string(), expr);
                            return Err(e);
                        }
                    }
                }
                if let Some(&eid) = self.classes[c.0 as usize].member_enums.get(member_name) {
                    return Ok(Some(CxxType::Enum(eid)));
                }
            }
            if let Some(targs) = raw_targs {
                let found_tmpl = self.classes[c.0 as usize]
                    .alias_templates
                    .iter()
                    .find(|(_, nm, _)| nm == member_name)
                    .cloned();
                if let Some((tparams, _, target_expr)) = found_tmpl {
                    let cls_ns = self.classes[c.0 as usize].ns_path.clone();
                    let mut sub_env = self.classes[c.0 as usize].subst_env.clone();
                    let concrete = self.resolve_concrete_template_args(
                        targs,
                        Some(&tparams),
                        caller_ns,
                        caller_class,
                        caller_env,
                    )?;
                    self.bind_alias_template_args(&tparams, &concrete, &cls_ns, Some(c), &mut sub_env)?;
                    let resolved = self.resolve_type_expr(&target_expr, &cls_ns, Some(c), &sub_env)?;
                    return Ok(Some(resolved));
                }
            }
            let owner_fq = &self.classes[c.0 as usize].canonical_key;
            let nested_fq = format!("{owner_fq}::{member_name}");
            if self.class_groups.contains_key(&nested_fq) {
                let nested_cid = self.instantiate_or_get_class(
                    &nested_fq,
                    raw_targs,
                    caller_ns,
                    caller_class,
                    caller_env,
                )?;
                return Ok(Some(CxxType::Class(nested_cid)));
            }
            let cls = &self.classes[c.0 as usize];
            let extra = cls.secondary_bases.iter().chain(&cls.virtual_bases)
                .map(|&(id, _)| id).collect::<Vec<_>>();
            for extra_id in extra {
                if let Some(ty) = self.lookup_class_member_type(extra_id, member_name, raw_targs,
                    caller_ns, caller_class, caller_env)? {
                    return Ok(Some(ty));
                }
            }
            cur = self.classes[c.0 as usize].base_class;
        }
        Ok(None)
    }

    pub(super) fn bind_alias_template_args(
        &mut self,
        tparams: &[CxxTemplateParam],
        provided: &[ConcreteTemplateArg],
        alias_ns: &[String],
        cur_class: Option<ClassId>,
        env: &mut TemplateSubstEnv,
    ) -> Result<(), String> {
        let mut args = provided.to_vec();
        if args.len() < tparams.len() {
            for (tp, arg) in tparams.iter().zip(args.iter()) {
                Self::bind_single_tparam(env, tp, arg);
            }
            for tp in &tparams[args.len()..] {
                match tp {
                    CxxTemplateParam::Type {
                        default: Some(def_ty),
                        ..
                    } => {
                        let t = self.resolve_type_expr(def_ty, alias_ns, cur_class, env)?;
                        let ca = ConcreteTemplateArg::Type(t);
                        Self::bind_single_tparam(env, tp, &ca);
                        args.push(ca);
                    }
                    CxxTemplateParam::NonType {
                        ty: p_ty_e,
                        default: Some(def_e),
                        ..
                    } => {
                        let p_ty = self
                            .resolve_type_expr(p_ty_e, alias_ns, cur_class, env)
                            .unwrap_or(CxxType::i32_ty());
                        let bty = match p_ty.unqualified() {
                            CxxType::Builtin(b) => *b,
                            _ => BuiltinType::Int,
                        };
                        let locals = env.to_constexpr_locals();
                        let v = self
                            .eval_cxx_constexpr(def_e, alias_ns, cur_class, env, &locals)?
                            .as_i128()?;
                        let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                        Self::bind_single_tparam(env, tp, &ca);
                        args.push(ca);
                    }
                    CxxTemplateParam::Type { is_pack: true, .. }
                    | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                    _ => {
                        return Err(format!(
                            "missing template argument for alias template parameter `{}`",
                            tp.name()
                        ));
                    }
                }
            }
        }
        self.bind_template_params_with_packs(tparams, &args, env)
    }

    /// Clone a `ConcreteClass` + `HirStructDef` with a raised typedef alignment while preserving
    /// `sizeof` (e.g. `typedef struct { void *p[3]; } EMax __attribute__((aligned));`: `size=24, align=16`).
    pub(super) fn apply_alias_alignment_to_type(
        &mut self,
        ty: CxxType,
        req_align: u32,
        allow_underalign: bool,
    ) -> CxxType {
        if let CxxType::Class(cid) = *ty.unqualified() {
            let cur_sid = self.classes[cid.0 as usize].struct_id;
            let cur_align = self.types.structs[cur_sid.0 as usize].layout.align.max(1);
            let new_align = if allow_underalign {
                req_align
            } else {
                cur_align.max(req_align)
            };
            if new_align != cur_align {
                self.before_declaration();
                let mut cloned_hir = self.types.structs[cur_sid.0 as usize].clone();
                cloned_hir.name = format!("{}_al{new_align}", cloned_hir.name);
                cloned_hir.layout.align = new_align;
                let new_sid = StructId(self.types.structs.len() as u32);
                self.types.structs.push(cloned_hir);
                if self.types.abi_irregular_structs.contains(&cur_sid) {
                    self.types.abi_irregular_structs.insert(new_sid);
                }
                if new_align > 8 || self.types.va_arg_irregular_structs.contains(&cur_sid) {
                    self.types.va_arg_irregular_structs.insert(new_sid);
                }
                if self.types.unaligned_packed_structs.contains(&cur_sid) {
                    self.types.unaligned_packed_structs.insert(new_sid);
                }
                if self.types.packed_bitfield_structs.contains(&cur_sid) {
                    self.types.packed_bitfield_structs.insert(new_sid);
                }
                let new_hir_ty = TypeId(self.types.types.len() as u32);
                self.types.types.push(crate::hir::HirType::Struct(new_sid));
                self.types
                    .register_imported_struct_type_id(new_sid, new_hir_ty);
                let mut cloned_cls = self.classes[cid.0 as usize].clone();
                cloned_cls.hir_ty = new_hir_ty;
                cloned_cls.struct_id = new_sid;
                let new_cid = ClassId(self.classes.len() as u32);
                self.classes.push(cloned_cls);
                let mut out = CxxType::Class(new_cid);
                if ty.is_volatile_qualified() {
                    out = out.with_volatile();
                }
                if ty.is_const_qualified() {
                    out = out.with_const();
                }
                return out;
            }
        }
        ty
    }

    /// Evaluate a list of `CxxAlignSpec`s (`alignas(N)`, `alignas(T)`, `alignas(Ts...)`,
    /// `__attribute__((aligned[(N)]))`) taking the maximum alignment (`None` if empty or all `0`).
    pub(super) fn eval_align_specs(
        &mut self,
        specs: &[CxxAlignSpec],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<u32>, String> {
        let mut max_align: Option<u32> = None;
        let mut push_align = |a: u32| {
            max_align = Some(max_align.map_or(a, |prev| prev.max(a)));
        };
        for spec in specs {
            match spec {
                CxxAlignSpec::DefaultGnu => {
                    push_align(crate::simd::DEFAULT_GNU_ALIGNED_BYTES);
                }
                CxxAlignSpec::Expr(e) => {
                    let locals = env.to_constexpr_locals();
                    let val = self
                        .eval_cxx_constexpr(e, ns, cur_class, env, &locals)?
                        .as_i128()?;
                    if let Some(a) = crate::simd::validate_alignment_value(val)? {
                        push_align(a);
                    }
                }
                CxxAlignSpec::Type(te) => {
                    if let Some(a) = self.eval_single_type_or_const_align(te, ns, cur_class, env)? {
                        push_align(a);
                    }
                }
                CxxAlignSpec::PackType(te) => {
                    if let CxxTypeExpr::Named(qn) = te
                        && let Some(single) = qn.as_single_ident()
                        && let Some(npack) = env.nttp_packs.get(single).cloned()
                    {
                        for (_, val) in npack {
                            if let Some(a) = crate::simd::validate_alignment_value(val)? {
                                push_align(a);
                            }
                        }
                        continue;
                    }
                    let mut expanded = Vec::new();
                    self.expand_template_arg_pack(
                        &CxxTemplateArgExpr::Type(te.clone()),
                        ns,
                        cur_class,
                        env,
                        &mut expanded,
                    )?;
                    for item in expanded {
                        match item {
                            CxxTemplateArgExpr::Type(sub_te) => {
                                if let Some(a) = self
                                    .eval_single_type_or_const_align(&sub_te, ns, cur_class, env)?
                                {
                                    push_align(a);
                                }
                            }
                            CxxTemplateArgExpr::Expr(sub_e) => {
                                let locals = env.to_constexpr_locals();
                                let val = self
                                    .eval_cxx_constexpr(&sub_e, ns, cur_class, env, &locals)?
                                    .as_i128()?;
                                if let Some(a) = crate::simd::validate_alignment_value(val)? {
                                    push_align(a);
                                }
                            }
                            CxxTemplateArgExpr::PackExpand(_) => {}
                        }
                    }
                }
                CxxAlignSpec::PackExpr(e) => {
                    let elems = self.expand_pack_pattern_expr(e, env)?;
                    let locals = env.to_constexpr_locals();
                    for sub_e in &elems {
                        let val = self
                            .eval_cxx_constexpr(sub_e, ns, cur_class, env, &locals)?
                            .as_i128()?;
                        if let Some(a) = crate::simd::validate_alignment_value(val)? {
                            push_align(a);
                        }
                    }
                }
            }
        }
        Ok(max_align)
    }

    fn eval_single_type_or_const_align(
        &mut self,
        te: &CxxTypeExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<u32>, String> {
        if let CxxTypeExpr::Named(qn) = te
            && let Some(single) = qn.as_single_ident()
            && let Some(&(_, val)) = env.nttps.get(single)
        {
            return crate::simd::validate_alignment_value(val);
        }
        match self.resolve_type_with_effective_align(te, ns, cur_class, env) {
            Ok((ty, eff_align)) => {
                if ty.is_void() || matches!(ty.unqualified(), CxxType::Function(_)) {
                    return Err("`alignas` cannot be applied to incomplete or function type".to_string());
                }
                Ok(Some(eff_align.max(1)))
            }
            Err(type_err) => {
                if let CxxTypeExpr::Named(qn) = te {
                    let locals = env.to_constexpr_locals();
                    if let Ok(cv) = self.eval_cxx_constexpr(
                        &CxxExpr::Name(qn.clone()),
                        ns,
                        cur_class,
                        env,
                        &locals,
                    ) {
                        let val = cv.as_i128()?;
                        return crate::simd::validate_alignment_value(val);
                    }
                }
                Err(type_err)
            }
        }
    }

    /// Look up any typedef/using alignment override `(align, allow_underalign)` for `qn`.
    pub(super) fn lookup_named_alias_alignment(
        &self,
        qn: &CxxQualName,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Option<(u32, bool)> {
        if qn.segments.iter().any(|(_, ta)| ta.is_some()) {
            return None;
        }
        if let Some(single) = qn.as_single_ident() {
            if env.types.contains_key(single) {
                return None;
            }
            let mut walk = cur_class;
            while let Some(cid) = walk {
                if let Some(&al) = self.classes[cid.0 as usize]
                    .member_alias_alignments
                    .get(single)
                {
                    return Some(al);
                }
                if self.classes[cid.0 as usize].type_aliases.contains_key(single) {
                    return None;
                }
                walk = self.classes[cid.0 as usize].base_class;
            }
        }
        let rel = qn
            .segments
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if qn.global_root {
            return self.alias_alignments.get(&rel).copied();
        }
        for pfx in self.search_namespaces(ns) {
            let cand = join_ns_name(&pfx, &rel);
            if let Some(&al) = self.alias_alignments.get(&cand) {
                return Some(al);
            }
            if self.resolved_aliases.contains_key(&cand) {
                return None;
            }
        }
        None
    }

    /// ABI classification and EH helpers may need to intern a pointer to an
    /// existing HIR type without instantiating a new class or function.
    pub(super) fn intern_hir_ptr(&mut self, inner: TypeId) -> TypeId {
        self.before_declaration();
        self.types.intern_ptr(inner)
    }

    /// Even a sizeof/alignof query during deduction can intern a pointer,
    /// array or function signature without declaring a class or function.
    pub(super) fn query_hir_type(&mut self, ty: &CxxType) -> TypeId {
        if !self.substitutions.is_empty() {
            match ty.unqualified() {
                CxxType::Builtin(b) if *b != BuiltinType::Nullptr => {}
                CxxType::Class(_) => {}
                CxxType::Enum(eid) if self.enums[eid.0 as usize].underlying_ty != BuiltinType::Nullptr => {}
                _ => self.before_declaration(),
            }
        }
        ty.to_hir_type(&mut self.types, &self.classes, &self.enums)
    }

    /// Resolve `te` to `(CxxType, effective_alignment_bytes)`, honoring typedef/using `aligned(N)`
    /// overrides (including over-aligned scalar typedefs and unaligned `vector_size` typedefs).
    pub(super) fn resolve_type_with_effective_align(
        &mut self,
        te: &CxxTypeExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<(CxxType, u32), String> {
        match te {
            CxxTypeExpr::Const(inner) => {
                let (t, a) = self.resolve_type_with_effective_align(inner, ns, cur_class, env)?;
                Ok((t.with_const(), a))
            }
            CxxTypeExpr::Volatile(inner) => {
                let (t, a) = self.resolve_type_with_effective_align(inner, ns, cur_class, env)?;
                Ok((t.with_volatile(), a))
            }
            CxxTypeExpr::Attributed {
                inner,
                is_packed,
                align_specs,
            } => {
                let (mut t, base_a) =
                    self.resolve_type_with_effective_align(inner, ns, cur_class, env)?;
                let mut eff = if *is_packed { 1 } else { base_a };
                if let Some(req_a) = self.eval_align_specs(align_specs, ns, cur_class, env)? {
                    eff = if *is_packed { req_a } else { eff.max(req_a) };
                    t = self.apply_alias_alignment_to_type(t, eff, *is_packed);
                }
                Ok((t, eff))
            }
            CxxTypeExpr::Array(elem_e, _) => {
                let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                let (_, elem_a) =
                    self.resolve_type_with_effective_align(elem_e, ns, cur_class, env)?;
                let hty = self.query_hir_type(ty.non_ref());
                let nat_a = self.types.align_of(hty).max(1);
                Ok((ty, nat_a.max(elem_a)))
            }
            CxxTypeExpr::Named(qn) => {
                let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                let hty = self.query_hir_type(ty.non_ref());
                let nat_a = self.types.align_of(hty).max(1);
                if let Some((al, allow_under)) =
                    self.lookup_named_alias_alignment(qn, ns, cur_class, env)
                {
                    let eff = if allow_under { al } else { nat_a.max(al) };
                    return Ok((ty, eff));
                }
                Ok((ty, nat_a))
            }
            _ => {
                let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                let hty = self.query_hir_type(ty.non_ref());
                let nat_a = self.types.align_of(hty).max(1);
                Ok((ty, nat_a))
            }
        }
    }

    pub(super) fn resolve_alias_fq(
        &mut self,
        ns: &[String],
        single_or_rel: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        global_root: bool,
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        let mut candidates = Vec::new();
        let paths = if global_root { vec![Vec::new()] } else { self.search_namespaces(ns) };
        for prefix in paths {
            candidates.push(join_ns_name(&prefix, single_or_rel));
            if raw_targs.is_some()
                && let Some(list) = self.using_funcs.get(&prefix.join("::"))
            {
                for (owner, name) in list {
                    if name == single_or_rel {
                        candidates.push(join_ns_name(owner, name));
                    }
                }
            }
        }
        for cand in candidates {
            if raw_targs.is_none()
                && let Some(ty) = self.resolved_aliases.get(&cand)
            {
                return Ok(Some(ty.clone()));
            }
            if let Some(alias_ast) = self.alias_asts.get(&cand).cloned() {
                if alias_ast.tparams.is_empty() {
                    if raw_targs.is_some() {
                        continue;
                    }
                    let empty_env = TemplateSubstEnv::default();
                    let (mut resolved, target_eff_align) = self.resolve_type_with_effective_align(
                        &alias_ast.target,
                        &alias_ast.ns_path,
                        None,
                        &empty_env,
                    )?;
                    let hty = self.query_hir_type(resolved.non_ref());
                    let nat_align = self.types.align_of(hty).max(1);
                    let mut eff_align = target_eff_align;
                    let mut allow_under = alias_ast.allow_underalign || eff_align < nat_align;
                    if let Some(req_a) = self.eval_align_specs(
                        &alias_ast.align_specs,
                        &alias_ast.ns_path,
                        None,
                        &empty_env,
                    )? {
                        if alias_ast.allow_underalign {
                            eff_align = req_a;
                            allow_under = true;
                        } else {
                            eff_align = eff_align.max(req_a);
                        }
                        resolved = self.apply_alias_alignment_to_type(
                            resolved,
                            eff_align,
                            alias_ast.allow_underalign,
                        );
                    }
                    if eff_align != nat_align {
                        self.set_alignment(cand.clone(), (eff_align, allow_under));
                    }
                    self.cache_alias(cand, resolved.clone());
                    return Ok(Some(resolved));
                } else {
                    let targs = raw_targs.unwrap_or(&[]);
                    let concrete = self.resolve_concrete_template_args(
                        targs,
                        Some(&alias_ast.tparams),
                        ns,
                        caller_class,
                        caller_env,
                    )?;
                    let mut sub_env = TemplateSubstEnv::default();
                    self.bind_alias_template_args(
                        &alias_ast.tparams,
                        &concrete,
                        &alias_ast.ns_path,
                        None,
                        &mut sub_env,
                    )?;
                    let mut resolved = self.resolve_type_expr(
                        &alias_ast.target,
                        &alias_ast.ns_path,
                        None,
                        &sub_env,
                    )?;
                    if let Some(req_a) = self.eval_align_specs(
                        &alias_ast.align_specs,
                        &alias_ast.ns_path,
                        None,
                        &sub_env,
                    )? {
                        resolved = self.apply_alias_alignment_to_type(
                            resolved,
                            req_a,
                            alias_ast.allow_underalign,
                        );
                    }
                    return Ok(Some(resolved));
                }
            }
        }
        Ok(None)
    }

    /// Resolve a `CxxTypeExpr` into a concrete `CxxType`, instantiating class/alias templates on demand!
    pub(super) fn resolve_type_expr(
        &mut self,
        texpr: &CxxTypeExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        match texpr {
            CxxTypeExpr::Builtin(b) => Ok(CxxType::Builtin(*b)),
            CxxTypeExpr::Auto | CxxTypeExpr::DecltypeAuto | CxxTypeExpr::AutoConstrained(_) => {
                Err("`auto` / `decltype(auto)` requires initializer or return deduction".to_string())
            }
            CxxTypeExpr::Const(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                Ok(t.with_const())
            }
            CxxTypeExpr::Volatile(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                Ok(t.with_volatile())
            }
            CxxTypeExpr::Ptr(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                Ok(CxxType::Ptr(Box::new(t)))
            }
            CxxTypeExpr::LValueRef(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                if !t.is_referenceable() {
                    return Err("cannot form reference to `void` or abominable function type".to_string());
                }
                match t {
                    CxxType::LValueRef(_) => Ok(t),
                    CxxType::RValueRef(x) => Ok(CxxType::LValueRef(x)),
                    other => Ok(CxxType::LValueRef(Box::new(other))),
                }
            }
            CxxTypeExpr::RValueRef(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                if !t.is_referenceable() {
                    return Err("cannot form reference to `void` or abominable function type".to_string());
                }
                match t {
                    CxxType::LValueRef(_) | CxxType::RValueRef(_) => Ok(t),
                    other => Ok(CxxType::RValueRef(Box::new(other))),
                }
            }
            CxxTypeExpr::Array(elem_e, opt_len_e) => {
                let (elem, elem_eff_align) =
                    self.resolve_type_with_effective_align(elem_e, ns, cur_class, env)?;
                if elem.is_void() || elem.is_ref() || matches!(elem, CxxType::Function(_)) {
                    return Err("cannot form array of void, reference, or function type".to_string());
                }
                let elem_hir = self.query_hir_type(&elem);
                let elem_sz_u32 = self.types.size_of(elem_hir).max(1);
                if elem_eff_align > 1 && elem_sz_u32 % elem_eff_align != 0 {
                    return Err(format!(
                        "alignment of array elements ({elem_eff_align}) is greater than or not a divisor of element size ({elem_sz_u32})"
                    ));
                }
                let len = if let Some(len_e) = opt_len_e {
                    let locals = env.to_constexpr_locals();
                    let n = self
                        .eval_cxx_constexpr(len_e, ns, cur_class, env, &locals)?
                        .as_i64()?;
                    if n <= 0 {
                        return Err(format!("non-positive array bound {n}"));
                    }
                    if n > i64::from(i32::MAX) {
                        return Err(format!("array bound {n} is too large"));
                    }
                    let elem_sz = u64::from(elem_sz_u32);
                    if elem_sz.saturating_mul(n as u64) > u64::from(i32::MAX as u32) {
                        return Err(format!("size of array of {n} elements is too large"));
                    }
                    n as u32
                } else {
                    0
                };
                Ok(CxxType::Array(Box::new(elem), len))
            }
            CxxTypeExpr::Function {
                ret,
                params,
                is_variadic,
                is_const,
                is_volatile,
                ref_qual,
                is_noexcept,
            } => {
                let ret_ty = self.resolve_type_expr(ret, ns, cur_class, env)?;
                if matches!(ret_ty, CxxType::Array(_, _) | CxxType::Function(_)) {
                    return Err("function cannot return an array or function type".to_string());
                }
                let mut resolved_params = Vec::with_capacity(params.len());
                for p in params {
                    if let CxxTypeExpr::PackExpand(inner_p) = p {
                        let mut expanded = Vec::new();
                        self.expand_template_arg_pack(
                            &CxxTemplateArgExpr::Type((**inner_p).clone()),
                            ns,
                            cur_class,
                            env,
                            &mut expanded,
                        )?;
                        for item in expanded {
                            if let CxxTemplateArgExpr::Type(pte) = item {
                                let pt = self.resolve_type_expr(&pte, ns, cur_class, env)?;
                                resolved_params.push(Self::normalize_fn_param_type(pt)?);
                            }
                        }
                    } else {
                        let pt = self.resolve_type_expr(p, ns, cur_class, env)?;
                        if pt.is_void() && params.len() == 1 {
                            continue;
                        }
                        resolved_params.push(Self::normalize_fn_param_type(pt)?);
                    }
                }
                Ok(CxxType::Function(CxxFnType {
                    ret: Box::new(ret_ty),
                    params: resolved_params,
                    is_variadic: *is_variadic,
                    is_const: *is_const,
                    is_volatile: *is_volatile,
                    ref_qual: *ref_qual,
                    is_noexcept: *is_noexcept,
                }))
            }
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => {
                let c_ty = self.resolve_type_expr(class_ty, ns, cur_class, env)?;
                if c_ty.is_ref() || !matches!(c_ty.unqualified(), CxxType::Class(_)) {
                    return Err("pointer-to-member class type must name a class or union".to_string());
                }
                let m_ty = self.resolve_type_expr(member_ty, ns, cur_class, env)?;
                if m_ty.is_void() || m_ty.is_ref() {
                    return Err("cannot form pointer-to-member to `void` or reference type".to_string());
                }
                Ok(CxxType::MemberPtr {
                    class_ty: Box::new(c_ty.unqualified().clone()),
                    member_ty: Box::new(m_ty),
                })
            }
            CxxTypeExpr::PackExpand(inner) => self.resolve_type_expr(inner, ns, cur_class, env),
            CxxTypeExpr::UnderlyingType(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                match *t.unqualified() {
                    CxxType::Enum(eid) => {
                        Ok(CxxType::Builtin(self.enums[eid.0 as usize].underlying_ty))
                    }
                    _ => Err("`__underlying_type(T)` requires an enumeration type `T`".to_string()),
                }
            }
            CxxTypeExpr::TypeTransform { kind, arg } => {
                let t = self.resolve_type_expr(arg, ns, cur_class, env)?;
                self.apply_type_transform(*kind, t)
            }
            CxxTypeExpr::Decltype {
                expr,
                is_parenthesized_id,
            } => {
                // Function parameters are in scope in a trailing return type.
                let locals = match &self.fn_param_scope {
                    Some((ctx, params)) if *ctx == cur_class => params.clone(),
                    _ => FxHashMap::default(),
                };
                self.infer_decltype_unevaluated(
                    expr,
                    *is_parenthesized_id,
                    &locals,
                    ns,
                    cur_class,
                    env,
                )
            }
            CxxTypeExpr::Attributed {
                inner,
                is_packed,
                align_specs,
            } => {
                let mut t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                if let Some(req_a) = self.eval_align_specs(align_specs, ns, cur_class, env)? {
                    t = self.apply_alias_alignment_to_type(t, req_a, *is_packed);
                }
                Ok(t)
            }
            CxxTypeExpr::VectorBytes { elem, bytes } => {
                let elem_ty = self.resolve_type_expr(elem, ns, cur_class, env)?;
                let locals = env.to_constexpr_locals();
                let vec_bytes = self
                    .eval_cxx_constexpr(bytes, ns, cur_class, env, &locals)?
                    .as_i128()?;
                if vec_bytes <= 0 || !((vec_bytes as u128).is_power_of_two()) {
                    return Err(format!(
                        "`vector_size({vec_bytes})` must be a positive power of two"
                    ));
                }
                self.apply_cxx_vector_size(elem_ty, vec_bytes as u32)
            }
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident() {
                    if single == "nullptr_t" {
                        return Ok(CxxType::Builtin(BuiltinType::Nullptr));
                    }
                    if single == "dim3" {
                        self.ensure_builtin_dim3_class();
                        if let Some(&cid) = self.class_cache.get(&("dim3".to_string(), None)) {
                            return Ok(CxxType::Class(cid));
                        }
                    }
                    // 1. Template type parameter binding
                    if let Some(bound) = env.types.get(single) {
                        return Ok(bound.clone());
                    }
                    // 2. Enclosing class self-name, inherited member `using`/`typedef` alias, or member enum
                    let mut class = cur_class;
                    while let Some(cid) = class {
                        if self.classes[cid.0 as usize].name == single {
                            return Ok(CxxType::Class(cid));
                        }
                        if let Some(mty) =
                            self.lookup_class_member_type(cid, single, None, ns, cur_class, env)?
                        {
                            return Ok(mty);
                        }
                        class = self.classes[cid.0 as usize].enclosing_class;
                    }
                    // 3. Namespace/global `using` / `typedef` alias or enum
                    if let Some(aty) =
                        self.resolve_alias_fq(ns, single, None, false, cur_class, env)?
                    {
                        return Ok(aty);
                    }
                    if let Some(eid) = self.resolve_enum_fq(ns, single, false) {
                        return Ok(CxxType::Enum(eid));
                    }
                }

                // Single-segment template-id on enclosing class member alias template (`MemberAlias<T>`)
                if !qn.global_root
                    && qn.segments.len() == 1
                    && qn.segments[0].1.is_some()
                    && let Some(cid) = cur_class
                    && let Some(mty) = self.lookup_class_member_type(
                        cid,
                        &qn.segments[0].0,
                        qn.segments[0].1.as_deref(),
                        ns,
                        cur_class,
                        env,
                    )?
                {
                    return Ok(mty);
                }

                // Check `PrefixType::MemberTypeAlias` (`Class<...>::type`, `T::value_type`, `Base::Alias<U>`)!
                if qn.segments.len() >= 2 {
                    let prefix_len = qn.segments.len() - 1;
                    let prefix_te = CxxTypeExpr::Named(CxxQualName {
                        global_root: qn.global_root,
                        segments: qn.segments[..prefix_len].to_vec(),
                    });
                    let prefix_res = self.resolve_type_expr(&prefix_te, ns, cur_class, env);
                    if let Err(e) = &prefix_res
                        && !e.starts_with("unknown C++ type")
                        && self.resolve_class_group_fq(ns, qn, prefix_len).is_some()
                    {
                        // The prefix names a class whose instantiation failed: report why.
                        return Err(e.clone());
                    }
                    if let Ok(prefix_ty) = prefix_res
                        && let CxxType::Class(cid) = *prefix_ty.unqualified()
                    {
                        let (member_name, member_targs) = qn.segments.last().unwrap();
                        if let Some(mty) = self.lookup_class_member_type(
                            cid,
                            member_name,
                            member_targs.as_deref(),
                            ns,
                            cur_class,
                            env,
                        )? {
                            return Ok(mty);
                        }
                    }
                }

                // Qualified or template `using` alias (`ns::Alias`, `std::make_index_sequence<4>`)!
                if qn.segments[..qn.segments.len() - 1]
                    .iter()
                    .all(|(_, ta)| ta.is_none())
                {
                    let rel = qn
                        .segments
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::");
                    let last_targs = qn.segments.last().unwrap().1.as_deref();
                    if let Some(aty) = self.resolve_alias_fq(
                        ns,
                        &rel,
                        last_targs,
                        qn.global_root,
                        cur_class,
                        env,
                    )? {
                        return Ok(aty);
                    }
                    if last_targs.is_none()
                        && let Some(eid) = self.resolve_enum_fq(ns, &rel, qn.global_root)
                    {
                        return Ok(CxxType::Enum(eid));
                    }
                }

                // Concrete struct/class or class template specialization!
                if let Some(fq_cls) = self.resolve_class_group_fq(ns, qn, qn.segments.len()) {
                    let raw_targs = qn.segments.last().unwrap().1.as_deref();
                    let cid =
                        self.instantiate_or_get_class(&fq_cls, raw_targs, ns, cur_class, env)?;
                    return Ok(CxxType::Class(cid));
                }

                // libstdc++'s GNU locale ABI unconditionally names this glibc
                // opaque pointer even when strict feature macros hide the typedef.
                if qn.as_single_ident() == Some("__locale_t") {
                    return Ok(CxxType::Ptr(Box::new(CxxType::void())));
                }
                // Fallback standard LP64 `<cstddef>` / `<cstdint>` fixed-width typedefs (`size_t`, `std::size_t`, `uint64_t`, ...)
                // when no explicit header `typedef` / `using` was declared in the TU!
                if qn.segments.iter().all(|(_, ta)| ta.is_none()) {
                    let fallback_short = if qn.segments.len() == 1 {
                        Some(qn.segments[0].0.as_str())
                    } else if qn.segments.len() == 2 && qn.segments[0].0 == "std" {
                        Some(qn.segments[1].0.as_str())
                    } else {
                        None
                    };
                    if let Some(short) = fallback_short
                        && let Some(bty) = fallback_std_alias_builtin(short)
                    {
                        return Ok(CxxType::Builtin(bty));
                    }
                }

                let fmt_qn = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                Err(format!("unknown C++ type `{fmt_qn}`"))
            }
        }
    }

    /// Resolve a `CxxTemplateArgExpr` given an expected `CxxTemplateParam` (or freely for variadic/specialization args).
    pub(super) fn resolve_concrete_template_args(
        &mut self,
        raw_args: &[CxxTemplateArgExpr],
        expected_params: Option<&[CxxTemplateParam]>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Vec<ConcreteTemplateArg>, String> {
        let mut expanded_raw: Vec<CxxTemplateArgExpr> = Vec::new();
        for rarg in raw_args {
            if let CxxTemplateArgExpr::PackExpand(inner) = rarg {
                self.expand_template_arg_pack(inner, ns, cur_class, env, &mut expanded_raw)?;
            } else {
                expanded_raw.push(rarg.clone());
            }
        }

        let mut out = Vec::new();
        // Progressively bind resolved template arguments into `param_env` so dependent
        // non-type template parameters like `template<typename T, T... Idx>` or
        // `template<typename T, T Num>` resolve `T` to the concrete type from arg 0!
        let mut param_env = env.clone();
        for (idx, rarg) in expanded_raw.iter().enumerate() {
            let param_hint = expected_params.and_then(|ps| {
                if idx < ps.len() {
                    Some(&ps[idx])
                } else {
                    ps.last().filter(|p| p.is_pack())
                }
            });

            match (rarg, param_hint) {
                (_, Some(tp @ CxxTemplateParam::NonType { ty: p_ty_expr, .. })) => {
                    let p_ty = self
                        .resolve_type_expr(p_ty_expr, ns, cur_class, &param_env)
                        .unwrap_or(CxxType::i32_ty());
                    let bty = match *p_ty.unqualified() {
                        CxxType::Builtin(b) if b != BuiltinType::Auto => b,
                        CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                        _ => BuiltinType::Int,
                    };
                    let val = self.eval_template_arg_as_int(rarg, ns, cur_class, env)?;
                    let ck = CxxType::Builtin(bty)
                        .const_int_kind()
                        .unwrap_or(ConstIntKind::I64);
                    let ca = ConcreteTemplateArg::Int {
                        ty: bty,
                        val: ck.normalize(val),
                    };
                    if !tp.is_pack() {
                        Self::bind_single_tparam(&mut param_env, tp, &ca);
                    }
                    out.push(ca);
                }
                (CxxTemplateArgExpr::Type(te), Some(tp @ CxxTemplateParam::Type { .. })) => {
                    let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                    let ca = ConcreteTemplateArg::Type(ty);
                    if !tp.is_pack() {
                        Self::bind_single_tparam(&mut param_env, tp, &ca);
                    }
                    out.push(ca);
                }
                (CxxTemplateArgExpr::Type(te), None) => {
                    if let CxxTypeExpr::Named(qn) = te
                        && let Some(single) = qn.as_single_ident()
                        && let Some(&(bty, val)) = env.nttps.get(single)
                    {
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                        continue;
                    }
                    if let Ok(ty) = self.resolve_type_expr(te, ns, cur_class, env) {
                        out.push(ConcreteTemplateArg::Type(ty));
                    } else {
                        let (bty, val) =
                            self.eval_template_arg_as_typed_int(rarg, ns, cur_class, env)?;
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    }
                }
                (CxxTemplateArgExpr::Expr(_), _) => {
                    let (bty, val) =
                        self.eval_template_arg_as_typed_int(rarg, ns, cur_class, env)?;
                    out.push(ConcreteTemplateArg::Int { ty: bty, val });
                }
                _ => {
                    return Err("mismatched template argument kind".to_string());
                }
            }
        }
        Ok(out)
    }

    pub(super) fn expand_template_arg_pack(
        &mut self,
        pattern: &CxxTemplateArgExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        out: &mut Vec<CxxTemplateArgExpr>,
    ) -> Result<(), String> {
        match pattern {
            // GCC `libstdc++` `__integer_pack(N)...` -> `0, 1, ..., N - 1`!
            CxxTemplateArgExpr::Expr(CxxExpr::IntegerPack(n_expr)) => {
                let locals = env.to_constexpr_locals();
                let val = self.eval_cxx_constexpr(n_expr, ns, cur_class, env, &locals)?;
                let bty = match val.int_kind() {
                    Some(ConstIntKind::U64) => BuiltinType::ULong,
                    Some(ConstIntKind::I64) => BuiltinType::Long,
                    Some(ConstIntKind::U32) => BuiltinType::UInt,
                    Some(ConstIntKind::U16) => BuiltinType::UShort,
                    Some(ConstIntKind::I16) => BuiltinType::Short,
                    Some(ConstIntKind::U8) => BuiltinType::UChar,
                    Some(ConstIntKind::I8) => BuiltinType::SChar,
                    _ => BuiltinType::Int,
                };
                let n = val.as_i128()?;
                if !(0..=4096).contains(&n) {
                    return Err(format!(
                        "`__integer_pack` count {n} out of range (expected 0..=4096)"
                    ));
                }
                for k in 0..n {
                    out.push(CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                        val: k,
                        builtin: bty,
                    }));
                }
                return Ok(());
            }
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn))
                if qn.as_single_ident().is_some_and(|n| {
                    env.type_packs.contains_key(n) || env.nttp_packs.contains_key(n)
                }) =>
            {
                if let Some(name) = qn.as_single_ident() {
                    if let Some(tpack) = env.type_packs.get(name) {
                        for t in tpack {
                            out.push(CxxTemplateArgExpr::Type(self.cxx_type_to_expr(t)));
                        }
                        return Ok(());
                    }
                    if let Some(npack) = env.nttp_packs.get(name) {
                        for &(bty, val) in npack {
                            out.push(CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                                val,
                                builtin: bty,
                            }));
                        }
                        return Ok(());
                    }
                }
            }
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn))
                if qn
                    .as_single_ident()
                    .is_some_and(|n| env.nttp_packs.contains_key(n)) =>
            {
                if let Some(name) = qn.as_single_ident()
                    && let Some(npack) = env.nttp_packs.get(name)
                {
                    for &(bty, val) in npack {
                        out.push(CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                            val,
                            builtin: bty,
                        }));
                    }
                    return Ok(());
                }
            }
            // Structured pack pattern `const Ts&...` / `Ts*...` / `Wrapper<Ts>...`
            CxxTemplateArgExpr::Type(texpr) => {
                if let Some(pack_name) = Self::first_type_pack_in_texpr(texpr, env) {
                    let arity = env.type_packs[&pack_name].len();
                    for k in 0..arity {
                        out.push(CxxTemplateArgExpr::Type(self.subst_type_pack_elem(
                            texpr, k, env,
                        )));
                    }
                    return Ok(());
                }
                // Pack buried in an expression argument or a `decltype`
                // (`__enable_if_t<!bool(_Bn::value)>...`).
                if let Some(arity) = Self::find_type_pack_arity(texpr, env) {
                    for k in 0..arity {
                        out.push(CxxTemplateArgExpr::Type(self.subst_type_pack_elem(
                            texpr, k, env,
                        )));
                    }
                    return Ok(());
                }
            }
            CxxTemplateArgExpr::Expr(e) => {
                if let Some(arity) = Self::find_pack_arity(e, env) {
                    for k in 0..arity {
                        out.push(CxxTemplateArgExpr::Expr(self.subst_pack_elem(e, k, env)));
                    }
                    return Ok(());
                }
            }
            _ => {}
        }
        Err("could not expand template argument pack".to_string())
    }

    fn first_type_pack_in_texpr(texpr: &CxxTypeExpr, env: &TemplateSubstEnv) -> Option<String> {
        match texpr {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && env.type_packs.contains_key(s)
                {
                    return Some(s.to_string());
                }
                for (_, targs) in &qn.segments {
                    if let Some(ta) = targs {
                        for a in ta {
                            if let CxxTemplateArgExpr::Type(sub) = a
                                && let Some(p) = Self::first_type_pack_in_texpr(sub, env)
                            {
                                return Some(p);
                            }
                        }
                    }
                }
                None
            }
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::Array(i, _)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::UnderlyingType(i)
            | CxxTypeExpr::TypeTransform { arg: i, .. }
            | CxxTypeExpr::VectorBytes { elem: i, .. }
            | CxxTypeExpr::Attributed { inner: i, .. } => Self::first_type_pack_in_texpr(i, env),
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => Self::first_type_pack_in_texpr(class_ty, env)
                .or_else(|| Self::first_type_pack_in_texpr(member_ty, env)),
            CxxTypeExpr::Function { ret, params, .. } => Self::first_type_pack_in_texpr(ret, env)
                .or_else(|| params.iter().find_map(|p| Self::first_type_pack_in_texpr(p, env))),
            _ => None,
        }
    }

    pub(super) fn normalize_fn_param_type(pt: CxxType) -> Result<CxxType, String> {
        if pt.is_void() {
            return Err("`void` is not a valid function parameter type".to_string());
        }
        if pt.is_ref() {
            return Ok(pt);
        }
        match pt.unqualified() {
            CxxType::Array(elem, _) => Ok(CxxType::Ptr(elem.clone())),
            f @ CxxType::Function(_) => Ok(CxxType::Ptr(Box::new(f.clone()))),
            other => Ok(other.clone()),
        }
    }

    pub(super) fn remove_top_cv(mut ty: CxxType) -> CxxType {
        if ty.is_ref() {
            return ty;
        }
        if let Some(s) = ty.strip_top_const() {
            ty = s;
        }
        if let Some(s) = ty.strip_top_volatile() {
            ty = s;
        }
        ty
    }

    pub(super) fn apply_type_transform(
        &self,
        kind: TypeTransformKind,
        ty: CxxType,
    ) -> Result<CxxType, String> {
        Ok(match kind {
            TypeTransformKind::RemoveConst => {
                if ty.is_ref() {
                    ty
                } else {
                    ty.strip_top_const().unwrap_or(ty)
                }
            }
            TypeTransformKind::RemoveVolatile => {
                if ty.is_ref() {
                    ty
                } else {
                    ty.strip_top_volatile().unwrap_or(ty)
                }
            }
            TypeTransformKind::RemoveCv => Self::remove_top_cv(ty),
            TypeTransformKind::RemoveReference => ty.non_ref().clone(),
            TypeTransformKind::RemoveCvRef => Self::remove_top_cv(ty.non_ref().clone()),
            TypeTransformKind::RemovePointer => {
                if !ty.is_ref()
                    && let CxxType::Ptr(inner) = ty.unqualified()
                {
                    (**inner).clone()
                } else {
                    ty
                }
            }
            TypeTransformKind::RemoveExtent => match ty {
                CxxType::Array(elem, _) => *elem,
                other => other,
            },
            TypeTransformKind::RemoveAllExtents => {
                let mut cur = ty;
                while let CxxType::Array(elem, _) = cur {
                    cur = *elem;
                }
                cur
            }
            TypeTransformKind::AddLValueReference => {
                if !ty.is_referenceable() {
                    ty
                } else {
                    match ty {
                        CxxType::LValueRef(_) => ty,
                        CxxType::RValueRef(inner) => CxxType::LValueRef(inner),
                        other => CxxType::LValueRef(Box::new(other)),
                    }
                }
            }
            TypeTransformKind::AddRValueReference => {
                if !ty.is_referenceable() {
                    ty
                } else {
                    match ty {
                        CxxType::LValueRef(_) | CxxType::RValueRef(_) => ty,
                        other => CxxType::RValueRef(Box::new(other)),
                    }
                }
            }
            TypeTransformKind::AddPointer => {
                if ty.is_referenceable() || ty.is_void() {
                    CxxType::Ptr(Box::new(ty.non_ref().clone()))
                } else {
                    ty
                }
            }
            TypeTransformKind::Decay => {
                let u = ty.non_ref().clone();
                match u {
                    CxxType::Array(elem, _) => CxxType::Ptr(elem),
                    f @ CxxType::Function(_) => CxxType::Ptr(Box::new(f)),
                    other => Self::remove_top_cv(other),
                }
            }
            TypeTransformKind::MakeUnsigned | TypeTransformKind::MakeSigned => {
                if ty.is_ref() {
                    return Err("`make_signed`/`make_unsigned` cannot be applied to reference type".to_string());
                }
                let has_c = ty.is_const_qualified();
                let has_v = ty.is_volatile_qualified();
                let want_unsigned = kind == TypeTransformKind::MakeUnsigned;
                let base_b = match ty.unqualified() {
                    CxxType::Builtin(b) => *b,
                    CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                    _ => return Err("`make_signed`/`make_unsigned` requires an integral or enum type".to_string()),
                };
                let mapped = match (base_b, want_unsigned) {
                    (BuiltinType::Char | BuiltinType::SChar | BuiltinType::UChar, true) => {
                        BuiltinType::UChar
                    }
                    (BuiltinType::Char | BuiltinType::SChar | BuiltinType::UChar, false) => {
                        BuiltinType::SChar
                    }
                    (BuiltinType::Short | BuiltinType::UShort | BuiltinType::Char16, true) => {
                        BuiltinType::UShort
                    }
                    (BuiltinType::Short | BuiltinType::UShort | BuiltinType::Char16, false) => {
                        BuiltinType::Short
                    }
                    (
                        BuiltinType::Int
                        | BuiltinType::UInt
                        | BuiltinType::WChar
                        | BuiltinType::Char32,
                        true,
                    ) => BuiltinType::UInt,
                    (
                        BuiltinType::Int
                        | BuiltinType::UInt
                        | BuiltinType::WChar
                        | BuiltinType::Char32,
                        false,
                    ) => BuiltinType::Int,
                    (BuiltinType::Long | BuiltinType::ULong, true) => BuiltinType::ULong,
                    (BuiltinType::Long | BuiltinType::ULong, false) => BuiltinType::Long,
                    (BuiltinType::LongLong | BuiltinType::ULongLong, true) => {
                        BuiltinType::ULongLong
                    }
                    (BuiltinType::LongLong | BuiltinType::ULongLong, false) => {
                        BuiltinType::LongLong
                    }
                    (BuiltinType::Int128 | BuiltinType::UInt128, true) => BuiltinType::UInt128,
                    (BuiltinType::Int128 | BuiltinType::UInt128, false) => BuiltinType::Int128,
                    _ => return Err("`make_signed`/`make_unsigned` disallows `bool` and non-integers".to_string()),
                };
                let mut res = CxxType::Builtin(mapped);
                if has_v {
                    res = res.with_volatile();
                }
                if has_c {
                    res = res.with_const();
                }
                res
            }
        })
    }

    pub(super) fn cxx_type_to_expr(&self, ty: &CxxType) -> CxxTypeExpr {
        match ty {
            CxxType::Builtin(b) => CxxTypeExpr::Builtin(*b),
            CxxType::Const(i) => CxxTypeExpr::Const(Box::new(self.cxx_type_to_expr(i))),
            CxxType::Volatile(i) => CxxTypeExpr::Volatile(Box::new(self.cxx_type_to_expr(i))),
            CxxType::Ptr(i) => CxxTypeExpr::Ptr(Box::new(self.cxx_type_to_expr(i))),
            CxxType::LValueRef(i) => CxxTypeExpr::LValueRef(Box::new(self.cxx_type_to_expr(i))),
            CxxType::RValueRef(i) => CxxTypeExpr::RValueRef(Box::new(self.cxx_type_to_expr(i))),
            CxxType::Array(i, len) => CxxTypeExpr::Array(
                Box::new(self.cxx_type_to_expr(i)),
                if *len > 0 {
                    Some(Box::new(CxxExpr::IntLit {
                        val: i128::from(*len),
                        builtin: BuiltinType::ULong,
                    }))
                } else {
                    None
                },
            ),
            CxxType::Function(ft) => CxxTypeExpr::Function {
                ret: Box::new(self.cxx_type_to_expr(&ft.ret)),
                params: ft.params.iter().map(|p| self.cxx_type_to_expr(p)).collect(),
                is_variadic: ft.is_variadic,
                is_const: ft.is_const,
                is_volatile: ft.is_volatile,
                ref_qual: ft.ref_qual,
                is_noexcept: ft.is_noexcept,
            },
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => CxxTypeExpr::MemberPtr {
                class_ty: Box::new(self.cxx_type_to_expr(class_ty)),
                member_ty: Box::new(self.cxx_type_to_expr(member_ty)),
            },
            CxxType::Vector { elem, lanes } => {
                let elem_hir = CxxType::Builtin(*elem).to_hir_type(
                    &mut HirTypeTable::new(),
                    &[],
                    &[],
                );
                let elem_sz = match elem_hir {
                    HirTypeTable::I8 | HirTypeTable::U8 => 1u32,
                    HirTypeTable::I16 | HirTypeTable::U16 => 2,
                    HirTypeTable::I32 | HirTypeTable::U32 | HirTypeTable::F32 => 4,
                    _ => 8,
                };
                CxxTypeExpr::VectorBytes {
                    elem: Box::new(CxxTypeExpr::Builtin(*elem)),
                    bytes: Box::new(CxxExpr::IntLit {
                        val: i128::from(u32::from(*lanes) * elem_sz),
                        builtin: BuiltinType::Int,
                    }),
                }
            }
            CxxType::Enum(eid) => {
                let en = &self.enums[eid.0 as usize];
                let mut segs: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)> = en
                    .ns_path
                    .iter()
                    .map(|s| (s.clone(), None))
                    .collect();
                segs.push((en.name.clone(), None));
                CxxTypeExpr::Named(CxxQualName {
                    global_root: true,
                    segments: segs,
                })
            }
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                let mut segs = if let Some(owner) = cls.enclosing_class {
                    let CxxTypeExpr::Named(qn) = self.cxx_type_to_expr(&CxxType::Class(owner)) else {
                        unreachable!()
                    };
                    qn.segments
                } else {
                    cls.ns_path.iter().map(|s| (s.clone(), None)).collect()
                };
                let targs = cls.targs.as_ref().map(|ta| {
                    ta.iter()
                        .map(|a| match a {
                            ConcreteTemplateArg::Type(t) => {
                                CxxTemplateArgExpr::Type(self.cxx_type_to_expr(t))
                            }
                            ConcreteTemplateArg::Int { ty: b, val: v } => {
                                CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                                    val: *v,
                                    builtin: *b,
                                })
                            }
                        })
                        .collect()
                });
                segs.push((cls.name.clone(), targs));
                CxxTypeExpr::Named(CxxQualName {
                    global_root: true,
                    segments: segs,
                })
            }
        }
    }

    pub(super) fn eval_template_arg_as_int(
        &mut self,
        rarg: &CxxTemplateArgExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<i128, String> {
        Ok(self
            .eval_template_arg_as_typed_int(rarg, ns, cur_class, env)?
            .1)
    }

    pub(super) fn eval_template_arg_as_typed_int(
        &mut self,
        rarg: &CxxTemplateArgExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<(BuiltinType, i128), String> {
        let expr = match rarg {
            CxxTemplateArgExpr::Expr(e) => e.clone(),
            // `T::pred<U>()` is syntactically ambiguous until the parameter
            // kind is known. A function type cannot supply an integral NTTP.
            CxxTemplateArgExpr::Type(CxxTypeExpr::Function { ret, params, .. })
                if params.is_empty() && matches!(ret.as_ref(), CxxTypeExpr::Named(_)) =>
            {
                let CxxTypeExpr::Named(name) = ret.as_ref() else { unreachable!() };
                CxxExpr::Call { callee: Box::new(CxxExpr::Name(name.clone())), args: Vec::new() }
            }
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => CxxExpr::Name(qn.clone()),
            other => {
                return Err(format!(
                    "expected integral non-type template argument, got `{other:?}`"
                ))
            }
        };
        let locals = env.to_constexpr_locals();
        let val = self.eval_cxx_constexpr(&expr, ns, cur_class, env, &locals)?;
        let bty = match val.int_kind() {
            Some(ConstIntKind::Bool) => BuiltinType::Bool,
            Some(ConstIntKind::I8) => BuiltinType::SChar,
            Some(ConstIntKind::U8) => BuiltinType::UChar,
            Some(ConstIntKind::I16) => BuiltinType::Short,
            Some(ConstIntKind::U16) => BuiltinType::UShort,
            Some(ConstIntKind::U32) => BuiltinType::UInt,
            Some(ConstIntKind::I64) => BuiltinType::Long,
            Some(ConstIntKind::U64) => BuiltinType::ULong,
            _ => BuiltinType::Int,
        };
        Ok((bty, val.as_i128()?))
    }

    pub(super) fn apply_cxx_vector_size(
        &mut self,
        ty: CxxType,
        vec_bytes: u32,
    ) -> Result<CxxType, String> {
        let has_c = ty.is_const_qualified();
        let has_v = ty.is_volatile_qualified();
        if let CxxType::Array(inner, len) = ty.unqualified().clone() {
            let v_inner = self.apply_cxx_vector_size(*inner, vec_bytes)?;
            let mut arr = CxxType::Array(Box::new(v_inner), len);
            if has_v {
                arr = arr.with_volatile();
            }
            if has_c {
                arr = arr.with_const();
            }
            return Ok(arr);
        }
        // 8-byte AArch64 NEON D-vectors (`__vector_size__(8)`): represented as 64-bit `ULong` SWAR
        // registers (`sizeof == 8, alignof == 8`) matching `simd::register_builtin_neon_types`.
        if vec_bytes == 8 && self.is_aarch64 {
            let CxxType::Builtin(elem_b) = *ty.unqualified() else {
                return Err("`vector_size(8)` requires a scalar builtin element type".to_string());
            };
            let elem_hir = self.query_hir_type(&CxxType::Builtin(elem_b));
            let elem_sz = self.types.size_of(elem_hir);
            if elem_sz == 0 || 8 % elem_sz != 0 {
                return Err(format!(
                    "invalid `vector_size(8)` for element size {elem_sz}"
                ));
            }
            let mut res = CxxType::Builtin(BuiltinType::ULong);
            if has_v {
                res = res.with_volatile();
            }
            if has_c {
                res = res.with_const();
            }
            return Ok(res);
        }
        if vec_bytes != 16 {
            return Err(format!(
                "unsupported `vector_size({vec_bytes})` (expected 16 bytes)"
            ));
        }
        let CxxType::Builtin(elem_b) = *ty.unqualified() else {
            return Err(
                "`vector_size(16)` requires a scalar integer or floating-point element type"
                    .to_string(),
            );
        };
        if matches!(
            elem_b,
            BuiltinType::Void
                | BuiltinType::Bool
                | BuiltinType::Nullptr
                | BuiltinType::Int128
                | BuiltinType::UInt128
                | BuiltinType::LongDouble
                | BuiltinType::Auto
        ) {
            return Err(format!(
                "unsupported SIMD vector element type `{elem_b:?}`"
            ));
        }
        let elem_hir =
            CxxType::Builtin(elem_b).to_hir_type(&mut self.types, &self.classes, &self.enums);
        let elem_sz = self.types.size_of(elem_hir);
        if elem_sz == 0 || 16 % elem_sz != 0 {
            return Err(format!(
                "invalid `vector_size(16)` for element size {elem_sz}"
            ));
        }
        let lanes = (16 / elem_sz) as u8;
        self.before_declaration();
        let _ = self.types.intern_vector(elem_hir, lanes);
        let mut res = CxxType::Vector {
            elem: elem_b,
            lanes,
        };
        if has_v {
            res = res.with_volatile();
        }
        if has_c {
            res = res.with_const();
        }
        Ok(res)
    }
}

/// Developer aid: with `GPUCC_CXX_TRACE_SFINAE=1`, print why a candidate was discarded
/// (substitution failures are otherwise silent by design).
pub(super) fn sfinae_trace(msg: impl FnOnce() -> String) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ENABLED.get_or_init(|| std::env::var_os("GPUCC_CXX_TRACE_SFINAE").is_some()) {
        eprintln!("[sfinae] {}", msg());
    }
}
