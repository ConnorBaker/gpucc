//! Shared initializer traversal and static data layout. Runtime stores and
//! link-time bytes must use exactly the same offsets, including bitfields.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct Object<'a> {
    pub ty: Ty,
    pub offset: u64,
    pub bit: Option<&'a BitfieldLayout>,
}

impl<'a> Object<'a> {
    pub fn new(ty: Ty, offset: u64) -> Self {
        Self {
            ty,
            offset,
            bit: None,
        }
    }
    pub fn bits(b: &'a BitfieldLayout) -> Self {
        Self {
            ty: b.storage_ty,
            offset: b.lsb_byte_offset,
            bit: Some(b),
        }
    }
}

// InitList designators are not BitfieldAccess expressions. For these alone,
// scatter the checked initializer's low bits into the zeroed record. Share the
// exact byte fragments for link-time bytes and runtime stores; never touch a
// neighboring C11 memory location, even for 64 bits at bit offset seven.
struct Fragment {
    byte: u64,
    src_bit: u32,
    dst_bit: u32,
    mask: u8,
}

fn fragments(b: &BitfieldLayout, size: u32) -> impl Iterator<Item = Fragment> {
    let start = u32::from(b.bit_offset_in_byte);
    let width = u32::from(b.bit_width).min(if b.is_bool { 1 } else { size * 8 });
    let end = start + width;
    (0..end.div_ceil(8)).map(move |i| {
        let base = i * 8;
        let dst_bit = start.saturating_sub(base);
        let n = (end - base).min(8) - dst_bit;
        Fragment {
            byte: u64::from(i),
            src_bit: base.saturating_sub(start),
            dst_bit,
            mask: (((1u16 << n) - 1) as u8) << dst_bit,
        }
    })
}

impl Builder<'_, '_> {
    pub(super) fn init_bitfield(
        &mut self,
        addr: Reg,
        b: &BitfieldLayout,
        id: ExprId,
    ) -> Result<()> {
        use MirType::{U8, U64};
        let size = self.cx.reg(b.storage_ty)?.byte_size();
        let value = self.expr(id)?;
        let raw = self.cast(value, U64)?;
        for f in fragments(b, size) {
            let p = self.offset(addr, f.byte);
            let shift = self.int(U64, f.src_bit.into());
            let piece = self.op(MirOp::LShr, U64, raw, shift);
            let shift = self.int(U64, f.dst_bit.into());
            let mut byte = self.op(MirOp::Shl, U64, piece, shift);
            if f.mask != u8::MAX {
                let mask = self.int(U64, f.mask.into());
                let bits = self.op(MirOp::And, U64, byte, mask);
                let old = self.op(MirOp::Load, U8, p, 0);
                let old = self.cast(old, U64)?;
                let keep = self.int(U64, (!f.mask).into());
                let rest = self.op(MirOp::And, U64, old, keep);
                byte = self.op(MirOp::Or, U64, rest, bits);
            }
            let byte = self.cast(byte, U8)?;
            self.store(p, byte, U8);
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Literals {
    ids: FxHashMap<BytesId, u32>,
    strings: Vec<String>,
    // DataReloc refers to named symbols, not GlobalAddr pool indices.
    named: FxHashMap<BytesId, String>,
    objects: Vec<MirGlobalVar>,
}

impl Literals {
    pub fn intern(&mut self, a: &CirArena, id: BytesId) -> u32 {
        *self.ids.entry(id).or_insert_with(|| {
            let n = self.strings.len() as u32;
            let bytes = a.get_bytes(id);
            // add_rodata_cstr appends exactly one terminator. MIR represents
            // execution-charset bytes as scalars, not UTF-8.
            self.strings.push(
                bytes
                    .strip_suffix(&[0])
                    .unwrap_or(bytes)
                    .iter()
                    .copied()
                    .map(char::from)
                    .collect(),
            );
            n
        })
    }
    fn named(&mut self, a: &CirArena, id: BytesId) -> String {
        self.named
            .entry(id)
            .or_insert_with(|| {
                let name = format!(".Lcir.str.{}", id.0);
                let mut bytes = a.get_bytes(id).to_vec();
                if !bytes.ends_with(&[0]) {
                    bytes.push(0);
                }
                self.objects.push(MirGlobalVar {
                    name: name.clone(),
                    linkage: SymLinkage::Local,
                    section: GlobalSectionKind::Rodata,
                    size: bytes.len() as u32,
                    align: 1,
                    init_bytes: bytes,
                    relocs: Vec::new(),
                });
                name
            })
            .clone()
    }
    pub fn finish(self, mir: &mut MirModule) {
        mir.rodata_strings = self.strings;
        mir.globals.extend(self.objects);
    }
}

impl<'a> Context<'a> {
    pub(super) fn member(self, record: RecordId, member: Member) -> Result<Object<'a>> {
        let layout = self.layout(record)?;
        Ok(match member {
            Member::Field(i) => {
                let f = layout.fields.get(i as usize).ok_or("invalid field index")?;
                Object::new(f.ty, f.byte_offset)
            }
            Member::Bitfield(i) => Object::bits(
                layout
                    .bitfields
                    .get(i as usize)
                    .ok_or("invalid bitfield index")?,
            ),
        })
    }

    pub(super) fn items(self, ty: Ty, elems: InitElemSlice) -> Result<Vec<(Object<'a>, ExprId)>> {
        let mut cursor = 0;
        let mut result = Vec::with_capacity(elems.len as usize);
        for item in self.arena.get_init_elems(elems) {
            use InitDesignator::*;
            let obj = match self.kind(ty) {
                CirType::Record(r) => {
                    let members = &self.layout(r)?.member_order;
                    let explicit = match item.designator {
                        Field(i) => Some(Member::Field(i)),
                        Bitfield(i) => Some(Member::Bitfield(i)),
                        Positional => None,
                        ArrayIndex(_) => {
                            return Err("array designator in record initializer".into());
                        }
                    };
                    if let Some(m) = explicit {
                        cursor = members
                            .iter()
                            .position(|&x| x == m)
                            .ok_or("invalid member designator")?
                            as u64;
                    } else if self.types.record_def(r).kind.is_union() && cursor != 0 {
                        return Err("excess union initializer".into());
                    }
                    loop {
                        let m = *members
                            .get(cursor as usize)
                            .ok_or("excess record initializer")?;
                        let member = self.member(r, m)?;
                        if explicit.is_some() || !member.bit.is_some_and(|b| b.name.is_none()) {
                            break member;
                        }
                        cursor += 1;
                    }
                }
                other => {
                    let (elem, len) = match other {
                        CirType::Vector { elem, lanes } => (elem, u64::from(lanes)),
                        CirType::Array { elem, len: Some(n) } => (elem, n),
                        CirType::Complex { .. } => (self.types.complex_element_ty(ty).unwrap(), 2),
                        _ => (ty, 1),
                    };
                    match item.designator {
                        ArrayIndex(i) => cursor = i,
                        Positional => (),
                        _ => return Err("member designator in non-record initializer".into()),
                    }
                    if cursor >= len {
                        return Err("initializer out of bounds".into());
                    }
                    Object::new(elem, cursor * self.types.size_of(elem))
                }
            };
            result.push((obj, item.value));
            cursor += 1;
        }
        Ok(result)
    }

    pub(super) fn global(
        self,
        decl: &CirDecl,
        name: String,
        linkage: SymLinkage,
        ext: bool,
        literals: &mut Literals,
        mir: &mut MirModule,
    ) -> Result<()> {
        let CirDecl::GlobalVar {
            ty,
            init,
            addr_space,
            is_const,
            is_tls,
            align_override,
            ..
        } = *decl
        else {
            unreachable!()
        };
        if addr_space == AddrSpace::Shared {
            return Ok(());
        } // declared per accessing function
        let size = self.size(ty)?;
        let align = align_override.unwrap_or(1).max(self.types.align_of(ty));
        if !align.is_power_of_two() {
            return Err("invalid global alignment".into());
        }
        let mut bytes = Vec::new();
        let mut relocs = Vec::new();
        if let Some(expr) = init {
            bytes.resize(size as usize, 0);
            self.static_init(Object::new(ty, 0), expr, &mut bytes, &mut relocs, literals)
                .map_err(|e| format!("initializer of {name}: {e}"))?;
        }
        if addr_space == AddrSpace::Constant {
            if is_tls || !relocs.is_empty() {
                return Err("PTX constant with TLS or relocation".into());
            }
            mir.const_vars.push(MirConstVar {
                name,
                byte_size: size,
                align,
                linkage,
                is_extern: ext,
                init_bytes: init.map(|_| bytes),
            });
            return Ok(());
        }
        // TLS model selection (PIC TLSDESC vs IE/LE) is done by the object
        // emitter using the TLS section and whether this is a definition.
        use GlobalSectionKind::*;
        let section = match (is_tls, ext, init.is_some()) {
            (true, true, _) => TlsExtern,
            (true, false, false) => Tbss,
            (true, false, true) => Tdata,
            (false, true, _) => Extern,
            (false, false, false) => Bss,
            // The ELF emitter only attaches relocations to .data/.tdata.
            (false, false, true)
                if (is_const || self.types.top_quals(ty).is_const()) && relocs.is_empty() =>
            {
                Rodata
            }
            _ => Data,
        };
        mir.globals.push(MirGlobalVar {
            name,
            linkage,
            section,
            size,
            align,
            init_bytes: bytes,
            relocs,
        });
        Ok(())
    }

    fn static_init(
        self,
        obj: Object<'a>,
        expr: ExprId,
        bytes: &mut [u8],
        relocs: &mut Vec<DataReloc>,
        literals: &mut Literals,
    ) -> Result<()> {
        let ty = obj.ty;
        let off = obj.offset as usize;
        let size = self.size(ty)? as usize;
        let node = self.arena.expr(expr);
        if let Some(b) = obj.bit {
            let value = self.integer(expr)?;
            for f in fragments(b, size as u32) {
                let byte = bytes
                    .get_mut(off + f.byte as usize)
                    .ok_or("bitfield outside initializer")?;
                let bits = ((value >> f.src_bit) as u8) << f.dst_bit;
                *byte = (*byte & !f.mask) | (bits & f.mask);
            }
            return Ok(());
        }
        let dst = bytes
            .get_mut(off..off + size)
            .ok_or("initializer outside object")?;
        match node.kind {
            E::InitList { elems } => {
                dst.fill(0);
                for (mut sub, value) in self.items(ty, elems)? {
                    sub.offset += obj.offset;
                    self.static_init(sub, value, bytes, relocs, literals)?;
                }
            }
            E::CompoundLiteral { init, .. } => {
                self.static_init(obj, init, bytes, relocs, literals)?
            }
            E::ComplexMake { real, imag } => {
                let elem = self
                    .types
                    .complex_element_ty(ty)
                    .ok_or("complex initializer type")?;
                self.static_init(Object::new(elem, obj.offset), real, bytes, relocs, literals)?;
                self.static_init(
                    Object::new(elem, obj.offset + self.types.size_of(elem)),
                    imag,
                    bytes,
                    relocs,
                    literals,
                )?;
            }
            E::StringLit(id) if matches!(self.kind(ty), CirType::Array { .. }) => {
                let src = self.arena.get_bytes(id);
                let n = src.len().min(size);
                dst[..n].copy_from_slice(&src[..n]);
            }
            E::Cast {
                kind: CastKind::VectorSplat,
                src,
                ..
            } => {
                let CirType::Vector { elem, lanes } = self.kind(ty) else {
                    return Err("non-vector splat".into());
                };
                for i in 0..u64::from(lanes) {
                    self.static_init(
                        Object::new(elem, obj.offset + i * self.types.size_of(elem)),
                        src,
                        bytes,
                        relocs,
                        literals,
                    )?;
                }
            }
            _ => {
                dst.fill(0);
                relocs.retain(|r| r.offset < obj.offset || r.offset >= obj.offset + size as u64);
                if let Ok(raw) = self.integer(expr) {
                    dst.copy_from_slice(raw.to_le_bytes().get(..size).ok_or("oversize literal")?);
                } else if size == 8 {
                    let (symbol, addend) = self.address(expr, literals, false)?;
                    relocs.push(DataReloc {
                        offset: obj.offset,
                        symbol,
                        addend,
                    });
                } else {
                    return Err(format!("non-constant initializer: {:?}", node.kind));
                }
            }
        }
        Ok(())
    }

    fn integer(self, expr: ExprId) -> Result<u128> {
        match self.arena.expr(expr).kind {
            E::IntLit(n) | E::FloatLit(n) => Ok(n),
            E::BoolLit(v) => Ok(u128::from(v)),
            E::NullPtrLit
            | E::Cast {
                kind: CastKind::NullToPointer,
                ..
            } => Ok(0),
            E::Cast {
                kind: CastKind::IntToPtr | CastKind::PtrToInt | CastKind::BitCast,
                src,
                ..
            } => self.integer(src),
            _ => Err("expected constant literal".into()),
        }
    }

    // Do not turn the value of a pointer variable into its address. Only a
    // function/array designator, a string, or an explicit & introduces a symbol.
    fn address(self, id: ExprId, literals: &mut Literals, lvalue: bool) -> Result<(String, i64)> {
        let e = self.arena.expr(id);
        match e.kind {
            E::StringLit(bytes) => Ok((literals.named(self.arena, bytes), 0)),
            E::GlobalRef(d)
                if lvalue
                    || matches!(self.kind(e.ty), CirType::Func(_) | CirType::Array { .. }) =>
            {
                Ok((self.name(d).into(), 0))
            }
            E::Cast {
                kind: CastKind::ArrayToPtrDecay | CastKind::FuncToPtrDecay,
                src,
                ..
            }
            | E::Unary {
                op: UnaryOp::AddrOf,
                operand: src,
            } => self.address(src, literals, true),
            E::Cast { src, .. } => self.address(src, literals, lvalue),
            E::Unary {
                op: UnaryOp::Deref,
                operand,
            } if lvalue => self.address(operand, literals, false),
            E::MemberAccess {
                base,
                record,
                field_idx,
                is_arrow,
            } if lvalue => {
                let (name, off) = self.address(base, literals, !is_arrow)?;
                let field = self.member(record, Member::Field(field_idx))?;
                Ok((name, off.wrapping_add(field.offset as i64)))
            }
            E::Subscript { base, index } if lvalue => self.relative(base, index, false, literals),
            E::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            } if self.pointee(self.arena.expr(rhs).ty).is_some() => {
                self.relative(rhs, lhs, false, literals)
            }
            E::Binary {
                op: op @ (BinOp::Add | BinOp::Sub),
                lhs,
                rhs,
            } => self.relative(lhs, rhs, op == BinOp::Sub, literals),
            _ => Err(format!("not a link-time address: {:?}", e.kind)),
        }
    }
    fn relative(
        self,
        base: ExprId,
        index: ExprId,
        subtract: bool,
        literals: &mut Literals,
    ) -> Result<(String, i64)> {
        let (name, off) = self.address(base, literals, false)?;
        let stride = self.stride(self.arena.expr(base).ty)? as i64;
        let delta = (self.integer(index)? as i64).wrapping_mul(stride);
        Ok((
            name,
            if subtract {
                off.wrapping_sub(delta)
            } else {
                off.wrapping_add(delta)
            },
        ))
    }
}
