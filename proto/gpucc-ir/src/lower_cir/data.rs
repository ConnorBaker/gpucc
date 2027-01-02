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
// scatter the checked initializer's low bits into the zeroed record at runtime.
// Like CirConstEval, start at the actual lsb byte; never touch a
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
            // Shared storage is declared per accessing function, not in ELF.
            if is_tls || init.is_some() || !ext && self.types.is_flexible_array(ty) {
                return Err(format!("invalid CUDA shared declaration for {name}"));
            }
            return Ok(());
        }
        let size = self.size(ty)?;
        let align = align_override.unwrap_or(1).max(self.types.align_of(ty));
        if !align.is_power_of_two() {
            return Err("invalid global alignment".into());
        }
        let mut bytes = Vec::new();
        let mut relocs = Vec::new();
        if let Some(expr) = init {
            use gpucc_cir::{CirConstEval, CirRelocTarget};
            let data = CirConstEval::new(self.types, self.arena)
                .eval_initializer(ty, expr)
                .map_err(|e| format!("initializer of {name}: {e}"))?;
            bytes = data.bytes;
            for r in data.relocs {
                let symbol = match r.target {
                    CirRelocTarget::Global(id) => self.name(id).into(),
                    CirRelocTarget::StringLit(id) => literals.named(self.arena, id),
                };
                relocs.push(DataReloc {
                    offset: r.offset,
                    symbol,
                    addend: r.addend,
                });
            }
        }
        if addr_space == AddrSpace::Constant {
            if !ext && size == 0 {
                return Err(format!("incomplete CUDA constant definition for {name}"));
            }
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
            // The ELF emitter only attaches relocations to .data/.tdata.
            (false, false, _)
                if (is_const || self.types.top_quals(ty).is_const()) && relocs.is_empty() =>
            {
                bytes.resize(size as usize, 0);
                Rodata
            }
            (false, false, false) => Bss,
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
}
