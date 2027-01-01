//! Itanium C++ ABI language-specific data area (LSDA) for `.gcc_except_table`.
//!
//! Layout of one LSDA as written by [`LsdaBuilder`]:
//!
//! ```text
//! u8      @LPStart encoding = 0xff (omitted: landing pads are relative to the function start)
//! u8      @TType encoding   = 0xff when there is no type table, else e.g. 0x9b
//! uleb    @TType base offset (only when there is a type table): from the end of this field
//!         to the end of the type table
//! u8      call-site encoding = 0x01 (ULEB128)
//! uleb    call-site table length in bytes
//!         call-site records  [cs_start, cs_len, cs_lp, cs_action], all ULEB128
//!         action records     [sleb type filter, sleb displacement to the next record]
//!         padding to 4 bytes
//!         type table, last entry first: filter N names the entry N slots below the base
//! ```
//!
//! A call site's `cs_action` is 0 for "no action" — with a landing pad that is a cleanup-only
//! pad (RAII destructors, then `_Unwind_Resume`) — or 1 plus the byte offset of its first action
//! record. A record's filter is a positive type-table index for a `catch`, or 0 for a cleanup
//! that runs when no earlier clause matched. Dynamic exception specifications (negative
//! filters) were removed from C++17 and are not emitted.
//!
//! The personality routine calls `std::terminate` for a throwing call that no call-site record
//! covers, so a function with an LSDA must list **every** call that can unwind — including
//! `_Unwind_Resume` at the end of a cleanup pad — using a record without a landing pad for calls
//! that have nothing to run.

use rustc_hash::FxHashMap;
use std::ops::Range;

use crate::EhError;
use crate::cie_fde::{Arch, EhReloc, IndirectSlot};
use crate::leb128::{
    DW_EH_PE_ABSPTR, DW_EH_PE_INDIRECT_PCREL_SDATA4, DW_EH_PE_OMIT, DW_EH_PE_PCREL_SDATA4,
    DW_EH_PE_UDATA4, DW_EH_PE_ULEB128, PeBases, encoded_pointer_size, read_encoded_pointer,
    read_sleb128, read_uleb128, uleb128_len, write_sleb128, write_uleb128, write_uleb128_padded,
};

/// LSDAs and their type tables are aligned to this many bytes.
pub const LSDA_ALIGN: usize = 4;

/// One clause of a landing pad, in the order the personality tries them.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Handler {
    /// `catch (T&)`: the symbol of `T`'s `std::type_info` object, e.g. `_ZTIi` for `int`.
    Catch(String),
    /// `catch (...)`: a null type-table entry, which matches every exception.
    CatchAll,
    /// The pad also runs cleanups when no catch clause matched. Only valid as the last clause
    /// after at least one catch; a cleanup-only pad is a [`CallSite`] with no handlers.
    Cleanup,
}

/// One call-site record: a range of code and what to do when a call in it unwinds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSite {
    /// Offset of the range from the function start.
    pub start: u32,
    /// Length of the range in bytes; it must cover the call instruction.
    pub len: u32,
    /// Offset of the landing pad from the function start, or 0 for none (unwinding continues
    /// into the caller).
    pub landing_pad: u32,
    /// Catch clauses of the landing pad. Empty with a landing pad means cleanup-only
    /// (`cs_action = 0`).
    pub handlers: Vec<Handler>,
}

impl CallSite {
    /// A call with nothing to run: the exception passes straight through.
    pub fn no_landing_pad(start: u32, len: u32) -> Self {
        CallSite {
            start,
            len,
            landing_pad: 0,
            handlers: Vec::new(),
        }
    }

    /// A call whose landing pad only runs cleanups and resumes unwinding.
    pub fn cleanup(start: u32, len: u32, landing_pad: u32) -> Self {
        CallSite {
            start,
            len,
            landing_pad,
            handlers: Vec::new(),
        }
    }

    /// A call whose landing pad has catch clauses.
    pub fn catching(start: u32, len: u32, landing_pad: u32, handlers: Vec<Handler>) -> Self {
        CallSite {
            start,
            len,
            landing_pad,
            handlers,
        }
    }
}

/// A finished LSDA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lsda {
    /// Contents; type-table entries with a relocation are zero.
    pub bytes: Vec<u8>,
    /// Type-table relocations, offsets relative to the start of this LSDA.
    pub relocs: Vec<EhReloc>,
    /// `DW.ref.*` slots the type table refers to (indirect encodings only).
    pub type_slots: Vec<IndirectSlot>,
}

/// Builds one function's LSDA.
#[derive(Debug, Clone)]
pub struct LsdaBuilder {
    arch: Arch,
    ttype_encoding: u8,
    call_sites: Vec<CallSite>,
    /// Types whose filter values were fixed up front with [`LsdaBuilder::declare_type`] /
    /// [`LsdaBuilder::declare_type_at`]; `None` is a filter value nothing uses.
    declared_types: Vec<Option<Handler>>,
}

impl LsdaBuilder {
    /// Starts an LSDA with the PIC type-table encoding
    /// `DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4` (`0x9b`).
    pub fn new(arch: Arch) -> Self {
        LsdaBuilder {
            arch,
            ttype_encoding: DW_EH_PE_INDIRECT_PCREL_SDATA4,
            call_sites: Vec::new(),
            declared_types: Vec::new(),
        }
    }

    /// Reserves the next type filter value (1, 2, ... in declaration order) for `handler` and
    /// returns it. A code generator that compares the landing pad's selector against constants
    /// needs the filter of every caught type before the call sites are known; types that are
    /// only mentioned by call sites are numbered after the declared ones, in first-use order.
    /// Declaring the same type again returns its existing filter. [`Handler::Cleanup`] has no
    /// type-table entry and always reports filter 0.
    pub fn declare_type(&mut self, handler: Handler) -> i64 {
        if handler == Handler::Cleanup {
            return 0;
        }
        if let Some(position) = self
            .declared_types
            .iter()
            .position(|h| h.as_ref() == Some(&handler))
        {
            return position as i64 + 1;
        }
        self.declared_types.push(Some(handler));
        self.declared_types.len() as i64
    }

    /// Gives `handler` exactly the filter value `filter` (1-based). Filter values below it that
    /// nothing has claimed become null type-table entries no action refers to.
    pub fn declare_type_at(&mut self, filter: u32, handler: Handler) -> Result<(), EhError> {
        let invalid = |message: String| Err(EhError::InvalidPlan(message));
        if handler == Handler::Cleanup || filter == 0 {
            return invalid("a cleanup has no type filter; filters start at 1".into());
        }
        let index = filter as usize - 1;
        if let Some(position) = self
            .declared_types
            .iter()
            .position(|h| h.as_ref() == Some(&handler))
        {
            return if position == index {
                Ok(())
            } else {
                invalid(format!(
                    "{handler:?} already has type filter {}, not {filter}",
                    position + 1
                ))
            };
        }
        if self.declared_types.len() <= index {
            self.declared_types.resize(index + 1, None);
        }
        if let Some(existing) = &self.declared_types[index] {
            return invalid(format!("type filter {filter} already names {existing:?}"));
        }
        self.declared_types[index] = Some(handler);
        Ok(())
    }

    /// Selects the `@TType` encoding: `0x9b` (PIC, through `DW.ref.*` slots), `0x1b` (direct
    /// PC-relative, for typeinfo that cannot be preempted) or `0x00` (absolute 8-byte pointers,
    /// non-PIC only: they need a dynamic relocation in a read-only section).
    pub fn ttype_encoding(mut self, encoding: u8) -> Result<Self, EhError> {
        match encoding {
            DW_EH_PE_INDIRECT_PCREL_SDATA4 | DW_EH_PE_PCREL_SDATA4 | DW_EH_PE_ABSPTR => {
                self.ttype_encoding = encoding;
                Ok(self)
            }
            _ => Err(EhError::Unsupported {
                what: "@TType encoding",
                value: encoding,
                offset: 0,
            }),
        }
    }

    /// Adds a call-site record. Records may be added in any order.
    pub fn call_site(&mut self, call_site: CallSite) -> &mut Self {
        self.call_sites.push(call_site);
        self
    }

    /// Encodes the LSDA.
    pub fn build(&self) -> Result<Lsda, EhError> {
        let invalid = |message: String| Err(EhError::InvalidPlan(message));
        // The personality scans the table in address order and stops at the first record that
        // starts beyond the IP, so the records must be sorted and must not overlap.
        let mut call_sites: Vec<&CallSite> = self.call_sites.iter().collect();
        call_sites.sort_by_key(|site| site.start);
        let mut previous_end = 0u64;
        for site in &call_sites {
            if site.len == 0 {
                return invalid(format!("call site at {:#x} is empty", site.start));
            }
            if u64::from(site.start) < previous_end {
                return invalid(format!("call site at {:#x} overlaps its predecessor", site.start));
            }
            previous_end = u64::from(site.start) + u64::from(site.len);
            if site.landing_pad == 0 && !site.handlers.is_empty() {
                return invalid(format!(
                    "call site at {:#x} has handlers but no landing pad",
                    site.start
                ));
            }
            if let Some(position) = site.handlers.iter().position(|h| *h == Handler::Cleanup) {
                if position == 0 || position + 1 != site.handlers.len() {
                    return invalid(format!(
                        "call site at {:#x}: a cleanup clause must come last, after a catch",
                        site.start
                    ));
                }
            }
        }

        // Type table: one entry per distinct caught type, numbered from 1 in first-use order.
        let mut types: Vec<Option<&str>> = Vec::new();
        let mut type_filters: FxHashMap<Option<&str>, i64> = FxHashMap::default();
        for handler in &self.declared_types {
            let key = match handler {
                Some(Handler::Catch(symbol)) => Some(symbol.as_str()),
                _ => None,
            };
            types.push(key);
            if handler.is_some() {
                type_filters.insert(key, types.len() as i64);
            }
        }
        // Action table: one chain of records per distinct handler list.
        let mut actions: Vec<u8> = Vec::new();
        let mut chains: FxHashMap<&[Handler], u64> = FxHashMap::default();
        let mut call_site_table: Vec<u8> = Vec::new();
        for site in &call_sites {
            let action = if site.handlers.is_empty() {
                0
            } else if let Some(action) = chains.get(site.handlers.as_slice()) {
                *action
            } else {
                let action = actions.len() as u64 + 1;
                for (index, handler) in site.handlers.iter().enumerate() {
                    let filter = match handler {
                        Handler::Cleanup => 0,
                        Handler::Catch(_) | Handler::CatchAll => {
                            let key = match handler {
                                Handler::Catch(symbol) => Some(symbol.as_str()),
                                _ => None,
                            };
                            *type_filters.entry(key).or_insert_with(|| {
                                types.push(key);
                                types.len() as i64
                            })
                        }
                    };
                    write_sleb128(&mut actions, filter);
                    // The displacement is measured from its own field. The next record of the
                    // chain follows directly, one byte on; 0 ends the chain.
                    let is_last = index + 1 == site.handlers.len();
                    write_sleb128(&mut actions, if is_last { 0 } else { 1 });
                }
                chains.insert(site.handlers.as_slice(), action);
                action
            };
            write_uleb128(&mut call_site_table, u64::from(site.start));
            write_uleb128(&mut call_site_table, u64::from(site.len));
            write_uleb128(&mut call_site_table, u64::from(site.landing_pad));
            write_uleb128(&mut call_site_table, action);
        }

        let mut bytes = vec![DW_EH_PE_OMIT];
        let call_site_len = call_site_table.len() as u64;
        // Bytes from the call-site encoding byte to the end of the action table.
        let tables_len = 1 + uleb128_len(call_site_len) + call_site_table.len() + actions.len();
        let mut relocs = Vec::new();
        let mut type_slots = Vec::new();
        if types.is_empty() {
            bytes.push(DW_EH_PE_OMIT);
            bytes.push(DW_EH_PE_ULEB128);
            write_uleb128(&mut bytes, call_site_len);
            bytes.extend_from_slice(&call_site_table);
            bytes.extend_from_slice(&actions);
            return Ok(Lsda {
                bytes,
                relocs,
                type_slots,
            });
        }

        let entry_size = encoded_pointer_size(self.ttype_encoding)?.unwrap_or(4);
        let type_table_len = types.len() * entry_size;
        // The base offset's own width shifts everything after it, and with it the padding in
        // front of the aligned type table. Take the narrowest width whose value fits; a value
        // that would fit a narrower field is padded out.
        let (width, padding) = (1..=crate::leb128::MAX_LEB128_LEN)
            .find_map(|width| {
                let unpadded = 2 + width + tables_len;
                let padding = unpadded.wrapping_neg() % LSDA_ALIGN;
                let base_offset = (tables_len + padding + type_table_len) as u64;
                (uleb128_len(base_offset) <= width).then_some((width, padding))
            })
            .expect("a 10-byte ULEB128 holds any offset");
        let base_offset = (tables_len + padding + type_table_len) as u64;
        bytes.push(self.ttype_encoding);
        write_uleb128_padded(&mut bytes, base_offset, width)?;
        bytes.push(DW_EH_PE_ULEB128);
        write_uleb128(&mut bytes, call_site_len);
        bytes.extend_from_slice(&call_site_table);
        bytes.extend_from_slice(&actions);
        bytes.resize(bytes.len() + padding, 0);
        // Filter N is the entry N slots below the base, so the table is written last-first.
        for name in types.iter().rev() {
            let offset = bytes.len() as u64;
            bytes.resize(bytes.len() + entry_size, 0);
            let Some(name) = name else {
                continue; // catch (...): a null entry, no relocation
            };
            let (symbol, r_type) = match self.ttype_encoding {
                DW_EH_PE_INDIRECT_PCREL_SDATA4 => {
                    let slot = IndirectSlot::new(self.arch, name);
                    let symbol = slot.symbol.clone();
                    if !type_slots.contains(&slot) {
                        type_slots.push(slot);
                    }
                    (symbol, self.arch.pc32_reloc())
                }
                DW_EH_PE_PCREL_SDATA4 => (name.to_string(), self.arch.pc32_reloc()),
                _ => (name.to_string(), self.arch.abs64_reloc()),
            };
            relocs.push(EhReloc {
                offset,
                r_type,
                symbol,
                addend: 0,
            });
        }
        Ok(Lsda {
            bytes,
            relocs,
            type_slots,
        })
    }
}

/// A finished `.gcc_except_table` section.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GccExceptTable {
    pub bytes: Vec<u8>,
    /// Type-table relocations, offsets relative to the section.
    pub relocs: Vec<EhReloc>,
    /// Every `DW.ref.*` typeinfo slot the section refers to, each once.
    pub type_slots: Vec<IndirectSlot>,
}

impl GccExceptTable {
    /// Section alignment (`sh_addralign`).
    pub const ALIGN: u64 = LSDA_ALIGN as u64;
}

/// Concatenates LSDAs into one `.gcc_except_table` section.
#[derive(Debug, Clone, Default)]
pub struct GccExceptTableBuilder {
    table: GccExceptTable,
}

impl GccExceptTableBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `lsda` at the next 4-byte boundary and returns its offset in the section: the
    /// addend for the FDE's LSDA relocation against the section symbol.
    pub fn add(&mut self, lsda: &Lsda) -> u64 {
        let table = &mut self.table;
        let aligned = table.bytes.len().next_multiple_of(LSDA_ALIGN);
        table.bytes.resize(aligned, 0);
        let offset = aligned as u64;
        table.bytes.extend_from_slice(&lsda.bytes);
        table.relocs.extend(lsda.relocs.iter().map(|reloc| EhReloc {
            offset: reloc.offset + offset,
            ..reloc.clone()
        }));
        for slot in &lsda.type_slots {
            if !table.type_slots.contains(slot) {
                table.type_slots.push(slot.clone());
            }
        }
        offset
    }

    pub fn finish(self) -> GccExceptTable {
        self.table
    }
}

// ---------------------------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------------------------

/// A decoded call-site record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedCallSite {
    pub start: u64,
    pub len: u64,
    /// 0 when there is no landing pad.
    pub landing_pad: u64,
    /// 0, or 1 + the offset of the first action record.
    pub action: u64,
}

/// A decoded LSDA header and call-site table. Offsets are relative to the start of the LSDA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedLsda {
    /// `@LPStart` when present; landing pads are relative to the function start otherwise.
    pub lpstart: Option<u64>,
    pub ttype_encoding: u8,
    /// Offset of the type-table base (the end of the table), when there is a type table.
    pub ttype_base: Option<usize>,
    pub call_site_encoding: u8,
    pub call_sites: Vec<ParsedCallSite>,
    /// Offset of the first action record; the table runs to the type table (or the end).
    pub action_table: usize,
}

impl ParsedLsda {
    /// Decodes the LSDA that starts at `data[0]`. `data` may extend past its end.
    pub fn parse(data: &[u8]) -> Result<Self, EhError> {
        let bases = PeBases::default();
        let byte = |at: usize, what| {
            data.get(at).copied().ok_or(EhError::Truncated { what, offset: at })
        };
        let mut pos = 0usize;
        let lpstart_encoding = byte(pos, "@LPStart encoding")?;
        pos += 1;
        let lpstart = if lpstart_encoding == DW_EH_PE_OMIT {
            None
        } else {
            Some(read_encoded_pointer(data, &mut pos, lpstart_encoding, 0, &bases)?.value)
        };
        let ttype_encoding = byte(pos, "@TType encoding")?;
        pos += 1;
        let ttype_base = if ttype_encoding == DW_EH_PE_OMIT {
            None
        } else {
            let at = pos;
            let offset = read_uleb128(data, &mut pos)?;
            let base = usize::try_from(offset)
                .ok()
                .and_then(|offset| pos.checked_add(offset))
                .filter(|base| *base <= data.len())
                .ok_or(EhError::Malformed {
                    what: "@TType base lies outside the LSDA",
                    offset: at,
                })?;
            Some(base)
        };
        let call_site_encoding = byte(pos, "call-site encoding")?;
        pos += 1;
        if !matches!(call_site_encoding, DW_EH_PE_ULEB128 | DW_EH_PE_UDATA4) {
            return Err(EhError::Unsupported {
                what: "call-site encoding",
                value: call_site_encoding,
                offset: pos - 1,
            });
        }
        let length_at = pos;
        let table_len = read_uleb128(data, &mut pos)?;
        let table_end = usize::try_from(table_len)
            .ok()
            .and_then(|len| pos.checked_add(len))
            .filter(|end| *end <= ttype_base.unwrap_or(data.len()))
            .ok_or(EhError::Malformed {
                what: "call-site table runs past the LSDA",
                offset: length_at,
            })?;
        let table = &data[..table_end];
        let field = |pos: &mut usize| {
            read_encoded_pointer(table, pos, call_site_encoding, 0, &bases).map(|p| p.value)
        };
        let mut call_sites = Vec::new();
        while pos < table_end {
            let start = field(&mut pos)?;
            let len = field(&mut pos)?;
            let landing_pad = field(&mut pos)?;
            let action = read_uleb128(table, &mut pos)?;
            call_sites.push(ParsedCallSite {
                start,
                len,
                landing_pad,
                action,
            });
        }
        Ok(ParsedLsda {
            lpstart,
            ttype_encoding,
            ttype_base,
            call_site_encoding,
            call_sites,
            action_table: table_end,
        })
    }

    /// The record covering `ip_offset` (an offset from the function start), found the way the
    /// personality finds it: the unwinder passes the return address minus one.
    pub fn find_call_site(&self, ip_offset: u64) -> Option<&ParsedCallSite> {
        self.call_sites
            .iter()
            .find(|site| ip_offset >= site.start && ip_offset - site.start < site.len)
    }

    /// The type filters of the action chain that `action` (a call site's `cs_action`) starts,
    /// in the order the personality tries them. Empty for `action == 0`.
    pub fn action_filters(&self, data: &[u8], action: u64) -> Result<Vec<i64>, EhError> {
        let mut filters = Vec::new();
        if action == 0 {
            return Ok(filters);
        }
        let end = self.ttype_base.unwrap_or(data.len()).min(data.len());
        let table = &data[..end];
        let outside = |offset: usize| EhError::Malformed {
            what: "action record lies outside the action table",
            offset,
        };
        let mut pos = usize::try_from(action - 1)
            .ok()
            .and_then(|offset| self.action_table.checked_add(offset))
            .filter(|pos| *pos < end)
            .ok_or(outside(self.action_table))?;
        // A chain cannot visit more records than the table has bytes: this bounds cycles.
        for _ in 0..=end - self.action_table {
            filters.push(read_sleb128(table, &mut pos)?);
            let displacement_at = pos;
            let displacement = read_sleb128(table, &mut pos)?;
            if displacement == 0 {
                return Ok(filters);
            }
            pos = i64::try_from(displacement_at)
                .ok()
                .and_then(|at| at.checked_add(displacement))
                .and_then(|next| usize::try_from(next).ok())
                .filter(|next| (self.action_table..end).contains(next))
                .ok_or(outside(displacement_at))?;
        }
        Err(EhError::Malformed {
            what: "action chain does not terminate",
            offset: self.action_table,
        })
    }

    /// Where the type-table entry for a positive `filter` is stored.
    ///
    /// An LSDA does not record how many types it has, so the only filters that can be rejected
    /// are those whose entry would start in front of the action table.
    pub fn type_entry(&self, filter: i64) -> Result<Range<usize>, EhError> {
        let malformed = EhError::Malformed {
            what: "type filter has no type-table entry",
            offset: self.ttype_base.unwrap_or(0),
        };
        let base = self.ttype_base.ok_or(malformed.clone())?;
        let size = encoded_pointer_size(self.ttype_encoding)?.ok_or(malformed.clone())?;
        let start = usize::try_from(filter)
            .ok()
            .filter(|filter| *filter > 0)
            .and_then(|filter| filter.checked_mul(size))
            .and_then(|distance| base.checked_sub(distance))
            .filter(|start| *start >= self.action_table)
            .ok_or(malformed)?;
        Ok(start..start + size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cie_fde::{R_AARCH64_ABS64, R_AARCH64_PREL32, R_X86_64_PC32};

    fn catch_int() -> Vec<Handler> {
        vec![Handler::Catch("_ZTIi".into())]
    }

    #[test]
    fn cleanup_only_lsda_is_byte_exact() {
        // The table a C++ compiler emits for `{ R r; callback(); }`: the call has a cleanup pad,
        // the pad's `_Unwind_Resume` has none.
        let mut builder = LsdaBuilder::new(Arch::Aarch64);
        builder
            .call_site(CallSite::no_landing_pad(0x94, 4)) // added out of order on purpose
            .call_site(CallSite::cleanup(0x20, 4, 0x64));
        let lsda = builder.build().unwrap();
        #[rustfmt::skip]
        assert_eq!(
            lsda.bytes,
            [
                0xff,                   // @LPStart omitted
                0xff,                   // @TType omitted
                0x01,                   // call-site encoding: ULEB128
                0x09,                   // call-site table length
                0x20, 0x04, 0x64, 0x00, // callback(): pad at 0x64, cs_action = 0 (cleanup)
                0x94, 0x01, 0x04, 0x00, 0x00, // _Unwind_Resume: no pad
            ]
        );
        assert!(lsda.relocs.is_empty());
        assert!(lsda.type_slots.is_empty());
    }

    #[test]
    fn catch_lsda_is_byte_exact() {
        // `try { callback(); } catch (int) { ... }` with the resume call of the non-matching
        // path: 20 bytes with one PC-relative reference to DW.ref._ZTIi.
        let mut builder = LsdaBuilder::new(Arch::Aarch64);
        builder
            .call_site(CallSite::catching(0x08, 4, 0x14, catch_int()))
            .call_site(CallSite::no_landing_pad(0x38, 4));
        let lsda = builder.build().unwrap();
        #[rustfmt::skip]
        assert_eq!(
            lsda.bytes,
            [
                0xff,                   // @LPStart omitted
                0x9b,                   // @TType: indirect | pcrel | sdata4
                0x11,                   // @TType base offset: 17 bytes from here to the base
                0x01,                   // call-site encoding
                0x08,                   // call-site table length
                0x08, 0x04, 0x14, 0x01, // callback(): pad at 0x14, first action record
                0x38, 0x04, 0x00, 0x00, // _Unwind_Resume: no pad
                0x01, 0x00,             // action: filter 1 (int), end of chain
                0x00,                   // padding to 4 bytes
                0, 0, 0, 0,             // type 1: DW.ref._ZTIi - .
            ]
        );
        assert_eq!(lsda.bytes.len() % 4, 0);
        assert_eq!(
            lsda.relocs,
            vec![EhReloc {
                offset: 16,
                r_type: R_AARCH64_PREL32,
                symbol: "DW.ref._ZTIi".into(),
                addend: 0,
            }]
        );
        assert_eq!(lsda.type_slots, vec![IndirectSlot::new(Arch::Aarch64, "_ZTIi")]);
        assert_eq!(lsda.type_slots[0].section, ".data.rel.local.DW.ref._ZTIi");
        assert_eq!(lsda.type_slots[0].reloc().r_type, R_AARCH64_ABS64);
    }

    #[test]
    fn declared_types_fix_their_filters_before_any_call_site() {
        // A code generator compares the selector against constants, so it fixes the numbering
        // up front: `double` is 1 and `catch (...)` is 2 even though the first call site in
        // address order only mentions `int`.
        let double = || Handler::Catch("_ZTId".into());
        let int = || Handler::Catch("_ZTIi".into());
        let mut builder = LsdaBuilder::new(Arch::Aarch64);
        assert_eq!(builder.declare_type(double()), 1);
        assert_eq!(builder.declare_type(Handler::CatchAll), 2);
        assert_eq!(builder.declare_type(double()), 1);
        assert_eq!(builder.declare_type(Handler::Cleanup), 0);
        builder
            .call_site(CallSite::catching(0x10, 4, 0x40, vec![int(), Handler::CatchAll]))
            .call_site(CallSite::catching(0x20, 4, 0x60, vec![double(), Handler::Cleanup]));
        let lsda = builder.build().unwrap();
        let parsed = ParsedLsda::parse(&lsda.bytes).unwrap();
        let first = parsed.find_call_site(0x10).unwrap();
        let second = parsed.find_call_site(0x20).unwrap();
        // `int` was not declared: it takes the next free filter, 3.
        assert_eq!(parsed.action_filters(&lsda.bytes, first.action).unwrap(), vec![3, 2]);
        assert_eq!(parsed.action_filters(&lsda.bytes, second.action).unwrap(), vec![1, 0]);
        let entry_symbol = |filter: i64| {
            let range = parsed.type_entry(filter).unwrap();
            lsda.relocs
                .iter()
                .find(|reloc| reloc.offset == range.start as u64)
                .map(|reloc| reloc.symbol.clone())
        };
        assert_eq!(entry_symbol(1).as_deref(), Some("DW.ref._ZTId"));
        assert_eq!(entry_symbol(2), None); // catch (...): a null entry
        assert_eq!(entry_symbol(3).as_deref(), Some("DW.ref._ZTIi"));
    }

    #[test]
    fn explicit_filter_values_leave_unused_slots_null() {
        let int = || Handler::Catch("_ZTIi".into());
        let mut builder = LsdaBuilder::new(Arch::X86_64);
        builder.declare_type_at(3, int()).unwrap();
        builder.declare_type_at(3, int()).unwrap(); // same claim again is fine
        assert!(builder.declare_type_at(2, int()).is_err()); // `int` is already 3
        assert!(builder.declare_type_at(3, Handler::CatchAll).is_err()); // 3 is taken
        assert!(builder.declare_type_at(0, Handler::CatchAll).is_err());
        assert!(builder.declare_type_at(1, Handler::Cleanup).is_err());
        builder.declare_type_at(1, Handler::CatchAll).unwrap();
        builder.call_site(CallSite::catching(0x10, 5, 0x40, vec![int(), Handler::CatchAll]));
        let lsda = builder.build().unwrap();
        let parsed = ParsedLsda::parse(&lsda.bytes).unwrap();
        let site = parsed.find_call_site(0x10).unwrap();
        assert_eq!(parsed.action_filters(&lsda.bytes, site.action).unwrap(), vec![3, 1]);
        // Three entries; only filter 3 carries a relocation.
        let third = parsed.type_entry(3).unwrap();
        assert_eq!(lsda.relocs.len(), 1);
        assert_eq!(lsda.relocs[0].offset, third.start as u64);
        assert_eq!(lsda.relocs[0].symbol, "DW.ref._ZTIi");
        assert!(parsed.type_entry(2).is_ok());
    }

    #[test]
    fn chains_types_and_cleanups_decode_as_built() {
        let int = || Handler::Catch("_ZTIi".into());
        let logic_error = || Handler::Catch("_ZTISt11logic_error".into());
        let mut builder = LsdaBuilder::new(Arch::X86_64);
        builder
            .call_site(CallSite::catching(0x10, 5, 0x80, vec![logic_error(), int(), Handler::CatchAll]))
            .call_site(CallSite::catching(0x20, 5, 0x90, vec![int(), Handler::Cleanup]))
            .call_site(CallSite::cleanup(0x30, 5, 0xa0))
            .call_site(CallSite::no_landing_pad(0x40, 5))
            // The same clause list again shares its action records.
            .call_site(CallSite::catching(0x50, 5, 0xb0, vec![int(), Handler::Cleanup]));
        let lsda = builder.build().unwrap();
        let parsed = ParsedLsda::parse(&lsda.bytes).unwrap();
        assert_eq!(parsed.lpstart, None);
        assert_eq!(parsed.ttype_encoding, 0x9b);
        assert_eq!(parsed.call_site_encoding, 0x01);
        assert_eq!(parsed.ttype_base, Some(lsda.bytes.len()));
        assert_eq!(parsed.ttype_base.unwrap() % 4, 0);
        assert_eq!(
            parsed.call_sites.iter().map(|s| (s.start, s.len, s.landing_pad)).collect::<Vec<_>>(),
            [(0x10, 5, 0x80), (0x20, 5, 0x90), (0x30, 5, 0xa0), (0x40, 5, 0), (0x50, 5, 0xb0)]
        );
        let filters = |index: usize| {
            parsed.action_filters(&lsda.bytes, parsed.call_sites[index].action).unwrap()
        };
        // Types are numbered in first-use order: logic_error = 1, int = 2, catch-all = 3.
        assert_eq!(filters(0), [1, 2, 3]);
        assert_eq!(filters(1), [2, 0]);
        assert_eq!(filters(2), [] as [i64; 0]);
        assert_eq!(parsed.call_sites[2].action, 0, "cleanup-only pad has no action");
        assert_eq!(filters(3), [] as [i64; 0]);
        assert_eq!(parsed.call_sites[4].action, parsed.call_sites[1].action);

        // Each filter's entry carries the relocation for its type; catch-all is null.
        let reloc_at = |filter: i64| {
            let entry = parsed.type_entry(filter).unwrap();
            assert_eq!(entry.len(), 4);
            lsda.relocs.iter().find(|r| r.offset == entry.start as u64).map(|r| r.symbol.as_str())
        };
        assert_eq!(reloc_at(1), Some("DW.ref._ZTISt11logic_error"));
        assert_eq!(reloc_at(2), Some("DW.ref._ZTIi"));
        assert_eq!(reloc_at(3), None);
        assert!(parsed.type_entry(0).is_err());
        assert!(parsed.type_entry(-1).is_err());
        assert!(parsed.type_entry(1000).is_err(), "would lie in front of the action table");
        assert!(lsda.relocs.iter().all(|r| r.r_type == R_X86_64_PC32));
        assert_eq!(lsda.type_slots.len(), 2);

        // Lookup uses the return address minus one, so the range is half-open.
        assert_eq!(parsed.find_call_site(0x10).unwrap().landing_pad, 0x80);
        assert_eq!(parsed.find_call_site(0x14).unwrap().landing_pad, 0x80);
        assert!(parsed.find_call_site(0x15).is_none());
        assert!(parsed.find_call_site(0x0f).is_none());
    }

    #[test]
    fn ttype_base_offset_is_consistent_at_every_size() {
        // Sweep table sizes across the points where the base offset outgrows one and two ULEB128
        // bytes: there the field's width and the alignment padding depend on each other. At
        // the second boundary a 3-byte field can remove a byte of padding and leave a value
        // that would fit in 2 bytes, which is the case that needs a padded field.
        let mut saw_padded_field = false;
        for sites in (0..40u32).chain(3260..3290) {
            for extra_types in 0..3 {
                let mut builder = LsdaBuilder::new(Arch::Aarch64);
                for index in 0..sites {
                    // Starts in 0x80..0x4000 keep every record at 5 bytes.
                    builder.call_site(CallSite::no_landing_pad(0x80 + index * 4, 4));
                }
                let mut handlers = catch_int();
                for extra in 0..extra_types {
                    handlers.push(Handler::Catch(format!("_ZTI{extra}")));
                }
                let types = handlers.len();
                builder.call_site(CallSite::catching(0, 4, 0x800, handlers));
                let lsda = builder.build().unwrap();
                assert_eq!(lsda.bytes.len() % 4, 0, "{sites} sites");

                let parsed = ParsedLsda::parse(&lsda.bytes).unwrap();
                assert_eq!(parsed.ttype_base, Some(lsda.bytes.len()));
                assert_eq!(parsed.call_sites.len(), sites as usize + 1);
                let first = parsed.call_sites[0];
                assert_eq!((first.start, first.landing_pad), (0, 0x800));
                let filters = parsed.action_filters(&lsda.bytes, first.action).unwrap();
                assert_eq!(filters, (1..=types as i64).collect::<Vec<_>>());
                // The type table sits exactly below the base, after the action table.
                let lowest = parsed.type_entry(types as i64).unwrap();
                assert_eq!(lowest.start, lsda.bytes.len() - 4 * types);
                assert_eq!(lowest.start % 4, 0);
                assert_eq!(lsda.relocs.len(), types);

                let mut pos = 2;
                let base_offset = read_uleb128(&lsda.bytes, &mut pos).unwrap();
                saw_padded_field |= pos - 2 > uleb128_len(base_offset);
            }
        }
        assert!(saw_padded_field, "the sweep crosses a size that needs a padded base offset");
    }

    #[test]
    fn other_ttype_encodings() {
        let build = |encoding: u8| {
            let mut builder = LsdaBuilder::new(Arch::Aarch64).ttype_encoding(encoding).unwrap();
            builder.call_site(CallSite::catching(0, 4, 0x40, catch_int()));
            builder.build().unwrap()
        };
        let direct = build(DW_EH_PE_PCREL_SDATA4);
        assert_eq!(direct.bytes[1], 0x1b);
        assert_eq!(direct.relocs[0].symbol, "_ZTIi");
        assert_eq!(direct.relocs[0].r_type, R_AARCH64_PREL32);
        assert!(direct.type_slots.is_empty());

        let absolute = build(DW_EH_PE_ABSPTR);
        assert_eq!(absolute.bytes[1], 0x00);
        assert_eq!(absolute.relocs[0].r_type, R_AARCH64_ABS64);
        let parsed = ParsedLsda::parse(&absolute.bytes).unwrap();
        assert_eq!(parsed.type_entry(1).unwrap().len(), 8);
        assert_eq!(parsed.type_entry(1).unwrap().end, absolute.bytes.len());

        assert!(LsdaBuilder::new(Arch::Aarch64).ttype_encoding(DW_EH_PE_UDATA4).is_err());
        assert!(LsdaBuilder::new(Arch::Aarch64).ttype_encoding(DW_EH_PE_OMIT).is_err());
    }

    #[test]
    fn invalid_call_sites_are_rejected() {
        let build = |sites: Vec<CallSite>| {
            let mut builder = LsdaBuilder::new(Arch::Aarch64);
            for site in sites {
                builder.call_site(site);
            }
            builder.build()
        };
        assert!(build(vec![]).is_ok(), "a function with no calls");
        assert!(build(vec![CallSite::no_landing_pad(8, 0)]).is_err());
        assert!(
            build(vec![CallSite::no_landing_pad(8, 8), CallSite::no_landing_pad(12, 4)]).is_err()
        );
        assert!(
            build(vec![CallSite::no_landing_pad(8, 4), CallSite::no_landing_pad(12, 4)]).is_ok()
        );
        assert!(build(vec![CallSite::catching(8, 4, 0, catch_int())]).is_err());
        assert!(build(vec![CallSite::catching(8, 4, 32, vec![Handler::Cleanup])]).is_err());
        assert!(
            build(vec![CallSite::catching(
                8,
                4,
                32,
                vec![Handler::Cleanup, Handler::Catch("_ZTIi".into())]
            )])
            .is_err()
        );
    }

    #[test]
    fn section_builder_aligns_and_rebases() {
        let mut cleanup = LsdaBuilder::new(Arch::Aarch64);
        cleanup.call_site(CallSite::cleanup(0x94, 4, 0x120));
        let cleanup = cleanup.build().unwrap();
        assert_eq!(cleanup.bytes.len(), 10, "not a multiple of 4: the next LSDA needs padding");
        let mut catching = LsdaBuilder::new(Arch::Aarch64);
        catching.call_site(CallSite::catching(0x08, 4, 0x14, catch_int()));
        let catching = catching.build().unwrap();

        let mut section = GccExceptTableBuilder::new();
        let first = section.add(&cleanup);
        let second = section.add(&catching);
        let third = section.add(&catching);
        let table = section.finish();
        assert_eq!(first, 0);
        assert_eq!(second, 12);
        assert_eq!(third, second + catching.bytes.len() as u64);
        assert_eq!(table.type_slots.len(), 1, "the typeinfo slot is listed once");
        assert_eq!(table.relocs.len(), 2);
        assert_eq!(table.relocs[0].offset, second + catching.relocs[0].offset);
        assert_eq!(table.relocs[1].offset, third + catching.relocs[0].offset);
        // Each LSDA parses from its recorded offset, even with the next one following it.
        for (offset, expected) in [(first, &cleanup), (second, &catching), (third, &catching)] {
            let parsed = ParsedLsda::parse(&table.bytes[offset as usize..]).unwrap();
            assert_eq!(parsed, ParsedLsda::parse(&expected.bytes).unwrap());
        }
    }

    #[test]
    fn parser_is_bounded() {
        let mut builder = LsdaBuilder::new(Arch::Aarch64);
        builder
            .call_site(CallSite::catching(0x08, 4, 0x14, vec![
                Handler::Catch("_ZTIi".into()),
                Handler::CatchAll,
            ]))
            .call_site(CallSite::cleanup(0x20, 4, 0x40));
        let good = builder.build().unwrap().bytes;
        let walk = |bytes: &[u8]| {
            if let Ok(parsed) = ParsedLsda::parse(bytes) {
                for site in &parsed.call_sites {
                    if let Ok(filters) = parsed.action_filters(bytes, site.action) {
                        for filter in filters {
                            let _ = parsed.type_entry(filter);
                        }
                    }
                }
            }
        };
        for end in 0..good.len() {
            walk(&good[..end]);
        }
        for index in 0..good.len() {
            for value in [0x00, 0x01, 0x7f, 0x80, 0xff] {
                let mut bad = good.clone();
                bad[index] = value;
                walk(&bad);
            }
        }
        // An action chain that points back at itself is reported, not followed forever.
        let looping = [0xff, 0xff, 0x01, 0x04, 0x00, 0x04, 0x10, 0x01, 0x01, 0x7f];
        let parsed = ParsedLsda::parse(&looping).unwrap();
        assert!(matches!(
            parsed.action_filters(&looping, 1),
            Err(EhError::Malformed { what: "action chain does not terminate", .. })
        ));
        // A chain that leaves the table.
        let escaping = [0xff, 0xff, 0x01, 0x04, 0x00, 0x04, 0x10, 0x01, 0x01, 0x30];
        let parsed = ParsedLsda::parse(&escaping).unwrap();
        assert!(parsed.action_filters(&escaping, 1).is_err());
        assert!(parsed.action_filters(&escaping, 9).is_err());
        assert!(ParsedLsda::parse(&[0xff, 0xff, 0x09, 0x00]).is_err());
        assert!(ParsedLsda::parse(&[0xff, 0x9b, 0x40, 0x01, 0x00]).is_err());
    }
}
