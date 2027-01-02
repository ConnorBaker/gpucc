//! Single-submit ELF64 RELA waves. Input indices are zero based, including
//! symbol 0. The caller normalizes ELF-local namespaces and supplies GOT slot
//! VMAs / synthetic symbols for PLT entries. No host layout or symbol lookup.
use super::*;
use crate::WaveBackend;
use crate::spirv_link::*;
use crate::spirv_shader::Push;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
/// Absolute symbol, zero-fill section, or absent second strong definition.
pub const LINK_NONE: u32 = u32::MAX;

#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum LinkRank {
    #[default]
    Bottom,
    /// A static, unbound weak name denotes zero. AArch64 PREL and ADRP
    /// use the place and its page respectively; direct branches become NOPs.
    WeakUndefined,
    Undefined,
    LazyArchiveMember,
    SharedDef,
    WeakDef,
    CommonDef,
    StrongDef,
    /// Output only. Winner and second_strong identify the two least strong keys.
    DuplicateError,
}

/// Name spans exclude the NUL terminator. Distinct local and versioned names
/// must already have distinct bytes. `value` is relative to `section`
/// (absolute for `LINK_NONE`); common storage can be assigned the same way.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct LinkSymbol {
    pub name_offset: u32,
    pub name_len: u32,
    pub obj_id: u32,
    pub rank: LinkRank,
    pub section: u32,
    pub align: u32,
    pub value: u64,
    pub size: u64,
}
impl Default for LinkSymbol {
    fn default() -> Self {
        Self {
            name_offset: 0,
            name_len: 0,
            obj_id: 0,
            rank: LinkRank::Bottom,
            section: LINK_NONE,
            align: 1,
            value: 0,
            size: 0,
        }
    }
}

/// A live section consumes `size` bytes after aligning its VMA. `input_offset`
/// indexes `payload` or is LINK_NONE for zero-fill. Dead rows are identities.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct LinkSection {
    pub input_offset: u32,
    pub size: u32,
    pub align: u32,
    pub live: u32,
}
impl LinkSection {
    pub const fn new(input_offset: u32, size: u32, align: u32) -> Self {
        Self {
            input_offset,
            size,
            align,
            live: 1,
        }
    }
}

/// One ELF64 RELA. `offset` is relative to `section`, in bytes. `got_vma`
/// is the address of this symbol's GOT entry (not the GOT base). For AArch64
/// this is already G(GDAT(S + A)); the slot, not the instruction, carries A.
/// x86-64 GOTPCREL instead adds A to the slot address. PLT32 uses
/// the supplied symbol; point it at the stub or the direct callee as needed.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct LinkReloc {
    pub section: u32,
    pub offset: u32,
    pub symbol: u32,
    pub kind: u32,
    pub addend: i64,
    pub got_vma: u64,
}

/// The image extent is a caller-selected bound, so even staged readback has
/// a fixed size before submission. Tail and alignment padding are zeroed.
/// `report.used_bytes` is the layout end. Overlaps between non-NONE patches,
/// malformed spans and an insufficient image extent return `Err`. Each slab
/// and the image use 32-bit byte offsets; VMAs, symbol values, symbol sizes
/// and addends are full-width. Input limits per wave are 2^27 symbols, 2^29
/// sections and 2^28 relocations, subject to device allocation limits.
#[derive(Copy, Clone, Debug, Default)]
pub struct LinkInput<'a> {
    pub machine: u16,
    pub base_vma: u64,
    pub output_size: u32,
    pub strtab: &'a [u8],
    pub symbols: &'a [LinkSymbol],
    pub sections: &'a [LinkSection],
    pub payload: &'a [u8],
    pub relocs: &'a [LinkReloc],
}

/// One dense result per input, so relocations and consumers can index it
/// directly. All equal names map to the same canonical `winner` index. The
/// internal table slot and scheduling-dependent claiming lane never escape.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedSymbol {
    pub gnu_hash: u32,
    pub secondary_hash: u32,
    pub(crate) rank_bits: u32,
    pub winner: u32,
    pub obj_id: u32,
    pub second_strong: u32,
    pub min2_obj_id: u32,
    pub align: u32,
    pub size: u64,
    /// Resolved VMA. Undefined, lazy and bottom symbols have value zero.
    pub value: u64,
}
impl ResolvedSymbol {
    pub fn rank(&self) -> LinkRank {
        use LinkRank::*;
        [
            Bottom,
            WeakUndefined,
            Undefined,
            LazyArchiveMember,
            SharedDef,
            WeakDef,
            CommonDef,
            StrongDef,
            DuplicateError,
        ][self.rank_bits as usize]
    }
}
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SectionLayout {
    pub offset: u64,
    pub vma: u64,
}
const _: () = {
    assert!(size_of::<LinkSymbol>() == 40);
    assert!(size_of::<LinkSection>() == 16);
    assert!(size_of::<LinkReloc>() == 32);
    assert!(size_of::<ResolvedSymbol>() == 48);
    assert!(size_of::<SectionLayout>() == 16);
};
// SAFETY: fixed-width integers, no padding; in particular the rank in the
// readback ABI is a u32, NOT a Rust enum with invalid bit patterns.
unsafe impl BdaPod for ResolvedSymbol {
    const SAFE_INIT: Self = Self {
        gnu_hash: 0,
        secondary_hash: 0,
        rank_bits: 0,
        winner: 0,
        obj_id: 0,
        second_strong: LINK_NONE,
        min2_obj_id: LINK_NONE,
        align: 0,
        size: 0,
        value: 0,
    };
}
unsafe impl BdaPod for SectionLayout {
    const SAFE_INIT: Self = Self { offset: 0, vma: 0 };
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LinkError {
    DuplicateStrong = 1,
    UnresolvedSymbol,
    RelocOverflow,
    AlignmentFault,
    UnsupportedReloc,
}
/// The index space of a link error. In particular `UnresolvedSymbol` can be
/// detected at a symbol descriptor or at a RELA referencing a missing symbol.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LinkRow {
    Symbol,
    Relocation,
}

/// Lexicographic minimum (input row index, error kind, row kind). DuplicateStrong is
/// reported at the first participating strong row and UnresolvedSymbol at
/// the first unbound nonweak undefined row. Other indices are RELA rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LinkDiagnostic {
    pub index: u32,
    pub error: LinkError,
    pub row: LinkRow,
}
impl LinkDiagnostic {
    fn decode(key: u64) -> Result<Option<Self>, String> {
        use LinkError::*;
        if key == u64::MAX {
            return Ok(None);
        }
        let error = match (key as u32) >> 1 {
            1 => DuplicateStrong,
            2 => UnresolvedSymbol,
            3 => RelocOverflow,
            4 => AlignmentFault,
            5 => UnsupportedReloc,
            _ => return Err("invalid GPU link diagnostic".into()),
        };
        Ok(Some(Self {
            index: (key >> 32) as u32,
            error,
            row: if key & 1 == 0 {
                LinkRow::Symbol
            } else {
                LinkRow::Relocation
            },
        }))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LinkReport {
    pub backend: WaveBackend,
    pub queue_submits: u32,
    pub gpu_dispatches: u64,
    pub used_bytes: u32,
    /// From queue submission through the fence, including any DMA. On the
    /// reference path this is identical to `wall_time`.
    pub compute_time: Duration,
    pub wall_time: Duration,
}
/// `status == None` indicates a successful link. On an ELF diagnostic,
/// inspect the indexed symbol or relocation before consuming the image;
/// failed patches retain their original bytes. Structural errors are `Err`.
pub struct LinkWave {
    pub symbols: WaveBuffer<ResolvedSymbol>,
    pub sections: WaveBuffer<SectionLayout>,
    pub output: WaveBuffer<u8>,
    pub status: Option<LinkDiagnostic>,
    pub report: LinkReport,
}

// Single source of truth for BDA span validation and shader routing. Keep
// the independent CPU evaluator's exhaustive relocation match as a cross-check.
pub(crate) const AARCH64_RELOCS: &[u16] = &[
    257, 258, 260, 261, 275, 277, 278, 282, 283, 284, 285, 286, 299, 311, 312,
];
pub(crate) const X86_64_RELOCS: &[u16] = &[1, 2, 4, 9, 10, 11, 24, 41, 42];
pub(crate) const WIDE_RELOCS: &[u16] = &[1, 24, 257, 260];

impl LinkInput<'_> {
    pub(crate) fn is_none(&self, kind: u32) -> bool {
        kind == 0 || (self.machine == EM_AARCH64 && kind == 256)
    }
    pub(crate) fn width(&self, kind: u32) -> Option<u32> {
        let kind = u16::try_from(kind).ok()?;
        let supported = if self.machine == EM_AARCH64 {
            AARCH64_RELOCS
        } else {
            X86_64_RELOCS
        };
        supported
            .contains(&kind)
            .then(|| if WIDE_RELOCS.contains(&kind) { 8 } else { 4 })
    }
    /// Validate only structural BDA constraints. In particular no name bytes,
    /// winners, VMAs, patch values or prefix sums are computed here.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if !matches!(self.machine, EM_AARCH64 | EM_X86_64) {
            return Err("invalid ELF64 machine".into());
        }
        // Bound signed OpAccessChain word indices and the low 28 bits of keys.
        if self.symbols.len() > 1 << 27
            || self.sections.len() > 1 << 29
            || self.relocs.len() > 1 << 28
            || self.strtab.len() > u32::MAX as usize
            || self.payload.len() > u32::MAX as usize
            || self.base_vma.checked_add(self.output_size as u64).is_none()
        {
            return Err("ELF64 wave exceeds address domain".into());
        }
        for s in self.sections.iter().filter(|s| s.live != 0) {
            if !s.align.is_power_of_two()
                || (s.input_offset != LINK_NONE
                    && s.input_offset as u64 + s.size as u64 > self.payload.len() as u64)
            {
                return Err("invalid ELF64 input section span or alignment".into());
            }
        }
        for s in self.symbols {
            if s.name_offset as u64 + s.name_len as u64 > self.strtab.len() as u64
                || s.rank == LinkRank::DuplicateError
                || (s.section != LINK_NONE
                    && self
                        .sections
                        .get(s.section as usize)
                        .is_none_or(|x| x.live == 0))
            {
                return Err("invalid ELF64 symbol".into());
            }
        }
        for r in self.relocs.iter().filter(|r| !self.is_none(r.kind)) {
            let s = self
                .sections
                .get(r.section as usize)
                .ok_or("invalid RELA section")?;
            if s.live != 0
                && let Some(width) = self.width(r.kind)
                && (r.offset as u64 + width as u64 > s.size as u64
                    || r.symbol as usize >= self.symbols.len())
            {
                return Err("invalid RELA span or symbol".into());
            }
        }
        Ok(())
    }
}

/// Five columns in one upload. LinkSymbol has a Rust enum, so it is only
/// ever copied *out* as bytes, never constructed from device memory.
fn input_bytes<T>(items: &[T]) -> &[u8]
where
    T: WireInput,
{
    // SAFETY: all private WireInput types have padding-free integer or repr(u32)
    // representations (see ABI size assertions above). Lifetime follows input.
    unsafe { std::slice::from_raw_parts(items.as_ptr().cast(), size_of_val(items)) }
}
/// # Safety
/// The entire object representation must be initialized, without padding.
unsafe trait WireInput: Copy {}
// SAFETY: repr(C) fixed-width fields, field widths sum to the asserted sizes.
unsafe impl WireInput for LinkSymbol {}
unsafe impl WireInput for LinkSection {}
unsafe impl WireInput for LinkReloc {}

impl VulkanComputeEngine {
    /// The other pipelines do not require 64-bit buffer atomics.
    pub fn supports_elf64_link(&self) -> bool {
        self.probe.shader_buffer_int64_atomics
            && self.probe.vulkan_memory_model
            && self.probe.vulkan_memory_model_device_scope
            && cfg!(all(target_endian = "little", target_pointer_width = "64"))
    }

    /// One command buffer and fence, even for an empty image. Only immutable
    /// input columns and the four public outputs cross the transport boundary.
    pub fn gpu_link_elf64_wave(&self, input: &LinkInput<'_>) -> Result<LinkWave, String> {
        let start = Instant::now();
        input.validate()?;
        if !self.supports_elf64_link() {
            return Err("ELF64 linker requires Vulkan memory model, device scope and buffer int64 atomics on little-endian 64-bit hosts".into());
        }
        let pipes = self
            .link_pipes
            .get_or_init(|| {
                LinkStage::ALL
                    .into_iter()
                    .map(|stage| {
                        let words = emit_link_spirv(stage);
                        // SAFETY: inline modules use the same 120-byte push layout as parse.
                        unsafe {
                            Self::compile_spirv_words_pipeline(
                                &self.core,
                                self.fused_pipeline_layout.handle,
                                &words,
                                &format!("Link::{stage:?}"),
                            )
                        }
                    })
                    .collect()
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let mut exec = self.exec.lock().map_err(|_| "execution lock poisoned")?;
        let ns = input.symbols.len() as u32;
        let count = input.sections.len() as u32;
        let nr = input.relocs.len() as u32;
        let capacity = input.output_size;
        let slots = (ns * 2).next_power_of_two();
        let occupancy = capacity.div_ceil(32);
        // The signed OpAccessChain indices are bounded in validate().
        // Even maximum-length columns, their sum and all workspace sizes
        // fit usize on the 64-bit hosts required by supports_elf64_link().
        let join_offset = ((slots + occupancy) as usize * 4).next_multiple_of(16);
        let scratch_bytes = join_offset + ns as usize * 32;
        let scratch = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.fused_arena,
            scratch_bytes,
            BufferMemoryRole::DeviceScratch,
        )?
        .dev_addr;
        let (spine_bytes, plan) = Self::plan_spine_suballocations(count, 16)?;
        let spine = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.spine_arena,
            spine_bytes,
            BufferMemoryRole::DeviceScratch,
        )?
        .dev_addr;
        let levels: Vec<_> = plan
            .into_iter()
            .map(|(a, b, g)| SpineLevelAddrs {
                sums_addr: spine + a as u64,
                exc_addr: spine + b as u64,
                g,
            })
            .collect();
        let columns = [
            input_bytes(input.symbols),
            input.strtab,
            input_bytes(input.sections),
            input.payload,
            input_bytes(input.relocs),
        ];
        let mut bytes = 0usize;
        let offsets = columns.map(|col| {
            let off = bytes;
            bytes += col.len().next_multiple_of(16);
            off
        });
        let upload = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.upload_arena,
            bytes,
            BufferMemoryRole::HostUpload,
        )?;
        for (off, col) in offsets.into_iter().zip(columns) {
            // SAFETY: the arena includes the 16-byte-rounded length of each
            // column; even a final partial word is initialized for the shader.
            unsafe {
                let dst = upload.mapped.add(off);
                ptr::copy_nonoverlapping(col.as_ptr(), dst, col.len());
                ptr::write_bytes(
                    dst.add(col.len()),
                    0,
                    col.len().next_multiple_of(16) - col.len(),
                );
            }
        }
        let mut inputs = [DispatchBuffer::input(upload, bytes)];
        let mut symbols = self.wave_output::<ResolvedSymbol>(ns as usize)?;
        let mut sections = self.wave_output::<SectionLayout>(count as usize)?;
        let mut output = self.wave_output::<u8>(capacity as usize)?;
        let mut status = self.wave_output::<u64>(2)?;
        let mut outputs = [
            &symbols.inner,
            &sections.inner,
            &output.inner,
            &status.inner,
        ]
        .map(|b| DispatchBuffer::output(b, b.byte_len));
        let mut dispatches = 0;
        // SAFETY: validated spans/counts and checked VkBuffer allocations;
        // only private, aligned regions are rebound. A layout exceeding the
        // supplied capacity disables scatter and relocation *on the device*.
        // The output arena rounds up to 16 bytes, including the last partial
        // word, but DMA copies back exactly the requested byte extent.
        let compute_time = unsafe {
            self.submit_one_time_compute(
                &mut exec,
                &mut inputs,
                &mut outputs,
                |cb, inputs, outputs| {
                    let mut pc = Push {
                        base: slots - 1,
                        mode: input.machine as u32,
                        row: capacity,
                        ..Push::default()
                    };
                    for (addr, off) in pc.addr[SYM..=REL].iter_mut().zip(offsets) {
                        *addr = inputs[0].addr + off as u64;
                    }
                    for (addr, col) in pc.addr[RES..=STATUS].iter_mut().zip(outputs) {
                        *addr = col.addr;
                    }
                    pc.addr[SLOTS] = scratch;
                    pc.addr[JOINS] = scratch + join_offset as u64;
                    pc.addr[VMA] = input.base_vma;
                    // Check the actual addresses after staged arena rebinding,
                    // including STATUS after a partial image word and JOINS
                    // after the variable-length occupancy bitmap.
                    if pc.addr[..VMA].iter().any(|&a| a % 16 != 0) {
                        return Err("unaligned ELF64 wave column".into());
                    }
                    let dispatch = |stage: LinkStage, n: u32, row: u32| -> Result<u64, String> {
                        if n == 0 {
                            return Ok(0);
                        }
                        self.record_wave_dispatch(
                            cb,
                            &pipes[stage as usize],
                            Push { n, row, ..pc },
                            n,
                        )?;
                        Ok(1)
                    };
                    use LinkStage::*;
                    dispatches += dispatch(Prepare, slots.max(capacity.div_ceil(4)), capacity)?;
                    for stage in [HashSymbols, InternNames, ResolveSemilattice] {
                        dispatches += dispatch(stage, ns, capacity)?;
                    }
                    if count != 0 {
                        dispatches += dispatch(LayoutInputs, count, capacity)?;
                        let layout = pc.addr[LAYOUT];
                        self.record_recursive_scan(
                            cb,
                            &self.pipelines[MonoidKind::AffineAlign as usize],
                            layout,
                            layout,
                            count,
                            true,
                            &levels,
                        )?;
                        self.emit_compute_barrier(cb);
                        dispatches += 1 + levels.len() as u64 * 3;
                        dispatches += dispatch(LayoutSections, count, capacity)?;
                    }
                    dispatches += dispatch(FinalizeSymbols, ns, capacity)?;
                    if count != 0 && capacity != 0 {
                        let lanes = capacity
                            .div_ceil(count)
                            .div_ceil(4)
                            .clamp(1, 1 << 17)
                            .next_power_of_two();
                        dispatches +=
                            dispatch(ScatterSections, count * lanes, lanes.trailing_zeros())?;
                    }
                    dispatches += dispatch(ApplyRelocs, nr, capacity)?;
                    Ok(())
                },
            )?
        };
        // Prepare wrote all image/status words, FinalizeSymbols all symbol
        // fields and LayoutSections all offset/VMA pairs before the fence.
        status.len = 2;
        match status[1] >> 32 {
            0 => (),
            1 => return Err("ELF64 output too small".into()),
            _ => return Err("overlapping ELF64 RELA patches".into()),
        }
        let used_bytes = status[1] as u32;
        symbols.len = ns as usize;
        sections.len = count as usize;
        output.len = capacity as usize;
        Ok(LinkWave {
            symbols: WaveBuffer::Unified(symbols),
            sections: WaveBuffer::Unified(sections),
            output: WaveBuffer::Unified(output),
            status: LinkDiagnostic::decode(status[0])?,
            report: LinkReport {
                backend: WaveBackend::Vulkan,
                queue_submits: 1,
                gpu_dispatches: dispatches,
                used_bytes,
                compute_time,
                wall_time: start.elapsed(),
            },
        })
    }
}
