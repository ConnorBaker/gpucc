//! `.eh_frame` parser, linker-side FDE filtering / relocation, and the `.eh_frame_hdr`
//! (`PT_GNU_EH_FRAME`) binary-search index.
//!
//! Three layers, each usable on its own:
//!
//! 1. [`parse_eh_frame`] splits a section into CIEs and FDEs (any number of CIEs, 64-bit
//!    extended lengths, the zero terminator) and decodes the fields the unwinder's lookup needs.
//!    Record boundaries are found by one sequential walk of the length chain; records are then
//!    decoded on several threads.
//! 2. [`link_eh_frames`] is the linker step: it takes the `.eh_frame` inputs of every object
//!    with their resolved relocations, drops FDEs whose function was garbage-collected or folded
//!    by ICF, keeps one copy of each distinct CIE, lays the survivors out, rewrites CIE pointers
//!    and applies the relocations.
//! 3. [`build_eh_frame_hdr`] emits the header for a sorted `(initial_pc, fde_vma)` table;
//!    [`par_radix_sort`] produces that order with a parallel most-significant-digit partition
//!    followed by per-bucket least-significant-digit passes.
//!
//! The header always has the layout the runtime's fast path requires: `version = 1`,
//! `eh_frame_ptr_enc = DW_EH_PE_pcrel | DW_EH_PE_sdata4` (`0x1b`), `fde_count_enc =
//! DW_EH_PE_udata4` (`0x03`), `table_enc = DW_EH_PE_datarel | DW_EH_PE_sdata4` (`0x3b`).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Mutex;
use std::thread;

use crate::EhError;
use crate::cie_fde::{
    Arch, R_AARCH64_ABS64, R_AARCH64_PREL32, R_X86_64_64, R_X86_64_PC32,
};
use crate::leb128::{
    DW_EH_PE_ABSPTR, DW_EH_PE_DATAREL_SDATA4, DW_EH_PE_OMIT, DW_EH_PE_PCREL,
    DW_EH_PE_PCREL_SDATA4, DW_EH_PE_UDATA4, DecodedPointer, PeBases, encoded_pointer_size,
    read_encoded_pointer, read_sleb128, read_uleb128,
};

pub const EH_FRAME_HDR_VERSION: u8 = 1;
pub const EH_FRAME_HDR_PTR_ENC: u8 = DW_EH_PE_PCREL_SDATA4;
pub const EH_FRAME_HDR_COUNT_ENC: u8 = DW_EH_PE_UDATA4;
pub const EH_FRAME_HDR_TABLE_ENC: u8 = DW_EH_PE_DATAREL_SDATA4;
/// Bytes before the search table: four encoding bytes, `eh_frame_ptr`, `fde_count`.
pub const EH_FRAME_HDR_FIXED_SIZE: usize = 12;
/// Section alignment of `.eh_frame_hdr`.
pub const EH_FRAME_HDR_ALIGN: u64 = 4;
/// `p_type` of the program header that locates `.eh_frame_hdr`.
pub const PT_GNU_EH_FRAME: u32 = 0x6474_e550;

pub const R_X86_64_PC64: u32 = 24;
pub const R_AARCH64_PREL64: u32 = 260;

/// Below this many records (or table rows) the work is done on the calling thread: spawning
/// costs more than it saves.
const PARALLEL_THRESHOLD: usize = 4096;
/// Below this many input bytes a link parses its inputs on the calling thread.
const PARALLEL_INPUT_BYTES: usize = 64 * 1024;
/// Buckets smaller than this are finished with a comparison sort.
const SMALL_BUCKET: usize = 64;

/// The number of worker threads to use when the caller passes `threads == 0`.
pub fn default_threads() -> usize {
    thread::available_parallelism().map_or(1, |count| count.get())
}

/// Thread count for `items` units of work: 1 below the threshold, otherwise the request
/// (`0` = all cores) capped at one thread per item.
fn effective_threads(requested: usize, items: usize) -> usize {
    if items < PARALLEL_THRESHOLD {
        return 1;
    }
    let requested = if requested == 0 { default_threads() } else { requested };
    requested.clamp(1, items)
}

/// Applies `work` to `threads` contiguous chunks of `items`, one thread per chunk, and returns
/// the per-chunk results in input order. The caller picks `threads` with
/// [`effective_threads`]; with one thread (or one item) nothing is spawned.
fn par_chunks<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    work: impl Fn(&[T]) -> R + Sync,
) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    if threads == 1 {
        return vec![work(items)];
    }
    let chunk_len = items.len().div_ceil(threads);
    let work = &work;
    thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk_len)
            .map(|chunk| scope.spawn(move || work(chunk)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("eh_frame worker thread panicked"))
            .collect()
    })
}

fn collect_results<R>(chunks: Vec<Result<Vec<R>, EhError>>) -> Result<Vec<R>, EhError> {
    let mut out = Vec::new();
    for chunk in chunks {
        out.extend(chunk?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------------------------

/// A Common Information Entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CieRecord {
    /// Offset of the record's length word within the section.
    pub offset: usize,
    /// Total size including the length word(s).
    pub size: usize,
    pub version: u8,
    pub augmentation: String,
    pub code_align: u64,
    pub data_align: i64,
    pub ra_reg: u64,
    /// The augmentation string starts with `z`, so CIE and FDEs carry sized augmentation data.
    pub has_augmentation_data: bool,
    /// `R`: encoding of FDE `pc_begin` (`DW_EH_PE_absptr` when absent).
    pub fde_encoding: u8,
    /// `L`: encoding of the FDE's LSDA pointer.
    pub lsda_encoding: Option<u8>,
    /// `P`: personality encoding, decoded pointer, and the offset of the pointer field.
    pub personality: Option<(u8, DecodedPointer, usize)>,
    /// `S`: signal trampoline frame.
    pub signal_frame: bool,
    /// Initial instructions, including trailing padding.
    pub initial_instructions: Range<usize>,
}

/// A Frame Description Entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdeRecord {
    /// Offset of the record's length word within the section.
    pub offset: usize,
    /// Total size including the length word(s).
    pub size: usize,
    /// Offset of the CIE-pointer field within the section.
    pub cie_pointer_offset: usize,
    /// Offset of the CIE this FDE refers to.
    pub cie_offset: usize,
    /// Index of that CIE in [`ParsedEhFrame::cies`].
    pub cie_index: usize,
    /// Offset of the `pc_begin` field within the section.
    pub pc_begin_offset: usize,
    /// First address covered. Meaningful only when the section has been relocated.
    pub initial_pc: u64,
    /// Number of bytes of code covered.
    pub pc_range: u64,
    /// Offset of the LSDA pointer field, when the CIE has an `L` augmentation.
    pub lsda_offset: Option<usize>,
    /// The LSDA address; `None` when absent or null.
    pub lsda: Option<u64>,
    /// Call frame instructions, including trailing padding.
    pub instructions: Range<usize>,
}

/// The records of one `.eh_frame` section.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedEhFrame {
    /// CIEs in ascending offset order.
    pub cies: Vec<CieRecord>,
    /// FDEs in ascending offset order.
    pub fdes: Vec<FdeRecord>,
    /// Offset of the zero length word that ends the section, if there is one. Anything after it
    /// is ignored, as the runtime ignores it.
    pub terminator: Option<usize>,
}

/// One record's extent, found by walking the length chain.
#[derive(Debug, Clone, Copy)]
struct RawRecord {
    offset: usize,
    id_offset: usize,
    end: usize,
    id: u32,
}

fn read_u32(data: &[u8], at: usize, what: &'static str) -> Result<u32, EhError> {
    at.checked_add(4)
        .and_then(|end| data.get(at..end))
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .ok_or(EhError::Truncated { what, offset: at })
}

fn read_u8(data: &[u8], at: usize, what: &'static str) -> Result<u8, EhError> {
    data.get(at).copied().ok_or(EhError::Truncated { what, offset: at })
}

fn scan_records(data: &[u8]) -> Result<(Vec<RawRecord>, Option<usize>), EhError> {
    let mut records = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let length = read_u32(data, pos, "record length")?;
        if length == 0 {
            return Ok((records, Some(pos)));
        }
        let (id_offset, body_len) = if length == u32::MAX {
            // 64-bit extended length; the CIE id / CIE pointer stays 4 bytes in .eh_frame.
            let low = read_u32(data, pos + 4, "extended record length")?;
            let high = read_u32(data, pos + 8, "extended record length")?;
            (pos + 12, (u64::from(high) << 32) | u64::from(low))
        } else {
            (pos + 4, u64::from(length))
        };
        let end = usize::try_from(body_len)
            .ok()
            .and_then(|len| id_offset.checked_add(len))
            .filter(|end| *end <= data.len())
            .ok_or(EhError::Malformed {
                what: "record length runs past the end of the section",
                offset: pos,
            })?;
        if body_len < 4 {
            return Err(EhError::Malformed {
                what: "record too short for its CIE id",
                offset: pos,
            });
        }
        let id = read_u32(data, id_offset, "CIE id")?;
        records.push(RawRecord {
            offset: pos,
            id_offset,
            end,
            id,
        });
        pos = end;
    }
    Ok((records, None))
}

fn parse_cie(data: &[u8], raw: &RawRecord, section_vma: u64) -> Result<CieRecord, EhError> {
    // Confine every read to this record.
    let record = &data[..raw.end];
    let mut pos = raw.id_offset + 4;
    let version = read_u8(record, pos, "CIE version")?;
    if !matches!(version, 1 | 3 | 4) {
        return Err(EhError::Unsupported {
            what: "CIE version",
            value: version,
            offset: pos,
        });
    }
    pos += 1;
    let augmentation_start = pos;
    let augmentation_len = record[pos..]
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(EhError::Malformed {
            what: "unterminated CIE augmentation string",
            offset: augmentation_start,
        })?;
    let augmentation_bytes = &record[pos..pos + augmentation_len];
    let augmentation = String::from_utf8_lossy(augmentation_bytes).into_owned();
    pos += augmentation_len + 1;
    if version == 4 {
        pos += 2; // address_size, segment_selector_size
    }
    if augmentation_bytes.starts_with(b"eh") {
        pos += 8; // legacy EH data pointer
    }
    let code_align = read_uleb128(record, &mut pos)?;
    let data_align = read_sleb128(record, &mut pos)?;
    let ra_reg = if version == 1 {
        let value = read_u8(record, pos, "CIE return address register")?;
        pos += 1;
        u64::from(value)
    } else {
        read_uleb128(record, &mut pos)?
    };

    let has_augmentation_data = augmentation_bytes.first() == Some(&b'z');
    let mut fde_encoding = DW_EH_PE_ABSPTR;
    let mut lsda_encoding = None;
    let mut personality = None;
    let mut signal_frame = false;
    if has_augmentation_data {
        let length_at = pos;
        let length = read_uleb128(record, &mut pos)?;
        let data_end = usize::try_from(length)
            .ok()
            .and_then(|len| pos.checked_add(len))
            .filter(|end| *end <= raw.end)
            .ok_or(EhError::Malformed {
                what: "CIE augmentation data runs past the record",
                offset: length_at,
            })?;
        let augmentation_data = &data[..data_end];
        for letter in &augmentation_bytes[1..] {
            match letter {
                b'R' => {
                    fde_encoding = read_u8(augmentation_data, pos, "FDE pointer encoding")?;
                    pos += 1;
                }
                b'L' => {
                    lsda_encoding = Some(read_u8(augmentation_data, pos, "LSDA encoding")?);
                    pos += 1;
                }
                b'P' => {
                    let encoding = read_u8(augmentation_data, pos, "personality encoding")?;
                    pos += 1;
                    let field = pos;
                    let pointer = read_encoded_pointer(
                        augmentation_data,
                        &mut pos,
                        encoding,
                        section_vma,
                        &PeBases::default(),
                    )?;
                    personality = Some((encoding, pointer, field));
                }
                b'S' => signal_frame = true,
                // 'B' (AArch64 pointer-authentication B key) and 'G' (memory tagging) carry no
                // data. Anything unknown ends interpretation; the length still bounds the data.
                b'B' | b'G' => {}
                _ => break,
            }
        }
        pos = data_end;
    } else if !augmentation_bytes.is_empty() && augmentation_bytes != b"eh" {
        return Err(EhError::Malformed {
            what: "unknown CIE augmentation without a length",
            offset: augmentation_start,
        });
    }
    if pos > raw.end {
        return Err(EhError::Malformed {
            what: "CIE header runs past the record",
            offset: raw.offset,
        });
    }
    Ok(CieRecord {
        offset: raw.offset,
        size: raw.end - raw.offset,
        version,
        augmentation,
        code_align,
        data_align,
        ra_reg,
        has_augmentation_data,
        fde_encoding,
        lsda_encoding,
        personality,
        signal_frame,
        initial_instructions: pos..raw.end,
    })
}

fn parse_fde(
    data: &[u8],
    raw: &RawRecord,
    cies: &[CieRecord],
    section_vma: u64,
) -> Result<FdeRecord, EhError> {
    let record = &data[..raw.end];
    let dangling = EhError::Malformed {
        what: "FDE refers to a CIE that is not in the section",
        offset: raw.offset,
    };
    let cie_offset = raw
        .id_offset
        .checked_sub(raw.id as usize)
        .ok_or(dangling.clone())?;
    let cie_index = cies
        .binary_search_by_key(&cie_offset, |cie| cie.offset)
        .map_err(|_| dangling)?;
    let cie = &cies[cie_index];

    let mut pos = raw.id_offset + 4;
    let pc_begin_offset = pos;
    let bases = PeBases::default();
    let begin = read_encoded_pointer(record, &mut pos, cie.fde_encoding, section_vma, &bases)?;
    if begin.indirect {
        return Err(EhError::Unsupported {
            what: "indirect FDE pointer encoding",
            value: cie.fde_encoding,
            offset: pc_begin_offset,
        });
    }
    // The range uses the value format alone: it is a length, not an address.
    let range = read_encoded_pointer(record, &mut pos, cie.fde_encoding & 0x0f, 0, &bases)?;

    let mut lsda_offset = None;
    let mut lsda = None;
    if cie.has_augmentation_data {
        let length_at = pos;
        let length = read_uleb128(record, &mut pos)?;
        let data_end = usize::try_from(length)
            .ok()
            .and_then(|len| pos.checked_add(len))
            .filter(|end| *end <= raw.end)
            .ok_or(EhError::Malformed {
                what: "FDE augmentation data runs past the record",
                offset: length_at,
            })?;
        if let Some(encoding) = cie.lsda_encoding.filter(|enc| *enc != DW_EH_PE_OMIT) {
            lsda_offset = Some(pos);
            let pointer =
                read_encoded_pointer(&data[..data_end], &mut pos, encoding, section_vma, &bases)?;
            lsda = (pointer.value != 0).then_some(pointer.value);
        }
        pos = data_end;
    }
    Ok(FdeRecord {
        offset: raw.offset,
        size: raw.end - raw.offset,
        cie_pointer_offset: raw.id_offset,
        cie_offset,
        cie_index,
        pc_begin_offset,
        initial_pc: begin.value,
        pc_range: range.value,
        lsda_offset,
        lsda,
        instructions: pos..raw.end,
    })
}

/// Parses an `.eh_frame` section.
///
/// `section_vma` is the address of `data[0]`; it is the base for PC-relative fields. For an
/// unrelocated section from an object file pass 0: the structure is still exact, while
/// `initial_pc` and `lsda` are whatever the unrelocated fields decode to. `threads == 0` uses
/// every available core.
pub fn parse_eh_frame(
    data: &[u8],
    section_vma: u64,
    threads: usize,
) -> Result<ParsedEhFrame, EhError> {
    let (records, terminator) = scan_records(data)?;
    let cies = records
        .iter()
        .filter(|raw| raw.id == 0)
        .map(|raw| parse_cie(data, raw, section_vma))
        .collect::<Result<Vec<_>, _>>()?;
    let fde_records: Vec<RawRecord> = records.into_iter().filter(|raw| raw.id != 0).collect();
    let cies_ref = &cies;
    let threads = effective_threads(threads, fde_records.len());
    let fdes = collect_results(par_chunks(&fde_records, threads, |chunk| {
        chunk
            .iter()
            .map(|raw| parse_fde(data, raw, cies_ref, section_vma))
            .collect()
    }))?;
    Ok(ParsedEhFrame {
        cies,
        fdes,
        terminator,
    })
}

// ---------------------------------------------------------------------------------------------
// Parallel radix sort
// ---------------------------------------------------------------------------------------------

/// One row of the `.eh_frame_hdr` search table, ordered by `(initial_pc, fde_vma)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HdrEntry {
    /// First address of the function.
    pub initial_pc: u64,
    /// Address of the FDE's length word.
    pub fde_vma: u64,
}

/// Sorts a slice by `initial_pc` with stable byte-wise counting passes over the low
/// `significant_bits` of `initial_pc - min`, then orders equal-PC runs by `fde_vma`.
fn lsd_radix_sort(entries: &mut [HdrEntry], min: u64, significant_bits: u32) {
    if entries.len() < SMALL_BUCKET {
        entries.sort_unstable();
        return;
    }
    let mut scratch = vec![HdrEntry::default(); entries.len()];
    let mut in_scratch = false;
    for pass in 0..significant_bits.div_ceil(8) {
        let shift = pass * 8;
        let digit = |entry: &HdrEntry| ((entry.initial_pc.wrapping_sub(min) >> shift) & 0xff) as usize;
        let (source, target): (&[HdrEntry], &mut [HdrEntry]) = if in_scratch {
            (&scratch[..], &mut entries[..])
        } else {
            (&entries[..], &mut scratch[..])
        };
        let mut counts = [0usize; 256];
        for entry in source {
            counts[digit(entry)] += 1;
        }
        if counts.contains(&source.len()) {
            continue; // every key has the same digit: the pass would be the identity
        }
        let mut next = 0usize;
        for count in &mut counts {
            let start = next;
            next += *count;
            *count = start;
        }
        for entry in source {
            let slot = &mut counts[digit(entry)];
            target[*slot] = *entry;
            *slot += 1;
        }
        in_scratch = !in_scratch;
    }
    if in_scratch {
        entries.copy_from_slice(&scratch);
    }
    // The passes ordered by PC only. Runs of equal PC are rare (ICF aliases) and short.
    let mut run_start = 0;
    for index in 1..=entries.len() {
        if index == entries.len() || entries[index].initial_pc != entries[run_start].initial_pc {
            if index - run_start > 1 {
                entries[run_start..index].sort_unstable_by_key(|entry| entry.fde_vma);
            }
            run_start = index;
        }
    }
}

/// Sorts `entries` by `(initial_pc, fde_vma)` on up to `threads` threads (`0` = all cores).
///
/// The result is the same for every thread count. Large inputs are partitioned by the most
/// significant varying byte of `initial_pc` — each thread scatters its own chunk into disjoint
/// regions computed from a prefix sum of the per-thread histograms — and the 256 buckets are
/// then sorted independently.
pub fn par_radix_sort(entries: &mut Vec<HdrEntry>, threads: usize) {
    let len = entries.len();
    if len < 2 {
        return;
    }
    let threads = effective_threads(threads, len);
    let (min, max) = par_chunks(entries, threads, |chunk| {
        chunk.iter().fold((u64::MAX, 0u64), |(low, high), entry| {
            (low.min(entry.initial_pc), high.max(entry.initial_pc))
        })
    })
    .into_iter()
    .fold((u64::MAX, 0u64), |(low, high), (chunk_low, chunk_high)| {
        (low.min(chunk_low), high.max(chunk_high))
    });
    let significant_bits = 64 - (max - min).leading_zeros();
    if threads == 1 {
        lsd_radix_sort(entries, min, significant_bits);
        return;
    }

    // Top digit: the highest 8 significant bits of the normalised key.
    let shift = significant_bits.saturating_sub(8);
    let bucket_of = |entry: &HdrEntry| ((entry.initial_pc - min) >> shift) as usize;
    let chunk_len = len.div_ceil(threads);
    let histograms: Vec<[usize; 256]> = par_chunks(entries, threads, |chunk| {
        let mut counts = [0usize; 256];
        for entry in chunk {
            counts[bucket_of(entry)] += 1;
        }
        counts
    });
    debug_assert_eq!(histograms.len(), entries.chunks(chunk_len).len());

    let mut scattered = vec![HdrEntry::default(); len];
    {
        // Carve the output into one region per (bucket, chunk), bucket-major, so that chunk
        // order is preserved inside a bucket and no two threads share a region.
        let mut regions: Vec<Vec<&mut [HdrEntry]>> =
            histograms.iter().map(|_| Vec::with_capacity(256)).collect();
        let mut rest: &mut [HdrEntry] = &mut scattered;
        for bucket in 0..256 {
            for (chunk_index, histogram) in histograms.iter().enumerate() {
                let (region, tail) = std::mem::take(&mut rest).split_at_mut(histogram[bucket]);
                regions[chunk_index].push(region);
                rest = tail;
            }
        }
        thread::scope(|scope| {
            for (chunk, mut chunk_regions) in entries.chunks(chunk_len).zip(regions) {
                scope.spawn(move || {
                    let mut cursors = [0usize; 256];
                    for entry in chunk {
                        let bucket = bucket_of(entry);
                        chunk_regions[bucket][cursors[bucket]] = *entry;
                        cursors[bucket] += 1;
                    }
                });
            }
        });
    }

    {
        // Sort the buckets, largest first, from a shared queue.
        let mut buckets: Vec<&mut [HdrEntry]> = Vec::with_capacity(256);
        let mut rest: &mut [HdrEntry] = &mut scattered;
        for bucket in 0..256 {
            let size: usize = histograms.iter().map(|histogram| histogram[bucket]).sum();
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(size);
            if size > 1 {
                buckets.push(head);
            }
            rest = tail;
        }
        buckets.sort_by_key(|bucket| bucket.len());
        let queue = Mutex::new(buckets);
        thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        let next = queue.lock().expect("bucket queue poisoned").pop();
                        let Some(bucket) = next else { break };
                        // Inside a bucket only the bits below the top digit still vary.
                        lsd_radix_sort(bucket, min, shift);
                    }
                });
            }
        });
    }
    *entries = scattered;
}

// ---------------------------------------------------------------------------------------------
// .eh_frame_hdr
// ---------------------------------------------------------------------------------------------

fn rel32(target: u64, base: u64, what: &'static str) -> Result<[u8; 4], EhError> {
    let delta = target.wrapping_sub(base) as i64;
    i32::try_from(delta)
        .map(i32::to_le_bytes)
        .map_err(|_| EhError::OutOfRange {
            what,
            value: i128::from(delta),
        })
}

/// Emits `.eh_frame_hdr` for a table already sorted by strictly ascending `initial_pc`.
///
/// `eh_frame_vma` and `hdr_vma` are the final addresses of the two sections. Everything in the
/// header is a 32-bit displacement, so the image stays position-independent; the function fails
/// if a displacement does not fit.
pub fn build_eh_frame_hdr(
    sorted: &[HdrEntry],
    eh_frame_vma: u64,
    hdr_vma: u64,
) -> Result<Vec<u8>, EhError> {
    let count = u32::try_from(sorted.len()).map_err(|_| EhError::OutOfRange {
        what: ".eh_frame_hdr FDE count",
        value: sorted.len() as i128,
    })?;
    if let Some(index) = sorted
        .windows(2)
        .position(|pair| pair[0].initial_pc >= pair[1].initial_pc)
    {
        return Err(EhError::Malformed {
            what: ".eh_frame_hdr table is not strictly ascending by initial PC",
            offset: index + 1,
        });
    }
    let mut out = Vec::with_capacity(EH_FRAME_HDR_FIXED_SIZE + 8 * sorted.len());
    out.extend_from_slice(&[
        EH_FRAME_HDR_VERSION,
        EH_FRAME_HDR_PTR_ENC,
        EH_FRAME_HDR_COUNT_ENC,
        EH_FRAME_HDR_TABLE_ENC,
    ]);
    // eh_frame_ptr is PC-relative to its own field, 4 bytes into the header.
    out.extend_from_slice(&rel32(eh_frame_vma, hdr_vma.wrapping_add(4), "eh_frame_ptr")?);
    out.extend_from_slice(&count.to_le_bytes());
    let threads = effective_threads(0, sorted.len());
    let rows = collect_results(par_chunks(sorted, threads, |chunk| {
        let mut bytes = Vec::with_capacity(8 * chunk.len());
        for entry in chunk {
            // Both columns are relative to the start of .eh_frame_hdr (DW_EH_PE_datarel).
            bytes.extend_from_slice(&rel32(entry.initial_pc, hdr_vma, "table initial PC")?);
            bytes.extend_from_slice(&rel32(entry.fde_vma, hdr_vma, "table FDE address")?);
        }
        Ok(bytes)
    }))?;
    out.extend_from_slice(&rows);
    Ok(out)
}

/// Sorts `entries` and keeps one row per `initial_pc` (the lowest `fde_vma`), which is the form
/// [`build_eh_frame_hdr`] accepts. Two FDEs share a PC when ICF made their functions aliases.
pub fn sort_and_dedup_entries(entries: &mut Vec<HdrEntry>, threads: usize) {
    par_radix_sort(entries, threads);
    entries.dedup_by_key(|entry| entry.initial_pc);
}

/// Builds `.eh_frame_hdr` for an already-linked `.eh_frame` section: parse, collect
/// `(initial_pc, fde_vma)`, sort in parallel, emit.
pub fn eh_frame_hdr_for_section(
    eh_frame: &[u8],
    eh_frame_vma: u64,
    hdr_vma: u64,
    threads: usize,
) -> Result<Vec<u8>, EhError> {
    let parsed = parse_eh_frame(eh_frame, eh_frame_vma, threads)?;
    let mut entries: Vec<HdrEntry> = parsed
        .fdes
        .iter()
        .map(|fde| HdrEntry {
            initial_pc: fde.initial_pc,
            fde_vma: eh_frame_vma.wrapping_add(fde.offset as u64),
        })
        .collect();
    sort_and_dedup_entries(&mut entries, threads);
    build_eh_frame_hdr(&entries, eh_frame_vma, hdr_vma)
}

/// A decoded `.eh_frame_hdr`, with the lookup the runtime performs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhFrameHdr {
    /// Address of `.eh_frame`.
    pub eh_frame_vma: u64,
    /// The search table, in file order.
    pub entries: Vec<HdrEntry>,
}

impl EhFrameHdr {
    /// Decodes a header in the layout [`build_eh_frame_hdr`] writes (the only one the runtime
    /// binary-searches); `hdr_vma` is the address of `data[0]`.
    pub fn parse(data: &[u8], hdr_vma: u64) -> Result<Self, EhError> {
        let version = read_u8(data, 0, ".eh_frame_hdr version")?;
        if version != EH_FRAME_HDR_VERSION {
            return Err(EhError::Unsupported {
                what: ".eh_frame_hdr version",
                value: version,
                offset: 0,
            });
        }
        let expected = [EH_FRAME_HDR_PTR_ENC, EH_FRAME_HDR_COUNT_ENC, EH_FRAME_HDR_TABLE_ENC];
        for (index, wanted) in expected.into_iter().enumerate() {
            let encoding = read_u8(data, 1 + index, ".eh_frame_hdr encoding")?;
            if encoding != wanted {
                return Err(EhError::Unsupported {
                    what: ".eh_frame_hdr encoding",
                    value: encoding,
                    offset: 1 + index,
                });
            }
        }
        let signed = |at: usize, what| read_u32(data, at, what).map(|raw| i64::from(raw as i32));
        let eh_frame_vma = hdr_vma
            .wrapping_add(4)
            .wrapping_add(signed(4, "eh_frame_ptr")? as u64);
        let count = read_u32(data, 8, "fde_count")? as usize;
        let table_end = count
            .checked_mul(8)
            .and_then(|size| size.checked_add(EH_FRAME_HDR_FIXED_SIZE))
            .filter(|end| *end <= data.len())
            .ok_or(EhError::Truncated {
                what: ".eh_frame_hdr table",
                offset: EH_FRAME_HDR_FIXED_SIZE,
            })?;
        let entries = data[EH_FRAME_HDR_FIXED_SIZE..table_end]
            .chunks_exact(8)
            .map(|row| {
                let column = |at: usize| {
                    let raw = i32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
                    hdr_vma.wrapping_add(i64::from(raw) as u64)
                };
                HdrEntry {
                    initial_pc: column(0),
                    fde_vma: column(4),
                }
            })
            .collect();
        Ok(EhFrameHdr {
            eh_frame_vma,
            entries,
        })
    }

    /// Address of the FDE whose function starts at or before `pc`: the last row with
    /// `initial_pc <= pc`. The caller still checks `pc` against that FDE's range.
    pub fn lookup(&self, pc: u64) -> Option<u64> {
        let after = self.entries.partition_point(|entry| entry.initial_pc <= pc);
        after.checked_sub(1).map(|index| self.entries[index].fde_vma)
    }
}

// ---------------------------------------------------------------------------------------------
// Linker step
// ---------------------------------------------------------------------------------------------

/// What a relocation in an input `.eh_frame` resolved to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelocTarget {
    /// Final `S + A`.
    Address(u64),
    /// The target section was removed by `--gc-sections`.
    GcDiscarded,
    /// The target section was folded into an identical one by ICF; the surviving copy has its
    /// own FDE.
    IcfFolded,
}

/// How a relocation's value is computed and stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EhRelocKind {
    /// 32-bit `S + A - P`: `R_AARCH64_PREL32`, `R_X86_64_PC32`.
    Pc32,
    /// 64-bit `S + A - P`: `R_AARCH64_PREL64`, `R_X86_64_PC64`.
    Pc64,
    /// 64-bit `S + A`: `R_AARCH64_ABS64`, `R_X86_64_64`.
    Abs64,
}

impl EhRelocKind {
    /// Classifies an ELF relocation type, or `None` if it cannot appear in `.eh_frame`.
    pub fn from_elf(arch: Arch, r_type: u32) -> Option<Self> {
        match (arch, r_type) {
            (Arch::Aarch64, R_AARCH64_PREL32) | (Arch::X86_64, R_X86_64_PC32) => Some(Self::Pc32),
            (Arch::Aarch64, R_AARCH64_PREL64) | (Arch::X86_64, R_X86_64_PC64) => Some(Self::Pc64),
            (Arch::Aarch64, R_AARCH64_ABS64) | (Arch::X86_64, R_X86_64_64) => Some(Self::Abs64),
            _ => None,
        }
    }

    fn size(self) -> usize {
        match self {
            EhRelocKind::Pc32 => 4,
            EhRelocKind::Pc64 | EhRelocKind::Abs64 => 8,
        }
    }

    /// Whether a field in pointer encoding `encoding` is one this relocation can fill: same
    /// width, and PC-relative exactly when the encoding is.
    fn fits_encoding(self, encoding: u8) -> bool {
        let pc_relative = match encoding & 0x70 {
            0x00 => false,
            DW_EH_PE_PCREL => true,
            _ => return false,
        };
        let is_pc_relative = !matches!(self, EhRelocKind::Abs64);
        encoded_pointer_size(encoding) == Ok(Some(self.size())) && pc_relative == is_pc_relative
    }
}

/// A relocation against an input `.eh_frame`, already resolved by the linker's symbol table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EhInputReloc {
    /// Offset of the field within the input section.
    pub offset: u64,
    pub kind: EhRelocKind,
    pub target: RelocTarget,
}

/// One object's `.eh_frame` section with its relocations (RELA: field contents are ignored).
#[derive(Debug, Clone, Copy)]
pub struct EhFrameInput<'a> {
    pub data: &'a [u8],
    pub relocs: &'a [EhInputReloc],
}

/// What [`link_eh_frames`] kept and dropped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LinkStats {
    pub input_cies: usize,
    pub output_cies: usize,
    pub input_fdes: usize,
    pub output_fdes: usize,
    /// FDEs whose function was garbage-collected.
    pub dropped_gc: usize,
    /// FDEs whose function ICF folded away.
    pub dropped_icf: usize,
    /// FDEs whose function resolved to an address another FDE already covers.
    pub dropped_duplicate_pc: usize,
}

/// The merged, relocated output `.eh_frame`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedEhFrame {
    /// Final section contents.
    pub bytes: Vec<u8>,
    /// The address the section was laid out for.
    pub vma: u64,
    /// The search table, sorted and unique by `initial_pc`.
    pub entries: Vec<HdrEntry>,
    pub stats: LinkStats,
}

impl LinkedEhFrame {
    /// The `.eh_frame_hdr` section for this output, placed at `hdr_vma`.
    pub fn eh_frame_hdr(&self, hdr_vma: u64) -> Result<Vec<u8>, EhError> {
        build_eh_frame_hdr(&self.entries, self.vma, hdr_vma)
    }
}

struct ParsedInput {
    parsed: ParsedEhFrame,
    /// The input's relocations sorted by offset.
    relocs: Vec<EhInputReloc>,
}

fn relocs_in(relocs: &[EhInputReloc], range: Range<usize>) -> &[EhInputReloc] {
    let start = relocs.partition_point(|reloc| reloc.offset < range.start as u64);
    let end = relocs.partition_point(|reloc| reloc.offset < range.end as u64);
    &relocs[start..end]
}

/// A record chosen for the output.
struct Piece {
    input: usize,
    source: Range<usize>,
    /// Offset in the output section.
    out_offset: usize,
    /// For an FDE: offset of its CIE-pointer field in the input, and its CIE's output offset.
    fde: Option<(usize, usize)>,
}

fn emit_piece(
    piece: &Piece,
    inputs: &[EhFrameInput<'_>],
    parsed: &[ParsedInput],
    out_vma: u64,
) -> Result<Vec<u8>, EhError> {
    let mut bytes = inputs[piece.input].data[piece.source.clone()].to_vec();
    if let Some((pointer_offset, cie_out_offset)) = piece.fde {
        let field = pointer_offset - piece.source.start;
        let pointer = u32::try_from(piece.out_offset + field - cie_out_offset).map_err(|_| {
            EhError::OutOfRange {
                what: "CIE pointer",
                value: (piece.out_offset + field - cie_out_offset) as i128,
            }
        })?;
        bytes[field..field + 4].copy_from_slice(&pointer.to_le_bytes());
    }
    for reloc in relocs_in(&parsed[piece.input].relocs, piece.source.clone()) {
        let field = reloc.offset as usize - piece.source.start;
        let size = reloc.kind.size();
        if field + size > bytes.len() {
            return Err(EhError::Malformed {
                what: "relocation runs past its record",
                offset: reloc.offset as usize,
            });
        }
        let place = out_vma.wrapping_add((piece.out_offset + field) as u64);
        // A reference to a discarded section (an LSDA, say) becomes null.
        let RelocTarget::Address(target) = reloc.target else {
            bytes[field..field + size].fill(0);
            continue;
        };
        match reloc.kind {
            EhRelocKind::Pc32 => {
                let value = rel32(target, place, ".eh_frame PC-relative relocation")?;
                bytes[field..field + 4].copy_from_slice(&value);
            }
            EhRelocKind::Pc64 => {
                let value = target.wrapping_sub(place);
                bytes[field..field + 8].copy_from_slice(&value.to_le_bytes());
            }
            EhRelocKind::Abs64 => bytes[field..field + 8].copy_from_slice(&target.to_le_bytes()),
        }
    }
    Ok(bytes)
}

/// Merges the `.eh_frame` sections of every input object into the output section at `out_vma`.
///
/// * An FDE is kept only if the relocation on its `pc_begin` field resolved to an address.
///   FDEs for garbage-collected or ICF-folded functions are dropped, as is every FDE after the
///   first that resolves to an address already covered (a folded symbol redirected to its
///   surviving twin).
/// * A CIE is emitted once per distinct content and personality target, and only if a kept FDE
///   uses it.
/// * Kept records are laid out in input order; CIE pointers are rewritten and relocations
///   applied for the final address.
///
/// Inputs are parsed, and output records produced, on up to `threads` threads (`0` = all
/// cores); the result does not depend on the thread count. A zero length word is appended when
/// `terminator` is set.
pub fn link_eh_frames(
    inputs: &[EhFrameInput<'_>],
    out_vma: u64,
    threads: usize,
    terminator: bool,
) -> Result<LinkedEhFrame, EhError> {
    // 1. Parse every input's structure, spreading the inputs across threads. A link with a
    //    single large input lets the section parser use the threads instead.
    let total_bytes: usize = inputs.iter().map(|input| input.data.len()).sum();
    let input_threads = if total_bytes < PARALLEL_INPUT_BYTES || inputs.len() < 2 {
        1
    } else {
        let requested = if threads == 0 { default_threads() } else { threads };
        requested.min(inputs.len())
    };
    let section_threads = if inputs.len() < 2 { threads } else { 1 };
    let parsed: Vec<ParsedInput> =
        collect_results(par_chunks(inputs, input_threads, |chunk| {
            chunk
                .iter()
                .map(|input| {
                    let parsed = parse_eh_frame(input.data, 0, section_threads)?;
                    let mut relocs = input.relocs.to_vec();
                    relocs.sort_by_key(|reloc| reloc.offset);
                    Ok(ParsedInput { parsed, relocs })
                })
                .collect()
        }))?;

    // 2. Classify FDEs by what their function resolved to.
    let mut stats = LinkStats::default();
    // (initial_pc, ordinal) for sorting; ordinal indexes `candidates`.
    let mut keys: Vec<HdrEntry> = Vec::new();
    // (input, fde index) per candidate.
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for (input_index, input) in parsed.iter().enumerate() {
        stats.input_cies += input.parsed.cies.len();
        stats.input_fdes += input.parsed.fdes.len();
        for (fde_index, fde) in input.parsed.fdes.iter().enumerate() {
            let field = fde.pc_begin_offset;
            let reloc = relocs_in(&input.relocs, field..field + 1)
                .first()
                .ok_or(EhError::Malformed {
                    what: "FDE pc_begin has no relocation",
                    offset: field,
                })?;
            // The relocation's value is taken as the function address, which is only right if
            // it fills the field the way the CIE says the field is encoded.
            if !reloc.kind.fits_encoding(input.parsed.cies[fde.cie_index].fde_encoding) {
                return Err(EhError::Malformed {
                    what: "FDE pc_begin relocation does not match the CIE's pointer encoding",
                    offset: field,
                });
            }
            match reloc.target {
                RelocTarget::Address(pc) => {
                    keys.push(HdrEntry {
                        initial_pc: pc,
                        fde_vma: candidates.len() as u64,
                    });
                    candidates.push((input_index, fde_index));
                }
                RelocTarget::GcDiscarded => stats.dropped_gc += 1,
                RelocTarget::IcfFolded => stats.dropped_icf += 1,
            }
        }
    }

    // 3. One FDE per address: sort by (pc, ordinal) and keep the first of each run.
    par_radix_sort(&mut keys, threads);
    let before = keys.len();
    keys.dedup_by_key(|key| key.initial_pc);
    stats.dropped_duplicate_pc = before - keys.len();
    let mut kept = vec![false; candidates.len()];
    for key in &keys {
        kept[key.fde_vma as usize] = true;
    }

    // 4. Lay out: each distinct CIE once, immediately before its first user. Two CIEs are the
    //    same when their bytes match and their relocations (the personality pointer) sit at
    //    the same place in the record and resolved to the same target.
    type CieKey<'a> = (&'a [u8], Vec<(u64, EhRelocKind, RelocTarget)>);
    let mut placed_cies: HashMap<CieKey<'_>, usize> = HashMap::new();
    // Output offset of each input CIE once it has been looked up, per input.
    let mut cie_out_offsets: Vec<Vec<Option<usize>>> = parsed
        .iter()
        .map(|input| vec![None; input.parsed.cies.len()])
        .collect();
    let mut pieces: Vec<Piece> = Vec::new();
    let mut fde_out_offsets = vec![0usize; candidates.len()];
    let mut out_size = 0usize;
    for (ordinal, (input_index, fde_index)) in candidates.iter().enumerate() {
        if !kept[ordinal] {
            continue;
        }
        let input = &parsed[*input_index];
        let fde = &input.parsed.fdes[*fde_index];
        let cie_out_offset = match cie_out_offsets[*input_index][fde.cie_index] {
            Some(offset) => offset,
            None => {
                let cie = &input.parsed.cies[fde.cie_index];
                let range = cie.offset..cie.offset + cie.size;
                let key: CieKey<'_> = (
                    &inputs[*input_index].data[range.clone()],
                    relocs_in(&input.relocs, range.clone())
                        .iter()
                        .map(|reloc| (reloc.offset - cie.offset as u64, reloc.kind, reloc.target))
                        .collect(),
                );
                let offset = *placed_cies.entry(key).or_insert_with(|| {
                    let offset = out_size;
                    pieces.push(Piece {
                        input: *input_index,
                        source: range,
                        out_offset: offset,
                        fde: None,
                    });
                    out_size += cie.size;
                    stats.output_cies += 1;
                    offset
                });
                cie_out_offsets[*input_index][fde.cie_index] = Some(offset);
                offset
            }
        };
        fde_out_offsets[ordinal] = out_size;
        pieces.push(Piece {
            input: *input_index,
            source: fde.offset..fde.offset + fde.size,
            out_offset: out_size,
            fde: Some((fde.cie_pointer_offset, cie_out_offset)),
        });
        out_size += fde.size;
        stats.output_fdes += 1;
    }

    // 5. Produce the records in parallel and concatenate.
    let parsed_ref = &parsed;
    let piece_threads = effective_threads(threads, pieces.len());
    let chunks = par_chunks(&pieces, piece_threads, |chunk| {
        let mut bytes = Vec::new();
        for piece in chunk {
            bytes.extend(emit_piece(piece, inputs, parsed_ref, out_vma)?);
        }
        Ok(bytes)
    });
    let mut bytes = Vec::with_capacity(out_size + 4);
    for chunk in chunks {
        bytes.extend(chunk?);
    }
    debug_assert_eq!(bytes.len(), out_size);
    if terminator {
        bytes.extend_from_slice(&[0; 4]);
    }

    // 6. The search table: `keys` is already in PC order.
    let entries = keys
        .iter()
        .map(|key| HdrEntry {
            initial_pc: key.initial_pc,
            fde_vma: out_vma.wrapping_add(fde_out_offsets[key.fde_vma as usize] as u64),
        })
        .collect();
    Ok(LinkedEhFrame {
        bytes,
        vma: out_vma,
        entries,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cie_fde::{EhFrameBuilder, FrameUnwindPlan, PrologueOffsets, SymbolRef, aarch64};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    fn plan(arch: Arch, name: &str, code_size: u32) -> FrameUnwindPlan {
        match arch {
            Arch::Aarch64 => FrameUnwindPlan {
                frame_size: 32,
                fp_lr_offset: Some(-32),
                saved_gprs: vec![(aarch64::X19, -16)],
                prologue: PrologueOffsets { frame_alloc: 4, fp_save: 4, fp_setup: 0, callee_saves: 8 },
                ..FrameUnwindPlan::new(arch, name, code_size)
            },
            Arch::X86_64 => FrameUnwindPlan {
                frame_size: 16,
                rbp_saved: true,
                cfa_on_fp: true,
                prologue: PrologueOffsets { frame_alloc: 1, fp_save: 1, fp_setup: 4, callee_saves: 0 },
                ..FrameUnwindPlan::new(arch, name, code_size)
            },
        }
    }

    /// Builds an input section and resolves its relocations with `resolve(symbol)`.
    fn input_for(
        arch: Arch,
        plans: &[FrameUnwindPlan],
        resolve: impl Fn(&str, i64) -> RelocTarget,
    ) -> (Vec<u8>, Vec<EhInputReloc>) {
        let mut builder = EhFrameBuilder::new(arch);
        for plan in plans {
            builder.add_function(plan).unwrap();
        }
        let section = builder.finish(false);
        let relocs = section
            .relocs
            .iter()
            .map(|reloc| EhInputReloc {
                offset: reloc.offset,
                kind: EhRelocKind::from_elf(arch, reloc.r_type).unwrap(),
                target: resolve(&reloc.symbol, reloc.addend),
            })
            .collect();
        (section.bytes, relocs)
    }

    #[test]
    fn parser_reads_back_what_the_builder_wrote() {
        for arch in [Arch::Aarch64, Arch::X86_64] {
            let mut builder = EhFrameBuilder::new(arch);
            builder.add_function(&plan(arch, "a", 64)).unwrap();
            let with_eh = FrameUnwindPlan {
                personality: Some("__gxx_personality_v0".into()),
                lsda: Some(SymbolRef::new("lsda", 0)),
                ..plan(arch, "b", 128)
            };
            builder.add_function(&with_eh).unwrap();
            builder.add_function(&plan(arch, "c", 32)).unwrap();
            let section = builder.finish(true);

            let parsed = parse_eh_frame(&section.bytes, 0x1000, 1).unwrap();
            assert_eq!(parsed.cies.len(), 2);
            assert_eq!(parsed.fdes.len(), 3);
            assert_eq!(parsed.terminator, Some(section.bytes.len() - 4));

            let plain = &parsed.cies[0];
            assert_eq!(plain.augmentation, "zR");
            assert_eq!(plain.version, 1);
            assert_eq!(plain.code_align, u64::from(arch.code_align()));
            assert_eq!(plain.data_align, -8);
            assert_eq!(plain.ra_reg, u64::from(arch.ra_reg()));
            assert_eq!(plain.fde_encoding, 0x1b);
            assert_eq!(plain.lsda_encoding, None);
            assert!(plain.personality.is_none());

            let eh = &parsed.cies[1];
            assert_eq!(eh.augmentation, "zPLR");
            assert_eq!(eh.lsda_encoding, Some(0x1b));
            let (encoding, pointer, field) = eh.personality.unwrap();
            assert_eq!(encoding, 0x9b);
            assert!(pointer.indirect);
            assert_eq!(pointer.value, 0, "unrelocated personality slot reads as null");
            assert_eq!(field as u64, section.relocs[1].offset);

            for (fde, info) in parsed.fdes.iter().zip(&section.fdes) {
                assert_eq!(fde.offset, info.fde_offset as usize);
                assert_eq!(fde.cie_offset, info.cie_offset as usize);
                assert_eq!(fde.pc_begin_offset, info.pc_begin_offset as usize);
                assert_eq!(fde.lsda_offset, info.lsda_offset.map(|offset| offset as usize));
                assert_eq!(fde.size % 8, 0);
            }
            assert_eq!(
                parsed.fdes.iter().map(|fde| fde.pc_range).collect::<Vec<_>>(),
                [64, 128, 32]
            );
            assert_eq!(parsed.fdes[1].cie_index, 1);
            assert_eq!(parsed.fdes[2].cie_index, 0);

            // The instruction ranges decode with the CIE's factors.
            for fde in &parsed.fdes {
                let cie = &parsed.cies[fde.cie_index];
                crate::cie_fde::CfaInstruction::decode_all(
                    &section.bytes[fde.instructions.clone()],
                    cie.code_align,
                    cie.data_align,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn parser_handles_extended_lengths_other_versions_and_data_after_the_terminator() {
        // A version-3 CIE (ULEB return address column) with an S augmentation, written with a
        // 64-bit extended length, then an absptr-encoded FDE without augmentation data.
        let mut section = Vec::new();
        let cie_body: Vec<u8> = {
            let mut body = vec![0, 0, 0, 0]; // CIE id
            body.push(3);
            body.extend_from_slice(b"zRS\0");
            body.extend_from_slice(&[1, 0x78, 0x90, 0x01]); // code 1, data -8, ra 144 (ULEB)
            body.extend_from_slice(&[1, DW_EH_PE_ABSPTR]);
            body.extend_from_slice(&[0x0c, 7, 8]);
            body
        };
        section.extend_from_slice(&u32::MAX.to_le_bytes());
        section.extend_from_slice(&(cie_body.len() as u64).to_le_bytes());
        section.extend_from_slice(&cie_body);
        let fde_start = section.len();
        let mut fde_body = Vec::new();
        fde_body.extend_from_slice(&((fde_start + 4) as u32).to_le_bytes()); // CIE pointer
        fde_body.extend_from_slice(&0x40_1000u64.to_le_bytes());
        fde_body.extend_from_slice(&0x80u64.to_le_bytes());
        fde_body.push(0); // augmentation length
        fde_body.extend_from_slice(&[0, 0, 0]);
        section.extend_from_slice(&(fde_body.len() as u32).to_le_bytes());
        section.extend_from_slice(&fde_body);
        let terminator = section.len();
        section.extend_from_slice(&[0, 0, 0, 0]);
        section.extend_from_slice(&[0xde, 0xad, 0xbe]); // ignored

        let parsed = parse_eh_frame(&section, 0, 1).unwrap();
        assert_eq!(parsed.terminator, Some(terminator));
        let cie = &parsed.cies[0];
        assert_eq!((cie.version, cie.ra_reg, cie.signal_frame), (3, 144, true));
        assert_eq!(cie.size, 12 + cie_body.len());
        let fde = &parsed.fdes[0];
        assert_eq!((fde.initial_pc, fde.pc_range, fde.cie_offset), (0x40_1000, 0x80, 0));
        assert_eq!(fde.lsda, None);
    }

    #[test]
    fn parser_never_panics_on_corrupt_input() {
        let mut builder = EhFrameBuilder::new(Arch::Aarch64);
        builder.add_function(&plan(Arch::Aarch64, "a", 64)).unwrap();
        let with_eh = FrameUnwindPlan {
            personality: Some("p".into()),
            lsda: Some(SymbolRef::new("lsda", 0)),
            ..plan(Arch::Aarch64, "b", 64)
        };
        builder.add_function(&with_eh).unwrap();
        let good = builder.finish(true).bytes;
        assert!(parse_eh_frame(&good, 0, 1).is_ok());

        // Every truncation.
        for end in 0..good.len() {
            let _ = parse_eh_frame(&good[..end], 0, 1);
        }
        // Every single-byte corruption with a few values.
        for index in 0..good.len() {
            for value in [0x00, 0x01, 0x7f, 0x80, 0xff] {
                let mut bad = good.clone();
                bad[index] = value;
                let _ = parse_eh_frame(&bad, 0, 1);
            }
        }
        // Random garbage.
        let mut rng = Rng(7);
        for round in 0..2000 {
            let len = (rng.next() % 96) as usize;
            let mut bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            if round % 2 == 0 && len >= 8 {
                // Make the first record plausible so the body parsers run.
                bytes[0..4].copy_from_slice(&((len as u32 - 4).min(60)).to_le_bytes());
                bytes[4..8].copy_from_slice(&[0; 4]);
            }
            let _ = parse_eh_frame(&bytes, 0, 1);
        }

        // Specific rejections.
        assert!(matches!(
            parse_eh_frame(&[0x10, 0, 0, 0, 0, 0, 0, 0], 0, 1),
            Err(EhError::Malformed { .. })
        ));
        assert!(matches!(
            parse_eh_frame(&[1, 0, 0], 0, 1),
            Err(EhError::Truncated { .. })
        ));
        // An FDE pointing at a CIE that does not exist.
        let dangling = [8, 0, 0, 0, 0x44, 0, 0, 0, 0, 0, 0, 0];
        assert!(matches!(parse_eh_frame(&dangling, 0, 1), Err(EhError::Malformed { .. })));
        // An unsupported CIE version.
        let version = [8, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0];
        assert!(matches!(parse_eh_frame(&version, 0, 1), Err(EhError::Unsupported { .. })));
    }

    #[test]
    fn radix_sort_matches_the_comparison_sort() {
        let mut rng = Rng(0xfeed_face_cafe_beef);
        let shapes: Vec<(&str, Vec<HdrEntry>)> = vec![
            ("empty", vec![]),
            ("one", vec![HdrEntry { initial_pc: 5, fde_vma: 1 }]),
            (
                "random 64-bit",
                (0..50_000).map(|_| HdrEntry { initial_pc: rng.next(), fde_vma: rng.next() }).collect(),
            ),
            (
                "text-like: dense in a 4 MiB window",
                (0..120_000)
                    .map(|index| HdrEntry {
                        initial_pc: 0x40_0000 + (rng.next() % 0x40_0000),
                        fde_vma: 0x80_0000 + index * 32,
                    })
                    .collect(),
            ),
            (
                "many equal PCs",
                (0..40_000)
                    .map(|_| HdrEntry { initial_pc: 0x1000 + rng.next() % 37, fde_vma: rng.next() })
                    .collect(),
            ),
            (
                "all equal",
                (0..10_000).map(|_| HdrEntry { initial_pc: 42, fde_vma: rng.next() }).collect(),
            ),
            (
                "descending",
                (0..30_000u64).rev().map(|pc| HdrEntry { initial_pc: pc * 16, fde_vma: pc }).collect(),
            ),
            (
                "skewed: one hot bucket and far outliers",
                (0..30_000u64)
                    .map(|index| HdrEntry {
                        initial_pc: if index % 1000 == 0 { u64::MAX - index } else { index % 257 },
                        fde_vma: rng.next(),
                    })
                    .collect(),
            ),
            (
                "extremes",
                (0..9_000u64)
                    .map(|index| HdrEntry {
                        initial_pc: [0, u64::MAX, 1 << 63, (1 << 63) - 1][index as usize % 4],
                        fde_vma: index,
                    })
                    .collect(),
            ),
        ];
        for (name, entries) in shapes {
            let mut expected = entries.clone();
            expected.sort();
            for threads in [1, 2, 3, 8, 20] {
                let mut sorted = entries.clone();
                par_radix_sort(&mut sorted, threads);
                assert!(sorted == expected, "shape `{name}` with {threads} threads");
            }
            let mut default_threads = entries.clone();
            par_radix_sort(&mut default_threads, 0);
            assert!(default_threads == expected, "shape `{name}` with default threads");
        }
    }

    #[test]
    fn header_layout_is_exact_and_lookup_matches_a_linear_scan() {
        let hdr_vma = 0x40_2000u64;
        let eh_frame_vma = 0x40_2040u64;
        let entries = [
            HdrEntry { initial_pc: 0x40_1000, fde_vma: 0x40_2058 },
            HdrEntry { initial_pc: 0x40_1040, fde_vma: 0x40_2078 },
            HdrEntry { initial_pc: 0x40_3000, fde_vma: 0x40_2098 },
        ];
        let hdr = build_eh_frame_hdr(&entries, eh_frame_vma, hdr_vma).unwrap();
        #[rustfmt::skip]
        assert_eq!(
            hdr,
            [
                1, 0x1b, 0x03, 0x3b,
                0x3c, 0, 0, 0,                      // .eh_frame - (hdr + 4)
                3, 0, 0, 0,                         // fde_count
                0x00, 0xf0, 0xff, 0xff, 0x58, 0, 0, 0,  // 0x401000 - hdr, fde - hdr
                0x40, 0xf0, 0xff, 0xff, 0x78, 0, 0, 0,
                0x00, 0x10, 0x00, 0x00, 0x98, 0, 0, 0,
            ]
        );
        let view = EhFrameHdr::parse(&hdr, hdr_vma).unwrap();
        assert_eq!(view.eh_frame_vma, eh_frame_vma);
        assert_eq!(view.entries, entries);
        assert_eq!(view.lookup(0x40_0fff), None);
        assert_eq!(view.lookup(0x40_1000), Some(0x40_2058));
        assert_eq!(view.lookup(0x40_103f), Some(0x40_2058));
        assert_eq!(view.lookup(0x40_1040), Some(0x40_2078));
        assert_eq!(view.lookup(u64::MAX), Some(0x40_2098));

        // Unsorted or duplicate tables are refused; so are displacements beyond 2 GiB.
        let mut swapped = entries;
        swapped.swap(0, 1);
        assert!(build_eh_frame_hdr(&swapped, eh_frame_vma, hdr_vma).is_err());
        assert!(build_eh_frame_hdr(&[entries[0], entries[0]], eh_frame_vma, hdr_vma).is_err());
        let far = [HdrEntry { initial_pc: hdr_vma + (1 << 31), fde_vma: hdr_vma }];
        assert!(build_eh_frame_hdr(&far, eh_frame_vma, hdr_vma).is_err());
        assert!(build_eh_frame_hdr(&[], hdr_vma + (1 << 32), hdr_vma).is_err());
        // An empty table is valid.
        let empty = build_eh_frame_hdr(&[], eh_frame_vma, hdr_vma).unwrap();
        assert_eq!(empty.len(), EH_FRAME_HDR_FIXED_SIZE);
        assert_eq!(EhFrameHdr::parse(&empty, hdr_vma).unwrap().lookup(0x40_1000), None);

        // Bounded decoding.
        for end in 0..hdr.len() {
            assert!(EhFrameHdr::parse(&hdr[..end], hdr_vma).is_err(), "prefix {end}");
        }
        let mut wrong = hdr.clone();
        wrong[3] = 0x1b;
        assert!(EhFrameHdr::parse(&wrong, hdr_vma).is_err());
    }

    #[test]
    fn link_drops_dead_and_folded_functions_and_relocates_the_rest() {
        for arch in [Arch::Aarch64, Arch::X86_64] {
            let text = 0x41_0000u64;
            // Object 0: live `a`, GC-discarded `dead`, live `b` with EH data.
            let object0 = [
                plan(arch, "a", 64),
                plan(arch, "dead", 64),
                FrameUnwindPlan {
                    personality: Some("__gxx_personality_v0".into()),
                    lsda: Some(SymbolRef::new("lsda_b", 0)),
                    ..plan(arch, "b", 64)
                },
            ];
            // Object 1: `folded` (ICF-folded into `a`), `alias` (resolves to a's address), `c`,
            // and `d` whose LSDA was discarded.
            let object1 = [
                plan(arch, "folded", 64),
                plan(arch, "alias", 64),
                plan(arch, "c", 64),
                FrameUnwindPlan {
                    personality: Some("__gxx_personality_v0".into()),
                    lsda: Some(SymbolRef::new("lsda_gone", 0)),
                    ..plan(arch, "d", 64)
                },
            ];
            let resolve = |symbol: &str, addend: i64| match symbol {
                "a" | "alias" => RelocTarget::Address(text + 0x300),
                "b" => RelocTarget::Address(text + 0x100),
                "c" => RelocTarget::Address(text),
                "d" => RelocTarget::Address(text + 0x200),
                "dead" | "lsda_gone" => RelocTarget::GcDiscarded,
                "folded" => RelocTarget::IcfFolded,
                "lsda_b" => RelocTarget::Address(0x42_0000 + addend as u64),
                "DW.ref.__gxx_personality_v0" => RelocTarget::Address(0x43_0000),
                other => panic!("unexpected symbol {other}"),
            };
            let (data0, relocs0) = input_for(arch, &object0, resolve);
            let (data1, relocs1) = input_for(arch, &object1, resolve);
            let inputs = [
                EhFrameInput { data: &data0, relocs: &relocs0 },
                EhFrameInput { data: &data1, relocs: &relocs1 },
            ];
            let out_vma = 0x40_8000u64;
            let linked = link_eh_frames(&inputs, out_vma, 1, true).unwrap();
            assert_eq!(
                linked.stats,
                LinkStats {
                    input_cies: 4,
                    output_cies: 2,
                    input_fdes: 7,
                    output_fdes: 4,
                    dropped_gc: 1,
                    dropped_icf: 1,
                    dropped_duplicate_pc: 1,
                }
            );

            // The output parses as a relocated section and describes exactly the live functions.
            let parsed = parse_eh_frame(&linked.bytes, out_vma, 1).unwrap();
            assert_eq!(parsed.terminator, Some(linked.bytes.len() - 4));
            assert_eq!(parsed.cies.len(), 2);
            let mut pcs: Vec<u64> = parsed.fdes.iter().map(|fde| fde.initial_pc).collect();
            assert_eq!(pcs, [text + 0x300, text + 0x100, text, text + 0x200], "input order");
            pcs.sort();
            assert_eq!(
                linked.entries.iter().map(|entry| entry.initial_pc).collect::<Vec<_>>(),
                pcs
            );
            for entry in &linked.entries {
                let fde = parsed
                    .fdes
                    .iter()
                    .find(|fde| out_vma + fde.offset as u64 == entry.fde_vma)
                    .expect("table row points at an FDE");
                assert_eq!(fde.initial_pc, entry.initial_pc);
            }
            // b keeps its LSDA; d's discarded LSDA became null.
            let by_pc = |pc: u64| parsed.fdes.iter().find(|fde| fde.initial_pc == pc).unwrap();
            assert_eq!(by_pc(text + 0x100).lsda, Some(0x42_0000));
            assert_eq!(by_pc(text + 0x200).lsda, None);
            // Both EH functions share the one personality CIE, relocated to the slot.
            assert_eq!(by_pc(text + 0x100).cie_index, by_pc(text + 0x200).cie_index);
            let eh_cie = &parsed.cies[by_pc(text + 0x100).cie_index];
            assert_eq!(eh_cie.personality.unwrap().1.value, 0x43_0000);
            assert_eq!(by_pc(text).cie_index, by_pc(text + 0x300).cie_index);

            // The header finds every live function and nothing in the dropped ones.
            let hdr_vma = 0x40_7000u64;
            let hdr = linked.eh_frame_hdr(hdr_vma).unwrap();
            assert_eq!(&hdr[..4], [1, 0x1b, 0x03, 0x3b]);
            let view = EhFrameHdr::parse(&hdr, hdr_vma).unwrap();
            assert_eq!(view.eh_frame_vma, out_vma);
            assert_eq!(view.entries, linked.entries);
            // Rebuilding the header from the linked bytes alone gives the same section.
            assert_eq!(
                eh_frame_hdr_for_section(&linked.bytes, out_vma, hdr_vma, 1).unwrap(),
                hdr
            );
        }
    }

    #[test]
    fn link_result_is_independent_of_thread_count() {
        let arch = Arch::Aarch64;
        let mut rng = Rng(99);
        // 40 objects of 300 functions: enough records to cross the parallel threshold.
        let mut sections = Vec::new();
        let mut next_pc = 0x100_0000u64;
        for object in 0..40 {
            let mut builder = EhFrameBuilder::new(arch);
            let mut targets = Vec::new();
            for function in 0..300 {
                let name = format!("f{object}_{function}");
                let with_eh = rng.next() % 5 == 0;
                let mut function_plan = plan(arch, &name, 64);
                if with_eh {
                    function_plan.personality = Some("__gxx_personality_v0".into());
                    function_plan.lsda = Some(SymbolRef::new("lsda", function * 16));
                }
                builder.add_function(&function_plan).unwrap();
                targets.push(match rng.next() % 10 {
                    0 => RelocTarget::GcDiscarded,
                    1 => RelocTarget::IcfFolded,
                    _ => {
                        next_pc += 64 + (rng.next() % 4) * 64;
                        RelocTarget::Address(next_pc)
                    }
                });
            }
            let section = builder.finish(false);
            let mut function = 0;
            let relocs: Vec<EhInputReloc> = section
                .relocs
                .iter()
                .map(|reloc| {
                    let target = if reloc.symbol.starts_with('f') {
                        function += 1;
                        targets[function - 1]
                    } else if reloc.symbol == "lsda" {
                        RelocTarget::Address(0x200_0000 + reloc.addend as u64)
                    } else {
                        RelocTarget::Address(0x300_0000)
                    };
                    EhInputReloc {
                        offset: reloc.offset,
                        kind: EhRelocKind::from_elf(arch, reloc.r_type).unwrap(),
                        target,
                    }
                })
                .collect();
            sections.push((section.bytes, relocs));
        }
        let inputs: Vec<EhFrameInput<'_>> = sections
            .iter()
            .map(|(data, relocs)| EhFrameInput { data, relocs })
            .collect();
        let reference = link_eh_frames(&inputs, 0x80_0000, 1, false).unwrap();
        assert_eq!(reference.stats.input_fdes, 12_000);
        assert_eq!(reference.stats.output_cies, 2, "CIEs are shared across objects");
        assert_eq!(
            reference.stats.output_fdes + reference.stats.dropped_gc + reference.stats.dropped_icf,
            12_000
        );
        assert!(reference.stats.dropped_gc > 500 && reference.stats.dropped_icf > 500);
        for threads in [2, 7, 0] {
            let linked = link_eh_frames(&inputs, 0x80_0000, threads, false).unwrap();
            assert!(linked == reference, "{threads} threads");
        }
        let hdr_vma = 0x7f_0000u64;
        let hdr = reference.eh_frame_hdr(hdr_vma).unwrap();
        assert_eq!(hdr.len(), 12 + 8 * reference.stats.output_fdes);
        for threads in [1, 3, 0] {
            assert!(
                eh_frame_hdr_for_section(&reference.bytes, 0x80_0000, hdr_vma, threads).unwrap()
                    == hdr
            );
        }
        // The binary search agrees with the FDE each function was given.
        let view = EhFrameHdr::parse(&hdr, hdr_vma).unwrap();
        let parsed = parse_eh_frame(&reference.bytes, 0x80_0000, 0).unwrap();
        assert_eq!(parsed.fdes.len(), reference.stats.output_fdes);
        for threads in [1, 2, 5] {
            assert!(parse_eh_frame(&reference.bytes, 0x80_0000, threads).unwrap() == parsed);
        }
        for fde in &parsed.fdes {
            let found = view.lookup(fde.initial_pc + fde.pc_range - 1);
            assert_eq!(found, Some(0x80_0000 + fde.offset as u64));
        }
    }

    #[test]
    fn link_reports_bad_inputs() {
        let arch = Arch::X86_64;
        let (data, relocs) = input_for(arch, &[plan(arch, "a", 16)], |_, _| {
            RelocTarget::Address(0x1000)
        });
        // No relocation on pc_begin.
        let missing = [EhFrameInput { data: &data, relocs: &[] }];
        assert!(matches!(
            link_eh_frames(&missing, 0, 1, false),
            Err(EhError::Malformed { what: "FDE pc_begin has no relocation", .. })
        ));
        // A function 4 GiB away cannot be reached by a 32-bit PC-relative field.
        let far = [EhInputReloc { target: RelocTarget::Address(1 << 33), ..relocs[0] }];
        let inputs = [EhFrameInput { data: &data, relocs: &far }];
        assert!(matches!(
            link_eh_frames(&inputs, 0, 1, false),
            Err(EhError::OutOfRange { .. })
        ));
        // An absolute 64-bit relocation on a 32-bit PC-relative pc_begin field.
        let mismatched = [EhInputReloc { kind: EhRelocKind::Abs64, ..relocs[0] }];
        let inputs = [EhFrameInput { data: &data, relocs: &mismatched }];
        assert!(matches!(
            link_eh_frames(&inputs, 0, 1, false),
            Err(EhError::Malformed { what, .. }) if what.contains("pointer encoding")
        ));
        // A relocation whose field straddles the end of its record.
        let mut straddling = relocs.clone();
        straddling.push(EhInputReloc {
            offset: data.len() as u64 - 2,
            kind: EhRelocKind::Abs64,
            target: RelocTarget::Address(1),
        });
        let inputs = [EhFrameInput { data: &data, relocs: &straddling }];
        assert!(link_eh_frames(&inputs, 0, 1, false).is_err());
        // No inputs at all: an empty section and an empty table.
        let empty = link_eh_frames(&[], 0x1000, 1, true).unwrap();
        assert_eq!(empty.bytes, [0; 4]);
        assert!(empty.entries.is_empty());
        assert_eq!(EhRelocKind::from_elf(Arch::Aarch64, 2), None);
        assert_eq!(EhRelocKind::from_elf(Arch::X86_64, 24), Some(EhRelocKind::Pc64));
        assert_eq!(EhRelocKind::from_elf(Arch::Aarch64, 257), Some(EhRelocKind::Abs64));
    }
}
