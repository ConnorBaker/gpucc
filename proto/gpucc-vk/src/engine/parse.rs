//! Resident parse wave. A TU reserves at most one output slot per source byte.
//! The host inspects only the count metadata per TU after the single fence.
//! Staged devices DMA raw input and the five dense output columns at wave edges.
//! Scratch is shared across TUs, not sum-sized; no host token or byte passes.
use super::*;
use crate::WaveBackend;
use crate::spirv_parse::*;
use gpucc_algebra::{GpuExprNode, GpuMinAnsvKey, GpuToken};
use std::ops::Range;

/// `Host` is only used by the deterministic CPU reference backend.
pub enum ParseBuffer<T: BdaPod> {
    Unified(UnifiedBuffer<T>),
    Host(Vec<T>),
}
impl<T: BdaPod> ParseBuffer<T> {
    pub fn unified(&self) -> Option<&UnifiedBuffer<T>> {
        match self {
            Self::Unified(x) => Some(x),
            Self::Host(_) => None,
        }
    }
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Unified(x) => x.as_slice(),
            Self::Host(x) => x,
        }
    }
}
impl<T: BdaPod> Deref for ParseBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseReport {
    pub backend: WaveBackend,
    pub source_bytes: usize,
    pub token_count: usize,
    pub queue_submits: u32,
    pub gpu_dispatches: u64,
    pub compute_time: Duration,
    pub wall_time: Duration,
}

/// Dense columns in input order, with no padding between TUs. `tu_range`
/// selects the same interval in each column. All stored links are TU-local.
pub struct ParseWave {
    pub tokens: ParseBuffer<GpuToken>,
    pub depth: ParseBuffer<u32>,
    pub match_idx: ParseBuffer<u32>,
    pub parent_open: ParseBuffer<u32>,
    pub nodes: ParseBuffer<GpuExprNode>,
    pub report: ParseReport,
    pub(crate) ranges: Vec<Range<usize>>,
}

/// Local indices, entry depth; the two ends of a pair have the same parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseTu<'a> {
    pub tokens: &'a [GpuToken],
    pub depth: &'a [u32],
    pub match_idx: &'a [u32],
    pub parent_open: &'a [u32],
    pub nodes: &'a [GpuExprNode],
}
impl ParseWave {
    pub fn tu_count(&self) -> usize {
        self.ranges.len()
    }
    pub fn tu_range(&self, i: usize) -> Option<Range<usize>> {
        self.ranges.get(i).cloned()
    }
    pub fn tu(&self, i: usize) -> Option<ParseTu<'_>> {
        let r = self.tu_range(i)?;
        Some(ParseTu {
            tokens: &self.tokens[r.clone()],
            depth: &self.depth[r.clone()],
            match_idx: &self.match_idx[r.clone()],
            parent_open: &self.parent_open[r.clone()],
            nodes: &self.nodes[r],
        })
    }
    pub fn is_zero_copy_coherent_cached(&self) -> bool {
        self.tokens
            .unified()
            .is_some_and(UnifiedBuffer::is_zero_copy_coherent_cached)
            && self
                .depth
                .unified()
                .is_some_and(UnifiedBuffer::is_zero_copy_coherent_cached)
            && self
                .match_idx
                .unified()
                .is_some_and(UnifiedBuffer::is_zero_copy_coherent_cached)
            && self
                .parent_open
                .unified()
                .is_some_and(UnifiedBuffer::is_zero_copy_coherent_cached)
            && self
                .nodes
                .unified()
                .is_some_and(UnifiedBuffer::is_zero_copy_coherent_cached)
    }
}

/// Immutable source descriptors. Everything else is private to the engine;
/// callers cannot feed untrusted counts or BDA addresses into a shader.
struct Source {
    input: usize,
    offset: u64,
    n: u32,
}
struct Recorder<'a> {
    engine: &'a VulkanComputeEngine,
    cb: vk::CommandBuffer,
    pipes: &'a [OwnedPipeline],
    spine: u64,
    pc: Push,
    dispatches: u64,
}
impl Recorder<'_> {
    fn dispatch(&mut self, stage: ParseStage, threads: u32) -> Result<(), String> {
        debug_assert!(self.pc.addr.iter().all(|a| a % 16 == 0),
            "unaligned {stage:?} push bases: {:?}", self.pc.addr.map(|p| p % 16));
        let e = self.engine;
        let (x, y) = compute_dispatch_grid_2d(
            threads.div_ceil(WORKGROUP_SIZE),
            e.probe.max_compute_work_group_count,
        )?;
        self.pc.stride_x = x;
        // SAFETY: private recorder, used only inside the locked submission below.
        unsafe {
            e.core.device.cmd_bind_pipeline(
                self.cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipes[stage as usize].handle,
            );
            e.core.device.cmd_push_constants(
                self.cb,
                e.fused_pipeline_layout.handle,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&self.pc),
            );
            e.core.device.cmd_dispatch(self.cb, x, y, 1);
            e.emit_compute_barrier(self.cb);
        }
        self.dispatches += 1;
        Ok(())
    }
    fn scan(
        &mut self,
        slot: usize,
        n: u32,
        kind: MonoidKind,
        exclusive: bool,
    ) -> Result<(), String> {
        let e = self.engine;
        let bytes = if kind == MonoidKind::WordAdd { 4 } else { 8 };
        let (_, plan) = VulkanComputeEngine::plan_spine_suballocations(n, bytes)?;
        let levels: Vec<_> = plan
            .into_iter()
            .map(|(a, b, g)| SpineLevelAddrs {
                sums_addr: self.spine + a as u64,
                exc_addr: self.spine + b as u64,
                g,
            })
            .collect();
        let addr = self.pc.addr[slot];
        unsafe {
            e.record_recursive_scan(
                self.cb,
                &e.pipelines[kind as usize],
                addr,
                addr,
                n,
                exclusive,
                &levels,
            )?;
            e.emit_compute_barrier(self.cb);
        }
        self.dispatches += 1 + 3 * levels.len() as u64;
        Ok(())
    }
    fn compact(&mut self) -> Result<(), String> {
        let n = self.pc.n;
        self.dispatch(ParseStage::Count, n)?;
        self.scan(SPINE, n.div_ceil(256) + 1, MonoidKind::WordAdd, true)?;
        self.dispatch(
            if self.pc.mode == 0 {
                ParseStage::Scatter
            } else {
                ParseStage::Repack
            },
            n,
        )
    }
    fn tree(&mut self) -> Result<(), String> {
        self.dispatch(ParseStage::Keys, self.pc.base)?;
        let mut row = self.pc.base / 512;
        while row != 0 {
            self.pc.row = row;
            self.dispatch(ParseStage::Reduce, row)?;
            row /= 2;
        }
        self.dispatch(
            if self.pc.mode == 2 {
                ParseStage::Link
            } else {
                ParseStage::Match
            },
            self.pc.n,
        )
    }
    fn delimiters(&mut self) -> Result<(), String> {
        self.dispatch(ParseStage::Delta, self.pc.n)?;
        self.scan(DEPTH, self.pc.n, MonoidKind::WordAdd, true)?;
        self.tree()
    }
    fn record(
        &mut self,
        pc: Push,
        heap: u64,
        parent: u64,
        nodes: u64,
        depth: u64,
    ) -> Result<(), String> {
        self.pc = pc;
        let n = pc.n;
        self.dispatch(ParseStage::Map, n)?;
        self.scan(ENDO, n, MonoidKind::LexEndo16, false)?;
        self.dispatch(ParseStage::States, n)?;
        self.dispatch(ParseStage::Repair, 1)?;
        self.dispatch(ParseStage::Mark, n)?;
        self.compact()?;
        self.pc.addr[HEAP] = heap;
        self.pc.addr[PARENT] = parent;
        self.pc.addr[NODE] = nodes;
        self.pc.addr[FINAL_DEPTH] = depth;
        self.delimiters()?;
        self.dispatch(ParseStage::Angles, n)?;
        self.dispatch(ParseStage::Fold, n)?;
        self.pc.mode = 1;
        self.compact()?;
        self.delimiters()?;
        self.pc.mode = 2;
        self.tree()
    }
}

impl VulkanComputeEngine {
    /// A private zero-length lease: do not walk the output on the host to
    /// initialize data which the GPU unconditionally produces. The logical
    /// length is committed only after a successful fence wait and range checks.
    fn parse_output<T: BdaPod>(&self, len: usize) -> Result<UnifiedBuffer<T>, String> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or("parse allocation overflow")?;
        // SAFETY: len=0 exposes no uninitialized storage. The allocation never
        // escapes this module before the live prefix is completely written.
        let inner = unsafe {
            Self::allocate_bda(
                &self.core,
                bytes,
                256,
                BufferMemoryRole::HostReadback,
                false,
            )?
        };
        if !(inner.mapped as usize).is_multiple_of(align_of::<T>()) {
            return Err("unaligned parse allocation".into());
        }
        Ok(UnifiedBuffer {
            inner,
            len: 0,
            cap: len,
            _marker: PhantomData,
        })
    }

    /// Bound 32-bit signed OpAccessChain word indices (8 words per padded leaf).
    pub const MAX_PARSE_TU_BYTES: usize = 1 << 28;
    /// No host memcpy. The input need not have a padded logical length;
    /// owned allocations include any padding required for whole-word loads.
    pub fn gpu_parse_frontend_zero_copy(
        &self,
        source: &UnifiedBuffer<u8>,
    ) -> Result<ParseWave, String> {
        self.gpu_parse_frontend_wave_zero_copy(&[source])
    }
    pub fn gpu_parse_frontend_wave_zero_copy(
        &self,
        tus: &[&UnifiedBuffer<u8>],
    ) -> Result<ParseWave, String> {
        let t = Instant::now();
        let mut sources = Vec::with_capacity(tus.len());
        let mut inputs = Vec::with_capacity(tus.len());
        for tu in tus {
            if !Arc::ptr_eq(&self.core, &tu.inner.core) {
                return Err("parse source belongs to a different VkDevice".into());
            }
            if tu.len() > Self::MAX_PARSE_TU_BYTES {
                return Err("parse TU too large".into());
            }
            sources.push(Source {
                input: inputs.len(),
                offset: 0,
                n: tu.len() as u32,
            });
            // Shader::raw clamps the byte index before its only u32 load;
            // 16-byte arena alignment does not require uploading the gap.
            inputs.push(DispatchBuffer::input(
                &tu.inner,
                tu.len().next_multiple_of(4),
            ));
        }
        self.parse(&sources, &mut inputs, t)
    }
    /// Host adapter: one bulk upload per TU into one mapped allocation. No
    /// source analysis, state or token conversion occurs on the host.
    pub fn gpu_parse_frontend_wave(&self, tus: &[&[u8]]) -> Result<ParseWave, String> {
        let t = Instant::now();
        let len = tus.iter().try_fold(0usize, |sum, tu| {
            if tu.len() > Self::MAX_PARSE_TU_BYTES {
                return Err("parse TU too large");
            }
            sum.checked_add(tu.len().next_multiple_of(16))
                .ok_or("source wave overflow")
        })?;
        let raw = self.parse_output::<u8>(len)?;
        let mut sources = Vec::with_capacity(tus.len());
        let mut off = 0;
        for tu in tus {
            // SAFETY: the checked, 16-byte-rounded total includes this entire
            // span and its padding. The shader only loads whole words.
            unsafe {
                let dst = raw.inner.mapped.add(off);
                ptr::copy_nonoverlapping(tu.as_ptr(), dst, tu.len());
                ptr::write_bytes(
                    dst.add(tu.len()),
                    0,
                    tu.len().next_multiple_of(16) - tu.len(),
                );
            }
            sources.push(Source {
                input: 0,
                offset: off as u64,
                n: tu.len() as u32,
            });
            off += tu.len().next_multiple_of(16);
        }
        self.parse(&sources, &mut [DispatchBuffer::input(&raw.inner, len)], t)
    }
    fn parse(
        &self,
        sources: &[Source],
        inputs: &mut [DispatchBuffer],
        start: Instant,
    ) -> Result<ParseWave, String> {
        let total = sources
            .iter()
            .try_fold(0usize, |sum, s| sum.checked_add(s.n as usize))
            .ok_or("wave length overflow")?;
        if total > u32::MAX as usize || total > isize::MAX as usize / 16 {
            return Err("oversized wave".into());
        }
        let max = sources.iter().map(|s| s.n).max().unwrap_or(0);
        let mut tokens = self.parse_output::<GpuToken>(total)?;
        let mut depth = self.parse_output::<u32>(total)?;
        let mut matches = self.parse_output::<u32>(total)?;
        let mut parents = self.parse_output::<u32>(total)?;
        let mut nodes = self.parse_output::<GpuExprNode>(total)?;
        let counts = self.alloc_unified_buffer::<u32>(
            COUNT_STRIDE
                .checked_mul(sources.len() + 1)
                .ok_or("count length overflow")?,
        )?;
        let mut dispatches = 0;
        let mut elapsed = Duration::ZERO;
        if max != 0 {
            let pipes = self
                .parse_pipes
                .get_or_init(|| {
                    ParseStage::ALL
                        .into_iter()
                        .map(|stage| {
                            let words = emit_parse_spirv(stage);
                            unsafe {
                                Self::compile_spirv_words_pipeline(
                                    &self.core,
                                    self.fused_pipeline_layout.handle,
                                    &words,
                                    &format!("Parse::{stage:?}"),
                                )
                            }
                        })
                        .collect()
                })
                .as_ref()
                .map_err(Clone::clone)?;
            let mut exec = self.exec.lock().map_err(|_| "execution lock poisoned")?;
            let (spine_bytes, _) = Self::plan_spine_suballocations(max, 8)?;
            let spine = Self::ensure_arena_capacity(
                &self.core,
                &mut exec.spine_arena,
                spine_bytes,
                BufferMemoryRole::DeviceScratch,
            )?
            .dev_addr;
            let mut bytes = 0usize;
            let mut reserve = |len: usize| {
                let off = bytes;
                bytes += len.next_multiple_of(256);
                off as u64
            };
            let len = max as usize;
            // The heap overlays the lexical endomorphism, logical units and offsets.
            // Partition the overlay by padded leaves, not by the potentially odd
            // byte count. Each column starts on a 256-byte suballocation boundary.
            let leaves = len.next_power_of_two().max(256);
            let heap = reserve(2 * size_of::<GpuMinAnsvKey>() * leaves);
            let scan_depth = reserve(4 * len);
            let marks = reserve(4 * len);
            let ranks = reserve(4 * len);
            let totals = reserve(4 * (len.div_ceil(256) + 1));
            let temp = reserve(16 * len);
            let scratch = Self::ensure_arena_capacity(
                &self.core,
                &mut exec.fused_arena,
                bytes,
                BufferMemoryRole::DeviceScratch,
            )?
            .dev_addr;
            let heap = scratch + heap;
            // COUNTS includes zero-initialized atomic flags and the first TU's
            // prefix. Reset it on every submission, including warm arena reuse.
            // Core CopyBuffer2 regions have static sizes. The GPU packs live
            // tokens densely; copy the five bounded columns without a mid-wave
            // count read, then commit only the validated prefix after the fence.
            let count_bytes = counts.inner.byte_len;
            let mut outputs = [
                DispatchBuffer::in_out(&counts.inner, count_bytes),
                DispatchBuffer::output(&tokens.inner, tokens.inner.byte_len),
                DispatchBuffer::output(&depth.inner, depth.inner.byte_len),
                DispatchBuffer::output(&matches.inner, matches.inner.byte_len),
                DispatchBuffer::output(&parents.inner, parents.inner.byte_len),
                DispatchBuffer::output(&nodes.inner, nodes.inner.byte_len),
            ];
            // SAFETY: all output capacities are bounded above by source length.
            // Scratch lifetime is serialized by exec; input and output allocations
            // stay live and inaccessible to other writers until the fence signals.
            elapsed = unsafe {
                self.submit_one_time_compute(
                    &mut exec,
                    inputs,
                    &mut outputs,
                    |cb, inputs, [counts, tokens, depth, matches, parents, nodes]| {
                        let mut rec = Recorder {
                            engine: self,
                            cb,
                            pipes,
                            spine,
                            pc: Push::default(),
                            dispatches: 0,
                        };
                        // Only count records are dense across nonempty TUs.
                        // s.input still indexes the original (possibly shared) buffer.
                        for (j, s) in sources.iter().filter(|s| s.n != 0).enumerate() {
                            let mut pc = Push {
                                n: s.n,
                                base: s.n.next_power_of_two().max(256),
                                ..Push::default()
                            };
                            pc.addr[RAW] = inputs[s.input].addr + s.offset;
                            pc.addr[ENDO] = heap;
                            pc.addr[UNIT] = heap + 8 * leaves as u64;
                            pc.addr[OFFSET] = heap + 12 * leaves as u64;
                            pc.addr[MARK] = scratch + marks;
                            pc.addr[RANK] = scratch + ranks;
                            pc.addr[SPINE] = scratch + totals;
                            pc.addr[COUNTS] = counts.addr + (4 * COUNT_STRIDE * j) as u64;
                            pc.addr[TEMP] = scratch + temp;
                            pc.addr[TOK] = tokens.addr;
                            pc.addr[DEPTH] = scratch + scan_depth;
                            pc.addr[MATCH] = matches.addr;
                            rec.record(pc, heap, parents.addr, nodes.addr, depth.addr)?;
                        }
                        dispatches = rec.dispatches;
                        Ok(())
                    },
                )?
            };
        }
        let mut ranges = Vec::with_capacity(sources.len());
        let mut token_count = 0;
        let mut iter = counts.chunks_exact(COUNT_STRIDE);
        for s in sources {
            let n = if s.n == 0 {
                0
            } else {
                let record = iter.next().unwrap();
                if record[1] > s.n || record[4] as usize != token_count {
                    return Err("invalid device token range".into());
                }
                record[1] as usize
            };
            ranges.push(token_count..token_count + n);
            token_count += n;
        }
        // Repack writes one complete GpuToken per live rank. Delta initializes
        // match_idx, Match writes every live parent and the final Keys pass
        // writes depth and all four node words, including inactive slots.
        // All five writes use the same checked device prefix for each TU.
        let end = token_count;
        tokens.len = end;
        depth.len = end;
        matches.len = end;
        parents.len = end;
        nodes.len = end;
        Ok(ParseWave {
            ranges,
            tokens: ParseBuffer::Unified(tokens),
            depth: ParseBuffer::Unified(depth),
            match_idx: ParseBuffer::Unified(matches),
            parent_open: ParseBuffer::Unified(parents),
            nodes: ParseBuffer::Unified(nodes),
            report: ParseReport {
                backend: WaveBackend::Vulkan,
                source_bytes: total,
                token_count,
                queue_submits: u32::from(max != 0),
                gpu_dispatches: dispatches,
                compute_time: elapsed,
                wall_time: start.elapsed(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bda_suballocations() {
        // Repack writes the next prefix through the current COUNTS pointer.
        // Every record, not just record zero, must be a legal push base.
        assert_eq!(size_of::<[u32; COUNT_STRIDE]>() % 16, 0);
        for n in [1, 255, 256, 257, 513, 65536, 65537, 1 << 28] {
            let (capacity, _) = VulkanComputeEngine::plan_spine_suballocations(n, 8).unwrap();
            for (length, stride) in [(n, 8), (n, 4), (n.div_ceil(256) + 1, 4)] {
                let (bytes, levels) =
                    VulkanComputeEngine::plan_spine_suballocations(length, stride).unwrap();
                assert!(bytes <= capacity);
                let mut end = 0;
                for (sums, exc, g) in levels {
                    let size = stride * g as usize;
                    for offset in [sums, exc] {
                        assert_eq!(offset % 256, 0);
                        assert!(offset >= end);
                        end = offset + size;
                    }
                }
                assert!(end <= bytes);
            }
        }
    }
}
