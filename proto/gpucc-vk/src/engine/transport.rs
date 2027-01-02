//! Memory placement and the two edges of a single-submit compute wave.
use super::*;
use std::ops::Range;

/// Where the compute shaders read/write their inputs and results.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemoryTransport {
    /// Dispatch directly against coherent cached device-local mappings.
    ZeroCopyUma,
    /// Upload once and read back once around the entire device-local pipeline.
    StagedDeviceLocal,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryTransportPolicy {
    #[default]
    Auto,
    ForceZeroCopyUma,
    ForceStagedDeviceLocal,
}

impl MemoryTransportPolicy {
    pub const ENV_VAR: &'static str = "GPUCC_VK_TRANSPORT";

    pub fn from_env() -> Result<Self, String> {
        let Some(value) = std::env::var_os(Self::ENV_VAR) else {
            return Ok(Self::Auto);
        };
        match value.to_ascii_lowercase().to_str() {
            Some("" | "auto") => Ok(Self::Auto),
            Some("uma" | "zero_copy" | "zerocopy") => Ok(Self::ForceZeroCopyUma),
            Some("staged" | "discrete" | "device_local") => Ok(Self::ForceStagedDeviceLocal),
            _ => Err(format!(
                "Invalid {}={value:?}: expected auto, uma/zero_copy/zerocopy or staged/discrete/device_local",
                Self::ENV_VAR
            )),
        }
    }

    /// Configuration overrides the process default, including an invalid environment value.
    pub(crate) fn or_env(self) -> Result<Self, String> {
        match self {
            Self::Auto => Self::from_env(),
            explicit => Ok(explicit),
        }
    }

    /// Resolve only against this device. A coherent write-combined BAR is not UMA.
    pub fn resolve(self, probe: &PhysicalDeviceProbe) -> Result<MemoryTransport, String> {
        match (self, probe.has_coherent_cached_unified_memory()) {
            (Self::ForceZeroCopyUma, false) => Err(format!(
                "{}: ZeroCopyUma requires coherent cached unified memory (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)",
                probe.device_name
            )),
            (Self::ForceStagedDeviceLocal, _) | (Self::Auto, false) => {
                Ok(MemoryTransport::StagedDeviceLocal)
            }
            (_, true) => Ok(MemoryTransport::ZeroCopyUma),
        }
    }
}

/// Memory tiering intent for `BdaBuffer` allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BufferMemoryRole {
    /// Coherent cached host input. In UMA mode this is also the compute input.
    HostUpload,
    /// Coherent cached readback or a caller-visible `UnifiedBuffer`.
    HostReadback,
    /// Strictly device-local; never mapped, even on a single-heap device.
    DeviceScratch,
}

impl BufferMemoryRole {
    /// Compatible memory type indices, in allocation order. Never retry an
    /// allocation on uncached BAR memory, even after exhausting cached RAM.
    pub fn ranked_memory_candidates(
        self,
        props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        transport: MemoryTransport,
    ) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let cached = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
        let mut preferred = Vec::new();
        let mut fallback = Vec::new();
        for (idx, ty) in props
            .memory_types
            .iter()
            .take(props.memory_type_count as usize)
            .enumerate()
        {
            let flags = ty.property_flags;
            if !crate::device::usable_buffer_memory(flags) {
                continue;
            }
            let local = flags.contains(F::DEVICE_LOCAL);
            if self == Self::DeviceScratch {
                // Prefer pure VRAM to a host-visible BAR; neither will be mapped.
                if local && !flags.contains(F::HOST_VISIBLE) {
                    preferred.push(idx as u32);
                } else if local {
                    fallback.push(idx as u32);
                }
            } else if flags.contains(cached) {
                match transport {
                    MemoryTransport::ZeroCopyUma if local => preferred.push(idx as u32),
                    MemoryTransport::StagedDeviceLocal if !local => preferred.push(idx as u32),
                    MemoryTransport::StagedDeviceLocal => fallback.push(idx as u32),
                    MemoryTransport::ZeroCopyUma => {}
                }
            }
        }
        // Scratch may retry any unmapped local type. For staging, use local
        // cached memory only when there is no cached system RAM type (UMA,
        // including APUs with a separate carveout). Choose the tier *before*
        // filtering memoryTypeBits, so neither that mask nor allocation failure
        // can cause staging to spill into a discrete device's cached BAR.
        if self == Self::DeviceScratch {
            preferred.append(&mut fallback);
        }
        let mut candidates = if preferred.is_empty() {
            fallback
        } else {
            preferred
        };
        candidates.retain(|&idx| type_bits & (1 << idx) != 0);
        candidates
    }
}

/// Cumulative counters for this engine's successful compute submissions and
/// reusable device-local arena growth. Host-side slice copies are not DMA.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TransportStats {
    pub queue_submits: u64,
    pub upload_copies: u64,
    pub readback_copies: u64,
    pub upload_bytes: u64,
    pub readback_bytes: u64,
    pub device_arena_allocations: u64,
}

/// One external column of a wave. Its compute BDA initially points at the
/// caller's buffer; only staged submissions rebind it to an arena subrange.
/// Output columns can also require initialization (e.g. an atomic counter).
#[derive(Default)]
pub(super) struct DispatchBuffer {
    pub(super) addr: vk::DeviceAddress,
    host: vk::Buffer,
    device: vk::Buffer,
    offset: vk::DeviceSize,
    upload: Range<usize>,
    readback_bytes: usize,
}

impl DispatchBuffer {
    pub(super) fn new(buf: &BdaBuffer, upload: Range<usize>, readback_bytes: usize) -> Self {
        // Whole-word loads may use the allocation's padding. Readback must
        // never expose device padding through a caller's mapped buffer.
        assert!(upload.start <= upload.end && upload.end <= buf.alloc_bytes);
        assert!(readback_bytes <= buf.byte_len);
        Self {
            addr: buf.dev_addr,
            host: buf.buffer,
            upload,
            readback_bytes,
            ..Self::default()
        }
    }

    pub(super) fn input(buf: &BdaBuffer, bytes: usize) -> Self {
        Self::new(buf, 0..bytes, 0)
    }

    pub(super) fn output(buf: &BdaBuffer, bytes: usize) -> Self {
        Self::new(buf, 0..0, bytes)
    }

    pub(super) fn in_out(buf: &BdaBuffer, bytes: usize) -> Self {
        Self::new(buf, 0..bytes, bytes)
    }

    fn arena_bytes(&self) -> usize {
        self.upload.end.max(self.readback_bytes)
    }
}

impl VulkanComputeEngine {
    pub fn transport(&self) -> MemoryTransport {
        self.core.transport
    }

    pub fn transport_stats(&self) -> TransportStats {
        let exec = self.exec.lock().unwrap_or_else(|p| p.into_inner());
        TransportStats {
            device_arena_allocations: exec.device_in_arena.allocations
                + exec.device_out_arena.allocations
                + exec.spine_arena.allocations
                + exec.fused_arena.allocations,
            ..exec.stats
        }
    }

    fn bind_device_arena(
        &self,
        arena: &mut Arena,
        columns: &mut [DispatchBuffer],
    ) -> Result<(), String> {
        let mut bytes = 0usize;
        for col in columns.iter_mut() {
            col.offset = bytes as u64;
            bytes = bytes
                .checked_add(col.arena_bytes())
                .and_then(|n| n.checked_next_multiple_of(16))
                .ok_or("device column arena size overflow")?;
        }
        if bytes != 0 {
            let slab = Self::ensure_arena_capacity(
                &self.core,
                arena,
                bytes,
                BufferMemoryRole::DeviceScratch,
            )?;
            for col in columns.iter_mut().filter(|col| col.arena_bytes() != 0) {
                col.device = slab.buffer;
                col.addr = slab.dev_addr + col.offset;
            }
        }
        Ok(())
    }

    unsafe fn emit_copy_buffer2(
        &self,
        cb: vk::CommandBuffer,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        bytes: usize,
    ) {
        debug_assert!(bytes != 0);
        let regions = [vk::BufferCopy2::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(bytes as u64)];
        let copy = vk::CopyBufferInfo2::default()
            .src_buffer(src)
            .dst_buffer(dst)
            .regions(&regions);
        unsafe { self.core.device.cmd_copy_buffer2(cb, &copy) };
    }

    /// All staging, if any, is outside `record`: no host round trip can
    /// separate dispatches.
    ///
    /// # Safety
    /// The caller holds `exec` and keeps all external buffers alive and free
    /// of conflicting accesses through the fence. `record` must respect the
    /// column sizes and use only the addresses passed to it or private scratch.
    pub(super) unsafe fn submit_one_time_compute<const N: usize>(
        &self,
        exec: &mut ExecutionContext,
        inputs: &mut [DispatchBuffer],
        outputs: &mut [DispatchBuffer; N],
        record: impl FnOnce(
            vk::CommandBuffer,
            &[DispatchBuffer],
            &[DispatchBuffer; N],
        ) -> Result<(), String>,
    ) -> Result<Duration, String> {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let staged = self.transport() == MemoryTransport::StagedDeviceLocal;
        if staged {
            self.bind_device_arena(&mut exec.device_in_arena, inputs)?;
            self.bind_device_arena(&mut exec.device_out_arena, outputs)?;
        }
        let cb = exec.cmd_buf;
        let fence = exec.fence.handle;
        let device = &self.core.device;
        let mut stats = exec.stats;
        let writes = A::SHADER_WRITE | A::SHADER_STORAGE_WRITE;
        let accesses = writes | A::SHADER_READ | A::SHADER_STORAGE_READ;
        let host = A::HOST_READ | A::HOST_WRITE;
        unsafe {
            device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer failed: {e}"))?;
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(cb, &begin_info)
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))?;

            if staged {
                self.emit_memory_barrier2(
                    cb,
                    S::HOST,
                    A::HOST_WRITE,
                    S::TRANSFER,
                    A::TRANSFER_READ | A::TRANSFER_WRITE,
                );
                for col in inputs
                    .iter()
                    .chain(outputs.iter())
                    .filter(|c| !c.upload.is_empty())
                {
                    let offset = col.upload.start as u64;
                    self.emit_copy_buffer2(
                        cb,
                        col.host,
                        offset,
                        col.device,
                        col.offset + offset,
                        col.upload.len(),
                    );
                    stats.upload_copies += 1;
                    stats.upload_bytes += col.upload.len() as u64;
                }
                self.emit_memory_barrier2(
                    cb,
                    S::TRANSFER,
                    A::TRANSFER_WRITE,
                    S::COMPUTE_SHADER,
                    accesses,
                );
            } else {
                self.emit_memory_barrier2(cb, S::HOST, A::HOST_WRITE, S::COMPUTE_SHADER, accesses);
            }

            record(cb, inputs, outputs)?;

            if staged {
                // Include the upload itself: e.g. hash[0] is copied back
                // unchanged and in-place host ranges transition read -> write.
                self.emit_memory_barrier2(
                    cb,
                    S::COMPUTE_SHADER | S::TRANSFER,
                    writes | A::TRANSFER_WRITE,
                    S::TRANSFER,
                    A::TRANSFER_READ | A::TRANSFER_WRITE,
                );
                for col in outputs.iter().filter(|c| c.readback_bytes != 0) {
                    self.emit_copy_buffer2(
                        cb,
                        col.device,
                        col.offset,
                        col.host,
                        0,
                        col.readback_bytes,
                    );
                    stats.readback_copies += 1;
                    stats.readback_bytes += col.readback_bytes as u64;
                }
                self.emit_memory_barrier2(cb, S::TRANSFER, A::TRANSFER_WRITE, S::HOST, host);
            } else {
                self.emit_memory_barrier2(cb, S::COMPUTE_SHADER, writes, S::HOST, host);
            }

            device
                .end_command_buffer(cb)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;
            device
                .reset_fences(&[fence])
                .map_err(|e| format!("vkResetFences failed: {e}"))?;
            let cmd_bufs = [cb];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmd_bufs)];
            let t0 = Instant::now();
            device
                .queue_submit(exec.queue, &submits, fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e}"))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences failed: {e}"))?;
            stats.queue_submits += 1;
            exec.stats = stats;
            Ok(t0.elapsed())
        }
    }
}
