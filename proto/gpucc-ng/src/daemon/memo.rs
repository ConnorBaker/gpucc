//! Per-resident-daemon artifact store. Only output bytes and their device image
//! count are reusable: argv diagnostics and depfiles belong to the current request.

use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gpucc_driver::{Blake3Hasher128, ContentDigest128, NvccPhase};
use gpucc_preproc::PpTokenKind;

use super::ParsedDaemonJob;
use crate::{PreprocessedTuEntry, map_host_targets};

// A small per-shard LRU bounds both retained bytes (128 MiB overall) and
// metadata, even for workloads generating thousands of tiny probe objects.
const SHARDS: usize = 16;
const MAX_ENTRIES: usize = 64;
const MAX_BYTES: usize = 8 << 20;

#[derive(Default)]
pub(super) struct ArtifactMemo([Mutex<Shard>; SHARDS]);

#[derive(Default)]
struct Shard {
    entries: VecDeque<Entry>,
    bytes: usize,
}

struct Entry {
    key: ContentDigest128,
    bytes: Arc<[u8]>,
    images: usize,
}

impl ArtifactMemo {
    fn shard(&self, key: ContentDigest128) -> &Mutex<Shard> {
        &self.0[key.0[0] as usize % SHARDS]
    }

    pub fn get(&self, key: ContentDigest128) -> Option<(Vec<u8>, usize)> {
        let mut shard = self.shard(key).lock().unwrap_or_else(|e| e.into_inner());
        let idx = shard.entries.iter().position(|e| e.key == key)?;
        let entry = shard.entries.remove(idx)?;
        let bytes = Arc::clone(&entry.bytes);
        let images = entry.images;
        shard.entries.push_front(entry);
        drop(shard);
        Some((bytes.to_vec(), images))
    }

    pub fn insert(&self, key: ContentDigest128, bytes: &[u8], images: usize) {
        if bytes.is_empty() || bytes.len() > MAX_BYTES {
            return;
        }
        let entry = Entry {
            key,
            bytes: Arc::from(bytes),
            images,
        };
        let mut shard = self.shard(key).lock().unwrap_or_else(|e| e.into_inner());
        if shard.entries.iter().any(|e| e.key == key) {
            // Two clients in the same cold wave may have compiled the same TU.
            return;
        }
        while shard.entries.len() >= MAX_ENTRIES || shard.bytes + bytes.len() > MAX_BYTES {
            shard.bytes -= shard.entries.pop_back().unwrap().bytes.len();
        }
        shard.bytes += bytes.len();
        shard.entries.push_front(entry);
    }
}

/// Include a live tool identity, not merely `--ptxas` or `$PTXAS`. As in the
/// driver VFS, canonical Nix store items are immutable. Hash mutable binaries
/// in bounded chunks, never allocating a copy of ptxas for every TU in a wave.
fn hash_assembler(h: &mut Blake3Hasher128, tool: &Path) -> Option<()> {
    if !tool.is_absolute() {
        return None;
    }
    let path = fs::canonicalize(tool).ok()?;
    let metadata = fs::metadata(&path).ok()?;
    if !metadata.is_file() || metadata.permissions().mode() & 0o111 == 0 {
        return None;
    }
    h.update_len_prefixed(path.as_os_str().as_encoded_bytes());
    let immutable = path.starts_with("/nix/store") && metadata.permissions().readonly();
    h.update(&[immutable as u8]);
    if !immutable {
        let mut file = fs::File::open(path).ok()?;
        let mut buf = vec![0; 64 << 10];
        let mut hash = Blake3Hasher128::new();
        loop {
            let n = file.read(&mut buf).ok()?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        h.update(&hash.finalize().0);
    }
    Some(())
}

/// Hash the actual post-expansion input, not the client-supplied wave/closure
/// digests. Wave keys deliberately coalesce different macros and languages.
pub(super) fn artifact_key(
    job: &ParsedDaemonJob,
    tu: &PreprocessedTuEntry,
    effective_pic: bool,
    sm_number: u32,
    ptxas: Option<&Path>,
) -> Option<ContentDigest128> {
    let parsed = &job.inv.parsed;
    let hosted = &parsed.hosted;
    if parsed.preprocess_only
        || parsed.depfile.preprocess_only
        || hosted.syntax_only
        || parsed.nvcc_phase == NvccPhase::DeviceLink
    {
        return None;
    }
    let (ir_arch, _) = map_host_targets(parsed.target).ok()?;
    let mut h = Blake3Hasher128::new();
    h.update_len_prefixed(b"gpucc-ng.daemon.artifact.v1");
    // Covers target, freestanding, RDC, all explicit gencode specs, codegen
    // flags, -D/-U, dialects, nvcc phase, and CUDA tool arguments.
    h.update(&parsed.abi_flags_digest().0);
    h.update_u32(sm_number);
    let standard = parsed.resolve_input_standard(&tu.path, tu.kind, job.explicit_lang.as_deref());
    h.update(&[
        effective_pic as u8,
        hosted
            .char_unsigned_override
            .unwrap_or_else(|| ir_arch.plain_char_is_unsigned()) as u8,
        parsed.compile_only as u8,
        parsed.assemble_only as u8,
        parsed.cuda_host_only as u8,
        parsed.cuda_device_only as u8,
        tu.kind as u8,
        tu.is_cxx as u8,
        standard.map_or(0, |s| s.abi_code()),
    ]);
    // Also used by the inline-asm seed, IR filename and CUDA module ID.
    h.update_len_prefixed(tu.path.as_os_str().as_encoded_bytes());
    h.update(&[ptxas.is_some() as u8]);
    if let Some(tool) = ptxas {
        h.update_len_prefixed(tool.as_os_str().as_encoded_bytes());
        if !tu.kind.is_assembly() && parsed.nvcc_phase != NvccPhase::Ptx {
            hash_assembler(&mut h, tool)?;
        }
    }
    h.update(&[tu.preproc_tokens.is_some() as u8]);
    if let Some(stream) = &tu.preproc_tokens {
        hash_stream(&mut h, stream);
    } else {
        h.update_len_prefixed(tu.raw_preproc_text.as_bytes());
    }
    Some(h.finalize())
}

fn hash_stream(h: &mut Blake3Hasher128, stream: &gpucc_preproc::PreprocTokenStream) {
    // Intern provenance once, then include the exact file ID in every
    // token. Include header digests even for macro-only or guarded files.
    h.update_u64(stream.includes.len() as u64);
    for include in &stream.includes {
        h.update_len_prefixed(include.path.as_os_str().as_encoded_bytes());
        h.update(&[include.is_system as u8]);
        h.update(&include.digest.0);
    }
    h.update_u64(stream.files.len() as u64);
    for file in stream.files.entries() {
        h.update_len_prefixed(file.logical_name.as_bytes());
        h.update(&[file.is_system_header as u8]);
    }
    h.update_u64(stream.len() as u64);
    // Batch the framing and spelling into bounded chunks. Calling BLAKE3
    // for every individual flag/coordinate defeats its SIMD fast path.
    const CHUNK: usize = 16 << 10;
    let mut buf = Vec::with_capacity((stream.len() * 12).min(CHUNK));
    for tok in stream.as_slice() {
        let kind = match tok.kind {
            PpTokenKind::Ident(_) => 0,
            PpTokenKind::PpNumber(_) => 1,
            PpTokenKind::StringLit(_) => 2,
            PpTokenKind::CharLit(_) => 3,
            PpTokenKind::Punct(_) => 4,
            PpTokenKind::Other(_) => 5,
        };
        let flags = kind
            | (tok.leading_space as u8) << 3
            | (tok.starts_line as u8) << 4
            | (tok.pragma_line as u8) << 5
            | (tok.is_system_header as u8) << 6;
        let spelling = tok.spelling().as_bytes();
        // Most tokens fit one 8-byte header. Use the spare high bit
        // to escape to full-width fields; never truncate a coordinate.
        if tok.file_id.0 <= u8::MAX as u32
            && tok.line <= u16::MAX as u32
            && tok.col <= u16::MAX as u32
            && spelling.len() <= u16::MAX as usize
        {
            let header = flags as u64
                | (tok.file_id.0 as u64) << 8
                | (tok.line as u64) << 16
                | (tok.col as u64) << 32
                | (spelling.len() as u64) << 48;
            buf.extend_from_slice(&header.to_le_bytes());
        } else {
            buf.push(flags | 0x80);
            buf.extend_from_slice(&tok.file_id.0.to_le_bytes());
            buf.extend_from_slice(&tok.line.to_le_bytes());
            buf.extend_from_slice(&tok.col.to_le_bytes());
            buf.extend_from_slice(&(spelling.len() as u64).to_le_bytes());
        }
        if buf.len() + spelling.len() > CHUNK {
            h.update(&buf);
            buf.clear();
        }
        if spelling.len() > CHUNK {
            h.update(spelling);
        } else {
            buf.extend_from_slice(spelling);
        }
    }
    h.update(&buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_token_field_and_full_width_coordinates_affect_the_key() {
        use gpucc_preproc::{FileId, PpToken, Preprocessor};
        let mut stream = Preprocessor::with_new_cache(Default::default())
            .preprocess_tokens_str("int i;", Path::new("x.c"))
            .unwrap();
        let digest = |stream: &gpucc_preproc::PreprocTokenStream| {
            let mut h = Blake3Hasher128::new();
            hash_stream(&mut h, stream);
            h.finalize()
        };
        let original = digest(&stream);
        let token = stream.tokens[0].clone();
        let mutations: &[fn(&mut PpToken)] = &[
            |t| t.leading_space ^= true,
            |t| t.starts_line ^= true,
            |t| t.pragma_line ^= true,
            |t| t.is_system_header ^= true,
            |t| t.kind = PpTokenKind::Other(t.spelling().into()),
            |t| t.kind = PpTokenKind::Ident("INT".into()),
            |t| t.kind = PpTokenKind::Ident("i".repeat(65536)),
            |t| t.file_id = FileId(t.file_id.0 + 256),
            |t| t.line += 65536,
            |t| t.col += 65536,
        ];
        for mutate in mutations {
            stream.tokens[0] = token.clone();
            mutate(&mut stream.tokens[0]);
            assert_ne!(digest(&stream), original);
        }
    }

    #[test]
    fn lru_bounds_count_and_bytes_in_each_shard() {
        let cache = ArtifactMemo::default();
        let key = |i| ContentDigest128::from_u64_pair(0, i as u64);
        for i in 0..MAX_ENTRIES {
            cache.insert(key(i), &[i as u8], 2);
        }
        assert_eq!(cache.get(key(0)), Some((vec![0], 2)));
        cache.insert(key(MAX_ENTRIES), &[99], 0);
        assert!(cache.get(key(1)).is_none());
        assert_eq!(cache.get(key(0)), Some((vec![0], 2)));
        cache.insert(key(MAX_ENTRIES + 1), &vec![1; MAX_BYTES], 0);
        assert!(cache.get(key(0)).is_none());
        let shard = cache.shard(key(0)).lock().unwrap();
        assert_eq!(shard.bytes, MAX_BYTES);
        assert_eq!(shard.entries.len(), 1);
    }
}
