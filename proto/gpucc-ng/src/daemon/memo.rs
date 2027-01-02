//! Per-resident-daemon artifact store. Only outputs of skipped stages are
//! reusable: banners, preprocessing diagnostics, timing and dependencies are live.

use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use gpucc_driver::{Blake3Hasher128, ContentDigest128, NvccPhase};
use gpucc_preproc::PpTokenKind;

use super::{ParsedDaemonJob, emits_compile_artifact};
use crate::toolchain::driver_options;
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
    tool_diagnostics: Arc<str>,
    images: usize,
}

impl ArtifactMemo {
    fn shard(&self, key: ContentDigest128) -> &Mutex<Shard> {
        &self.0[key.0[0] as usize % SHARDS]
    }

    pub fn get(&self, key: ContentDigest128, diagnostics: &mut String) -> Option<(Vec<u8>, usize)> {
        let mut shard = self.shard(key).lock().unwrap_or_else(|e| e.into_inner());
        let idx = shard.entries.iter().position(|e| e.key == key)?;
        let entry = shard.entries.remove(idx)?;
        let bytes = Arc::clone(&entry.bytes);
        let images = entry.images;
        let warnings = Arc::clone(&entry.tool_diagnostics);
        shard.entries.push_front(entry);
        drop(shard);
        diagnostics.push_str(&warnings);
        Some((bytes.to_vec(), images))
    }

    pub fn insert(
        &self,
        key: ContentDigest128,
        bytes: &[u8],
        images: usize,
        tool_diagnostics: &str,
    ) {
        let cost = bytes.len().saturating_add(tool_diagnostics.len());
        if bytes.is_empty() || cost > MAX_BYTES {
            return;
        }
        let entry = Entry {
            key,
            bytes: Arc::from(bytes),
            tool_diagnostics: Arc::from(tool_diagnostics),
            images,
        };
        let mut shard = self.shard(key).lock().unwrap_or_else(|e| e.into_inner());
        if shard.entries.iter().any(|e| e.key == key) {
            // Two clients in the same cold wave may have compiled the same TU.
            return;
        }
        while shard.entries.len() >= MAX_ENTRIES || shard.bytes + cost > MAX_BYTES {
            let old = shard.entries.pop_back().unwrap();
            shard.bytes -= old.bytes.len() + old.tool_diagnostics.len();
        }
        shard.bytes += cost;
        shard.entries.push_front(entry);
    }
}

// Bound transient memory even for a large mutable ptxas binary.
fn binary_digest(mut file: fs::File) -> Option<ContentDigest128> {
    let mut buf = vec![0; 64 << 10];
    let mut hash = Blake3Hasher128::new();
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            return Some(hash.finalize());
        }
        hash.update(&buf[..n]);
    }
}

// The resident process owns the memo and cannot change its own code in place.
// Read the running image (not argv[0], which can be a symlink or a different
// client binary) at most once per process. Fail closed if it is unreadable.
pub(super) fn compiler_digest() -> Option<ContentDigest128> {
    static DIGEST: OnceLock<Option<ContentDigest128>> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let image = gpucc_ld::MappedBytes::open_file("/proc/self/exe")
            .ok()
            .or_else(|| gpucc_ld::MappedBytes::open_file(std::env::current_exe().ok()?).ok())?;
        Some(ContentDigest128::of_bytes(&image))
    })
}

/// Include a live tool identity, not merely `--ptxas` or `$PTXAS`. As in the
/// driver VFS, canonical Nix store items are immutable. Hash mutable binaries
/// in bounded chunks, never allocating a copy of ptxas for every TU in a wave.
fn assembler_digest(tool: &Path) -> Option<ContentDigest128> {
    if !tool.is_absolute() {
        return None;
    }
    let path = fs::canonicalize(tool).ok()?;
    let metadata = fs::metadata(&path).ok()?;
    if !metadata.is_file() || metadata.permissions().mode() & 0o111 == 0 {
        return None;
    }
    let mut h = Blake3Hasher128::new();
    h.update_len_prefixed(b"gpucc-ng.daemon.ptxas.v1");
    h.update_len_prefixed(path.as_os_str().as_encoded_bytes());
    let immutable = path.starts_with("/nix/store") && metadata.permissions().readonly();
    h.update(&[immutable as u8]);
    if !immutable {
        // A permission/ownership change can prevent execution without altering
        // any of the content bytes (even with an execute bit still set).
        h.update_u32(metadata.mode());
        h.update_u32(metadata.uid());
        h.update_u32(metadata.gid());
        h.update(&binary_digest(fs::File::open(path).ok()?)?.0);
    }
    Some(h.finalize())
}

#[derive(Clone, Copy)]
pub(super) struct ArtifactKey {
    pub digest: ContentDigest128,
    assembler: Option<ContentDigest128>,
}

impl ArtifactKey {
    // The assembler is external. A replacement between preprocessing and
    // invocation must not publish new output under the old tool's digest.
    pub fn still_current(&self, tool: Option<&Path>) -> bool {
        self.assembler
            .is_none_or(|id| tool.and_then(assembler_digest) == Some(id))
    }
}

// The driver's wave digest canonicalizes a full target triple to just its
// architecture and intentionally drops many -f/-W flags. Keep ordered,
// length-framed option/operand pairs for these and assembler pass-throughs.
// Do not include output names, depfile arguments, -v or the timing preference:
// these are handled afresh on every request, including a hit.
fn hash_codegen_options(h: &mut Blake3Hasher128, args: &[String]) {
    for (arg, operand) in driver_options(args) {
        if matches!(arg, "-ftime-report" | "-fini")
            || arg.starts_with("-Wp,")
            || arg.starts_with("-Wl,")
        {
            continue;
        }
        // Keep the relative order of forwarding groups and direct switches.
        // The split host_compiler_args segment also covers quotes and escapes.
        let forwarded = match arg {
            "-Xcompiler" | "--compiler-options" => operand,
            _ => arg
                .strip_prefix("-Xcompiler=")
                .or_else(|| arg.strip_prefix("--compiler-options=")),
        };
        if matches!(
            arg,
            "--target" | "-target" | "-w" | "-Xassembler" | "-param" | "--param"
        ) || arg.starts_with("--target=")
            || arg.starts_with("-Xassembler=")
            || arg.starts_with("-f")
            || arg.starts_with("-m")
            || arg.starts_with("-O")
            || arg.starts_with("-g")
            || arg.starts_with("-W")
            || forwarded.is_some_and(|v| {
                v.contains("-f") || v.contains("-Wa,") || v.contains("-Xassembler")
            })
        {
            h.update_len_prefixed(arg.as_bytes());
            hash_optional_str(h, operand);
        }
    }
    h.update_u64(0); // empty-string terminator for this option segment
}

fn hash_optional_str(h: &mut Blake3Hasher128, value: Option<&str>) {
    h.update(&[value.is_some() as u8]);
    if let Some(s) = value {
        h.update_len_prefixed(s.as_bytes());
    }
}

/// Hash the actual post-expansion input, not the client-supplied wave/closure
/// digests. Wave keys deliberately coalesce different macros and languages.
pub(super) fn artifact_key(
    job: &ParsedDaemonJob,
    tu: &PreprocessedTuEntry,
    effective_pic: bool,
    sm_number: u32,
    ptxas: Option<&Path>,
) -> Option<ArtifactKey> {
    let parsed = &job.inv.parsed;
    let hosted = &parsed.hosted;
    if !emits_compile_artifact(parsed) || parsed.dry_run || hosted.use_vulkan_lex_prescan {
        return None;
    }
    let (ir_arch, _) = map_host_targets(parsed.target).ok()?;
    let mut h = Blake3Hasher128::new();
    h.update_len_prefixed(b"gpucc-ng.daemon.artifact.v4.parse-wave-cir");
    h.update_len_prefixed(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(&compiler_digest()?.0);
    // Covers target, freestanding, RDC, all explicit gencode specs, codegen
    // flags, -D/-U, dialects, nvcc phase, and CUDA tool arguments.
    h.update(&parsed.abi_flags_digest().0);
    // The ABI digest was designed for wave partitioning, not artifact reuse.
    // Include resolved per-input state, irrespective of CLI vs. env/forwarding.
    h.update_len_prefixed(parsed.persona.canonical_name().as_bytes());
    hash_optional_str(&mut h, job.explicit_lang.as_deref());
    hash_optional_str(&mut h, hosted.visibility.as_deref());
    hash_codegen_options(&mut h, &parsed.expanded_cli_args);
    hash_codegen_options(&mut h, &parsed.host_compiler_args);
    // The parser exposes expanded CLI args but not expanded environment
    // segments. Don't re-read a mutable env response file after parsing it.
    for flags in [
        job.env.nix_cflags_compile_before.as_deref(),
        job.env.nix_cflags_compile.as_deref(),
    ] {
        let active = flags.filter(|_| !job.env.nix_cc_wrapper_active);
        let args = gpucc_driver::hosted::parse_shell_words_str(active);
        if args.iter().any(|a| {
            a.starts_with('@') || matches!(a.split('=').next(), Some("-optf" | "--options-file"))
        }) {
            return None;
        }
        hash_codegen_options(&mut h, &args);
    }
    h.update_u32(sm_number);
    let standard = parsed.resolve_input_standard(&tu.path, tu.kind, job.explicit_lang.as_deref());
    h.update(&[
        effective_pic as u8,
        hosted.function_sections as u8,
        hosted.data_sections as u8,
        hosted.fopenmp as u8,
        hosted.pthread as u8,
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
    // Keep the uncanonicalized spelling: the inline-asm seed, IR filename
    // and deterministic_cuda_module_id all use it. Text-only inputs lack a
    // file table, so include the physical context here for those as well.
    h.update_len_prefixed(job.cwd.as_os_str().as_encoded_bytes());
    h.update_len_prefixed(tu.path.as_os_str().as_encoded_bytes());
    h.update(&[ptxas.is_some() as u8]);
    let mut assembler = None;
    if let Some(tool) = ptxas {
        h.update_len_prefixed(tool.as_os_str().as_encoded_bytes());
        if !tu.kind.is_assembly() && parsed.nvcc_phase != NvccPhase::Ptx {
            hash_optional_str(&mut h, job.env.path.as_deref());
            let id = assembler_digest(tool)?;
            h.update(&id.0);
            assembler = Some(id);
        }
    }
    h.update_len_prefixed(tu.diagnostics.as_bytes());
    // Hash the exact input to deterministic normalization, including all
    // spacing/pragma flags, *after* remapping __FILE__. This lets hits skip
    // normalization itself and covers rendered .S and raw .s/.i/.ii as well.
    h.update(&[tu.preproc_tokens.is_some() as u8]);
    if let Some(stream) = &tu.preproc_tokens {
        hash_stream(&mut h, stream);
    } else {
        h.update_len_prefixed(tu.raw_preproc_text.as_bytes());
    }
    Some(ArtifactKey {
        digest: h.finalize(),
        assembler,
    })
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
        h.update(&[
            file.is_system_header as u8,
            file.physical_path.is_some() as u8,
        ]);
        if let Some(path) = &file.physical_path {
            h.update_len_prefixed(path.as_os_str().as_encoded_bytes());
        }
    }
    h.update_u64(stream.len() as u64);
    // Batch the framing and spelling into bounded chunks. Calling BLAKE3
    // for every individual flag/coordinate defeats its SIMD fast path.
    const CHUNK: usize = 16 << 10;
    let mut buf = Vec::with_capacity((stream.len() * 12).min(CHUNK));
    for tok in stream.as_slice() {
        let kind = match tok.kind {
            // Macro expansion only ever paints an identifier with its own
            // spelling. Reserve a distinct tag for that (post-expansion inert) bit.
            PpTokenKind::Ident(_) if !tok.hide_set.is_empty() => 6,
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
            |t| t.hide_set = t.hide_set.with_inserted(&Arc::from(t.spelling())),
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
    fn adjacent_token_spellings_are_byte_length_framed_across_chunk_boundaries() {
        let mut stream = gpucc_preproc::Preprocessor::with_new_cache(Default::default())
            .preprocess_tokens_str("ab c", Path::new("x.c"))
            .unwrap();
        let mut digest = |a: &str, b: &str| {
            stream.tokens[0].kind = PpTokenKind::Ident(a.into());
            stream.tokens[1].kind = PpTokenKind::Ident(b.into());
            let mut h = Blake3Hasher128::new();
            hash_stream(&mut h, &stream);
            h.finalize()
        };
        for n in [0, 16_382, 65_534] {
            let prefix = "a".repeat(n);
            assert_ne!(
                digest(&format!("{prefix}ab"), "c"),
                digest(&format!("{prefix}a"), "bc")
            );
            assert_ne!(digest(&format!("{prefix}β"), "c"), digest(&prefix, "βc"));
        }
    }

    #[test]
    fn lru_bounds_count_and_bytes_in_each_shard() {
        let cache = ArtifactMemo::default();
        let key = |i| ContentDigest128::from_u64_pair(0, i as u64);
        for i in 0..MAX_ENTRIES {
            cache.insert(key(i), &[i as u8], 2, "");
        }
        assert_eq!(cache.get(key(0), &mut String::new()), Some((vec![0], 2)));
        cache.insert(key(MAX_ENTRIES), &[99], 0, "");
        assert!(cache.get(key(1), &mut String::new()).is_none());
        assert_eq!(cache.get(key(0), &mut String::new()), Some((vec![0], 2)));
        cache.insert(key(MAX_ENTRIES + 1), &vec![1; MAX_BYTES + 1], 0, "");
        assert!(
            cache
                .get(key(MAX_ENTRIES + 1), &mut String::new())
                .is_none()
        );
        assert_eq!(cache.get(key(0), &mut String::new()), Some((vec![0], 2)));
        cache.insert(key(MAX_ENTRIES + 1), &vec![1; MAX_BYTES], 0, "warning");
        assert!(
            cache
                .get(key(MAX_ENTRIES + 1), &mut String::new())
                .is_none()
        );
        cache.insert(key(MAX_ENTRIES + 1), &vec![1; MAX_BYTES - 7], 0, "warning");
        assert!(cache.get(key(0), &mut String::new()).is_none());
        let shard = cache.shard(key(0)).lock().unwrap();
        assert_eq!(shard.bytes, MAX_BYTES);
        assert_eq!(shard.entries.len(), 1);
    }

    #[test]
    fn memo_stays_bounded_under_thousands_of_inserts_and_duplicate_keys() {
        let cache = ArtifactMemo::default();
        let n = SHARDS * MAX_ENTRIES * 10;
        let key = |i: usize| ContentDigest128::from_u64_pair(i as u64, 0);
        for i in 0..n {
            let bytes = i.to_le_bytes();
            cache.insert(key(i), &bytes, i, "");
            cache.insert(key(i), &bytes, i, "");
        }
        for (idx, shard) in cache.0.iter().enumerate() {
            let shard = shard.lock().unwrap();
            assert_eq!(shard.entries.len(), MAX_ENTRIES);
            assert_eq!(shard.bytes, MAX_ENTRIES * size_of::<usize>());
            assert!(shard.bytes <= MAX_BYTES);
            assert_eq!(shard.entries.front().unwrap().key, key(n - SHARDS + idx));
            assert_eq!(
                shard.entries.back().unwrap().key,
                key(n - MAX_ENTRIES * SHARDS + idx)
            );
        }
    }
}
