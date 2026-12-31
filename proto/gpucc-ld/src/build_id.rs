//! Deterministic `.note.gnu.build-id` (`NT_GNU_BUILD_ID = 3`, owner `"GNU\0"`) synthesis.
//!
//! Supports `--build-id` styles:
//! - `none`: omit `.note.gnu.build-id`,
//! - `fast`: 16-byte parallel 128-bit Merkle tree digest over the output image,
//! - `md5`: 16-byte clean-room RFC 1321 MD5 digest over the output image,
//! - `sha1` (and bare `--build-id`): 20-byte clean-room FIPS 180-4 SHA-1 digest over the output image,
//! - `uuid`: 16-byte deterministic RFC 4122 v5 (SHA-1 content-derived) UUID over the output image,
//! - `0x<hex>`: exact caller-supplied bytes (allowing `-` or `:` byte separators).

use std::thread;

use crate::elf::{align_up, write_u32_le, Hasher128, NT_GNU_BUILD_ID};
use crate::ingest::worker_count;

/// Fixed 16-byte `Elf64_Nhdr` (`n_namesz = 4`, `n_descsz`, `n_type = 3`) + `"GNU\0"` prefix size.
pub const BUILD_ID_NOTE_HDR_SIZE: usize = 16;

/// `--build-id` emission mode.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum BuildIdStyle {
    #[default]
    None,
    /// 16-byte parallel 128-bit Merkle tree digest over the output image.
    Fast,
    /// 16-byte RFC 1321 MD5 content digest.
    Md5,
    /// 20-byte FIPS 180-4 SHA-1 content digest (default for bare `--build-id`).
    Sha1,
    /// 16-byte deterministic RFC 4122 version-5 (SHA-1 content-based) UUID.
    Uuid,
    /// Exact caller-supplied byte string (`--build-id=0x<hex>`).
    Hex(Vec<u8>),
}

impl BuildIdStyle {
    /// Parse the style argument of `--build-id=<style>` (or `""` for bare `--build-id`).
    pub fn parse(style: &str) -> Result<Self, String> {
        match style {
            "" | "sha1" => Ok(Self::Sha1),
            "none" => Ok(Self::None),
            "fast" => Ok(Self::Fast),
            "md5" => Ok(Self::Md5),
            "uuid" => Ok(Self::Uuid),
            _ if style.starts_with("0x") || style.starts_with("0X") => {
                let raw = &style[2..];
                let clean: Vec<u8> = raw
                    .bytes()
                    .filter(|&b| b != b'-' && b != b':')
                    .collect();
                if clean.is_empty() {
                    return Err("--build-id=0x requires at least one hex byte".to_string());
                }
                if clean.len() % 2 != 0 {
                    return Err(format!(
                        "invalid --build-id hex string '{style}': odd number of hex digits"
                    ));
                }
                let mut bytes = Vec::with_capacity(clean.len() / 2);
                for pair in clean.chunks_exact(2) {
                    let hi = hex_nibble(pair[0])
                        .ok_or_else(|| format!("invalid hex digit in --build-id '{style}'"))?;
                    let lo = hex_nibble(pair[1])
                        .ok_or_else(|| format!("invalid hex digit in --build-id '{style}'"))?;
                    bytes.push((hi << 4) | lo);
                }
                Ok(Self::Hex(bytes))
            }
            other => Err(format!("unsupported --build-id style '{other}'")),
        }
    }

    /// Unpadded descriptor byte length (`n_descsz`), or `None` when disabled.
    #[inline]
    pub fn descriptor_len(&self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::Fast | Self::Md5 | Self::Uuid => Some(16),
            Self::Sha1 => Some(20),
            Self::Hex(bytes) => Some(bytes.len()),
        }
    }

    /// Total `.note.gnu.build-id` section size (12B `Nhdr` + 4B `"GNU\0"` + 4B-aligned payload).
    #[inline]
    pub fn note_section_size(&self) -> Option<u64> {
        self.descriptor_len()
            .map(|n| (BUILD_ID_NOTE_HDR_SIZE as u64) + align_up(n as u64, 4))
    }

    /// Write the `.note.gnu.build-id` header (`Nhdr` + `"GNU\0"`) and zero the descriptor area.
    pub fn write_placeholder(&self, dst: &mut [u8]) {
        let Some(desc_len) = self.descriptor_len() else {
            return;
        };
        dst.fill(0);
        write_u32_le(dst, 0, 4); // n_namesz = sizeof("GNU\0")
        write_u32_le(dst, 4, desc_len as u32); // n_descsz
        write_u32_le(dst, 8, NT_GNU_BUILD_ID); // n_type = 3
        dst[12..16].copy_from_slice(b"GNU\0");
    }

    /// Compute the build-id over the finalized ELF image (whose note descriptor payload at
    /// `note_file_offset + 16 .. note_file_offset + 16 + desc_len` is currently zeroed) and
    /// write the resulting bytes into the note descriptor.
    pub fn fill_image_build_id(&self, image: &mut [u8], note_file_offset: usize) {
        let Some(desc_len) = self.descriptor_len() else {
            return;
        };
        let desc_start = note_file_offset + BUILD_ID_NOTE_HDR_SIZE;
        let desc_end = desc_start + desc_len;
        // Guarantee the descriptor payload is zeroed before hashing for strict idempotence.
        image[desc_start..desc_end].fill(0);

        match self {
            Self::None => {}
            Self::Hex(bytes) => {
                image[desc_start..desc_end].copy_from_slice(bytes);
            }
            Self::Fast => {
                let digest = fast_merkle_digest(image);
                image[desc_start..desc_end].copy_from_slice(&digest);
            }
            Self::Md5 => {
                let digest = md5_digest(image);
                image[desc_start..desc_end].copy_from_slice(&digest);
            }
            Self::Sha1 => {
                let digest = sha1_digest(image);
                image[desc_start..desc_end].copy_from_slice(&digest);
            }
            Self::Uuid => {
                let sha = sha1_digest(image);
                let mut uuid = [0u8; 16];
                uuid.copy_from_slice(&sha[..16]);
                // RFC 4122 version 5 (SHA-1 name/content-based) & IETF variant 0b10xx.
                uuid[6] = (uuid[6] & 0x0f) | 0x50;
                uuid[8] = (uuid[8] & 0x3f) | 0x80;
                image[desc_start..desc_end].copy_from_slice(&uuid);
            }
        }
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Thread-count-invariant parallel 128-bit Merkle digest over 64 KiB fixed blocks.
pub fn fast_merkle_digest(data: &[u8]) -> [u8; 16] {
    const BLOCK_SIZE: usize = 64 * 1024;
    let n_blocks = data.len().div_ceil(BLOCK_SIZE).max(1);
    let hash_leaf = |idx: usize, chunk: &[u8]| -> u128 {
        let mut h = Hasher128::new(0x4750_5543_435f_4249 ^ (idx as u64)); // "GPUCC_BI"
        h.write_bytes(chunk);
        h.finish()
    };

    let n_threads = worker_count(n_blocks);
    let leaf_hashes: Vec<u128> = if data.is_empty() {
        vec![hash_leaf(0, &[])]
    } else if n_threads <= 1 || n_blocks < 4 {
        data.chunks(BLOCK_SIZE)
            .enumerate()
            .map(|(i, c)| hash_leaf(i, c))
            .collect()
    } else {
        let blocks: Vec<&[u8]> = data.chunks(BLOCK_SIZE).collect();
        let per_worker = blocks.len().div_ceil(n_threads);
        let mut parts: Vec<Vec<u128>> =
            (0..blocks.chunks(per_worker).len()).map(|_| Vec::new()).collect();
        thread::scope(|s| {
            for (w_idx, (b_chunk, slot)) in
                blocks.chunks(per_worker).zip(parts.iter_mut()).enumerate()
            {
                let base_idx = w_idx * per_worker;
                s.spawn(move || {
                    *slot = b_chunk
                        .iter()
                        .enumerate()
                        .map(|(i, c)| hash_leaf(base_idx + i, c))
                        .collect();
                });
            }
        });
        parts.into_iter().flatten().collect()
    };

    let mut root = Hasher128::new(0x4255_494c_445f_4944); // "BUILD_ID"
    root.write_u64(data.len() as u64);
    for h in leaf_hashes {
        root.write_u128(h);
    }
    root.finish().to_le_bytes()
}

// ============================================================
// Clean-Room RFC 1321 MD5 (Zero Dependencies, Zero `unsafe`)
// ============================================================
const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
    0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
    0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
    0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

fn md5_compress(state: &mut [u32; 4], block: &[u8; 64]) {
    let mut m = [0u32; 16];
    for (i, word) in m.iter_mut().enumerate() {
        let o = i * 4;
        *word = u32::from_le_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
    }

    let (mut a, mut b, mut c, mut d) = (state[0], state[1], state[2], state[3]);
    for i in 0..64 {
        let (f, g) = match i {
            0..=15 => ((b & c) | (!b & d), i),
            16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let tmp = d;
        d = c;
        c = b;
        let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
        b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
        a = tmp;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

pub fn md5_digest(data: &[u8]) -> [u8; 16] {
    let mut state: [u32; 4] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(chunk);
        md5_compress(&mut state, &blk);
    }

    let rem = chunks.remainder();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_le_bytes());

    for blk_slice in tail[..total_tail].chunks_exact(64) {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(blk_slice);
        md5_compress(&mut state, &blk);
    }

    let mut out = [0u8; 16];
    for (i, &w) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

// ============================================================
// Clean-Room FIPS 180-4 SHA-1 (Zero Dependencies, Zero `unsafe`)
// ============================================================
fn sha1_compress(state: &mut [u32; 5], block: &[u8; 64]) {
    let mut w = [0u32; 80];
    for i in 0..16 {
        let o = i * 4;
        w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
    }
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }

    let (mut a, mut b, mut c, mut d, mut e) = (state[0], state[1], state[2], state[3], state[4]);
    for (i, &wi) in w.iter().enumerate() {
        let (f, k) = match i {
            0..=19 => ((b & c) | (!b & d), 0x5a827999u32),
            20..=39 => (b ^ c ^ d, 0x6ed9eba1u32),
            40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdcu32),
            _ => (b ^ c ^ d, 0xca62c1d6u32),
        };
        let temp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(wi);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = temp;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
}

pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut state: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(chunk);
        sha1_compress(&mut state, &blk);
    }

    let rem = chunks.remainder();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());

    for blk_slice in tail[..total_tail].chunks_exact(64) {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(blk_slice);
        sha1_compress(&mut state, &blk);
    }

    let mut out = [0u8; 20];
    for (i, &w) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn rfc1321_md5_vectors() {
        assert_eq!(to_hex(&md5_digest(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(to_hex(&md5_digest(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            to_hex(&md5_digest(b"message digest")),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            to_hex(&md5_digest(
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            )),
            "d174ab98d277d9f5a5611c2c9f419d9f"
        );
    }

    #[test]
    fn fips180_4_sha1_vectors() {
        assert_eq!(
            to_hex(&sha1_digest(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            to_hex(&sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            to_hex(&sha1_digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
    }

    #[test]
    fn parse_build_id_styles() {
        assert_eq!(BuildIdStyle::parse("").unwrap(), BuildIdStyle::Sha1);
        assert_eq!(BuildIdStyle::parse("sha1").unwrap(), BuildIdStyle::Sha1);
        assert_eq!(BuildIdStyle::parse("none").unwrap(), BuildIdStyle::None);
        assert_eq!(BuildIdStyle::parse("fast").unwrap(), BuildIdStyle::Fast);
        assert_eq!(BuildIdStyle::parse("md5").unwrap(), BuildIdStyle::Md5);
        assert_eq!(BuildIdStyle::parse("uuid").unwrap(), BuildIdStyle::Uuid);
        assert_eq!(
            BuildIdStyle::parse("0xdead-beef:01").unwrap(),
            BuildIdStyle::Hex(vec![0xde, 0xad, 0xbe, 0xef, 0x01])
        );
        assert_eq!(BuildIdStyle::parse("0x010203").unwrap().note_section_size(), Some(20));
        assert!(BuildIdStyle::parse("0x").is_err());
        assert!(BuildIdStyle::parse("0x123").is_err());
        assert!(BuildIdStyle::parse("0xzz").is_err());
        assert!(BuildIdStyle::parse("blake3").is_err());
    }
}
