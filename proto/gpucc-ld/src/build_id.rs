//! Deterministic `.note.gnu.build-id` (`NT_GNU_BUILD_ID = 3`, owner `"GNU\0"`) synthesis.
//!
//! Supports `--build-id` styles:
//! - `none`: omit `.note.gnu.build-id`,
//! - `fast` / `tree`: 16-byte parallel SIMD BLAKE3 1 KiB-chunk RFC Merkle digest over the output image,
//! - `md5`: 16-byte RFC 1321 MD5 digest over the output image (`md-5` crate),
//! - `sha1` (and bare `--build-id`): 20-byte FIPS 180-4 SHA-1 digest over the output image (`sha1` crate),
//! - `uuid`: 16-byte deterministic RFC 4122 v5 (SHA-1 content-derived) UUID over the output image,
//! - `0x<hex>`: exact caller-supplied bytes (allowing `-` or `:` byte separators).

use md5::{Digest as _, Md5};
use sha1::Sha1;

use crate::elf::{align_up, bytes_of, Elf64Nhdr, LittleEndian, NT_GNU_BUILD_ID, U32};

/// Fixed 16-byte `Elf64_Nhdr` (`n_namesz = 4`, `n_descsz`, `n_type = 3`) + `"GNU\0"` prefix size.
pub const BUILD_ID_NOTE_HDR_SIZE: usize = 16;

/// `--build-id` emission mode.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum BuildIdStyle {
    #[default]
    None,
    /// 16-byte parallel SIMD BLAKE3 Merkle tree digest over the output image.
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
            "fast" | "tree" => Ok(Self::Fast),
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
                if !clean.len().is_multiple_of(2) {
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
        let nhdr = Elf64Nhdr {
            n_namesz: U32::new(LittleEndian, 4),
            n_descsz: U32::new(LittleEndian, desc_len as u32),
            n_type: U32::new(LittleEndian, NT_GNU_BUILD_ID),
        };
        dst[..12].copy_from_slice(bytes_of(&nhdr));
        dst[12..16].copy_from_slice(b"GNU\0");
    }

    /// Compute the build-id over the finalized ELF image (whose note descriptor payload at
    /// `note_file_offset + 16 .. note_file_offset + 16 + desc_len` is currently zeroed) and
    /// write the resulting bytes into the note descriptor.
    pub fn fill_image_build_id(&self, image: &mut [u8], note_file_offset: usize) {
        let Some(desc_len) = self.descriptor_len() else {
            return;
        };
        let Some(note_sz) = self.note_section_size().map(|n| n as usize) else {
            return;
        };
        let Some(desc_start) = note_file_offset.checked_add(BUILD_ID_NOTE_HDR_SIZE) else {
            return;
        };
        let Some(desc_end) = desc_start.checked_add(desc_len) else {
            return;
        };
        let Some(note_end) = note_file_offset.checked_add(note_sz) else {
            return;
        };
        if note_end > image.len() {
            return;
        }
        image[desc_start..note_end].fill(0);

        match self {
            Self::None => {}
            Self::Hex(bytes) => image[desc_start..desc_end].copy_from_slice(bytes),
            Self::Fast => {
                let d = fast_merkle_digest(image);
                image[desc_start..desc_end].copy_from_slice(&d);
            }
            Self::Md5 => {
                let d = md5_digest(image);
                image[desc_start..desc_end].copy_from_slice(&d);
            }
            Self::Sha1 => {
                let d = sha1_digest(image);
                image[desc_start..desc_end].copy_from_slice(&d);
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

/// Thread-count-invariant parallel 128-bit canonical RFC BLAKE3 1 KiB-chunk SIMD Merkle digest.
pub fn fast_merkle_digest(data: &[u8]) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update_rayon(data);
    let full = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full.as_bytes()[..16]);
    out
}

#[inline]
pub fn md5_digest(data: &[u8]) -> [u8; 16] {
    Md5::digest(data).into()
}

#[inline]
pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    Sha1::digest(data).into()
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
        assert_eq!(BuildIdStyle::parse("tree").unwrap(), BuildIdStyle::Fast);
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

    #[test]
    fn fast_merkle_digest_matches_canonical_rfc_blake3() {
        for len in [0usize, 63, 1024, 1025, 65_536, 320 * 1024] {
            let buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) & 0xff) as u8).collect();
            let got = fast_merkle_digest(&buf);
            let full = blake3::hash(&buf);
            assert_eq!(
                &got[..],
                &full.as_bytes()[..16],
                "canonical RFC BLAKE3 mismatch at len={len}"
            );
        }
    }
}
