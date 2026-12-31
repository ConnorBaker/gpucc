//! ULEB128 / SLEB128 and `DW_EH_PE_*` pointer-encoding primitives.
//!
//! Encoders always produce the canonical (shortest) form, except
//! [`write_uleb128_padded`], which exists for fields whose width must be fixed before their value
//! is known. Decoders are bounded: they never read past the slice, never accept more than
//! [`MAX_LEB128_LEN`] bytes, reject values that do not fit in 64 bits, and leave `pos` untouched
//! on error.

use crate::EhError;

/// Longest LEB128 encoding of a 64-bit value: `ceil(64 / 7)` bytes.
pub const MAX_LEB128_LEN: usize = 10;

/// Appends `value` as ULEB128 and returns the number of bytes written.
pub fn write_uleb128(out: &mut Vec<u8>, mut value: u64) -> usize {
    let start = out.len();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
    out.len() - start
}

/// Appends `value` as SLEB128 and returns the number of bytes written.
pub fn write_sleb128(out: &mut Vec<u8>, mut value: i64) -> usize {
    let start = out.len();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7; // arithmetic shift: the sign fills in from the top
        let sign_bit_set = byte & 0x40 != 0;
        if (value == 0 && !sign_bit_set) || (value == -1 && sign_bit_set) {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
    out.len() - start
}

/// Length in bytes of the canonical ULEB128 encoding of `value`.
pub fn uleb128_len(value: u64) -> usize {
    let bits = (64 - value.leading_zeros()).max(1) as usize;
    bits.div_ceil(7)
}

/// Length in bytes of the canonical SLEB128 encoding of `value`.
pub fn sleb128_len(value: i64) -> usize {
    // Bits needed for the magnitude plus one sign bit.
    let magnitude_bits = if value < 0 {
        64 - value.leading_ones()
    } else {
        64 - value.leading_zeros()
    } as usize;
    (magnitude_bits + 1).div_ceil(7)
}

/// Appends `value` as a ULEB128 of exactly `width` bytes, padding with `0x80` continuation bytes.
///
/// A padded ULEB128 decodes to the same value. It is needed where a field's own length feeds
/// back into its value (the LSDA `@TType` base offset, which sits in front of an aligned table).
pub fn write_uleb128_padded(out: &mut Vec<u8>, value: u64, width: usize) -> Result<(), EhError> {
    if width > MAX_LEB128_LEN || uleb128_len(value) > width {
        return Err(EhError::OutOfRange {
            what: "padded ULEB128 width",
            value: width as i128,
        });
    }
    let mut value = value;
    for index in 0..width {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        out.push(if index + 1 == width { byte } else { byte | 0x80 });
    }
    Ok(())
}

/// Reads a ULEB128 at `*pos`, advancing `*pos` past it on success.
pub fn read_uleb128(data: &[u8], pos: &mut usize) -> Result<u64, EhError> {
    let start = *pos;
    let mut result = 0u64;
    for index in 0..MAX_LEB128_LEN {
        let Some(&byte) = start.checked_add(index).and_then(|at| data.get(at)) else {
            return Err(EhError::Truncated {
                what: "ULEB128",
                offset: start,
            });
        };
        let payload = u64::from(byte & 0x7f);
        let shift = 7 * index as u32;
        // The tenth byte holds only bit 63; anything above it does not fit.
        if shift == 63 && payload > 1 {
            return Err(EhError::LebOverflow { offset: start });
        }
        result |= payload << shift;
        if byte & 0x80 == 0 {
            *pos = start + index + 1;
            return Ok(result);
        }
    }
    Err(EhError::LebOverflow { offset: start })
}

/// Reads an SLEB128 at `*pos`, advancing `*pos` past it on success.
pub fn read_sleb128(data: &[u8], pos: &mut usize) -> Result<i64, EhError> {
    let start = *pos;
    let mut result = 0u64;
    for index in 0..MAX_LEB128_LEN {
        let Some(&byte) = start.checked_add(index).and_then(|at| data.get(at)) else {
            return Err(EhError::Truncated {
                what: "SLEB128",
                offset: start,
            });
        };
        let payload = u64::from(byte & 0x7f);
        let shift = 7 * index as u32;
        if shift == 63 {
            // Only bit 0 is a value bit; the other six must repeat it as sign extension.
            if payload != 0 && payload != 0x7f {
                return Err(EhError::LebOverflow { offset: start });
            }
            result |= (payload & 1) << 63;
        } else {
            result |= payload << shift;
        }
        if byte & 0x80 == 0 {
            let next_shift = shift + 7;
            if next_shift < 64 && byte & 0x40 != 0 {
                result |= u64::MAX << next_shift;
            }
            *pos = start + index + 1;
            return Ok(result as i64);
        }
    }
    Err(EhError::LebOverflow { offset: start })
}

// ---------------------------------------------------------------------------------------------
// DW_EH_PE_* pointer encodings
// ---------------------------------------------------------------------------------------------

/// Value format (low nibble): a native pointer, 8 bytes on ELF64.
pub const DW_EH_PE_ABSPTR: u8 = 0x00;
pub const DW_EH_PE_ULEB128: u8 = 0x01;
pub const DW_EH_PE_UDATA2: u8 = 0x02;
pub const DW_EH_PE_UDATA4: u8 = 0x03;
pub const DW_EH_PE_UDATA8: u8 = 0x04;
pub const DW_EH_PE_SLEB128: u8 = 0x09;
pub const DW_EH_PE_SDATA2: u8 = 0x0a;
pub const DW_EH_PE_SDATA4: u8 = 0x0b;
pub const DW_EH_PE_SDATA8: u8 = 0x0c;

/// Application (bits 4..6): relative to the address of the encoded field itself.
pub const DW_EH_PE_PCREL: u8 = 0x10;
/// Relative to the start of `.text`.
pub const DW_EH_PE_TEXTREL: u8 = 0x20;
/// Relative to the start of the section that defines the base (`.eh_frame_hdr` for its table).
pub const DW_EH_PE_DATAREL: u8 = 0x30;
/// Relative to the start of the enclosing function.
pub const DW_EH_PE_FUNCREL: u8 = 0x40;
/// An absolute pointer stored at the next pointer-aligned address.
pub const DW_EH_PE_ALIGNED: u8 = 0x50;
/// The decoded address is that of a slot holding the real pointer.
pub const DW_EH_PE_INDIRECT: u8 = 0x80;
/// No value is present.
pub const DW_EH_PE_OMIT: u8 = 0xff;

/// `DW_EH_PE_pcrel | DW_EH_PE_sdata4`: PIC-safe FDE `pc_begin` and LSDA pointers.
pub const DW_EH_PE_PCREL_SDATA4: u8 = DW_EH_PE_PCREL | DW_EH_PE_SDATA4; // 0x1b
/// `DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4`: PIC-safe personality and typeinfo
/// references through a `DW.ref.*` slot.
pub const DW_EH_PE_INDIRECT_PCREL_SDATA4: u8 = DW_EH_PE_INDIRECT | DW_EH_PE_PCREL_SDATA4; // 0x9b
/// `DW_EH_PE_datarel | DW_EH_PE_sdata4`: `.eh_frame_hdr` search-table entries.
pub const DW_EH_PE_DATAREL_SDATA4: u8 = DW_EH_PE_DATAREL | DW_EH_PE_SDATA4; // 0x3b

/// Size of a native pointer in the ELF64 targets this crate supports.
pub const POINTER_SIZE: usize = 8;

/// Base addresses for the non-PC-relative applications. A base that is needed but `None` makes
/// the encode / decode fail with [`EhError::Unsupported`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeBases {
    pub text: Option<u64>,
    pub data: Option<u64>,
    pub func: Option<u64>,
}

/// A pointer read by [`read_encoded_pointer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedPointer {
    /// The decoded address, or 0 for a null pointer (a stored value of 0 is null whatever the
    /// application, exactly as the runtime unwinder treats it).
    pub value: u64,
    /// When set, `value` is the address of a slot that holds the real pointer.
    pub indirect: bool,
}

/// Fixed size in bytes of a value in encoding `enc`, or `None` for the LEB128 formats.
pub fn encoded_pointer_size(enc: u8) -> Result<Option<usize>, EhError> {
    if enc == DW_EH_PE_OMIT {
        return Err(unsupported_encoding(enc, 0));
    }
    match enc & 0x0f {
        DW_EH_PE_ABSPTR | DW_EH_PE_UDATA8 | DW_EH_PE_SDATA8 => Ok(Some(8)),
        DW_EH_PE_UDATA2 | DW_EH_PE_SDATA2 => Ok(Some(2)),
        DW_EH_PE_UDATA4 | DW_EH_PE_SDATA4 => Ok(Some(4)),
        DW_EH_PE_ULEB128 | DW_EH_PE_SLEB128 => Ok(None),
        _ => Err(unsupported_encoding(enc, 0)),
    }
}

fn unsupported_encoding(enc: u8, offset: usize) -> EhError {
    EhError::Unsupported {
        what: "DW_EH_PE pointer encoding",
        value: enc,
        offset,
    }
}

fn application_base(
    enc: u8,
    field_vma: u64,
    bases: &PeBases,
    offset: usize,
) -> Result<u64, EhError> {
    let base = match enc & 0x70 {
        0x00 => Some(0),
        DW_EH_PE_PCREL => Some(field_vma),
        DW_EH_PE_TEXTREL => bases.text,
        DW_EH_PE_DATAREL => bases.data,
        DW_EH_PE_FUNCREL => bases.func,
        _ => None,
    };
    base.ok_or_else(|| unsupported_encoding(enc, offset))
}

/// Appends `target` in encoding `enc` and returns the number of bytes written.
///
/// `field_vma` is the address the first appended byte will have at run time; it is the base for
/// `DW_EH_PE_pcrel`. For `DW_EH_PE_indirect` encodings `target` is the address of the slot, so
/// the indirect bit does not change the bytes. A target equal to its base encodes as 0 and
/// therefore reads back as null.
pub fn write_encoded_pointer(
    out: &mut Vec<u8>,
    enc: u8,
    target: u64,
    field_vma: u64,
    bases: &PeBases,
) -> Result<usize, EhError> {
    let start = out.len();
    if enc == DW_EH_PE_OMIT {
        return Err(unsupported_encoding(enc, start));
    }
    if enc & 0x70 == DW_EH_PE_ALIGNED {
        if enc & 0x0f != DW_EH_PE_ABSPTR {
            return Err(unsupported_encoding(enc, start));
        }
        let padding = field_vma.wrapping_neg() % POINTER_SIZE as u64;
        out.resize(start + padding as usize, 0);
        out.extend_from_slice(&target.to_le_bytes());
        return Ok(out.len() - start);
    }
    let base = application_base(enc, field_vma, bases, start)?;
    let raw = target.wrapping_sub(base);
    let signed = raw as i64;
    let out_of_range = || EhError::OutOfRange {
        what: "encoded pointer",
        value: i128::from(signed),
    };
    match enc & 0x0f {
        DW_EH_PE_ABSPTR | DW_EH_PE_UDATA8 | DW_EH_PE_SDATA8 => {
            out.extend_from_slice(&raw.to_le_bytes());
        }
        DW_EH_PE_UDATA2 => {
            let value = u16::try_from(raw).map_err(|_| out_of_range())?;
            out.extend_from_slice(&value.to_le_bytes());
        }
        DW_EH_PE_UDATA4 => {
            let value = u32::try_from(raw).map_err(|_| out_of_range())?;
            out.extend_from_slice(&value.to_le_bytes());
        }
        DW_EH_PE_SDATA2 => {
            let value = i16::try_from(signed).map_err(|_| out_of_range())?;
            out.extend_from_slice(&value.to_le_bytes());
        }
        DW_EH_PE_SDATA4 => {
            let value = i32::try_from(signed).map_err(|_| out_of_range())?;
            out.extend_from_slice(&value.to_le_bytes());
        }
        DW_EH_PE_ULEB128 => {
            write_uleb128(out, raw);
        }
        DW_EH_PE_SLEB128 => {
            write_sleb128(out, signed);
        }
        _ => return Err(unsupported_encoding(enc, start)),
    }
    Ok(out.len() - start)
}

fn read_fixed<const N: usize>(
    data: &[u8],
    at: usize,
    what: &'static str,
) -> Result<[u8; N], EhError> {
    at.checked_add(N)
        .and_then(|end| data.get(at..end))
        .and_then(|bytes| <[u8; N]>::try_from(bytes).ok())
        .ok_or(EhError::Truncated { what, offset: at })
}

/// Reads a pointer in encoding `enc` at `*pos`, advancing `*pos` past it on success.
///
/// `data_vma` is the run-time address of `data[0]`, so the field's own address (the
/// `DW_EH_PE_pcrel` base) is `data_vma + *pos`.
pub fn read_encoded_pointer(
    data: &[u8],
    pos: &mut usize,
    enc: u8,
    data_vma: u64,
    bases: &PeBases,
) -> Result<DecodedPointer, EhError> {
    let start = *pos;
    if enc == DW_EH_PE_OMIT {
        return Err(unsupported_encoding(enc, start));
    }
    let indirect = enc & DW_EH_PE_INDIRECT != 0;
    if enc & 0x70 == DW_EH_PE_ALIGNED {
        if enc & 0x0f != DW_EH_PE_ABSPTR {
            return Err(unsupported_encoding(enc, start));
        }
        let field_vma = data_vma.wrapping_add(start as u64);
        let padding = (field_vma.wrapping_neg() % POINTER_SIZE as u64) as usize;
        let at = start.checked_add(padding).ok_or(EhError::Truncated {
            what: "aligned pointer",
            offset: start,
        })?;
        let value = u64::from_le_bytes(read_fixed(data, at, "aligned pointer")?);
        *pos = at + POINTER_SIZE;
        return Ok(DecodedPointer { value, indirect });
    }
    let field_vma = data_vma.wrapping_add(start as u64);
    let base = application_base(enc, field_vma, bases, start)?;
    let what = "encoded pointer";
    let mut cursor = start;
    let raw = match enc & 0x0f {
        DW_EH_PE_ABSPTR | DW_EH_PE_UDATA8 | DW_EH_PE_SDATA8 => {
            cursor += 8;
            u64::from_le_bytes(read_fixed(data, start, what)?)
        }
        DW_EH_PE_UDATA2 => {
            cursor += 2;
            u64::from(u16::from_le_bytes(read_fixed(data, start, what)?))
        }
        DW_EH_PE_UDATA4 => {
            cursor += 4;
            u64::from(u32::from_le_bytes(read_fixed(data, start, what)?))
        }
        DW_EH_PE_SDATA2 => {
            cursor += 2;
            i64::from(i16::from_le_bytes(read_fixed(data, start, what)?)) as u64
        }
        DW_EH_PE_SDATA4 => {
            cursor += 4;
            i64::from(i32::from_le_bytes(read_fixed(data, start, what)?)) as u64
        }
        DW_EH_PE_ULEB128 => read_uleb128(data, &mut cursor)?,
        DW_EH_PE_SLEB128 => read_sleb128(data, &mut cursor)? as u64,
        _ => return Err(unsupported_encoding(enc, start)),
    };
    *pos = cursor;
    let value = if raw == 0 { 0 } else { raw.wrapping_add(base) };
    Ok(DecodedPointer { value, indirect })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* generator: the crate has no dependencies, tests included.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    fn uleb(value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        write_uleb128(&mut out, value);
        out
    }

    fn sleb(value: i64) -> Vec<u8> {
        let mut out = Vec::new();
        write_sleb128(&mut out, value);
        out
    }

    #[test]
    fn dwarf_spec_vectors() {
        // DWARF v5 Appendix C, figures 7.6 and 7.7.
        assert_eq!(uleb(2), [0x02]);
        assert_eq!(uleb(127), [0x7f]);
        assert_eq!(uleb(128), [0x80, 0x01]);
        assert_eq!(uleb(129), [0x81, 0x01]);
        assert_eq!(uleb(130), [0x82, 0x01]);
        assert_eq!(uleb(12857), [0xb9, 0x64]);
        assert_eq!(uleb(624_485), [0xe5, 0x8e, 0x26]);
        assert_eq!(sleb(2), [0x02]);
        assert_eq!(sleb(-2), [0x7e]);
        assert_eq!(sleb(127), [0xff, 0x00]);
        assert_eq!(sleb(-127), [0x81, 0x7f]);
        assert_eq!(sleb(128), [0x80, 0x01]);
        assert_eq!(sleb(-128), [0x80, 0x7f]);
        assert_eq!(sleb(129), [0x81, 0x01]);
        assert_eq!(sleb(-129), [0xff, 0x7e]);
        assert_eq!(sleb(-123_456), [0xc0, 0xbb, 0x78]);
        assert_eq!(sleb(-8), [0x78]);
    }

    #[test]
    fn extremes_round_trip() {
        assert_eq!(uleb(u64::MAX).len(), 10);
        assert_eq!(sleb(i64::MIN).len(), 10);
        assert_eq!(sleb(i64::MAX).len(), 10);
        for value in [0, 1, 63, 64, 127, 128, u64::from(u32::MAX), u64::MAX - 1, u64::MAX] {
            let bytes = uleb(value);
            assert_eq!(bytes.len(), uleb128_len(value), "{value}");
            let mut pos = 0;
            assert_eq!(read_uleb128(&bytes, &mut pos), Ok(value));
            assert_eq!(pos, bytes.len());
        }
        for value in [0, 1, -1, 63, 64, -64, -65, i64::from(i32::MIN), i64::MIN, i64::MAX] {
            let bytes = sleb(value);
            assert_eq!(bytes.len(), sleb128_len(value), "{value}");
            let mut pos = 0;
            assert_eq!(read_sleb128(&bytes, &mut pos), Ok(value));
            assert_eq!(pos, bytes.len());
        }
    }

    #[test]
    fn random_round_trip_at_every_magnitude() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for round in 0..20_000 {
            let value = rng.next() >> (round % 64);
            let mut buffer = vec![0xaa; round % 3];
            let prefix = buffer.len();
            let written = write_uleb128(&mut buffer, value);
            assert_eq!(written, uleb128_len(value));
            let mut pos = prefix;
            assert_eq!(read_uleb128(&buffer, &mut pos), Ok(value));
            assert_eq!(pos, buffer.len());

            let signed = (rng.next() as i64) >> (round % 64);
            let mut buffer = vec![0x55; round % 3];
            let prefix = buffer.len();
            let written = write_sleb128(&mut buffer, signed);
            assert_eq!(written, sleb128_len(signed));
            let mut pos = prefix;
            assert_eq!(read_sleb128(&buffer, &mut pos), Ok(signed));
            assert_eq!(pos, buffer.len());
        }
    }

    #[test]
    fn decoders_are_bounded() {
        // Truncated: continuation bit set on the last available byte.
        let mut pos = 0;
        assert_eq!(
            read_uleb128(&[0x80, 0x80], &mut pos),
            Err(EhError::Truncated { what: "ULEB128", offset: 0 })
        );
        assert_eq!(pos, 0, "pos is untouched on error");
        assert!(read_sleb128(&[], &mut pos).is_err());
        let mut past_end = 7;
        assert!(read_uleb128(&[0x01], &mut past_end).is_err());
        let mut huge = usize::MAX;
        assert!(read_uleb128(&[0x01], &mut huge).is_err());

        // Eleven bytes: longer than any 64-bit value needs.
        let too_long = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00];
        assert_eq!(read_uleb128(&too_long, &mut pos), Err(EhError::LebOverflow { offset: 0 }));
        assert_eq!(read_sleb128(&too_long, &mut pos), Err(EhError::LebOverflow { offset: 0 }));

        // Ten bytes whose last byte carries bits above bit 63.
        let mut overflow = vec![0xff; 9];
        overflow.push(0x02);
        assert_eq!(read_uleb128(&overflow, &mut pos), Err(EhError::LebOverflow { offset: 0 }));
        assert_eq!(read_sleb128(&overflow, &mut pos), Err(EhError::LebOverflow { offset: 0 }));
        // ...while 0x01 there is exactly u64::MAX.
        *overflow.last_mut().unwrap() = 0x01;
        assert_eq!(read_uleb128(&overflow, &mut pos), Ok(u64::MAX));
    }

    #[test]
    fn padded_uleb_decodes_to_the_same_value() {
        for (value, width) in [(0u64, 1usize), (0, 4), (127, 2), (128, 2), (300, 5), (1, 10)] {
            let mut out = Vec::new();
            write_uleb128_padded(&mut out, value, width).unwrap();
            assert_eq!(out.len(), width);
            let mut pos = 0;
            assert_eq!(read_uleb128(&out, &mut pos), Ok(value));
            assert_eq!(pos, width);
        }
        assert_eq!(
            {
                let mut out = Vec::new();
                write_uleb128_padded(&mut out, 127, 2).unwrap();
                out
            },
            [0xff, 0x00]
        );
        assert!(write_uleb128_padded(&mut Vec::new(), 128, 1).is_err());
        assert!(write_uleb128_padded(&mut Vec::new(), 1, 11).is_err());
    }

    #[test]
    fn encoding_constants_match_the_abi() {
        assert_eq!(DW_EH_PE_PCREL_SDATA4, 0x1b);
        assert_eq!(DW_EH_PE_INDIRECT_PCREL_SDATA4, 0x9b);
        assert_eq!(DW_EH_PE_DATAREL_SDATA4, 0x3b);
        assert_eq!(DW_EH_PE_UDATA4, 0x03);
        assert_eq!(encoded_pointer_size(0x1b), Ok(Some(4)));
        assert_eq!(encoded_pointer_size(0x9b), Ok(Some(4)));
        assert_eq!(encoded_pointer_size(DW_EH_PE_ABSPTR), Ok(Some(8)));
        assert_eq!(encoded_pointer_size(DW_EH_PE_ULEB128), Ok(None));
        assert!(encoded_pointer_size(DW_EH_PE_OMIT).is_err());
        assert!(encoded_pointer_size(0x05).is_err());
    }

    #[test]
    fn pcrel_sdata4_is_relative_to_the_field() {
        let bases = PeBases::default();
        let mut out = vec![0; 3];
        // Field lives at 0x1000 + 3; target is 0x40 bytes below it.
        let written =
            write_encoded_pointer(&mut out, 0x1b, 0x1003 - 0x40, 0x1003, &bases).unwrap();
        assert_eq!(written, 4);
        assert_eq!(&out[3..], (-0x40i32).to_le_bytes());
        let mut pos = 3;
        let decoded = read_encoded_pointer(&out, &mut pos, 0x1b, 0x1000, &bases).unwrap();
        assert_eq!(decoded, DecodedPointer { value: 0x1003 - 0x40, indirect: false });
        assert_eq!(pos, 7);

        // The PIC personality encoding produces the same bytes and reports the indirection.
        let mut indirect = vec![0; 3];
        write_encoded_pointer(&mut indirect, 0x9b, 0x1003 - 0x40, 0x1003, &bases).unwrap();
        assert_eq!(indirect, out);
        let mut pos = 3;
        let decoded = read_encoded_pointer(&indirect, &mut pos, 0x9b, 0x1000, &bases).unwrap();
        assert_eq!(decoded, DecodedPointer { value: 0x1003 - 0x40, indirect: true });
    }

    #[test]
    fn every_format_and_application_round_trips() {
        let bases = PeBases {
            text: Some(0x40_0000),
            data: Some(0x60_0000),
            func: Some(0x40_1230),
        };
        let formats = [
            DW_EH_PE_ABSPTR,
            DW_EH_PE_ULEB128,
            DW_EH_PE_UDATA2,
            DW_EH_PE_UDATA4,
            DW_EH_PE_UDATA8,
            DW_EH_PE_SLEB128,
            DW_EH_PE_SDATA2,
            DW_EH_PE_SDATA4,
            DW_EH_PE_SDATA8,
        ];
        let applications = [0, DW_EH_PE_PCREL, DW_EH_PE_TEXTREL, DW_EH_PE_DATAREL, DW_EH_PE_FUNCREL];
        let data_vma = 0x50_0000u64;
        for format in formats {
            for application in applications {
                for indirect in [0, DW_EH_PE_INDIRECT] {
                    let enc = format | application | indirect;
                    let prefix = 5usize;
                    let field_vma = data_vma + prefix as u64;
                    let base = match application {
                        0 => 0,
                        DW_EH_PE_PCREL => field_vma,
                        DW_EH_PE_TEXTREL => 0x40_0000,
                        DW_EH_PE_DATAREL => 0x60_0000,
                        _ => 0x40_1230,
                    };
                    // A small positive displacement is representable in every format.
                    let target = base + 0x123;
                    let mut out = vec![0xee; prefix];
                    write_encoded_pointer(&mut out, enc, target, field_vma, &bases).unwrap();
                    if let Some(size) = encoded_pointer_size(enc).unwrap() {
                        assert_eq!(out.len(), prefix + size, "enc {enc:#x}");
                    }
                    let mut pos = prefix;
                    let decoded =
                        read_encoded_pointer(&out, &mut pos, enc, data_vma, &bases).unwrap();
                    assert_eq!(decoded.value, target, "enc {enc:#x}");
                    assert_eq!(decoded.indirect, indirect != 0);
                    assert_eq!(pos, out.len());
                }
            }
        }
    }

    #[test]
    fn range_and_base_errors() {
        let bases = PeBases::default();
        let mut out = Vec::new();
        // Displacement of 2 GiB does not fit sdata4.
        assert!(write_encoded_pointer(&mut out, 0x1b, 0x1_0000_0000, 0x8000_0000, &bases).is_err());
        // Negative displacement does not fit an unsigned format.
        assert!(
            write_encoded_pointer(&mut out, DW_EH_PE_PCREL | DW_EH_PE_UDATA4, 0x10, 0x20, &bases)
                .is_err()
        );
        // datarel without a data base.
        assert!(write_encoded_pointer(&mut out, 0x3b, 0x10, 0x20, &bases).is_err());
        assert!(write_encoded_pointer(&mut out, DW_EH_PE_OMIT, 0, 0, &bases).is_err());
        assert!(out.is_empty(), "failed encodes write nothing");

        let mut pos = 0;
        assert!(read_encoded_pointer(&[1, 2, 3], &mut pos, 0x1b, 0, &bases).is_err());
        assert!(read_encoded_pointer(&[0; 8], &mut pos, 0x3b, 0, &bases).is_err());
        assert!(read_encoded_pointer(&[0; 8], &mut pos, DW_EH_PE_OMIT, 0, &bases).is_err());
        assert!(read_encoded_pointer(&[0; 8], &mut pos, 0x06, 0, &bases).is_err());
        assert_eq!(pos, 0);
    }

    #[test]
    fn stored_zero_is_null_and_aligned_pads_to_pointer_size() {
        let bases = PeBases::default();
        let mut pos = 0;
        let null = read_encoded_pointer(&[0; 4], &mut pos, 0x1b, 0x7000, &bases).unwrap();
        assert_eq!(null.value, 0);

        let mut out = vec![0x11; 3];
        let written = write_encoded_pointer(
            &mut out,
            DW_EH_PE_ALIGNED,
            0xdead_beef_0000_1234,
            0x1003,
            &bases,
        )
        .unwrap();
        assert_eq!(written, 5 + 8);
        let mut pos = 3;
        let decoded =
            read_encoded_pointer(&out, &mut pos, DW_EH_PE_ALIGNED, 0x1000, &bases).unwrap();
        assert_eq!(decoded.value, 0xdead_beef_0000_1234);
        assert_eq!(pos, 16);
    }
}
