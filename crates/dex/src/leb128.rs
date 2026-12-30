//! DWARF-style LEB128 decoders used by the DEX format.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::reader::ByteReader;

/// Decodes an unsigned 32-bit LEB128 value (`uleb128`, at most 5 bytes).
///
/// Rejects encodings longer than 5 bytes or with overflow bits set in the 5th byte (`> 0x0f`).
pub fn read_uleb128(r: &mut ByteReader<'_>) -> DexResult<u32> {
    let start = r.pos();
    let mut result: u32 = 0;
    for i in 0..5 {
        let byte = r.read_u8()?;
        if i == 4 {
            if byte & 0x80 != 0 {
                return Err(DexError::at(
                    DexErrorKind::InvalidLeb128,
                    start,
                    "uleb128 exceeds 5 bytes",
                ));
            }
            if byte > 0x0f {
                return Err(DexError::at(
                    DexErrorKind::InvalidLeb128,
                    start,
                    format!("uleb128 overflows u32 (5th byte {byte:#04x})"),
                ));
            }
            result |= u32::from(byte) << 28;
            return Ok(result);
        }
        result |= u32::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            return Ok(result);
        }
    }
    Err(DexError::at(
        DexErrorKind::InvalidLeb128,
        start,
        "uleb128 exceeds 5 bytes",
    ))
}

/// Decodes a `uleb128p1` value, mapping encoded `0` to `None` and `v` to `Some(v - 1)`.
pub fn read_uleb128p1(r: &mut ByteReader<'_>) -> DexResult<Option<u32>> {
    let raw = read_uleb128(r)?;
    Ok(raw.checked_sub(1))
}

/// Decodes a signed 32-bit LEB128 value (`sleb128`, at most 5 bytes).
///
/// Sign-extends from bit 6 of the final byte for 1..=4 byte encodings, and rejects
/// encodings longer than 5 bytes or with inconsistent sign-extension bits in the 5th byte.
pub fn read_sleb128(r: &mut ByteReader<'_>) -> DexResult<i32> {
    let start = r.pos();
    let mut result: u32 = 0;
    for i in 0..5 {
        let byte = r.read_u8()?;
        if i == 4 {
            if byte & 0x80 != 0 {
                return Err(DexError::at(
                    DexErrorKind::InvalidLeb128,
                    start,
                    "sleb128 exceeds 5 bytes",
                ));
            }
            // Bits 3..=6 must all equal the sign bit (bit 3) for a valid i32.
            let sign_bits = byte & 0x78;
            if sign_bits != 0x00 && sign_bits != 0x78 {
                return Err(DexError::at(
                    DexErrorKind::InvalidLeb128,
                    start,
                    format!("sleb128 overflows i32 (5th byte {byte:#04x})"),
                ));
            }
            result |= u32::from(byte & 0x0f) << 28;
            return Ok(result as i32);
        }
        result |= u32::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            let shift = (i + 1) * 7;
            if byte & 0x40 != 0 {
                result |= !0u32 << shift;
            }
            return Ok(result as i32);
        }
    }
    Err(DexError::at(
        DexErrorKind::InvalidLeb128,
        start,
        "sleb128 exceeds 5 bytes",
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::reader::Endian;

    #[test]
    fn uleb128_valid_boundaries() {
        let cases: &[(&[u8], u32)] = &[
            (&[0x00], 0),
            (&[0x01], 1),
            (&[0x7f], 127),
            (&[0x80, 0x01], 128),
            (&[0x80, 0x7f], 16_256),
            (&[0xff, 0xff, 0xff, 0xff, 0x0f], u32::MAX),
            (&[0x80, 0x80, 0x80, 0x80, 0x08], 0x8000_0000),
        ];
        for (bytes, expected) in cases {
            let mut r = ByteReader::new(bytes, Endian::Little);
            assert_eq!(read_uleb128(&mut r).unwrap(), *expected);
            assert_eq!(r.remaining(), 0);
        }
    }

    #[test]
    fn uleb128_rejects_overflow_and_truncation() {
        let bad: &[&[u8]] = &[
            &[],
            &[0x80],
            &[0x80, 0x80, 0x80, 0x80, 0x10],
            &[0x80, 0x80, 0x80, 0x80, 0x7f],
            &[0x80, 0x80, 0x80, 0x80, 0x80, 0x00],
        ];
        for bytes in bad {
            let mut r = ByteReader::new(bytes, Endian::Little);
            assert!(
                read_uleb128(&mut r).is_err(),
                "expected error for {bytes:?}"
            );
        }
    }

    #[test]
    fn uleb128p1_values() {
        let mut r = ByteReader::new(
            &[0x00, 0x01, 0x7f, 0xff, 0xff, 0xff, 0xff, 0x0f],
            Endian::Little,
        );
        assert_eq!(read_uleb128p1(&mut r).unwrap(), None);
        assert_eq!(read_uleb128p1(&mut r).unwrap(), Some(0));
        assert_eq!(read_uleb128p1(&mut r).unwrap(), Some(126));
        assert_eq!(read_uleb128p1(&mut r).unwrap(), Some(u32::MAX - 1));
    }

    #[test]
    fn sleb128_valid_boundaries() {
        let cases: &[(&[u8], i32)] = &[
            (&[0x00], 0),
            (&[0x01], 1),
            (&[0x7f], -1),
            (&[0x3f], 63),
            (&[0x40], -64),
            (&[0x80, 0x01], 128),
            (&[0x80, 0x7f], -128),
            (&[0xff, 0x00], 127),
            (&[0xff, 0xff, 0xff, 0xff, 0x07], i32::MAX),
            (&[0x80, 0x80, 0x80, 0x80, 0x78], i32::MIN),
            (&[0xff, 0xff, 0xff, 0xff, 0x7f], -1),
        ];
        for (bytes, expected) in cases {
            let mut r = ByteReader::new(bytes, Endian::Little);
            assert_eq!(read_sleb128(&mut r).unwrap(), *expected);
            assert_eq!(r.remaining(), 0);
        }
    }

    #[test]
    fn sleb128_rejects_overflow_and_truncation() {
        let bad: &[&[u8]] = &[
            &[],
            &[0x80],
            &[0x80, 0x80, 0x80, 0x80, 0x08],
            &[0x80, 0x80, 0x80, 0x80, 0x77],
            &[0x80, 0x80, 0x80, 0x80, 0x40],
            &[0x80, 0x80, 0x80, 0x80, 0x80, 0x00],
        ];
        for bytes in bad {
            let mut r = ByteReader::new(bytes, Endian::Little);
            assert!(
                read_sleb128(&mut r).is_err(),
                "expected error for {bytes:?}"
            );
        }
    }
}
