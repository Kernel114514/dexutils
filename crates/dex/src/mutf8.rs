//! Modified UTF-8 (MUTF-8) string decoding with lossless UTF-16 code-unit storage.

use std::fmt;

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::leb128::read_uleb128;
use crate::reader::ByteReader;

/// Lossless representation of a DEX Modified UTF-8 string as UTF-16 code units.
///
/// Storing raw UTF-16 code units preserves lone surrogates that appear in real-world
/// and obfuscated DEX files for lossless escaping.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mutf8String {
    units: Vec<u16>,
}

impl Mutf8String {
    /// Decodes a Modified UTF-8 byte slice (without trailing NUL terminator).
    ///
    /// Supports 1-byte ASCII (`0x01..=0x7F`), 2-byte `0xC0 0x80` (`U+0000`),
    /// standard 2-byte sequences, and 3-byte sequences including individual UTF-16
    /// surrogates (`U+D800..=U+DFFF`).
    pub fn decode(bytes: &[u8]) -> DexResult<Self> {
        let mut units = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            let b0 = bytes[i];
            if b0 == 0 {
                return Err(DexError::at(
                    DexErrorKind::InvalidMutf8,
                    i,
                    "unexpected embedded NUL byte in MUTF-8",
                ));
            } else if b0 < 0x80 {
                units.push(u16::from(b0));
                i += 1;
            } else if (b0 & 0xE0) == 0xC0 {
                let b1 = *bytes.get(i + 1).ok_or_else(|| {
                    DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        "truncated 2-byte MUTF-8 sequence",
                    )
                })?;
                if (b1 & 0xC0) != 0x80 {
                    return Err(DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        "invalid continuation byte in 2-byte MUTF-8 sequence",
                    ));
                }
                let code = (u16::from(b0 & 0x1F) << 6) | u16::from(b1 & 0x3F);
                if code != 0 && code < 0x80 {
                    return Err(DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        format!("overlong 2-byte MUTF-8 sequence for {code:#06x}"),
                    ));
                }
                units.push(code);
                i += 2;
            } else if (b0 & 0xF0) == 0xE0 {
                let b1 = *bytes.get(i + 1).ok_or_else(|| {
                    DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        "truncated 3-byte MUTF-8 sequence",
                    )
                })?;
                let b2 = *bytes.get(i + 2).ok_or_else(|| {
                    DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        "truncated 3-byte MUTF-8 sequence",
                    )
                })?;
                if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
                    return Err(DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        "invalid continuation byte in 3-byte MUTF-8 sequence",
                    ));
                }
                let code = (u16::from(b0 & 0x0F) << 12)
                    | (u16::from(b1 & 0x3F) << 6)
                    | u16::from(b2 & 0x3F);
                if code < 0x0800 {
                    return Err(DexError::at(
                        DexErrorKind::InvalidMutf8,
                        i,
                        format!("overlong 3-byte MUTF-8 sequence for {code:#06x}"),
                    ));
                }
                units.push(code);
                i += 3;
            } else {
                return Err(DexError::at(
                    DexErrorKind::InvalidMutf8,
                    i,
                    format!("invalid MUTF-8 lead byte {b0:#04x}"),
                ));
            }
        }
        Ok(Self { units })
    }

    /// Constructs a string directly from raw UTF-16 code units.
    pub fn from_utf16(units: Vec<u16>) -> Self {
        Self { units }
    }

    /// Constructs a string by encoding a Rust `&str` into UTF-16 code units.
    pub fn from_str_lossy(s: &str) -> Self {
        Self {
            units: s.encode_utf16().collect(),
        }
    }

    /// Returns the underlying UTF-16 code units.
    pub fn utf16_units(&self) -> &[u16] {
        &self.units
    }

    /// Returns the number of UTF-16 code units.
    pub fn len_utf16(&self) -> usize {
        self.units.len()
    }

    /// Returns `true` if the string contains zero UTF-16 code units.
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// Converts the string to UTF-8, replacing unpaired surrogates with U+FFFD.
    pub fn to_string_lossy(&self) -> String {
        String::from_utf16_lossy(&self.units)
    }

    /// Converts the string to UTF-8 if it contains no unpaired surrogates.
    pub fn as_utf8(&self) -> Option<String> {
        String::from_utf16(&self.units).ok()
    }
}

impl fmt::Display for Mutf8String {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_lossy())
    }
}

/// Reads a `string_data_item` at `offset` from `r`.
///
/// Returns the decoded [`Mutf8String`] and an optional warning message if the declared
/// `utf16_size` does not match the decoded UTF-16 code-unit length (seen in obfuscated DEX files).
pub fn read_string_data_item(
    r: &mut ByteReader<'_>,
    offset: usize,
) -> DexResult<(Mutf8String, Option<String>)> {
    r.set_pos(offset)?;
    let utf16_size = read_uleb128(r)?;
    let data_start = r.pos();
    let tail = &r.bytes()[data_start..];
    let nul_pos = tail.iter().position(|&b| b == 0).ok_or_else(|| {
        DexError::at(
            DexErrorKind::UnexpectedEof,
            data_start,
            "unterminated string_data_item (missing NUL byte)",
        )
    })?;
    let raw = r.read_bytes(nul_pos)?;
    // Consume the trailing NUL terminator.
    let _ = r.read_u8()?;

    let decoded = Mutf8String::decode(raw).map_err(|err| DexError {
        kind: err.kind,
        offset: err.offset.and_then(|rel| data_start.checked_add(rel)),
        message: err.message,
    })?;

    let warning = if decoded.len_utf16() as u64 != u64::from(utf16_size) {
        Some(format!(
            "string_data_item at offset {offset:#x}: declared utf16_size {utf16_size} != decoded length {}",
            decoded.len_utf16()
        ))
    } else {
        None
    };

    Ok((decoded, warning))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::reader::Endian;

    #[test]
    fn decode_ascii_null_and_bmp() {
        // "A\0é中"
        let bytes = [b'A', 0xC0, 0x80, 0xC3, 0xA9, 0xE4, 0xB8, 0xAD];
        let s = Mutf8String::decode(&bytes).unwrap();
        assert_eq!(s.len_utf16(), 4);
        assert_eq!(s.as_utf8().as_deref(), Some("A\0é中"));
        assert_eq!(s.to_string(), "A\0é中");
    }

    #[test]
    fn decode_surrogate_pair_and_lone_surrogate() {
        // U+1F600 (😀) encoded as MUTF-8 surrogate pair: D83D DE00
        let pair = [0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80];
        let s = Mutf8String::decode(&pair).unwrap();
        assert_eq!(s.utf16_units(), &[0xD83D, 0xDE00]);
        assert_eq!(s.as_utf8().as_deref(), Some("😀"));

        // Lone high surrogate U+D800
        let lone = [0xED, 0xA0, 0x80];
        let s_lone = Mutf8String::decode(&lone).unwrap();
        assert_eq!(s_lone.utf16_units(), &[0xD800]);
        assert_eq!(s_lone.as_utf8(), None);
        assert_eq!(s_lone.to_string_lossy(), "\u{FFFD}");
    }

    #[test]
    fn reject_invalid_sequences() {
        let bad: &[&[u8]] = &[
            &[0x00],                   // embedded NUL
            &[0x80],                   // bare continuation
            &[0xC0, 0x81],             // overlong 2-byte
            &[0xC2],                   // truncated 2-byte
            &[0xE0, 0x80, 0x80],       // overlong 3-byte
            &[0xE0, 0xA0],             // truncated 3-byte
            &[0xF0, 0x9F, 0x98, 0x80], // 4-byte UTF-8 disallowed in MUTF-8
        ];
        for bytes in bad {
            assert!(
                Mutf8String::decode(bytes).is_err(),
                "expected error for {bytes:?}"
            );
        }
    }

    #[test]
    fn read_string_data_item_warning_on_mismatch() {
        // utf16_size = 5, actual string = "hi" (length 2)
        let buf = [0x00, 0x05, b'h', b'i', 0x00];
        let mut r = ByteReader::new(&buf, Endian::Little);
        let (s, warn) = read_string_data_item(&mut r, 1).unwrap();
        assert_eq!(s.as_utf8().as_deref(), Some("hi"));
        assert!(warn.is_some());
    }

    #[test]
    fn read_string_data_item_ok() {
        let buf = [0x02, b'o', b'k', 0x00];
        let mut r = ByteReader::new(&buf, Endian::Little);
        let (s, warn) = read_string_data_item(&mut r, 0).unwrap();
        assert_eq!(s.as_utf8().as_deref(), Some("ok"));
        assert_eq!(warn, None);
    }

    #[test]
    fn read_string_data_item_unterminated() {
        let buf = [0x02, b'o', b'k'];
        let mut r = ByteReader::new(&buf, Endian::Little);
        assert_eq!(
            read_string_data_item(&mut r, 0).unwrap_err().kind,
            DexErrorKind::UnexpectedEof
        );
    }
}
