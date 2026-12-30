//! Bounds-checked, endian-aware byte slice reader.

use crate::error::{DexError, DexErrorKind, DexResult};

/// Byte ordering used when decoding multi-byte integers from a DEX file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    /// Little-endian byte order (`ENDIAN_CONSTANT`).
    Little,
    /// Big-endian byte order (`REVERSE_ENDIAN_CONSTANT`).
    Big,
}

/// Cursor over a borrowed byte slice with checked arithmetic and endianness support.
#[derive(Debug, Clone)]
pub struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    endian: Endian,
}

impl<'a> ByteReader<'a> {
    /// Creates a new reader positioned at offset `0`.
    pub fn new(bytes: &'a [u8], endian: Endian) -> Self {
        Self {
            bytes,
            pos: 0,
            endian,
        }
    }

    /// Creates a new reader positioned at `pos`, failing if `pos > bytes.len()`.
    pub fn with_pos(bytes: &'a [u8], pos: usize, endian: Endian) -> DexResult<Self> {
        if pos > bytes.len() {
            return Err(DexError::at(
                DexErrorKind::InvalidOffset,
                pos,
                format!("offset {pos:#x} exceeds buffer length {:#x}", bytes.len()),
            ));
        }
        Ok(Self { bytes, pos, endian })
    }

    /// Returns the underlying byte slice.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the configured byte order.
    pub fn endian(&self) -> Endian {
        self.endian
    }

    /// Returns the current cursor position in bytes.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Returns the total length of the underlying slice.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` if the underlying slice has length `0`.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Returns the number of unread bytes remaining from `pos` to the end.
    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// Moves the cursor to `pos`, failing if `pos > len()`.
    pub fn set_pos(&mut self, pos: usize) -> DexResult<()> {
        if pos > self.bytes.len() {
            return Err(DexError::at(
                DexErrorKind::InvalidOffset,
                pos,
                format!(
                    "offset {pos:#x} exceeds buffer length {:#x}",
                    self.bytes.len()
                ),
            ));
        }
        self.pos = pos;
        Ok(())
    }

    /// Advances the cursor forward until `pos` is a multiple of `align`.
    ///
    /// `align` must be non-zero and a power of two.
    pub fn align_to(&mut self, align: usize) -> DexResult<()> {
        if align == 0 || !align.is_power_of_two() {
            return Err(DexError::at(
                DexErrorKind::InvalidAlignment,
                self.pos,
                format!("invalid alignment {align}"),
            ));
        }
        let rem = self.pos & (align - 1);
        if rem != 0 {
            let pad = align - rem;
            let next = self.pos.checked_add(pad).ok_or_else(|| {
                DexError::at(DexErrorKind::Overflow, self.pos, "alignment overflow")
            })?;
            if next > self.bytes.len() {
                return Err(DexError::at(
                    DexErrorKind::UnexpectedEof,
                    self.pos,
                    format!(
                        "cannot align to {align} bytes: need {next:#x}, have {:#x}",
                        self.bytes.len()
                    ),
                ));
            }
            self.pos = next;
        }
        Ok(())
    }

    /// Reads a single `u8` and advances the cursor by 1 byte.
    pub fn read_u8(&mut self) -> DexResult<u8> {
        let slice = self.read_bytes(1)?;
        Ok(slice[0])
    }

    /// Reads a `u16` using the configured endianness and advances by 2 bytes.
    pub fn read_u16(&mut self) -> DexResult<u16> {
        let slice = self.read_bytes(2)?;
        let arr: [u8; 2] = [slice[0], slice[1]];
        Ok(match self.endian {
            Endian::Little => u16::from_le_bytes(arr),
            Endian::Big => u16::from_be_bytes(arr),
        })
    }

    /// Reads an `i16` using the configured endianness and advances by 2 bytes.
    pub fn read_i16(&mut self) -> DexResult<i16> {
        Ok(self.read_u16()? as i16)
    }

    /// Reads a `u32` using the configured endianness and advances by 4 bytes.
    pub fn read_u32(&mut self) -> DexResult<u32> {
        let slice = self.read_bytes(4)?;
        let arr: [u8; 4] = [slice[0], slice[1], slice[2], slice[3]];
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes(arr),
            Endian::Big => u32::from_be_bytes(arr),
        })
    }

    /// Reads an `i32` using the configured endianness and advances by 4 bytes.
    pub fn read_i32(&mut self) -> DexResult<i32> {
        Ok(self.read_u32()? as i32)
    }

    /// Reads a `u64` using the configured endianness and advances by 8 bytes.
    pub fn read_u64(&mut self) -> DexResult<u64> {
        let slice = self.read_bytes(8)?;
        let arr: [u8; 8] = [
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ];
        Ok(match self.endian {
            Endian::Little => u64::from_le_bytes(arr),
            Endian::Big => u64::from_be_bytes(arr),
        })
    }

    /// Reads `len` bytes from the current position and advances the cursor.
    pub fn read_bytes(&mut self, len: usize) -> DexResult<&'a [u8]> {
        let slice = self.read_slice_at(self.pos, len)?;
        self.pos = self.pos.checked_add(len).ok_or_else(|| {
            DexError::at(DexErrorKind::Overflow, self.pos, "cursor position overflow")
        })?;
        Ok(slice)
    }

    /// Returns a slice of `len` bytes starting at `offset` without moving the cursor.
    pub fn read_slice_at(&self, offset: usize, len: usize) -> DexResult<&'a [u8]> {
        let end = offset.checked_add(len).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                offset,
                format!("offset {offset:#x} + length {len:#x} overflows"),
            )
        })?;
        self.bytes.get(offset..end).ok_or_else(|| {
            DexError::at(
                DexErrorKind::UnexpectedEof,
                offset,
                format!(
                    "need {len} bytes at {offset:#x} (end {end:#x}), buffer length is {:#x}",
                    self.bytes.len()
                ),
            )
        })
    }

    /// Reads a `u16` at `offset` without moving the cursor.
    pub fn read_u16_at(&self, offset: usize) -> DexResult<u16> {
        let slice = self.read_slice_at(offset, 2)?;
        let arr: [u8; 2] = [slice[0], slice[1]];
        Ok(match self.endian {
            Endian::Little => u16::from_le_bytes(arr),
            Endian::Big => u16::from_be_bytes(arr),
        })
    }

    /// Reads a `u32` at `offset` without moving the cursor.
    pub fn read_u32_at(&self, offset: usize) -> DexResult<u32> {
        let slice = self.read_slice_at(offset, 4)?;
        let arr: [u8; 4] = [slice[0], slice[1], slice[2], slice[3]];
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes(arr),
            Endian::Big => u32::from_be_bytes(arr),
        })
    }

    /// Returns a new reader over the same underlying slice positioned at `offset`.
    pub fn sub_reader(&self, offset: usize) -> DexResult<ByteReader<'a>> {
        ByteReader::with_pos(self.bytes, offset, self.endian)
    }

    /// Returns a new reader scoped to `bytes[offset..offset + len]` starting at position `0`.
    pub fn sub_reader_range(&self, offset: usize, len: usize) -> DexResult<ByteReader<'a>> {
        let slice = self.read_slice_at(offset, len)?;
        Ok(ByteReader::new(slice, self.endian))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn read_integers_little_and_big_endian() {
        let data = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];

        let mut le = ByteReader::new(&data, Endian::Little);
        assert_eq!(le.len(), 8);
        assert!(!le.is_empty());
        assert_eq!(le.remaining(), 8);
        assert_eq!(le.read_u8().unwrap(), 0x01);
        assert_eq!(le.read_u16().unwrap(), 0x0302);
        assert_eq!(le.read_i16().unwrap(), 0x0504);
        assert_eq!(le.remaining(), 3);
        assert_eq!(le.read_u32_at(0).unwrap(), 0x0403_0201);
        assert_eq!(le.read_u16_at(6).unwrap(), 0x0807);
        le.set_pos(0).unwrap();
        assert_eq!(le.read_u64().unwrap(), 0x0807_0605_0403_0201);
        assert_eq!(le.remaining(), 0);

        let mut be = ByteReader::new(&data, Endian::Big);
        assert_eq!(be.read_u32().unwrap(), 0x0102_0304);
        assert_eq!(be.read_i32().unwrap(), 0x0506_0708);
        assert_eq!(be.read_u32_at(4).unwrap(), 0x0506_0708);
    }

    #[test]
    fn alignment_and_sub_readers() {
        let data = [0u8; 10];
        let mut r = ByteReader::with_pos(&data, 1, Endian::Little).unwrap();
        r.align_to(4).unwrap();
        assert_eq!(r.pos(), 4);
        r.align_to(4).unwrap();
        assert_eq!(r.pos(), 4);
        assert_eq!(
            r.align_to(0).unwrap_err().kind,
            DexErrorKind::InvalidAlignment
        );
        assert_eq!(
            r.align_to(3).unwrap_err().kind,
            DexErrorKind::InvalidAlignment
        );

        let sub = r.sub_reader(6).unwrap();
        assert_eq!(sub.pos(), 6);
        assert_eq!(sub.len(), 10);

        let ranged = r.sub_reader_range(2, 5).unwrap();
        assert_eq!(ranged.pos(), 0);
        assert_eq!(ranged.len(), 5);

        assert_eq!(
            r.sub_reader_range(8, 5).unwrap_err().kind,
            DexErrorKind::UnexpectedEof
        );
        assert_eq!(
            r.read_slice_at(usize::MAX, 2).unwrap_err().kind,
            DexErrorKind::Overflow
        );
        assert_eq!(
            ByteReader::with_pos(&data, 11, Endian::Little)
                .unwrap_err()
                .kind,
            DexErrorKind::InvalidOffset
        );
    }

    #[test]
    fn align_past_end_errors() {
        let data = [0u8; 5];
        let mut r = ByteReader::with_pos(&data, 5, Endian::Little).unwrap();
        assert_eq!(r.align_to(4).unwrap_err().kind, DexErrorKind::UnexpectedEof);
    }
}
