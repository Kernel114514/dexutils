//! DEX header parser supporting versions `035`–`041` (including `v041` containers)
//! and both little-endian and big-endian byte orders.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::reader::{ByteReader, Endian};
use crate::version::DexVersion;

/// Standard little-endian tag value stored at header offset `0x28`.
pub const ENDIAN_CONSTANT: u32 = 0x1234_5678;

/// Byte-swapped endian tag value indicating big-endian byte order when read as little-endian.
pub const REVERSE_ENDIAN_CONSTANT: u32 = 0x7856_3412;

/// Sentinel value indicating "no index" in DEX structures.
pub const NO_INDEX: u32 = 0xFFFF_FFFF;

/// Header size for DEX versions `035` through `040`.
pub const HEADER_SIZE_V35: u32 = 0x70;

/// Header size for DEX container version `041`.
pub const HEADER_SIZE_V41: u32 = 0x78;

/// Parsed DEX `header_item` (covering both `0x70`-byte and `v041` `0x78`-byte headers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexHeader {
    /// 8-byte file magic (`dex\nXXX\0`).
    pub magic: [u8; 8],
    /// Parsed DEX format version.
    pub version: DexVersion,
    /// Detected byte order for multi-byte fields.
    pub endian: Endian,
    /// Adler-32 checksum over `[header_offset + 0x0C .. header_offset + file_size)`.
    pub checksum: u32,
    /// SHA-1 signature over `[header_offset + 0x20 .. header_offset + file_size)`.
    pub signature: [u8; 20],
    /// Size of this logical DEX entry in bytes.
    pub file_size: u32,
    /// Size of this header in bytes (`0x70` for `< 041`, `0x78` for `041`).
    pub header_size: u32,
    /// Endian tag value read using the detected byte order.
    pub endian_tag: u32,
    /// Size of the link section in bytes, or `0` if statically linked.
    pub link_size: u32,
    /// Offset of the link section, or `0` if `link_size == 0`.
    pub link_off: u32,
    /// Offset of the `map_list` section.
    pub map_off: u32,
    /// Number of entries in `string_ids`.
    pub string_ids_size: u32,
    /// Offset of `string_ids`.
    pub string_ids_off: u32,
    /// Number of entries in `type_ids`.
    pub type_ids_size: u32,
    /// Offset of `type_ids`.
    pub type_ids_off: u32,
    /// Number of entries in `proto_ids`.
    pub proto_ids_size: u32,
    /// Offset of `proto_ids`.
    pub proto_ids_off: u32,
    /// Number of entries in `field_ids`.
    pub field_ids_size: u32,
    /// Offset of `field_ids`.
    pub field_ids_off: u32,
    /// Number of entries in `method_ids`.
    pub method_ids_size: u32,
    /// Offset of `method_ids`.
    pub method_ids_off: u32,
    /// Number of entries in `class_defs`.
    pub class_defs_size: u32,
    /// Offset of `class_defs`.
    pub class_defs_off: u32,
    /// Size of the data section in bytes (`0` permitted in `v041` when `data_off == 0`).
    pub data_size: u32,
    /// Offset of the data section (`0` permitted in `v041` when `data_size == 0`).
    pub data_off: u32,
    /// Total byte size of the container (`file_size` for `< 041`).
    pub container_size: u32,
    /// Offset of this header from physical container start (`0` for `< 041`).
    pub header_offset: u32,
}

impl DexHeader {
    /// Parses and validates a DEX header starting at `offset` within `container`.
    pub fn parse(container: &[u8], offset: usize) -> DexResult<Self> {
        let rem = container.len().checked_sub(offset).ok_or_else(|| {
            DexError::at(
                DexErrorKind::InvalidOffset,
                offset,
                format!(
                    "header offset {offset:#x} exceeds container length {:#x}",
                    container.len()
                ),
            )
        })?;
        if rem < 8 {
            return Err(DexError::at(
                DexErrorKind::UnexpectedEof,
                offset,
                "fewer than 8 bytes remaining for DEX magic",
            ));
        }

        let mut magic = [0u8; 8];
        magic.copy_from_slice(&container[offset..offset + 8]);
        let version = DexVersion::from_magic(magic).map_err(|err| DexError {
            kind: err.kind,
            offset: err.offset.and_then(|rel| offset.checked_add(rel)),
            message: err.message,
        })?;

        let expected_header_size = version.expected_header_size();
        if rem < expected_header_size as usize {
            return Err(DexError::at(
                DexErrorKind::UnexpectedEof,
                offset,
                format!(
                    "DEX {version} header requires {expected_header_size:#x} bytes, only {rem:#x} available"
                ),
            ));
        }

        // Detect endianness from raw endian_tag bytes at header offset 0x28.
        let tag_off = offset.checked_add(0x28).ok_or_else(|| {
            DexError::at(DexErrorKind::Overflow, offset, "endian_tag offset overflow")
        })?;
        let raw_tag = u32::from_le_bytes([
            container[tag_off],
            container[tag_off + 1],
            container[tag_off + 2],
            container[tag_off + 3],
        ]);
        let endian = match raw_tag {
            ENDIAN_CONSTANT => Endian::Little,
            REVERSE_ENDIAN_CONSTANT => Endian::Big,
            other => {
                return Err(DexError::at(
                    DexErrorKind::InvalidEndian,
                    tag_off,
                    format!("invalid endian_tag {other:#010x}"),
                ));
            }
        };

        let mut r = ByteReader::with_pos(container, offset + 8, endian)?;
        let checksum = r.read_u32()?;
        let sig_slice = r.read_bytes(20)?;
        let mut signature = [0u8; 20];
        signature.copy_from_slice(sig_slice);

        let file_size = r.read_u32()?;
        let header_size = r.read_u32()?;
        let endian_tag = r.read_u32()?;
        let link_size = r.read_u32()?;
        let link_off = r.read_u32()?;
        let map_off = r.read_u32()?;
        let string_ids_size = r.read_u32()?;
        let string_ids_off = r.read_u32()?;
        let type_ids_size = r.read_u32()?;
        let type_ids_off = r.read_u32()?;
        let proto_ids_size = r.read_u32()?;
        let proto_ids_off = r.read_u32()?;
        let field_ids_size = r.read_u32()?;
        let field_ids_off = r.read_u32()?;
        let method_ids_size = r.read_u32()?;
        let method_ids_off = r.read_u32()?;
        let class_defs_size = r.read_u32()?;
        let class_defs_off = r.read_u32()?;
        let data_size = r.read_u32()?;
        let data_off = r.read_u32()?;

        if header_size != expected_header_size {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                offset + 0x24,
                format!(
                    "expected header_size {expected_header_size:#x} for DEX {version}, got {header_size:#x}"
                ),
            ));
        }

        if file_size < header_size {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                offset + 0x20,
                format!("file_size {file_size:#x} is smaller than header_size {header_size:#x}"),
            ));
        }

        if (file_size as usize) > rem {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                offset + 0x20,
                format!("file_size {file_size:#x} exceeds remaining buffer length {rem:#x}"),
            ));
        }

        let (container_size, header_offset) = if version.is_container() {
            let cs = r.read_u32()?;
            let ho = r.read_u32()?;

            let expected_ho = u32::try_from(offset).map_err(|_| {
                DexError::at(
                    DexErrorKind::Overflow,
                    offset + 0x74,
                    "header_offset does not fit in u32",
                )
            })?;
            if ho != expected_ho {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x74,
                    format!(
                        "v041 header_offset {ho:#x} does not match physical offset {expected_ho:#x}"
                    ),
                ));
            }
            if cs <= ho {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x70,
                    format!("v041 container_size {cs:#x} must exceed header_offset {ho:#x}"),
                ));
            }
            if (cs as usize) > container.len() {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x70,
                    format!(
                        "v041 container_size {cs:#x} exceeds buffer length {:#x}",
                        container.len()
                    ),
                ));
            }
            let max_file_size = cs - ho;
            if file_size > max_file_size {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x20,
                    format!(
                        "v041 file_size {file_size:#x} exceeds remaining container size {max_file_size:#x}"
                    ),
                ));
            }
            (cs, ho)
        } else {
            (file_size, 0)
        };

        // Logical section/offset bounds: [0, container_size) for v041, [0, file_size) for < 041.
        let range_end = if version.is_container() {
            container_size as usize
        } else {
            file_size as usize
        };

        // Validate data section: allow (0, 0) (standard in v041), reject non-zero off with size 0.
        if data_size == 0 {
            if data_off != 0 {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x6C,
                    format!("data_off is {data_off:#x} while data_size is 0"),
                ));
            }
        } else {
            let end = (data_off as usize)
                .checked_add(data_size as usize)
                .ok_or_else(|| {
                    DexError::at(
                        DexErrorKind::Overflow,
                        offset + 0x68,
                        "data section overflow",
                    )
                })?;
            if end > range_end {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x68,
                    format!(
                        "data section [{data_off:#x}..{end:#x}) exceeds logical bound {range_end:#x}"
                    ),
                ));
            }
        }

        // Validate link section if present.
        if link_size == 0 {
            if link_off != 0 {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x30,
                    format!("link_off is {link_off:#x} while link_size is 0"),
                ));
            }
        } else {
            let end = (link_off as usize)
                .checked_add(link_size as usize)
                .ok_or_else(|| {
                    DexError::at(
                        DexErrorKind::Overflow,
                        offset + 0x2C,
                        "link section overflow",
                    )
                })?;
            if end > range_end {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x2C,
                    format!(
                        "link section [{link_off:#x}..{end:#x}) exceeds logical bound {range_end:#x}"
                    ),
                ));
            }
        }

        // Validate map_off.
        if map_off == 0 {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                offset + 0x34,
                "map_off must be non-zero",
            ));
        }
        if map_off % 4 != 0 {
            return Err(DexError::at(
                DexErrorKind::InvalidAlignment,
                offset + 0x34,
                format!("map_off {map_off:#x} is not 4-byte aligned"),
            ));
        }
        let map_min_end = (map_off as usize).checked_add(4).ok_or_else(|| {
            DexError::at(DexErrorKind::Overflow, offset + 0x34, "map_off overflow")
        })?;
        if map_min_end > range_end {
            return Err(DexError::at(
                DexErrorKind::InvalidOffset,
                offset + 0x34,
                format!("map_off {map_off:#x} exceeds logical bound {range_end:#x}"),
            ));
        }

        // Validate all ID tables.
        validate_table(
            "string_ids",
            offset + 0x38,
            string_ids_size,
            string_ids_off,
            4,
            range_end,
        )?;
        validate_table(
            "type_ids",
            offset + 0x40,
            type_ids_size,
            type_ids_off,
            4,
            range_end,
        )?;
        validate_table(
            "proto_ids",
            offset + 0x48,
            proto_ids_size,
            proto_ids_off,
            12,
            range_end,
        )?;
        validate_table(
            "field_ids",
            offset + 0x50,
            field_ids_size,
            field_ids_off,
            8,
            range_end,
        )?;
        validate_table(
            "method_ids",
            offset + 0x58,
            method_ids_size,
            method_ids_off,
            8,
            range_end,
        )?;
        validate_table(
            "class_defs",
            offset + 0x60,
            class_defs_size,
            class_defs_off,
            32,
            range_end,
        )?;

        Ok(Self {
            magic,
            version,
            endian,
            checksum,
            signature,
            file_size,
            header_size,
            endian_tag,
            link_size,
            link_off,
            map_off,
            string_ids_size,
            string_ids_off,
            type_ids_size,
            type_ids_off,
            proto_ids_size,
            proto_ids_off,
            field_ids_size,
            field_ids_off,
            method_ids_size,
            method_ids_off,
            class_defs_size,
            class_defs_off,
            data_size,
            data_off,
            container_size,
            header_offset,
        })
    }

    /// Returns `true` if this is the first entry in the file/container.
    pub fn is_first_entry(&self) -> bool {
        self.header_offset == 0
    }

    /// Returns `true` if this is the last entry in the file/container.
    pub fn is_last_entry(&self) -> bool {
        self.header_offset.checked_add(self.file_size) == Some(self.container_size)
    }

    /// Returns the logical data range `(start, end)` relative to physical container start.
    ///
    /// When `data_off == 0 && data_size == 0` (standard for `v041`), returns
    /// `(0, container_size)`.
    pub fn data_range(&self) -> (usize, usize) {
        if self.data_off == 0 && self.data_size == 0 {
            (0, self.container_size as usize)
        } else {
            (
                self.data_off as usize,
                (self.data_off as usize).saturating_add(self.data_size as usize),
            )
        }
    }
}

fn validate_table(
    name: &str,
    field_off: usize,
    size: u32,
    off: u32,
    item_size: usize,
    range_end: usize,
) -> DexResult<()> {
    if size == 0 {
        if off != 0 {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                field_off,
                format!("{name}_off is {off:#x} while {name}_size is 0"),
            ));
        }
        return Ok(());
    }
    if !off.is_multiple_of(4) {
        return Err(DexError::at(
            DexErrorKind::InvalidAlignment,
            field_off,
            format!("{name}_off {off:#x} is not 4-byte aligned"),
        ));
    }
    let byte_len = (size as usize).checked_mul(item_size).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            field_off,
            format!("{name} byte size overflow"),
        )
    })?;
    let end = (off as usize).checked_add(byte_len).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            field_off,
            format!("{name} end offset overflow"),
        )
    })?;
    if end > range_end {
        return Err(DexError::at(
            DexErrorKind::InvalidOffset,
            field_off,
            format!("{name} [{off:#x}..{end:#x}) exceeds logical bound {range_end:#x}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn write_u32(buf: &mut [u8], off: usize, val: u32, endian: Endian) {
        let bytes = match endian {
            Endian::Little => val.to_le_bytes(),
            Endian::Big => val.to_be_bytes(),
        };
        buf[off..off + 4].copy_from_slice(&bytes);
    }

    fn build_header(version: DexVersion, endian: Endian, file_size: u32, map_off: u32) -> Vec<u8> {
        let hdr_size = version.expected_header_size();
        let total = file_size.max(hdr_size) as usize;
        let mut buf = vec![0u8; total];
        buf[0..8].copy_from_slice(&version.to_magic());
        write_u32(&mut buf, 0x20, file_size, endian);
        write_u32(&mut buf, 0x24, hdr_size, endian);
        write_u32(&mut buf, 0x28, ENDIAN_CONSTANT, endian);
        write_u32(&mut buf, 0x34, map_off, endian);
        if version.is_container() {
            write_u32(&mut buf, 0x70, file_size, endian);
            write_u32(&mut buf, 0x74, 0, endian);
        }
        buf
    }

    #[test]
    fn parse_v035_and_v040_headers() {
        for v in [DexVersion::V035, DexVersion::V040] {
            let mut buf = build_header(v, Endian::Little, 0x90, 0x70);
            write_u32(&mut buf, 0x38, 2, Endian::Little); // string_ids_size
            write_u32(&mut buf, 0x3C, 0x70, Endian::Little); // string_ids_off
            write_u32(&mut buf, 0x68, 0x10, Endian::Little); // data_size
            write_u32(&mut buf, 0x6C, 0x80, Endian::Little); // data_off
            let h = DexHeader::parse(&buf, 0).unwrap();
            assert_eq!(h.version, v);
            assert_eq!(h.endian, Endian::Little);
            assert_eq!(h.header_size, HEADER_SIZE_V35);
            assert_eq!(h.container_size, 0x90);
            assert_eq!(h.header_offset, 0);
            assert!(h.is_first_entry());
            assert!(h.is_last_entry());
            assert_eq!(h.data_range(), (0x80, 0x90));
        }
    }

    #[test]
    fn parse_big_endian_header() {
        let buf = build_header(DexVersion::V035, Endian::Big, 0x80, 0x70);
        let h = DexHeader::parse(&buf, 0).unwrap();
        assert_eq!(h.endian, Endian::Big);
        assert_eq!(h.endian_tag, ENDIAN_CONSTANT);
        assert_eq!(h.file_size, 0x80);
        assert_eq!(h.map_off, 0x70);
    }

    #[test]
    fn parse_v041_header_with_zero_data_span() {
        let buf = build_header(DexVersion::V041, Endian::Little, 0x88, 0x78);
        let h = DexHeader::parse(&buf, 0).unwrap();
        assert_eq!(h.version, DexVersion::V041);
        assert_eq!(h.header_size, HEADER_SIZE_V41);
        assert_eq!(h.data_off, 0);
        assert_eq!(h.data_size, 0);
        assert_eq!(h.data_range(), (0, 0x88));
    }

    #[test]
    fn reject_invalid_data_and_alignment() {
        let mut buf = build_header(DexVersion::V041, Endian::Little, 0x90, 0x78);
        // Non-zero data_off with zero data_size
        write_u32(&mut buf, 0x6C, 0x80, Endian::Little);
        assert_eq!(
            DexHeader::parse(&buf, 0).unwrap_err().kind,
            DexErrorKind::InvalidHeader
        );

        // Unaligned string_ids_off
        let mut buf2 = build_header(DexVersion::V035, Endian::Little, 0x90, 0x70);
        write_u32(&mut buf2, 0x38, 1, Endian::Little);
        write_u32(&mut buf2, 0x3C, 0x72, Endian::Little);
        assert_eq!(
            DexHeader::parse(&buf2, 0).unwrap_err().kind,
            DexErrorKind::InvalidAlignment
        );
    }
}
