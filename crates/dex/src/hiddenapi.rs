//! DEX `hiddenapi_class_data_item` (`0xF000`) section and flag stream parser.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::leb128::read_uleb128;
use crate::reader::{ByteReader, Endian};
use crate::types::HiddenApiFlags;

/// Parsed header and offset table of a `hiddenapi_class_data_item` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiddenApiSection {
    /// File offset where the `hiddenapi_class_data_item` section begins.
    pub section_offset: u32,
    /// Declared byte size of the section.
    pub size: u32,
    /// Relative offsets (from `section_offset`) per `class_def`; `0` means no stream.
    pub offsets: Vec<u32>,
}

/// Lossless hidden API flags for every member of a single class definition.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClassHiddenApiFlags {
    /// Hidden API flags for static fields.
    pub static_fields: Vec<HiddenApiFlags>,
    /// Hidden API flags for instance fields.
    pub instance_fields: Vec<HiddenApiFlags>,
    /// Hidden API flags for direct methods.
    pub direct_methods: Vec<HiddenApiFlags>,
    /// Hidden API flags for virtual methods.
    pub virtual_methods: Vec<HiddenApiFlags>,
}

/// Reads the header and per-class offset table of a `hiddenapi_class_data_item` section.
pub fn read_hiddenapi_section(
    bytes: &[u8],
    endian: Endian,
    offset: u32,
    class_defs_size: u32,
) -> DexResult<HiddenApiSection> {
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let size = r.read_u32()?;
    let end = off.checked_add(size as usize).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            off,
            "hiddenapi_class_data_item size overflow",
        )
    })?;
    if end > bytes.len() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            off,
            format!(
                "hiddenapi_class_data_item of {size} bytes exceeds file length {}",
                bytes.len()
            ),
        ));
    }
    let header_bytes = 4usize
        .checked_add((class_defs_size as usize).checked_mul(4).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                off,
                "hiddenapi_class_data_item offset table overflow",
            )
        })?)
        .ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                off,
                "hiddenapi_class_data_item header size overflow",
            )
        })?;
    if header_bytes > size as usize {
        return Err(DexError::at(
            DexErrorKind::InvalidData,
            off,
            format!(
                "hiddenapi_class_data_item size {size} is smaller than header ({header_bytes} bytes)"
            ),
        ));
    }

    let mut offsets = Vec::with_capacity(class_defs_size as usize);
    for _ in 0..class_defs_size {
        offsets.push(r.read_u32()?);
    }
    Ok(HiddenApiSection {
        section_offset: offset,
        size,
        offsets,
    })
}

fn read_flag_vec(r: &mut ByteReader<'_>, count: usize) -> DexResult<Vec<HiddenApiFlags>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(HiddenApiFlags(read_uleb128(r)?));
    }
    Ok(out)
}

/// Reads the hidden API flag stream for a single class definition.
///
/// Returns `Ok(None)` when the class has no hidden API stream (`offset == 0`).
#[allow(clippy::too_many_arguments)]
pub fn read_class_hiddenapi_flags(
    bytes: &[u8],
    endian: Endian,
    section: &HiddenApiSection,
    class_def_idx: usize,
    static_fields: usize,
    instance_fields: usize,
    direct_methods: usize,
    virtual_methods: usize,
) -> DexResult<Option<ClassHiddenApiFlags>> {
    let Some(&rel_off) = section.offsets.get(class_def_idx) else {
        return Err(DexError::new(
            DexErrorKind::InvalidIndex,
            format!(
                "class_def_idx {class_def_idx} out of bounds for hiddenapi section ({} entries)",
                section.offsets.len()
            ),
        ));
    };
    if rel_off == 0 {
        return Ok(None);
    }
    let section_start = section.section_offset as usize;
    let section_end = section_start
        .checked_add(section.size as usize)
        .ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                section_start,
                "hiddenapi section end overflow",
            )
        })?;
    if section_end > bytes.len() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            section_start,
            "hiddenapi section extends past end of file",
        ));
    }
    if rel_off >= section.size {
        return Err(DexError::at(
            DexErrorKind::InvalidOffset,
            section_start,
            format!(
                "hiddenapi class offset {rel_off} is outside section size {}",
                section.size
            ),
        ));
    }
    let abs_off = section_start.checked_add(rel_off as usize).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            section_start,
            "hiddenapi class offset overflow",
        )
    })?;
    let mut r = ByteReader::with_pos(&bytes[..section_end], abs_off, endian)?;
    let total = static_fields
        .checked_add(instance_fields)
        .and_then(|n| n.checked_add(direct_methods))
        .and_then(|n| n.checked_add(virtual_methods))
        .ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                abs_off,
                "hiddenapi member count overflow",
            )
        })?;
    if total > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            abs_off,
            format!(
                "hiddenapi stream needs at least {total} bytes, {} remaining in section",
                r.remaining()
            ),
        ));
    }

    Ok(Some(ClassHiddenApiFlags {
        static_fields: read_flag_vec(&mut r, static_fields)?,
        instance_fields: read_flag_vec(&mut r, instance_fields)?,
        direct_methods: read_flag_vec(&mut r, direct_methods)?,
        virtual_methods: read_flag_vec(&mut r, virtual_methods)?,
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn read_hiddenapi_section_and_class_flags() {
        let mut buf = vec![0u8; 8]; // prefix bytes before section
        let sec_off = buf.len() as u32;
        let stream_rel = 12u32; // 4 (size) + 2 * 4 (offsets)
        let stream = [0u8, 1u8, 2u8, 3 | 0x8 | 0x10];
        let total_size = stream_rel + stream.len() as u32;
        buf.extend_from_slice(&total_size.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // class 0: no stream
        buf.extend_from_slice(&stream_rel.to_le_bytes()); // class 1
        buf.extend_from_slice(&stream);

        let sec = read_hiddenapi_section(&buf, Endian::Little, sec_off, 2).unwrap();
        assert_eq!(sec.section_offset, sec_off);
        assert_eq!(sec.size, total_size);
        assert_eq!(sec.offsets, vec![0, stream_rel]);

        assert_eq!(
            read_class_hiddenapi_flags(&buf, Endian::Little, &sec, 0, 1, 1, 1, 1).unwrap(),
            None
        );
        let flags = read_class_hiddenapi_flags(&buf, Endian::Little, &sec, 1, 1, 1, 1, 1)
            .unwrap()
            .unwrap();
        assert_eq!(flags.static_fields, vec![HiddenApiFlags(0)]);
        assert_eq!(flags.instance_fields, vec![HiddenApiFlags(1)]);
        assert_eq!(flags.direct_methods, vec![HiddenApiFlags(2)]);
        assert_eq!(flags.virtual_methods, vec![HiddenApiFlags(3 | 0x8 | 0x10)]);
    }

    #[test]
    fn hiddenapi_out_of_bounds_index_and_offset_error() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // invalid offset == size
        let sec = read_hiddenapi_section(&buf, Endian::Little, 0, 1).unwrap();
        assert_eq!(
            read_class_hiddenapi_flags(&buf, Endian::Little, &sec, 1, 0, 0, 0, 0)
                .unwrap_err()
                .kind,
            DexErrorKind::InvalidIndex
        );
        assert_eq!(
            read_class_hiddenapi_flags(&buf, Endian::Little, &sec, 0, 0, 0, 0, 0)
                .unwrap_err()
                .kind,
            DexErrorKind::InvalidOffset
        );
    }
}
