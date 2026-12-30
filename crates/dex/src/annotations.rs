//! DEX annotation items, sets, reference lists, and directory parsers.

use crate::encoded_value::{EncodedAnnotation, read_encoded_annotation};
use crate::error::{DexError, DexErrorKind, DexResult};
use crate::reader::{ByteReader, Endian};
use crate::types::{FieldIdx, MethodIdx};

/// Visibility level of a DEX `annotation_item`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AnnotationVisibility {
    /// `VISIBILITY_BUILD` (`0`).
    Build = 0,
    /// `VISIBILITY_RUNTIME` (`1`).
    Runtime = 1,
    /// `VISIBILITY_SYSTEM` (`2`).
    System = 2,
}

impl AnnotationVisibility {
    /// Parses an `AnnotationVisibility` from its raw `u8` tag.
    pub fn from_u8(value: u8) -> DexResult<Self> {
        match value {
            0 => Ok(Self::Build),
            1 => Ok(Self::Runtime),
            2 => Ok(Self::System),
            _ => Err(DexError::new(
                DexErrorKind::InvalidData,
                format!("invalid annotation visibility: {value}"),
            )),
        }
    }

    /// Returns the smali keyword for this annotation visibility.
    pub fn smali_name(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Runtime => "runtime",
            Self::System => "system",
        }
    }
}

/// Decoded DEX `annotation_item`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotationItem {
    /// Annotation visibility.
    pub visibility: AnnotationVisibility,
    /// Encoded annotation payload.
    pub annotation: EncodedAnnotation,
}

/// Decoded DEX `annotations_directory_item`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AnnotationsDirectory {
    /// File offset to the class-level `annotation_set_item`, or `0` if none.
    pub class_annotations_off: u32,
    /// `(field_idx, annotations_off)` pairs.
    pub field_annotations: Vec<(FieldIdx, u32)>,
    /// `(method_idx, annotations_off)` pairs.
    pub method_annotations: Vec<(MethodIdx, u32)>,
    /// `(method_idx, annotations_off)` pairs pointing to `annotation_set_ref_list`.
    pub parameter_annotations: Vec<(MethodIdx, u32)>,
}

/// Reads a single `annotation_item` at `offset`.
pub fn read_annotation_item(
    bytes: &[u8],
    endian: Endian,
    offset: u32,
) -> DexResult<AnnotationItem> {
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let raw_vis = r.read_u8()?;
    let visibility = AnnotationVisibility::from_u8(raw_vis).map_err(|mut e| {
        e.offset = Some(off);
        e
    })?;
    let annotation = read_encoded_annotation(&mut r)?;
    Ok(AnnotationItem {
        visibility,
        annotation,
    })
}

/// Reads an `annotation_set_item` at `offset`, returning an empty vector if `offset == 0`.
pub fn read_annotation_set(
    bytes: &[u8],
    endian: Endian,
    offset: u32,
) -> DexResult<Vec<AnnotationItem>> {
    if offset == 0 {
        return Ok(Vec::new());
    }
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let size = r.read_u32()?;
    let byte_len = (size as usize).checked_mul(4).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            off,
            "annotation_set_item byte size overflow",
        )
    })?;
    if byte_len > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "annotation_set_item of {size} entries ({byte_len} bytes) exceeds remaining {} bytes",
                r.remaining()
            ),
        ));
    }
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        let ann_off = r.read_u32()?;
        out.push(read_annotation_item(bytes, endian, ann_off)?);
    }
    Ok(out)
}

/// Reads an `annotation_set_ref_list` at `offset`, returning an empty vector if `offset == 0`.
///
/// Entries with offset `0` decode to empty inner vectors.
pub fn read_annotation_set_ref_list(
    bytes: &[u8],
    endian: Endian,
    offset: u32,
) -> DexResult<Vec<Vec<AnnotationItem>>> {
    if offset == 0 {
        return Ok(Vec::new());
    }
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let size = r.read_u32()?;
    let byte_len = (size as usize).checked_mul(4).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            off,
            "annotation_set_ref_list byte size overflow",
        )
    })?;
    if byte_len > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "annotation_set_ref_list of {size} entries ({byte_len} bytes) exceeds remaining {} bytes",
                r.remaining()
            ),
        ));
    }
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        let set_off = r.read_u32()?;
        if set_off == 0 {
            out.push(Vec::new());
        } else {
            out.push(read_annotation_set(bytes, endian, set_off)?);
        }
    }
    Ok(out)
}

/// Reads an `annotations_directory_item` at `offset`, returning [`AnnotationsDirectory::default`]
/// if `offset == 0`.
pub fn read_annotations_directory(
    bytes: &[u8],
    endian: Endian,
    offset: u32,
) -> DexResult<AnnotationsDirectory> {
    if offset == 0 {
        return Ok(AnnotationsDirectory::default());
    }
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let class_annotations_off = r.read_u32()?;
    let fields_size = r.read_u32()?;
    let methods_size = r.read_u32()?;
    let params_size = r.read_u32()?;

    let total_entries = (fields_size as usize)
        .checked_add(methods_size as usize)
        .and_then(|n| n.checked_add(params_size as usize))
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                off,
                "annotations_directory_item byte size overflow",
            )
        })?;
    if total_entries > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "annotations_directory_item requires {total_entries} bytes, {} remaining",
                r.remaining()
            ),
        ));
    }

    let mut field_annotations = Vec::with_capacity(fields_size as usize);
    for _ in 0..fields_size {
        field_annotations.push((FieldIdx(r.read_u32()?), r.read_u32()?));
    }
    let mut method_annotations = Vec::with_capacity(methods_size as usize);
    for _ in 0..methods_size {
        method_annotations.push((MethodIdx(r.read_u32()?), r.read_u32()?));
    }
    let mut parameter_annotations = Vec::with_capacity(params_size as usize);
    for _ in 0..params_size {
        parameter_annotations.push((MethodIdx(r.read_u32()?), r.read_u32()?));
    }

    Ok(AnnotationsDirectory {
        class_annotations_off,
        field_annotations,
        method_annotations,
        parameter_annotations,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::TypeIdx;

    #[test]
    fn read_annotations_round_trip() {
        let mut buf = vec![0u8; 4]; // reserve offset 0
        // annotation_item at 4: runtime, type_idx 2, 0 elements
        let ann_off = buf.len() as u32;
        buf.push(AnnotationVisibility::Runtime as u8);
        buf.push(2);
        buf.push(0);

        // annotation_set_item
        let set_off = buf.len() as u32;
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&ann_off.to_le_bytes());

        // annotation_set_ref_list: [0, set_off]
        let ref_list_off = buf.len() as u32;
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&set_off.to_le_bytes());

        // annotations_directory_item
        let dir_off = buf.len() as u32;
        buf.extend_from_slice(&set_off.to_le_bytes()); // class_annotations_off
        buf.extend_from_slice(&1u32.to_le_bytes()); // fields_size
        buf.extend_from_slice(&0u32.to_le_bytes()); // methods_size
        buf.extend_from_slice(&1u32.to_le_bytes()); // params_size
        buf.extend_from_slice(&3u32.to_le_bytes()); // field_idx
        buf.extend_from_slice(&set_off.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes()); // method_idx
        buf.extend_from_slice(&ref_list_off.to_le_bytes());

        let item = read_annotation_item(&buf, Endian::Little, ann_off).unwrap();
        assert_eq!(item.visibility, AnnotationVisibility::Runtime);
        assert_eq!(item.visibility.smali_name(), "runtime");
        assert_eq!(item.annotation.type_idx, TypeIdx(2));
        assert!(item.annotation.elements.is_empty());

        assert!(
            read_annotation_set(&buf, Endian::Little, 0)
                .unwrap()
                .is_empty()
        );
        let set = read_annotation_set(&buf, Endian::Little, set_off).unwrap();
        assert_eq!(set.len(), 1);

        let refs = read_annotation_set_ref_list(&buf, Endian::Little, ref_list_off).unwrap();
        assert_eq!(refs.len(), 2);
        assert!(refs[0].is_empty());
        assert_eq!(refs[1].len(), 1);

        assert_eq!(
            read_annotations_directory(&buf, Endian::Little, 0).unwrap(),
            AnnotationsDirectory::default()
        );
        let dir = read_annotations_directory(&buf, Endian::Little, dir_off).unwrap();
        assert_eq!(dir.class_annotations_off, set_off);
        assert_eq!(dir.field_annotations, vec![(FieldIdx(3), set_off)]);
        assert_eq!(
            dir.parameter_annotations,
            vec![(MethodIdx(5), ref_list_off)]
        );

        // Confirm visibility names
        assert_eq!(AnnotationVisibility::Build.smali_name(), "build");
        assert_eq!(AnnotationVisibility::System.smali_name(), "system");
        assert_eq!(
            AnnotationVisibility::from_u8(3).unwrap_err().kind,
            DexErrorKind::InvalidData
        );
    }
}
