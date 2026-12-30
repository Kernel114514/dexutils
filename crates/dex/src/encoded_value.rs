//! DEX `encoded_value`, `encoded_array`, and `encoded_annotation` parsers.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::leb128::read_uleb128;
use crate::reader::{ByteReader, Endian};
use crate::types::{FieldIdx, MethodHandleIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx};

const VALUE_BYTE: u8 = 0x00;
const VALUE_SHORT: u8 = 0x02;
const VALUE_CHAR: u8 = 0x03;
const VALUE_INT: u8 = 0x04;
const VALUE_LONG: u8 = 0x06;
const VALUE_FLOAT: u8 = 0x10;
const VALUE_DOUBLE: u8 = 0x11;
const VALUE_METHOD_TYPE: u8 = 0x15;
const VALUE_METHOD_HANDLE: u8 = 0x16;
const VALUE_STRING: u8 = 0x17;
const VALUE_TYPE: u8 = 0x18;
const VALUE_FIELD: u8 = 0x19;
const VALUE_METHOD: u8 = 0x1a;
const VALUE_ENUM: u8 = 0x1b;
const VALUE_ARRAY: u8 = 0x1c;
const VALUE_ANNOTATION: u8 = 0x1d;
const VALUE_NULL: u8 = 0x1e;
const VALUE_BOOLEAN: u8 = 0x1f;

const MAX_NESTING_DEPTH: usize = 128;

/// Decoded DEX `encoded_value` item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodedValue {
    /// `VALUE_BYTE` (`0x00`).
    Byte(i8),
    /// `VALUE_SHORT` (`0x02`).
    Short(i16),
    /// `VALUE_CHAR` (`0x03`).
    Char(u16),
    /// `VALUE_INT` (`0x04`).
    Int(i32),
    /// `VALUE_LONG` (`0x06`).
    Long(i64),
    /// `VALUE_FLOAT` (`0x10`), stored as IEEE 754 raw `u32` bits.
    FloatBits(u32),
    /// `VALUE_DOUBLE` (`0x11`), stored as IEEE 754 raw `u64` bits.
    DoubleBits(u64),
    /// `VALUE_METHOD_TYPE` (`0x15`).
    MethodType(ProtoIdx),
    /// `VALUE_METHOD_HANDLE` (`0x16`).
    MethodHandle(MethodHandleIdx),
    /// `VALUE_STRING` (`0x17`).
    String(StringIdx),
    /// `VALUE_TYPE` (`0x18`).
    Type(TypeIdx),
    /// `VALUE_FIELD` (`0x19`).
    Field(FieldIdx),
    /// `VALUE_METHOD` (`0x1a`).
    Method(MethodIdx),
    /// `VALUE_ENUM` (`0x1b`).
    Enum(FieldIdx),
    /// `VALUE_ARRAY` (`0x1c`).
    Array(Vec<EncodedValue>),
    /// `VALUE_ANNOTATION` (`0x1d`).
    Annotation(EncodedAnnotation),
    /// `VALUE_NULL` (`0x1e`).
    Null,
    /// `VALUE_BOOLEAN` (`0x1f`).
    Boolean(bool),
}

impl EncodedValue {
    /// Returns `true` if this value equals the JVM default value for its type.
    pub fn is_default(&self) -> bool {
        match *self {
            Self::Boolean(v) => !v,
            Self::Byte(v) => v == 0,
            Self::Short(v) => v == 0,
            Self::Char(v) => v == 0,
            Self::Int(v) => v == 0,
            Self::Long(v) => v == 0,
            Self::FloatBits(bits) => f32::from_bits(bits) == 0.0,
            Self::DoubleBits(bits) => f64::from_bits(bits) == 0.0,
            Self::Null => true,
            _ => false,
        }
    }
}

/// Decoded DEX `encoded_annotation` item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedAnnotation {
    /// Annotation type index into `type_ids`.
    pub type_idx: TypeIdx,
    /// Name-value elements of this annotation.
    pub elements: Vec<AnnotationElement>,
}

/// Single name-value pair inside an [`EncodedAnnotation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotationElement {
    /// Element name index into `string_ids`.
    pub name_idx: StringIdx,
    /// Element value.
    pub value: EncodedValue,
}

fn check_value_arg(offset: usize, value_type: u8, value_arg: u8, max_arg: u8) -> DexResult<()> {
    if value_arg > max_arg {
        return Err(DexError::at(
            DexErrorKind::InvalidData,
            offset,
            format!(
                "invalid value_arg {value_arg} for encoded value type 0x{value_type:02x} (max {max_arg})"
            ),
        ));
    }
    Ok(())
}

fn read_signed_le(r: &mut ByteReader<'_>, count: usize) -> DexResult<i64> {
    let raw = r.read_bytes(count)?;
    let mut buf = [0u8; 8];
    buf[..count].copy_from_slice(raw);
    if (raw[count - 1] & 0x80) != 0 {
        buf[count..].fill(0xFF);
    }
    Ok(i64::from_le_bytes(buf))
}

fn read_unsigned_le(r: &mut ByteReader<'_>, count: usize) -> DexResult<u64> {
    let raw = r.read_bytes(count)?;
    let mut buf = [0u8; 8];
    buf[..count].copy_from_slice(raw);
    Ok(u64::from_le_bytes(buf))
}

fn read_right_zero_extended_u32(r: &mut ByteReader<'_>, count: usize) -> DexResult<u32> {
    let raw = r.read_bytes(count)?;
    let mut buf = [0u8; 4];
    buf[4 - count..].copy_from_slice(raw);
    Ok(u32::from_le_bytes(buf))
}

fn read_right_zero_extended_u64(r: &mut ByteReader<'_>, count: usize) -> DexResult<u64> {
    let raw = r.read_bytes(count)?;
    let mut buf = [0u8; 8];
    buf[8 - count..].copy_from_slice(raw);
    Ok(u64::from_le_bytes(buf))
}

/// Reads a single `encoded_value` from `r`.
pub fn read_encoded_value(r: &mut ByteReader<'_>) -> DexResult<EncodedValue> {
    read_encoded_value_depth(r, 0)
}

fn read_encoded_value_depth(r: &mut ByteReader<'_>, depth: usize) -> DexResult<EncodedValue> {
    let offset = r.pos();
    if depth >= MAX_NESTING_DEPTH {
        return Err(DexError::at(
            DexErrorKind::InvalidData,
            offset,
            "encoded_value nesting depth exceeded",
        ));
    }
    let header = r.read_u8()?;
    let value_arg = header >> 5;
    let value_type = header & 0x1F;
    let byte_count = (value_arg as usize) + 1;

    match value_type {
        VALUE_BYTE => {
            check_value_arg(offset, value_type, value_arg, 0)?;
            Ok(EncodedValue::Byte(r.read_u8()? as i8))
        }
        VALUE_SHORT => {
            check_value_arg(offset, value_type, value_arg, 1)?;
            Ok(EncodedValue::Short(read_signed_le(r, byte_count)? as i16))
        }
        VALUE_CHAR => {
            check_value_arg(offset, value_type, value_arg, 1)?;
            Ok(EncodedValue::Char(read_unsigned_le(r, byte_count)? as u16))
        }
        VALUE_INT => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::Int(read_signed_le(r, byte_count)? as i32))
        }
        VALUE_LONG => {
            check_value_arg(offset, value_type, value_arg, 7)?;
            Ok(EncodedValue::Long(read_signed_le(r, byte_count)?))
        }
        VALUE_FLOAT => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::FloatBits(read_right_zero_extended_u32(
                r, byte_count,
            )?))
        }
        VALUE_DOUBLE => {
            check_value_arg(offset, value_type, value_arg, 7)?;
            Ok(EncodedValue::DoubleBits(read_right_zero_extended_u64(
                r, byte_count,
            )?))
        }
        VALUE_METHOD_TYPE => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::MethodType(ProtoIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_METHOD_HANDLE => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::MethodHandle(MethodHandleIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_STRING => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::String(StringIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_TYPE => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::Type(TypeIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_FIELD => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::Field(FieldIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_METHOD => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::Method(MethodIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_ENUM => {
            check_value_arg(offset, value_type, value_arg, 3)?;
            Ok(EncodedValue::Enum(FieldIdx(
                read_unsigned_le(r, byte_count)? as u32,
            )))
        }
        VALUE_ARRAY => {
            check_value_arg(offset, value_type, value_arg, 0)?;
            Ok(EncodedValue::Array(read_encoded_array_depth(r, depth + 1)?))
        }
        VALUE_ANNOTATION => {
            check_value_arg(offset, value_type, value_arg, 0)?;
            Ok(EncodedValue::Annotation(read_encoded_annotation_depth(
                r,
                depth + 1,
            )?))
        }
        VALUE_NULL => {
            check_value_arg(offset, value_type, value_arg, 0)?;
            Ok(EncodedValue::Null)
        }
        VALUE_BOOLEAN => {
            check_value_arg(offset, value_type, value_arg, 1)?;
            Ok(EncodedValue::Boolean(value_arg != 0))
        }
        _ => Err(DexError::at(
            DexErrorKind::InvalidData,
            offset,
            format!("unknown encoded value type: 0x{value_type:02x}"),
        )),
    }
}

/// Reads an `encoded_array` from `r`.
pub fn read_encoded_array(r: &mut ByteReader<'_>) -> DexResult<Vec<EncodedValue>> {
    read_encoded_array_depth(r, 0)
}

fn read_encoded_array_depth(r: &mut ByteReader<'_>, depth: usize) -> DexResult<Vec<EncodedValue>> {
    let start = r.pos();
    let size = read_uleb128(r)? as usize;
    if size > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            start,
            format!(
                "encoded_array of {size} items exceeds remaining {} bytes",
                r.remaining()
            ),
        ));
    }
    let mut values = Vec::with_capacity(size);
    for _ in 0..size {
        values.push(read_encoded_value_depth(r, depth)?);
    }
    Ok(values)
}

/// Reads an `encoded_array_item` at `offset`, returning an empty vector if `offset == 0`.
pub fn read_encoded_array_item(
    bytes: &[u8],
    endian: Endian,
    offset: u32,
) -> DexResult<Vec<EncodedValue>> {
    if offset == 0 {
        return Ok(Vec::new());
    }
    let mut r = ByteReader::with_pos(bytes, offset as usize, endian)?;
    read_encoded_array(&mut r)
}

/// Reads an `encoded_annotation` from `r`.
pub fn read_encoded_annotation(r: &mut ByteReader<'_>) -> DexResult<EncodedAnnotation> {
    read_encoded_annotation_depth(r, 0)
}

fn read_encoded_annotation_depth(
    r: &mut ByteReader<'_>,
    depth: usize,
) -> DexResult<EncodedAnnotation> {
    let start = r.pos();
    let type_idx = TypeIdx(read_uleb128(r)?);
    let size = read_uleb128(r)? as usize;
    let min_bytes = size.checked_mul(2).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            start,
            "encoded_annotation element count overflow",
        )
    })?;
    if min_bytes > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            start,
            format!(
                "encoded_annotation of {size} elements requires at least {min_bytes} bytes, {} remaining",
                r.remaining()
            ),
        ));
    }
    let mut elements = Vec::with_capacity(size);
    for _ in 0..size {
        let name_idx = StringIdx(read_uleb128(r)?);
        let value = read_encoded_value_depth(r, depth)?;
        elements.push(AnnotationElement { name_idx, value });
    }
    Ok(EncodedAnnotation { type_idx, elements })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn header(value_arg: u8, value_type: u8) -> u8 {
        (value_arg << 5) | value_type
    }

    #[test]
    fn primitive_sign_zero_and_right_extension() {
        let buf = vec![
            // byte -1
            header(0, VALUE_BYTE),
            0xFF,
            // short -1 encoded in 1 byte
            header(0, VALUE_SHORT),
            0xFF,
            // char 0x00FF encoded in 1 byte (must zero-extend, NOT sign-extend!)
            header(0, VALUE_CHAR),
            0xFF,
            // int -2 encoded in 1 byte
            header(0, VALUE_INT),
            0xFE,
            // long -128 encoded in 1 byte
            header(0, VALUE_LONG),
            0x80,
            // float 1.0f = 0x3f800000 encoded in 2 bytes: [0x80, 0x3f]
            header(1, VALUE_FLOAT),
            0x80,
            0x3f,
            // double 1.0 = 0x3ff0000000000000 encoded in 2 bytes: [0xf0, 0x3f]
            header(1, VALUE_DOUBLE),
            0xf0,
            0x3f,
            // boolean true / false, null
            header(1, VALUE_BOOLEAN),
            header(0, VALUE_BOOLEAN),
            header(0, VALUE_NULL),
        ];

        let mut r = ByteReader::new(&buf, Endian::Little);
        assert_eq!(read_encoded_value(&mut r).unwrap(), EncodedValue::Byte(-1));
        assert_eq!(read_encoded_value(&mut r).unwrap(), EncodedValue::Short(-1));
        assert_eq!(
            read_encoded_value(&mut r).unwrap(),
            EncodedValue::Char(0x00FF)
        );
        assert_eq!(read_encoded_value(&mut r).unwrap(), EncodedValue::Int(-2));
        assert_eq!(
            read_encoded_value(&mut r).unwrap(),
            EncodedValue::Long(-128)
        );
        assert_eq!(
            read_encoded_value(&mut r).unwrap(),
            EncodedValue::FloatBits(1.0f32.to_bits())
        );
        assert_eq!(
            read_encoded_value(&mut r).unwrap(),
            EncodedValue::DoubleBits(1.0f64.to_bits())
        );
        assert_eq!(
            read_encoded_value(&mut r).unwrap(),
            EncodedValue::Boolean(true)
        );
        assert_eq!(
            read_encoded_value(&mut r).unwrap(),
            EncodedValue::Boolean(false)
        );
        assert_eq!(read_encoded_value(&mut r).unwrap(), EncodedValue::Null);
    }

    #[test]
    fn indices_array_annotation_and_defaults() {
        let buf = vec![
            header(0, VALUE_ARRAY),
            2, // 2 elements
            header(0, VALUE_STRING),
            0xAA, // zero-extended -> 0xAA
            header(0, VALUE_ANNOTATION),
            5, // type_idx
            1, // 1 element
            9, // name_idx
            header(0, VALUE_METHOD_HANDLE),
            3,
        ];

        let mut r = ByteReader::new(&buf, Endian::Little);
        let val = read_encoded_value(&mut r).unwrap();
        assert_eq!(
            val,
            EncodedValue::Array(vec![
                EncodedValue::String(StringIdx(0xAA)),
                EncodedValue::Annotation(EncodedAnnotation {
                    type_idx: TypeIdx(5),
                    elements: vec![AnnotationElement {
                        name_idx: StringIdx(9),
                        value: EncodedValue::MethodHandle(MethodHandleIdx(3)),
                    }],
                }),
            ])
        );

        assert!(EncodedValue::Boolean(false).is_default());
        assert!(!EncodedValue::Boolean(true).is_default());
        assert!(EncodedValue::Byte(0).is_default());
        assert!(EncodedValue::Short(0).is_default());
        assert!(EncodedValue::Char(0).is_default());
        assert!(EncodedValue::Int(0).is_default());
        assert!(EncodedValue::Long(0).is_default());
        assert!(EncodedValue::FloatBits(0.0f32.to_bits()).is_default());
        assert!(EncodedValue::FloatBits((-0.0f32).to_bits()).is_default());
        assert!(!EncodedValue::FloatBits(1.0f32.to_bits()).is_default());
        assert!(EncodedValue::DoubleBits(0.0f64.to_bits()).is_default());
        assert!(EncodedValue::DoubleBits((-0.0f64).to_bits()).is_default());
        assert!(EncodedValue::Null.is_default());
        assert!(!EncodedValue::String(StringIdx(0)).is_default());
    }

    #[test]
    fn invalid_value_arg_and_type_error() {
        let bad_byte = [header(1, VALUE_BYTE), 0, 0];
        let mut r = ByteReader::new(&bad_byte, Endian::Little);
        assert_eq!(
            read_encoded_value(&mut r).unwrap_err().kind,
            DexErrorKind::InvalidData
        );

        let bad_bool = [header(2, VALUE_BOOLEAN)];
        let mut r = ByteReader::new(&bad_bool, Endian::Little);
        assert_eq!(
            read_encoded_value(&mut r).unwrap_err().kind,
            DexErrorKind::InvalidData
        );

        let bad_type = [header(0, 0x05)];
        let mut r = ByteReader::new(&bad_type, Endian::Little);
        assert_eq!(
            read_encoded_value(&mut r).unwrap_err().kind,
            DexErrorKind::InvalidData
        );
    }

    #[test]
    fn encoded_array_item_zero_offset_is_empty() {
        assert!(
            read_encoded_array_item(&[], Endian::Little, 0)
                .unwrap()
                .is_empty()
        );
    }
}
