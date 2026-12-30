//! DEX `class_data_item` parser.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::leb128::read_uleb128;
use crate::reader::{ByteReader, Endian};
use crate::types::{AccessFlags, FieldIdx, MethodIdx};

/// Decoded DEX `encoded_field` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedField {
    /// Absolute index into `field_ids`.
    pub field_idx: FieldIdx,
    /// Field access flags.
    pub access_flags: AccessFlags,
}

/// Decoded DEX `encoded_method` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedMethod {
    /// Absolute index into `method_ids`.
    pub method_idx: MethodIdx,
    /// Method access flags.
    pub access_flags: AccessFlags,
    /// File offset to the `code_item`, or `0` if abstract/native.
    pub code_off: u32,
}

/// Decoded DEX `class_data_item`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClassData {
    /// Static fields of the class.
    pub static_fields: Vec<EncodedField>,
    /// Instance fields of the class.
    pub instance_fields: Vec<EncodedField>,
    /// Direct (`static`, `private`, or constructor) methods of the class.
    pub direct_methods: Vec<EncodedMethod>,
    /// Virtual methods of the class.
    pub virtual_methods: Vec<EncodedMethod>,
}

fn read_encoded_fields(r: &mut ByteReader<'_>, count: usize) -> DexResult<Vec<EncodedField>> {
    let min_bytes = count.checked_mul(2).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            r.pos(),
            "encoded_field count overflow",
        )
    })?;
    if min_bytes > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "{count} encoded_field entries require at least {min_bytes} bytes, {} remaining",
                r.remaining()
            ),
        ));
    }
    let mut out = Vec::with_capacity(count);
    let mut idx = 0u32;
    for _ in 0..count {
        let diff_off = r.pos();
        let diff = read_uleb128(r)?;
        idx = idx.checked_add(diff).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                diff_off,
                "encoded_field field_idx overflow",
            )
        })?;
        let access_flags = AccessFlags(read_uleb128(r)?);
        out.push(EncodedField {
            field_idx: FieldIdx(idx),
            access_flags,
        });
    }
    Ok(out)
}

fn read_encoded_methods(r: &mut ByteReader<'_>, count: usize) -> DexResult<Vec<EncodedMethod>> {
    let min_bytes = count.checked_mul(3).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            r.pos(),
            "encoded_method count overflow",
        )
    })?;
    if min_bytes > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "{count} encoded_method entries require at least {min_bytes} bytes, {} remaining",
                r.remaining()
            ),
        ));
    }
    let mut out = Vec::with_capacity(count);
    let mut idx = 0u32;
    for _ in 0..count {
        let diff_off = r.pos();
        let diff = read_uleb128(r)?;
        idx = idx.checked_add(diff).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                diff_off,
                "encoded_method method_idx overflow",
            )
        })?;
        let access_flags = AccessFlags(read_uleb128(r)?);
        let code_off = read_uleb128(r)?;
        out.push(EncodedMethod {
            method_idx: MethodIdx(idx),
            access_flags,
            code_off,
        });
    }
    Ok(out)
}

/// Reads a `class_data_item` at `offset`, returning [`ClassData::default`] if `offset == 0`.
pub fn read_class_data(bytes: &[u8], endian: Endian, offset: u32) -> DexResult<ClassData> {
    if offset == 0 {
        return Ok(ClassData::default());
    }
    let mut r = ByteReader::with_pos(bytes, offset as usize, endian)?;
    let static_fields_size = read_uleb128(&mut r)? as usize;
    let instance_fields_size = read_uleb128(&mut r)? as usize;
    let direct_methods_size = read_uleb128(&mut r)? as usize;
    let virtual_methods_size = read_uleb128(&mut r)? as usize;

    let static_fields = read_encoded_fields(&mut r, static_fields_size)?;
    let instance_fields = read_encoded_fields(&mut r, instance_fields_size)?;
    let direct_methods = read_encoded_methods(&mut r, direct_methods_size)?;
    let virtual_methods = read_encoded_methods(&mut r, virtual_methods_size)?;

    Ok(ClassData {
        static_fields,
        instance_fields,
        direct_methods,
        virtual_methods,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn read_class_data_delta_encoding() {
        assert_eq!(
            read_class_data(&[], Endian::Little, 0).unwrap(),
            ClassData::default()
        );
        let buf = [
            0u8, // reserved offset 0
            2, 1, 1, 1, // counts: 2 static, 1 instance, 1 direct, 1 virtual
            // static fields
            3, 0x09, // idx 3, public static
            4, 0x10, // idx 7, final
            // instance field
            10, 0x02, // idx 10, private
            // direct method
            5, 0x01, 0x40, // idx 5, public, code_off 0x40
            // virtual method
            2, 0x01, 0x00, // idx 2, public, code_off 0
        ];
        let cd = read_class_data(&buf, Endian::Little, 1).unwrap();
        assert_eq!(
            cd.static_fields,
            vec![
                EncodedField {
                    field_idx: FieldIdx(3),
                    access_flags: AccessFlags(0x09),
                },
                EncodedField {
                    field_idx: FieldIdx(7),
                    access_flags: AccessFlags(0x10),
                },
            ]
        );
        assert_eq!(cd.instance_fields[0].field_idx, FieldIdx(10));
        assert_eq!(cd.direct_methods[0].method_idx, MethodIdx(5));
        assert_eq!(cd.direct_methods[0].code_off, 0x40);
        assert_eq!(cd.virtual_methods[0].method_idx, MethodIdx(2));
        assert_eq!(cd.virtual_methods[0].code_off, 0);
    }

    #[test]
    fn field_idx_overflow_errors() {
        let buf = [
            0u8, // offset 0
            2, 0, 0, 0, // 2 static fields
            0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x01, // u32::MAX
            0x01, 0x01, // +1 overflows
        ];
        let err = read_class_data(&buf, Endian::Little, 1).unwrap_err();
        assert_eq!(err.kind, DexErrorKind::Overflow);
    }
}
