//! Raw DEX ID table items and table/type-list readers.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::header::NO_INDEX;
use crate::reader::{ByteReader, Endian};
use crate::types::{AccessFlags, FieldIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx};

/// Raw `string_id_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawStringId {
    /// File offset to the `string_data_item`.
    pub string_data_off: u32,
}

/// Raw `type_id_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawTypeId {
    /// Index into `string_ids` for the type descriptor string.
    pub descriptor_idx: StringIdx,
}

/// Raw `proto_id_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawProtoId {
    /// Index into `string_ids` for the shorty descriptor.
    pub shorty_idx: StringIdx,
    /// Index into `type_ids` for the return type.
    pub return_type_idx: TypeIdx,
    /// File offset to the parameter `type_list`, or `0` if there are no parameters.
    pub parameters_off: u32,
}

/// Raw `field_id_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawFieldId {
    /// Index into `type_ids` for the defining class.
    pub class_idx: TypeIdx,
    /// Index into `type_ids` for the field type.
    pub type_idx: TypeIdx,
    /// Index into `string_ids` for the field name.
    pub name_idx: StringIdx,
}

/// Raw `method_id_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawMethodId {
    /// Index into `type_ids` for the defining class.
    pub class_idx: TypeIdx,
    /// Index into `proto_ids` for the method prototype.
    pub proto_idx: ProtoIdx,
    /// Index into `string_ids` for the method name.
    pub name_idx: StringIdx,
}

/// Raw `class_def_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawClassDef {
    /// Index into `type_ids` for this class.
    pub class_idx: TypeIdx,
    /// Access flags for this class.
    pub access_flags: AccessFlags,
    /// Index into `type_ids` for the superclass, or `None` for `NO_INDEX`.
    pub superclass_idx: Option<TypeIdx>,
    /// File offset to the implemented interfaces `type_list`, or `0` if none.
    pub interfaces_off: u32,
    /// Index into `string_ids` for the source file name, or `None` for `NO_INDEX`.
    pub source_file_idx: Option<StringIdx>,
    /// File offset to the `annotations_directory_item`, or `0` if none.
    pub annotations_off: u32,
    /// File offset to the `class_data_item`, or `0` if none.
    pub class_data_off: u32,
    /// File offset to the static values `encoded_array_item`, or `0` if none.
    pub static_values_off: u32,
}

/// Raw `call_site_id_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawCallSiteId {
    /// File offset to the `call_site_item` (`encoded_array_item`).
    pub call_site_off: u32,
}

/// DEX `method_handle_type` kind values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum MethodHandleKind {
    /// `METHOD_HANDLE_TYPE_STATIC_PUT` (`0`).
    StaticPut = 0,
    /// `METHOD_HANDLE_TYPE_STATIC_GET` (`1`).
    StaticGet = 1,
    /// `METHOD_HANDLE_TYPE_INSTANCE_PUT` (`2`).
    InstancePut = 2,
    /// `METHOD_HANDLE_TYPE_INSTANCE_GET` (`3`).
    InstanceGet = 3,
    /// `METHOD_HANDLE_TYPE_INVOKE_STATIC` (`4`).
    InvokeStatic = 4,
    /// `METHOD_HANDLE_TYPE_INVOKE_INSTANCE` (`5`).
    InvokeInstance = 5,
    /// `METHOD_HANDLE_TYPE_INVOKE_CONSTRUCTOR` (`6`).
    InvokeConstructor = 6,
    /// `METHOD_HANDLE_TYPE_INVOKE_DIRECT` (`7`).
    InvokeDirect = 7,
    /// `METHOD_HANDLE_TYPE_INVOKE_INTERFACE` (`8`).
    InvokeInterface = 8,
}

impl MethodHandleKind {
    /// Parses a `MethodHandleKind` from its raw `u16` tag.
    pub fn from_u16(value: u16) -> DexResult<Self> {
        match value {
            0 => Ok(Self::StaticPut),
            1 => Ok(Self::StaticGet),
            2 => Ok(Self::InstancePut),
            3 => Ok(Self::InstanceGet),
            4 => Ok(Self::InvokeStatic),
            5 => Ok(Self::InvokeInstance),
            6 => Ok(Self::InvokeConstructor),
            7 => Ok(Self::InvokeDirect),
            8 => Ok(Self::InvokeInterface),
            _ => Err(DexError::new(
                DexErrorKind::InvalidData,
                format!("invalid method handle type: {value}"),
            )),
        }
    }

    /// Returns the smali keyword for this method handle kind.
    pub fn smali_name(self) -> &'static str {
        match self {
            Self::StaticPut => "static-put",
            Self::StaticGet => "static-get",
            Self::InstancePut => "instance-put",
            Self::InstanceGet => "instance-get",
            Self::InvokeStatic => "invoke-static",
            Self::InvokeInstance => "invoke-instance",
            Self::InvokeConstructor => "invoke-constructor",
            Self::InvokeDirect => "invoke-direct",
            Self::InvokeInterface => "invoke-interface",
        }
    }

    /// Returns `true` if this handle references a field rather than a method.
    pub fn is_field(self) -> bool {
        matches!(
            self,
            Self::StaticPut | Self::StaticGet | Self::InstancePut | Self::InstanceGet
        )
    }
}

/// Raw `method_handle_item` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawMethodHandle {
    /// Kind of this method handle.
    pub kind: MethodHandleKind,
    /// Index into `field_ids` if `kind.is_field()`, otherwise into `method_ids`.
    pub field_or_method_id: u16,
}

impl RawMethodHandle {
    /// Returns the target [`FieldIdx`] if `kind.is_field()` is `true`.
    pub fn field_idx(self) -> Option<FieldIdx> {
        self.kind
            .is_field()
            .then_some(FieldIdx(u32::from(self.field_or_method_id)))
    }

    /// Returns the target [`MethodIdx`] if `kind.is_field()` is `false`.
    pub fn method_idx(self) -> Option<MethodIdx> {
        (!self.kind.is_field()).then_some(MethodIdx(u32::from(self.field_or_method_id)))
    }
}

fn prepare_table_reader<'a>(
    bytes: &'a [u8],
    endian: Endian,
    size: u32,
    offset: u32,
    item_size: usize,
    table_name: &str,
) -> DexResult<Option<ByteReader<'a>>> {
    if size == 0 {
        return Ok(None);
    }
    let off = offset as usize;
    let total = (size as usize).checked_mul(item_size).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            off,
            format!("{table_name} table byte size overflow"),
        )
    })?;
    let r = ByteReader::with_pos(bytes, off, endian)?;
    if total > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            off,
            format!(
                "{table_name} table of {size} items ({total} bytes) exceeds remaining {} bytes",
                r.remaining()
            ),
        ));
    }
    Ok(Some(r))
}

/// Reads the `string_ids` table.
pub fn read_string_ids(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawStringId>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 4, "string_ids")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(RawStringId {
            string_data_off: r.read_u32()?,
        });
    }
    Ok(out)
}

/// Reads the `type_ids` table.
pub fn read_type_ids(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawTypeId>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 4, "type_ids")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(RawTypeId {
            descriptor_idx: StringIdx(r.read_u32()?),
        });
    }
    Ok(out)
}

/// Reads the `proto_ids` table.
pub fn read_proto_ids(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawProtoId>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 12, "proto_ids")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(RawProtoId {
            shorty_idx: StringIdx(r.read_u32()?),
            return_type_idx: TypeIdx(r.read_u32()?),
            parameters_off: r.read_u32()?,
        });
    }
    Ok(out)
}

/// Reads the `field_ids` table.
pub fn read_field_ids(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawFieldId>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 8, "field_ids")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(RawFieldId {
            class_idx: TypeIdx(u32::from(r.read_u16()?)),
            type_idx: TypeIdx(u32::from(r.read_u16()?)),
            name_idx: StringIdx(r.read_u32()?),
        });
    }
    Ok(out)
}

/// Reads the `method_ids` table.
pub fn read_method_ids(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawMethodId>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 8, "method_ids")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(RawMethodId {
            class_idx: TypeIdx(u32::from(r.read_u16()?)),
            proto_idx: ProtoIdx(u32::from(r.read_u16()?)),
            name_idx: StringIdx(r.read_u32()?),
        });
    }
    Ok(out)
}

/// Reads the `class_defs` table.
pub fn read_class_defs(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawClassDef>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 32, "class_defs")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        let class_idx = TypeIdx(r.read_u32()?);
        let access_flags = AccessFlags(r.read_u32()?);
        let raw_super = r.read_u32()?;
        let superclass_idx = (raw_super != NO_INDEX).then_some(TypeIdx(raw_super));
        let interfaces_off = r.read_u32()?;
        let raw_source = r.read_u32()?;
        let source_file_idx = (raw_source != NO_INDEX).then_some(StringIdx(raw_source));
        let annotations_off = r.read_u32()?;
        let class_data_off = r.read_u32()?;
        let static_values_off = r.read_u32()?;
        out.push(RawClassDef {
            class_idx,
            access_flags,
            superclass_idx,
            interfaces_off,
            source_file_idx,
            annotations_off,
            class_data_off,
            static_values_off,
        });
    }
    Ok(out)
}

/// Reads the `call_site_ids` table.
pub fn read_call_site_ids(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawCallSiteId>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 4, "call_site_ids")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(RawCallSiteId {
            call_site_off: r.read_u32()?,
        });
    }
    Ok(out)
}

/// Reads the `method_handles` table.
pub fn read_method_handles(
    bytes: &[u8],
    endian: Endian,
    size: u32,
    offset: u32,
) -> DexResult<Vec<RawMethodHandle>> {
    let Some(mut r) = prepare_table_reader(bytes, endian, size, offset, 8, "method_handles")?
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        let pos = r.pos();
        let raw_kind = r.read_u16()?;
        let _unused1 = r.read_u16()?;
        let field_or_method_id = r.read_u16()?;
        let _unused2 = r.read_u16()?;
        let kind = MethodHandleKind::from_u16(raw_kind).map_err(|mut e| {
            e.offset = Some(pos);
            e
        })?;
        out.push(RawMethodHandle {
            kind,
            field_or_method_id,
        });
    }
    Ok(out)
}

/// Reads a `type_list` at `offset`, returning an empty vector if `offset == 0`.
pub fn read_type_list(bytes: &[u8], endian: Endian, offset: u32) -> DexResult<Vec<TypeIdx>> {
    if offset == 0 {
        return Ok(Vec::new());
    }
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let size = r.read_u32()?;
    let byte_len = (size as usize)
        .checked_mul(2)
        .ok_or_else(|| DexError::at(DexErrorKind::Overflow, off, "type_list byte size overflow"))?;
    if byte_len > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "type_list of {size} items ({byte_len} bytes) exceeds remaining {} bytes",
                r.remaining()
            ),
        ));
    }
    let mut out = Vec::with_capacity(size as usize);
    for _ in 0..size {
        out.push(TypeIdx(u32::from(r.read_u16()?)));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn read_tables_and_type_list() {
        let mut buf = Vec::new();
        // string_ids (2)
        buf.extend_from_slice(&0x100u32.to_le_bytes());
        buf.extend_from_slice(&0x108u32.to_le_bytes());
        let sids = read_string_ids(&buf, Endian::Little, 2, 0).unwrap();
        assert_eq!(sids[0].string_data_off, 0x100);
        assert_eq!(sids[1].string_data_off, 0x108);
        assert!(
            read_string_ids(&buf, Endian::Little, 0, 0)
                .unwrap()
                .is_empty()
        );

        // type_ids (1)
        let tid_off = buf.len() as u32;
        buf.extend_from_slice(&3u32.to_le_bytes());
        let tids = read_type_ids(&buf, Endian::Little, 1, tid_off).unwrap();
        assert_eq!(tids[0].descriptor_idx, StringIdx(3));

        // proto_ids (1)
        let pid_off = buf.len() as u32;
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0x200u32.to_le_bytes());
        let pids = read_proto_ids(&buf, Endian::Little, 1, pid_off).unwrap();
        assert_eq!(
            pids[0],
            RawProtoId {
                shorty_idx: StringIdx(1),
                return_type_idx: TypeIdx(2),
                parameters_off: 0x200,
            }
        );

        // field_ids (1)
        let fid_off = buf.len() as u32;
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        let fids = read_field_ids(&buf, Endian::Little, 1, fid_off).unwrap();
        assert_eq!(fids[0].class_idx, TypeIdx(1));
        assert_eq!(fids[0].type_idx, TypeIdx(2));
        assert_eq!(fids[0].name_idx, StringIdx(5));

        // method_ids (1)
        let mid_off = buf.len() as u32;
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        let mids = read_method_ids(&buf, Endian::Little, 1, mid_off).unwrap();
        assert_eq!(mids[0].class_idx, TypeIdx(3));
        assert_eq!(mids[0].proto_idx, ProtoIdx(4));
        assert_eq!(mids[0].name_idx, StringIdx(6));

        // class_defs (1) with NO_INDEX superclass and source file
        let cdef_off = buf.len() as u32;
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&AccessFlags::PUBLIC.to_le_bytes());
        buf.extend_from_slice(&NO_INDEX.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&NO_INDEX.to_le_bytes());
        buf.extend_from_slice(&0x30u32.to_le_bytes());
        buf.extend_from_slice(&0x40u32.to_le_bytes());
        buf.extend_from_slice(&0x50u32.to_le_bytes());
        let cdefs = read_class_defs(&buf, Endian::Little, 1, cdef_off).unwrap();
        assert_eq!(cdefs[0].class_idx, TypeIdx(7));
        assert_eq!(cdefs[0].superclass_idx, None);
        assert_eq!(cdefs[0].source_file_idx, None);
        assert_eq!(cdefs[0].static_values_off, 0x50);

        // call_site_ids (1)
        let cs_off = buf.len() as u32;
        buf.extend_from_slice(&0x80u32.to_le_bytes());
        let css = read_call_site_ids(&buf, Endian::Little, 1, cs_off).unwrap();
        assert_eq!(css[0].call_site_off, 0x80);

        // method_handles (2: field & method)
        let mh_off = buf.len() as u32;
        buf.extend_from_slice(&1u16.to_le_bytes()); // StaticGet
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&9u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes()); // InvokeStatic
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&10u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        let mhs = read_method_handles(&buf, Endian::Little, 2, mh_off).unwrap();
        assert!(mhs[0].kind.is_field());
        assert_eq!(mhs[0].kind.smali_name(), "static-get");
        assert_eq!(mhs[0].field_idx(), Some(FieldIdx(9)));
        assert_eq!(mhs[0].method_idx(), None);
        assert!(!mhs[1].kind.is_field());
        assert_eq!(mhs[1].kind.smali_name(), "invoke-static");
        assert_eq!(mhs[1].method_idx(), Some(MethodIdx(10)));

        // type_list
        assert!(read_type_list(&buf, Endian::Little, 0).unwrap().is_empty());
        let tl_off = buf.len() as u32;
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&11u16.to_le_bytes());
        buf.extend_from_slice(&12u16.to_le_bytes());
        assert_eq!(
            read_type_list(&buf, Endian::Little, tl_off).unwrap(),
            vec![TypeIdx(11), TypeIdx(12)]
        );
    }

    #[test]
    fn method_handle_invalid_kind_errors() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&9u16.to_le_bytes());
        buf.extend_from_slice(&[0u8; 6]);
        let err = read_method_handles(&buf, Endian::Little, 1, 0).unwrap_err();
        assert_eq!(err.kind, DexErrorKind::InvalidData);
    }

    #[test]
    fn truncated_table_errors() {
        let buf = [0u8; 3];
        let err = read_string_ids(&buf, Endian::Little, 1, 0).unwrap_err();
        assert_eq!(err.kind, DexErrorKind::UnexpectedEof);
    }
}
