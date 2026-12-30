//! Parser for the DEX `map_list` section.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::reader::{ByteReader, Endian};

/// Section type codes appearing in a DEX `map_item`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapItemType {
    /// `TYPE_HEADER_ITEM` (`0x0000`).
    HeaderItem,
    /// `TYPE_STRING_ID_ITEM` (`0x0001`).
    StringIdItem,
    /// `TYPE_TYPE_ID_ITEM` (`0x0002`).
    TypeIdItem,
    /// `TYPE_PROTO_ID_ITEM` (`0x0003`).
    ProtoIdItem,
    /// `TYPE_FIELD_ID_ITEM` (`0x0004`).
    FieldIdItem,
    /// `TYPE_METHOD_ID_ITEM` (`0x0005`).
    MethodIdItem,
    /// `TYPE_CLASS_DEF_ITEM` (`0x0006`).
    ClassDefItem,
    /// `TYPE_CALL_SITE_ID_ITEM` (`0x0007`).
    CallSiteIdItem,
    /// `TYPE_METHOD_HANDLE_ITEM` (`0x0008`).
    MethodHandleItem,
    /// `TYPE_MAP_LIST` (`0x1000`).
    MapList,
    /// `TYPE_TYPE_LIST` (`0x1001`).
    TypeList,
    /// `TYPE_ANNOTATION_SET_REF_LIST` (`0x1002`).
    AnnotationSetRefList,
    /// `TYPE_ANNOTATION_SET_ITEM` (`0x1003`).
    AnnotationSetItem,
    /// `TYPE_CLASS_DATA_ITEM` (`0x2000`).
    ClassDataItem,
    /// `TYPE_CODE_ITEM` (`0x2001`).
    CodeItem,
    /// `TYPE_STRING_DATA_ITEM` (`0x2002`).
    StringDataItem,
    /// `TYPE_DEBUG_INFO_ITEM` (`0x2003`).
    DebugInfoItem,
    /// `TYPE_ANNOTATION_ITEM` (`0x2004`).
    AnnotationItem,
    /// `TYPE_ENCODED_ARRAY_ITEM` (`0x2005`).
    EncodedArrayItem,
    /// `TYPE_ANNOTATIONS_DIRECTORY_ITEM` (`0x2006`).
    AnnotationsDirectoryItem,
    /// `TYPE_HIDDENAPI_CLASS_DATA_ITEM` (`0xF000`).
    HiddenapiClassDataItem,
    /// Unrecognized map item type code.
    Unknown(u16),
}

impl MapItemType {
    /// Converts a raw `u16` map type code into a [`MapItemType`].
    pub const fn from_u16(code: u16) -> Self {
        match code {
            0x0000 => Self::HeaderItem,
            0x0001 => Self::StringIdItem,
            0x0002 => Self::TypeIdItem,
            0x0003 => Self::ProtoIdItem,
            0x0004 => Self::FieldIdItem,
            0x0005 => Self::MethodIdItem,
            0x0006 => Self::ClassDefItem,
            0x0007 => Self::CallSiteIdItem,
            0x0008 => Self::MethodHandleItem,
            0x1000 => Self::MapList,
            0x1001 => Self::TypeList,
            0x1002 => Self::AnnotationSetRefList,
            0x1003 => Self::AnnotationSetItem,
            0x2000 => Self::ClassDataItem,
            0x2001 => Self::CodeItem,
            0x2002 => Self::StringDataItem,
            0x2003 => Self::DebugInfoItem,
            0x2004 => Self::AnnotationItem,
            0x2005 => Self::EncodedArrayItem,
            0x2006 => Self::AnnotationsDirectoryItem,
            0xF000 => Self::HiddenapiClassDataItem,
            other => Self::Unknown(other),
        }
    }

    /// Returns the raw `u16` code for this map item type.
    pub const fn as_u16(self) -> u16 {
        match self {
            Self::HeaderItem => 0x0000,
            Self::StringIdItem => 0x0001,
            Self::TypeIdItem => 0x0002,
            Self::ProtoIdItem => 0x0003,
            Self::FieldIdItem => 0x0004,
            Self::MethodIdItem => 0x0005,
            Self::ClassDefItem => 0x0006,
            Self::CallSiteIdItem => 0x0007,
            Self::MethodHandleItem => 0x0008,
            Self::MapList => 0x1000,
            Self::TypeList => 0x1001,
            Self::AnnotationSetRefList => 0x1002,
            Self::AnnotationSetItem => 0x1003,
            Self::ClassDataItem => 0x2000,
            Self::CodeItem => 0x2001,
            Self::StringDataItem => 0x2002,
            Self::DebugInfoItem => 0x2003,
            Self::AnnotationItem => 0x2004,
            Self::EncodedArrayItem => 0x2005,
            Self::AnnotationsDirectoryItem => 0x2006,
            Self::HiddenapiClassDataItem => 0xF000,
            Self::Unknown(other) => other,
        }
    }
}

/// Single entry in a DEX `map_list`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapItem {
    /// Type of section described by this entry.
    pub item_type: MapItemType,
    /// Reserved unused field (typically `0`).
    pub unused: u16,
    /// Number of items present at `offset`.
    pub size: u32,
    /// Byte offset of this section relative to physical file/container start.
    pub offset: u32,
}

/// Parsed DEX `map_list`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapList {
    /// Ordered list of map entries.
    pub items: Vec<MapItem>,
}

impl MapList {
    /// Parses a `map_list` located at `map_off` inside `bytes`.
    pub fn parse(bytes: &[u8], endian: Endian, map_off: u32) -> DexResult<Self> {
        if map_off == 0 {
            return Err(DexError::at(
                DexErrorKind::InvalidMap,
                0,
                "map_off must be non-zero",
            ));
        }
        if !map_off.is_multiple_of(4) {
            return Err(DexError::at(
                DexErrorKind::InvalidAlignment,
                map_off as usize,
                format!("map_off {map_off:#x} is not 4-byte aligned"),
            ));
        }

        let mut r = ByteReader::with_pos(bytes, map_off as usize, endian)?;
        let count = r.read_u32()?;
        let entries_bytes = (count as usize).checked_mul(12).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                map_off as usize,
                "map_list size overflows",
            )
        })?;
        if entries_bytes > r.remaining() {
            return Err(DexError::at(
                DexErrorKind::InvalidMap,
                map_off as usize,
                format!(
                    "map_list declares {count} items ({entries_bytes} bytes), only {} bytes remain",
                    r.remaining()
                ),
            ));
        }

        let mut items = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let raw_type = r.read_u16()?;
            let unused = r.read_u16()?;
            let size = r.read_u32()?;
            let offset = r.read_u32()?;
            items.push(MapItem {
                item_type: MapItemType::from_u16(raw_type),
                unused,
                size,
                offset,
            });
        }
        Ok(Self { items })
    }

    /// Finds the first map entry matching `item_type`.
    pub fn find(&self, item_type: MapItemType) -> Option<&MapItem> {
        self.items.iter().find(|item| item.item_type == item_type)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn parse_map_list_and_find() {
        let mut buf = vec![0u8; 4]; // padding so map_off = 4
        buf.extend_from_slice(&3u32.to_le_bytes()); // count = 3
        // Entry 0: HeaderItem
        buf.extend_from_slice(&0x0000u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        // Entry 1: HiddenapiClassDataItem
        buf.extend_from_slice(&0xF000u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0x100u32.to_le_bytes());
        // Entry 2: Unknown
        buf.extend_from_slice(&0xBEEFu16.to_le_bytes());
        buf.extend_from_slice(&7u16.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0x200u32.to_le_bytes());

        let map = MapList::parse(&buf, Endian::Little, 4).unwrap();
        assert_eq!(map.items.len(), 3);
        assert_eq!(map.find(MapItemType::HeaderItem).unwrap().offset, 0);
        assert_eq!(
            map.find(MapItemType::HiddenapiClassDataItem)
                .unwrap()
                .offset,
            0x100
        );
        let unk = map.find(MapItemType::Unknown(0xBEEF)).unwrap();
        assert_eq!(unk.item_type.as_u16(), 0xBEEF);
        assert_eq!(unk.unused, 7);
        assert_eq!(map.find(MapItemType::CodeItem), None);
    }

    #[test]
    fn reject_invalid_map() {
        let buf = [0u8; 8];
        assert_eq!(
            MapList::parse(&buf, Endian::Little, 0).unwrap_err().kind,
            DexErrorKind::InvalidMap
        );
        assert_eq!(
            MapList::parse(&buf, Endian::Little, 2).unwrap_err().kind,
            DexErrorKind::InvalidAlignment
        );
        let mut bad_count = [0u8; 8];
        bad_count[4..8].copy_from_slice(&10u32.to_le_bytes());
        assert_eq!(
            MapList::parse(&bad_count, Endian::Little, 4)
                .unwrap_err()
                .kind,
            DexErrorKind::InvalidMap
        );
    }
}
