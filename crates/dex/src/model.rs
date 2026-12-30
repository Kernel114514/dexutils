//! Version-agnostic semantic model and high-level entry points for parsed DEX files.
//!
//! Downstream layers (such as `dexutils-smali` and future decompiler IR passes)
//! should consume [`DexContainer`], [`DexModule`], and the structs in this module
//! rather than reading raw wire offsets or binary tables directly. All metadata
//! from wire parsing that later layers may need (DEX version, endianness,
//! `v041` container provenance, `hiddenapi` raw flags, debug events, code-unit
//! offsets, and typed table indices) is preserved cleanly here.

use std::collections::BTreeMap;

use crate::annotations::{
    AnnotationItem, read_annotation_set, read_annotation_set_ref_list, read_annotations_directory,
};
use crate::class_data::read_class_data;
use crate::code::{TryBlock, read_code_item};
use crate::container::{HeaderEntry, ParseOptions, parse_container_headers};
use crate::debug_info::{DebugEvent, read_debug_info};
use crate::encoded_value::{EncodedValue, read_encoded_array_item};
use crate::error::{DexError, DexErrorKind, DexResult};
use crate::hiddenapi::{read_class_hiddenapi_flags, read_hiddenapi_section};
use crate::ids::{
    MethodHandleKind, read_call_site_ids, read_class_defs, read_field_ids, read_method_handles,
    read_method_ids, read_proto_ids, read_string_ids, read_type_ids, read_type_list,
};
use crate::instruction::{DecodedInstruction, decode_instructions};
use crate::map::{MapItemType, MapList};
use crate::mutf8::{Mutf8String, read_string_data_item};
use crate::reader::{ByteReader, Endian};
use crate::types::{
    AccessFlags, CallSiteIdx, ClassIdx, FieldIdx, HiddenApiFlags, MethodHandleIdx, MethodIdx,
    ProtoIdx, StringIdx, TypeIdx,
};
use crate::version::DexVersion;

/// Provenance metadata passed down from wire parsing for a single logical DEX file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexProvenance {
    /// DEX format version (`035`–`041`).
    pub version: DexVersion,
    /// Byte order declared by `endian_tag`.
    pub endian: Endian,
    /// Index of this logical DEX entry within its physical container (`0` for standalone DEX).
    pub entry_index: usize,
    /// Byte offset of this logical DEX header inside the physical container.
    pub header_offset: u32,
    /// Logical size of this DEX entry (`file_size`).
    pub file_size: u32,
    /// Total physical container size (equals `file_size` for `v035`–`v040`).
    pub container_size: u32,
    /// Result of Adler-32 checksum verification, if requested.
    pub checksum_valid: Option<bool>,
    /// Result of SHA-1 signature verification, if requested.
    pub signature_valid: Option<bool>,
    /// Original `map_list` item count.
    pub map_item_count: usize,
}

/// Non-fatal parsing warning recorded for malformed/obfuscated constructs that
/// were recovered losslessly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexWarning {
    /// Optional byte offset associated with the warning.
    pub offset: Option<usize>,
    /// Human-readable description.
    pub message: String,
}

/// Parsed physical DEX file containing one or more logical [`DexModule`]s.
///
/// For standard DEX `v035`–`v040`, `modules.len() == 1`. For `v041` container
/// DEX files, every concatenated logical DEX entry is parsed in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexContainer {
    /// Logical DEX modules in container order.
    pub modules: Vec<DexModule>,
}

impl DexContainer {
    /// Parses all logical DEX modules in `bytes` using default verification options.
    pub fn parse(bytes: &[u8]) -> DexResult<Self> {
        Self::parse_with_options(bytes, &ParseOptions::default())
    }

    /// Parses all logical DEX modules in `bytes` with configurable verification options.
    pub fn parse_with_options(bytes: &[u8], options: &ParseOptions) -> DexResult<Self> {
        let entries = parse_container_headers(bytes, options)?;
        let mut modules = Vec::with_capacity(entries.len());
        for entry in entries {
            modules.push(DexModule::from_header_entry(bytes, entry)?);
        }
        Ok(Self { modules })
    }

    /// Parses only the logical DEX entry at `entry_index` without fully resolving
    /// other entries in a `v041` container.
    pub fn parse_entry(
        bytes: &[u8],
        entry_index: usize,
        options: &ParseOptions,
    ) -> DexResult<DexModule> {
        let entries = parse_container_headers(bytes, options)?;
        let entry = entries.into_iter().nth(entry_index).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("DEX container entry index {entry_index} out of bounds"),
            )
        })?;
        DexModule::from_header_entry(bytes, entry)
    }

    /// Returns the primary (first) logical DEX module, if present.
    pub fn primary(&self) -> Option<&DexModule> {
        self.modules.first()
    }
}

/// Fully parsed, pool-indexed semantic model of a single logical DEX file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexModule {
    /// Wire-layer provenance passed downstream.
    pub provenance: DexProvenance,
    /// String pool indexed by [`StringIdx`].
    pub strings: Vec<Mutf8String>,
    /// Type descriptors indexed by [`TypeIdx`] (descriptor string index).
    pub types: Vec<StringIdx>,
    /// Method prototypes indexed by [`ProtoIdx`].
    pub protos: Vec<ProtoDef>,
    /// Field references indexed by [`FieldIdx`].
    pub fields: Vec<FieldRef>,
    /// Method references indexed by [`MethodIdx`].
    pub methods: Vec<MethodRef>,
    /// Call-site entries (`v038+`) indexed by [`CallSiteIdx`].
    pub call_sites: Vec<CallSiteDef>,
    /// Method handles (`v038+`) indexed by [`MethodHandleIdx`].
    pub method_handles: Vec<MethodHandleDef>,
    /// Class definitions indexed by [`ClassIdx`].
    pub classes: Vec<ClassDef>,
    /// Whether the module contained a `hiddenapi_class_data_item` section (`0xF000`).
    pub has_hiddenapi_section: bool,
    /// Non-fatal warnings encountered while decoding.
    pub warnings: Vec<DexWarning>,
}

/// Method prototype entry using typed pool indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtoDef {
    /// Shorty descriptor string index.
    pub shorty_idx: StringIdx,
    /// Return type index.
    pub return_type_idx: TypeIdx,
    /// Parameter type indices in declaration order.
    pub parameters: Vec<TypeIdx>,
}

/// Field reference entry using typed pool indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldRef {
    /// Defining class type index.
    pub class_idx: TypeIdx,
    /// Field type index.
    pub type_idx: TypeIdx,
    /// Field name string index.
    pub name_idx: StringIdx,
}

/// Method reference entry using typed pool indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodRef {
    /// Defining class type index.
    pub class_idx: TypeIdx,
    /// Method prototype index.
    pub proto_idx: ProtoIdx,
    /// Method name string index.
    pub name_idx: StringIdx,
}

/// Resolved `method_handle_item` (`v038+`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodHandleDef {
    /// Handle behavior kind.
    pub kind: MethodHandleKind,
    /// Target field or method reference.
    pub member: MethodHandleMember,
}

/// Target member of a [`MethodHandleDef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodHandleMember {
    /// Field reference (for `STATIC_PUT`, `STATIC_GET`, `INSTANCE_PUT`, `INSTANCE_GET`).
    Field(FieldIdx),
    /// Method reference (for `INVOKE_*`).
    Method(MethodIdx),
}

/// Resolved `call_site_id_item` (`v038+`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSiteDef {
    /// Synthetic call-site name (e.g., `call_site_0`), generated by index for smali parity.
    pub name: String,
    /// Bootstrap linker method handle.
    pub bootstrap_method: MethodHandleIdx,
    /// Invoked method name string index.
    pub method_name_idx: StringIdx,
    /// Invoked method prototype index.
    pub method_proto_idx: ProtoIdx,
    /// Extra bootstrap arguments passed to the linker method.
    pub extra_args: Vec<EncodedValue>,
}

/// Class definition with resolved annotations, fields, methods, and provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassDef {
    /// Index of this class in `DexModule::classes`.
    pub class_def_idx: ClassIdx,
    /// Class descriptor type index.
    pub type_idx: TypeIdx,
    /// Class access flags.
    pub access_flags: AccessFlags,
    /// Optional superclass type index (`None` for `Ljava/lang/Object;` or interface root).
    pub superclass_idx: Option<TypeIdx>,
    /// Implemented/extended interface type indices in declaration order.
    pub interfaces: Vec<TypeIdx>,
    /// Optional source file name string index.
    pub source_file_idx: Option<StringIdx>,
    /// Class-level annotations.
    pub annotations: Vec<AnnotationItem>,
    /// Static fields in declaration order.
    pub static_fields: Vec<FieldDef>,
    /// Instance fields in declaration order.
    pub instance_fields: Vec<FieldDef>,
    /// Direct methods (`<init>`, `<clinit>`, `private`, `static`).
    pub direct_methods: Vec<MethodDef>,
    /// Virtual methods.
    pub virtual_methods: Vec<MethodDef>,
}

/// Field definition within a [`ClassDef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDef {
    /// Field reference index in `DexModule::fields`.
    pub field_idx: FieldIdx,
    /// Field access flags.
    pub access_flags: AccessFlags,
    /// Optional raw `hiddenapi_class_data_item` flags (`v039+` bootclasspath DEX).
    pub hiddenapi: Option<HiddenApiFlags>,
    /// Optional static field initializer value.
    pub initial_value: Option<EncodedValue>,
    /// Field-level annotations.
    pub annotations: Vec<AnnotationItem>,
}

/// Method definition within a [`ClassDef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodDef {
    /// Method reference index in `DexModule::methods`.
    pub method_idx: MethodIdx,
    /// Method access flags.
    pub access_flags: AccessFlags,
    /// Optional raw `hiddenapi_class_data_item` flags (`v039+` bootclasspath DEX).
    pub hiddenapi: Option<HiddenApiFlags>,
    /// Method-level annotations.
    pub annotations: Vec<AnnotationItem>,
    /// Per-parameter annotations (outer index corresponds to parameter position).
    pub parameter_annotations: Vec<Vec<AnnotationItem>>,
    /// Per-parameter debug names from `debug_info_item`, if present.
    pub parameter_names: Vec<Option<StringIdx>>,
    /// Method body (`code_item`), absent for `abstract` / `native` methods.
    pub body: Option<MethodBody>,
}

/// Decoded method body (`code_item` + `debug_info_item`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodBody {
    /// Total registers used by this method.
    pub registers_size: u16,
    /// Incoming argument register count (includes implicit `this` for instance methods).
    pub ins_size: u16,
    /// Outgoing argument register count.
    pub outs_size: u16,
    /// Total code-unit length of the instruction stream.
    pub insns_size: u32,
    /// Decoded instructions and payload pseudo-instructions.
    pub instructions: Vec<DecodedInstruction>,
    /// Try/catch/catchall blocks.
    pub try_blocks: Vec<TryBlock>,
    /// Starting line number from `debug_info_item`, if present.
    pub line_start: Option<u32>,
    /// Decoded debug state-machine events.
    pub debug_events: Vec<DebugEvent>,
}

impl DexModule {
    /// Parses the first logical DEX module from `bytes` using default verification options.
    pub fn parse_first(bytes: &[u8]) -> DexResult<Self> {
        DexContainer::parse_entry(bytes, 0, &ParseOptions::default())
    }

    /// Parses the first logical DEX module with explicit [`ParseOptions`].
    pub fn parse_first_with_options(bytes: &[u8], options: &ParseOptions) -> DexResult<Self> {
        DexContainer::parse_entry(bytes, 0, options)
    }

    fn from_header_entry(bytes: &[u8], entry: HeaderEntry) -> DexResult<Self> {
        let header = entry.header;
        let endian = header.endian;
        let (_, range_end) = header.data_range();
        let data_slice = bytes.get(..range_end).ok_or_else(|| {
            DexError::at(
                DexErrorKind::UnexpectedEof,
                range_end,
                "DEX data range exceeds physical buffer length",
            )
        })?;

        let map_list = MapList::parse(data_slice, endian, header.map_off)?;
        let mut warnings = Vec::new();

        // Strings
        let raw_strings = read_string_ids(
            data_slice,
            endian,
            header.string_ids_size,
            header.string_ids_off,
        )?;
        let mut strings = Vec::with_capacity(raw_strings.len());
        let mut str_reader = ByteReader::new(data_slice, endian);
        for raw_id in raw_strings {
            let (s, warn) =
                read_string_data_item(&mut str_reader, raw_id.string_data_off as usize)?;
            if let Some(message) = warn {
                warnings.push(DexWarning {
                    offset: Some(raw_id.string_data_off as usize),
                    message,
                });
            }
            strings.push(s);
        }

        // Types
        let raw_types = read_type_ids(
            data_slice,
            endian,
            header.type_ids_size,
            header.type_ids_off,
        )?;
        let types: Vec<StringIdx> = raw_types.into_iter().map(|t| t.descriptor_idx).collect();

        // Protos
        let raw_protos = read_proto_ids(
            data_slice,
            endian,
            header.proto_ids_size,
            header.proto_ids_off,
        )?;
        let mut protos = Vec::with_capacity(raw_protos.len());
        for p in raw_protos {
            let parameters = read_type_list(data_slice, endian, p.parameters_off)?;
            protos.push(ProtoDef {
                shorty_idx: p.shorty_idx,
                return_type_idx: p.return_type_idx,
                parameters,
            });
        }

        // Fields
        let raw_fields = read_field_ids(
            data_slice,
            endian,
            header.field_ids_size,
            header.field_ids_off,
        )?;
        let fields: Vec<FieldRef> = raw_fields
            .into_iter()
            .map(|f| FieldRef {
                class_idx: f.class_idx,
                type_idx: f.type_idx,
                name_idx: f.name_idx,
            })
            .collect();

        // Methods
        let raw_methods = read_method_ids(
            data_slice,
            endian,
            header.method_ids_size,
            header.method_ids_off,
        )?;
        let methods: Vec<MethodRef> = raw_methods
            .into_iter()
            .map(|m| MethodRef {
                class_idx: m.class_idx,
                proto_idx: m.proto_idx,
                name_idx: m.name_idx,
            })
            .collect();

        // Optional v038+ call sites and method handles (from map_list)
        let method_handles = if let Some(mh_item) = map_list.find(MapItemType::MethodHandleItem) {
            let raw_handles =
                read_method_handles(data_slice, endian, mh_item.size, mh_item.offset)?;
            raw_handles
                .into_iter()
                .map(|mh| {
                    let member = if mh.kind.is_field() {
                        MethodHandleMember::Field(FieldIdx(u32::from(mh.field_or_method_id)))
                    } else {
                        MethodHandleMember::Method(MethodIdx(u32::from(mh.field_or_method_id)))
                    };
                    MethodHandleDef {
                        kind: mh.kind,
                        member,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let call_sites = if let Some(cs_item) = map_list.find(MapItemType::CallSiteIdItem) {
            let raw_cs = read_call_site_ids(data_slice, endian, cs_item.size, cs_item.offset)?;
            let mut out = Vec::with_capacity(raw_cs.len());
            for (idx, cs) in raw_cs.into_iter().enumerate() {
                let items = read_encoded_array_item(data_slice, endian, cs.call_site_off)?;
                if items.len() < 3 {
                    return Err(DexError::at(
                        DexErrorKind::InvalidData,
                        cs.call_site_off as usize,
                        format!(
                            "call_site_item {idx} expected at least 3 elements, got {}",
                            items.len()
                        ),
                    ));
                }
                let bootstrap_method = match items[0] {
                    EncodedValue::MethodHandle(h) => h,
                    _ => {
                        return Err(DexError::at(
                            DexErrorKind::InvalidData,
                            cs.call_site_off as usize,
                            format!("call_site_item {idx} element 0 is not a method handle"),
                        ));
                    }
                };
                let method_name_idx = match items[1] {
                    EncodedValue::String(s) => s,
                    _ => {
                        return Err(DexError::at(
                            DexErrorKind::InvalidData,
                            cs.call_site_off as usize,
                            format!("call_site_item {idx} element 1 is not a string"),
                        ));
                    }
                };
                let method_proto_idx = match items[2] {
                    EncodedValue::MethodType(p) => p,
                    _ => {
                        return Err(DexError::at(
                            DexErrorKind::InvalidData,
                            cs.call_site_off as usize,
                            format!("call_site_item {idx} element 2 is not a method type"),
                        ));
                    }
                };
                let extra_args = items.into_iter().skip(3).collect();
                out.push(CallSiteDef {
                    name: format!("call_site_{idx}"),
                    bootstrap_method,
                    method_name_idx,
                    method_proto_idx,
                    extra_args,
                });
            }
            out
        } else {
            Vec::new()
        };

        // Optional hiddenapi_class_data_item (0xF000)
        let hiddenapi_section =
            if let Some(ha_item) = map_list.find(MapItemType::HiddenapiClassDataItem) {
                Some(read_hiddenapi_section(
                    data_slice,
                    endian,
                    ha_item.offset,
                    header.class_defs_size,
                )?)
            } else {
                None
            };
        let has_hiddenapi_section = hiddenapi_section.is_some();

        // Class definitions
        let raw_classes = read_class_defs(
            data_slice,
            endian,
            header.class_defs_size,
            header.class_defs_off,
        )?;
        let mut classes = Vec::with_capacity(raw_classes.len());
        for (class_idx_usize, raw_cls) in raw_classes.into_iter().enumerate() {
            let interfaces = read_type_list(data_slice, endian, raw_cls.interfaces_off)?;
            let ann_dir = read_annotations_directory(data_slice, endian, raw_cls.annotations_off)?;
            let class_annotations =
                read_annotation_set(data_slice, endian, ann_dir.class_annotations_off)?;

            let mut field_ann_map: BTreeMap<FieldIdx, Vec<AnnotationItem>> = BTreeMap::new();
            for (f_idx, off) in ann_dir.field_annotations {
                field_ann_map.insert(f_idx, read_annotation_set(data_slice, endian, off)?);
            }
            let mut method_ann_map: BTreeMap<MethodIdx, Vec<AnnotationItem>> = BTreeMap::new();
            for (m_idx, off) in ann_dir.method_annotations {
                method_ann_map.insert(m_idx, read_annotation_set(data_slice, endian, off)?);
            }
            let mut param_ann_map: BTreeMap<MethodIdx, Vec<Vec<AnnotationItem>>> = BTreeMap::new();
            for (m_idx, off) in ann_dir.parameter_annotations {
                param_ann_map.insert(
                    m_idx,
                    read_annotation_set_ref_list(data_slice, endian, off)?,
                );
            }

            let class_data = read_class_data(data_slice, endian, raw_cls.class_data_off)?;
            let static_values =
                read_encoded_array_item(data_slice, endian, raw_cls.static_values_off)?;

            let class_hiddenapi = if let Some(section) = hiddenapi_section.as_ref() {
                read_class_hiddenapi_flags(
                    data_slice,
                    endian,
                    section,
                    class_idx_usize,
                    class_data.static_fields.len(),
                    class_data.instance_fields.len(),
                    class_data.direct_methods.len(),
                    class_data.virtual_methods.len(),
                )?
            } else {
                None
            };

            let static_fields = class_data
                .static_fields
                .into_iter()
                .enumerate()
                .map(|(i, ef)| FieldDef {
                    field_idx: ef.field_idx,
                    access_flags: ef.access_flags,
                    hiddenapi: class_hiddenapi
                        .as_ref()
                        .and_then(|h| h.static_fields.get(i).copied()),
                    initial_value: static_values.get(i).cloned(),
                    annotations: field_ann_map.remove(&ef.field_idx).unwrap_or_default(),
                })
                .collect();

            let instance_fields = class_data
                .instance_fields
                .into_iter()
                .enumerate()
                .map(|(i, ef)| FieldDef {
                    field_idx: ef.field_idx,
                    access_flags: ef.access_flags,
                    hiddenapi: class_hiddenapi
                        .as_ref()
                        .and_then(|h| h.instance_fields.get(i).copied()),
                    initial_value: None,
                    annotations: field_ann_map.remove(&ef.field_idx).unwrap_or_default(),
                })
                .collect();

            let direct_methods = build_methods(
                data_slice,
                endian,
                class_data.direct_methods,
                class_hiddenapi
                    .as_ref()
                    .map(|h| h.direct_methods.as_slice()),
                &mut method_ann_map,
                &mut param_ann_map,
            )?;

            let virtual_methods = build_methods(
                data_slice,
                endian,
                class_data.virtual_methods,
                class_hiddenapi
                    .as_ref()
                    .map(|h| h.virtual_methods.as_slice()),
                &mut method_ann_map,
                &mut param_ann_map,
            )?;

            let class_def_idx = u32::try_from(class_idx_usize).map_err(|_| {
                DexError::new(DexErrorKind::Overflow, "class_defs index exceeds u32")
            })?;

            classes.push(ClassDef {
                class_def_idx: ClassIdx(class_def_idx),
                type_idx: raw_cls.class_idx,
                access_flags: raw_cls.access_flags,
                superclass_idx: raw_cls.superclass_idx,
                interfaces,
                source_file_idx: raw_cls.source_file_idx,
                annotations: class_annotations,
                static_fields,
                instance_fields,
                direct_methods,
                virtual_methods,
            });
        }

        let provenance = DexProvenance {
            version: header.version,
            endian: header.endian,
            entry_index: entry.entry_index,
            header_offset: header.header_offset,
            file_size: header.file_size,
            container_size: header.container_size,
            checksum_valid: entry.checksum_valid,
            signature_valid: entry.signature_valid,
            map_item_count: map_list.items.len(),
        };

        Ok(Self {
            provenance,
            strings,
            types,
            protos,
            fields,
            methods,
            call_sites,
            method_handles,
            classes,
            has_hiddenapi_section,
            warnings,
        })
    }

    /// Looks up a string by typed [`StringIdx`].
    pub fn string(&self, idx: StringIdx) -> DexResult<&Mutf8String> {
        self.strings.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("string index {} out of bounds", idx.0),
            )
        })
    }

    /// Looks up a type descriptor string by typed [`TypeIdx`].
    pub fn type_desc(&self, idx: TypeIdx) -> DexResult<&Mutf8String> {
        let str_idx = *self.types.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("type index {} out of bounds", idx.0),
            )
        })?;
        self.string(str_idx)
    }

    /// Looks up a prototype by typed [`ProtoIdx`].
    pub fn proto(&self, idx: ProtoIdx) -> DexResult<&ProtoDef> {
        self.protos.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("proto index {} out of bounds", idx.0),
            )
        })
    }

    /// Looks up a field reference by typed [`FieldIdx`].
    pub fn field(&self, idx: FieldIdx) -> DexResult<&FieldRef> {
        self.fields.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("field index {} out of bounds", idx.0),
            )
        })
    }

    /// Looks up a method reference by typed [`MethodIdx`].
    pub fn method(&self, idx: MethodIdx) -> DexResult<&MethodRef> {
        self.methods.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("method index {} out of bounds", idx.0),
            )
        })
    }

    /// Looks up a call site by typed [`CallSiteIdx`].
    pub fn call_site(&self, idx: CallSiteIdx) -> DexResult<&CallSiteDef> {
        self.call_sites.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("call site index {} out of bounds", idx.0),
            )
        })
    }

    /// Looks up a method handle by typed [`MethodHandleIdx`].
    pub fn method_handle(&self, idx: MethodHandleIdx) -> DexResult<&MethodHandleDef> {
        self.method_handles.get(idx.index()).ok_or_else(|| {
            DexError::new(
                DexErrorKind::InvalidIndex,
                format!("method handle index {} out of bounds", idx.0),
            )
        })
    }
}

fn build_methods(
    data_slice: &[u8],
    endian: Endian,
    raw_methods: Vec<crate::class_data::EncodedMethod>,
    hiddenapi_slice: Option<&[HiddenApiFlags]>,
    method_ann_map: &mut BTreeMap<MethodIdx, Vec<AnnotationItem>>,
    param_ann_map: &mut BTreeMap<MethodIdx, Vec<Vec<AnnotationItem>>>,
) -> DexResult<Vec<MethodDef>> {
    let mut out = Vec::with_capacity(raw_methods.len());
    for (i, em) in raw_methods.into_iter().enumerate() {
        let (parameter_names, body) = if em.code_off == 0 {
            (Vec::new(), None)
        } else {
            let raw_code = read_code_item(data_slice, endian, em.code_off)?;
            let instructions = decode_instructions(&raw_code.insns, endian)?;
            let (line_start, param_names, debug_events) = if raw_code.debug_info_off == 0 {
                (None, Vec::new(), Vec::new())
            } else {
                let dbg = read_debug_info(data_slice, endian, raw_code.debug_info_off)?;
                (Some(dbg.line_start), dbg.parameter_names, dbg.events)
            };
            let insns_size = u32::try_from(raw_code.insns.len())
                .map_err(|_| DexError::new(DexErrorKind::Overflow, "insns_size exceeds u32"))?;
            (
                param_names,
                Some(MethodBody {
                    registers_size: raw_code.registers_size,
                    ins_size: raw_code.ins_size,
                    outs_size: raw_code.outs_size,
                    insns_size,
                    instructions,
                    try_blocks: raw_code.tries,
                    line_start,
                    debug_events,
                }),
            )
        };

        out.push(MethodDef {
            method_idx: em.method_idx,
            access_flags: em.access_flags,
            hiddenapi: hiddenapi_slice.and_then(|s| s.get(i).copied()),
            annotations: method_ann_map.remove(&em.method_idx).unwrap_or_default(),
            parameter_annotations: param_ann_map.remove(&em.method_idx).unwrap_or_default(),
            parameter_names,
            body,
        });
    }
    Ok(out)
}
