//! Pure-Rust Android DEX (`035`–`041`, incl. `v041` container DEX) parser
//! and version-agnostic semantic model.

pub mod annotations;
pub mod checksum;
pub mod class_data;
pub mod code;
pub mod container;
pub mod debug_info;
pub mod encoded_value;
pub mod error;
pub mod header;
pub mod hiddenapi;
pub mod ids;
pub mod instruction;
pub mod leb128;
pub mod map;
pub mod model;
pub mod mutf8;
pub mod opcodes;
pub mod reader;
pub mod types;
pub mod version;

pub use container::{HeaderEntry, ParseOptions};
pub use error::{DexError, DexErrorKind, DexResult};
pub use model::{
    CallSiteDef, ClassDef, DexContainer, DexModule, DexProvenance, FieldDef, FieldRef, MethodBody,
    MethodDef, MethodHandleDef, MethodRef, ProtoDef,
};
pub use version::DexVersion;
