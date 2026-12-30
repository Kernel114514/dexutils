//! Smali disassembly backend for `dexutils`.

pub mod accessor;
pub mod class_writer;
pub mod emitter;
pub mod escape;
pub mod format;
pub mod java_float;
pub mod method_item;
pub mod options;
pub mod path;

pub use emitter::{EmitStats, emit_container, emit_module, emit_module_to_dir};
pub use options::SmaliOptions;
