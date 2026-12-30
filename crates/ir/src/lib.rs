//! Backend-agnostic register TAC IR, CFG, dominators, sparse SSA,
//! type inference, generic signature parsing, and compiler provenance.

pub mod arena;
pub mod cfg;
pub mod debug_apply;
pub mod diagnostics;
pub mod dom;
pub mod hierarchy;
pub mod lift;
pub mod provenance;
pub mod signature;
pub mod ssa;
pub mod type_lattice;
pub mod type_solver;

pub use arena::{Arena, BlockId, ExcRegionId, InstId, LocalId, SsaId};
pub use cfg::{BasicBlock, Cfg, EdgeKind, ExceptionHandlerEdge, ExceptionRegion};
pub use diagnostics::{Diagnostic, DiagnosticSeverity, DiagnosticSink};
pub use dom::{DomInfo, NaturalLoop, PostDom};
pub use hierarchy::{TypeHierarchy, core_jdk_hierarchy};
pub use lift::{TacFunc, TacInst, TacOp, TacResult, TacSwitchEntry};
pub use provenance::{CompilationMode, CompilerMarker, CompilerProvenance, CompilerTool, R8Mode};
pub use signature::{ClassSignature, FieldSignature, GenericType, MethodSignature, TypeParam};
pub use ssa::{SsaFunc, SsaInst, SsaOp, SsaPhi, SsaValue};
pub use type_lattice::{IrType, UnknownKind};
pub use type_solver::{TypedSsaFunc, infer_types};
