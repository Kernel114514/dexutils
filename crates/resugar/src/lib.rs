//! Evidence-gated, reverse-order desugaring passes over DEX IR.
//!
//! Each pass verifies strict structural, flag, and bytecode preconditions
//! via [`InversePass::detect`] returning [`Proof::Proven`] or [`Proof::Absent`].
//! Ambiguous or lossy transforms are skipped cleanly without heuristics.

pub mod desugar;
pub mod ir_lower;
pub mod origin;
pub mod pass;
pub mod postlude;
pub mod witnesses;

pub use origin::{
    ClassOrigin, ClassOriginKind, ClassRelationKind, DirectOriginEvidence, OriginMap,
};
pub use pass::{InversePass, Proof, ResugarCtx, ResugarResult, ResugarState, run_resugar_pipeline};
pub use witnesses::{
    AssertionWitness, BackportWitness, BufferCastWitness, CondyWitness, EnumSwitchMapWitness,
    InterfaceCompanionWitness, LambdaCapture, LambdaWitness, NestBridgeKind, NestBridgeWitness,
    OutlinedHelperWitness, RecordWitness, StaticizedMethodWitness, StringConcatWitness,
    StringSwitchWitness, SyntheticMergeWitness, TwrWitness, TypeSwitchWitness,
};
