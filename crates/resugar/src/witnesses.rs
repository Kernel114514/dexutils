//! Strongly typed proof witnesses emitted by reverse-order resugaring passes.
//!
//! Each witness captures the exact program elements whose structural, flag, and
//! bytecode invariants were verified before any logical transformation is
//! recorded in [`crate::ResugarState`].

use std::collections::BTreeMap;

use dexutils_dex::types::{ClassIdx, FieldIdx, MethodIdx, TypeIdx};
use dexutils_ir::{BlockId, ExcRegionId, InstId, SsaId};

/// Witness proving a private interface method was staticized with an explicit
/// leading receiver parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticizedMethodWitness {
    /// Interface class definition owning the staticized method.
    pub interface_idx: ClassIdx,
    /// Staticized method reference index.
    pub method_idx: MethodIdx,
    /// Parameter slot carrying the explicit interface receiver (`0`).
    pub receiver_param: u16,
}

/// Witness proving a synthetic class was produced by horizontal merging with
/// an immutable integer class-id discriminator field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticMergeWitness {
    /// Merged synthetic class definition index.
    pub class_idx: ClassIdx,
    /// Immutable `int` discriminator field assigned during `<init>`.
    pub id_field: FieldIdx,
    /// Dispatch methods paired with `(case_id, target_arm_index)` mappings.
    pub dispatch_methods: Vec<(MethodIdx, Vec<(i32, usize)>)>,
}

/// Witness proving a static synthetic helper method is a pure outlined fragment
/// or throw helper eligible for inlining/elision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutlinedHelperWitness {
    /// Synthetic helper method index.
    pub method_idx: MethodIdx,
    /// Proven call sites `(caller_method, invoke_inst)`.
    pub call_sites: Vec<(MethodIdx, InstId)>,
    /// Whether the helper always terminates by throwing an exception.
    pub is_throw_helper: bool,
}

/// Witness proving a `hashCode()` switch dispatch implements Java `String`
/// switching with verified UTF-16 hash keys and literal equality checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringSwitchWitness {
    /// Method containing the lowered string switch.
    pub owner_method: MethodIdx,
    /// Basic block terminated by the hash-code `Switch` instruction.
    pub switch_block: BlockId,
    /// SSA value holding the switched `String` receiver.
    pub target_ssa: SsaId,
    /// Verified `(string_literal, target_case_block)` entries.
    pub cases: Vec<(String, BlockId)>,
    /// Default target block when no literal matches.
    pub default_block: BlockId,
}

/// Witness proving a synthetic `int[]` field encodes an enum `switch` lookup
/// table initialized strictly from `E.values().length` and `E.C.ordinal()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumSwitchMapWitness {
    /// Synthetic holder class defining the lookup array field.
    pub holder_class: ClassIdx,
    /// Static final synthetic `int[]` lookup table field.
    pub map_field: FieldIdx,
    /// Target enum class type index.
    pub enum_class: TypeIdx,
    /// Verified mapping from positive switch-table index to enum constant field.
    pub mapping: BTreeMap<i32, FieldIdx>,
    /// Call sites `(method, block)` indexing into `map_field`.
    pub call_sites: Vec<(MethodIdx, BlockId)>,
}

/// Witness proving a class uses a compiler-generated assertion-status field
/// initialized once from `!Cls.class.desiredAssertionStatus()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssertionWitness {
    /// Class owning the assertion-status field.
    pub owner_class: ClassIdx,
    /// Static final synthetic `boolean` field.
    pub field_idx: FieldIdx,
    /// Proven assertion guard sites `(method, block, guard_inst)`.
    pub guards: Vec<(MethodIdx, BlockId, InstId)>,
}

/// Exact member access forwarded by a nest-based access bridge method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NestBridgeKind {
    /// Instance field read (`iget`).
    InstanceGet(FieldIdx),
    /// Static field read (`sget`).
    StaticGet(FieldIdx),
    /// Instance field write (`iput`).
    InstancePut(FieldIdx),
    /// Static field write (`sput`).
    StaticPut(FieldIdx),
    /// Virtual or interface method forward.
    InvokeInstance(MethodIdx),
    /// Static method forward.
    InvokeStatic(MethodIdx),
    /// Direct/private method forward.
    InvokeDirect(MethodIdx),
    /// Package-private constructor taking a trailing empty synthetic tag class.
    ConstructorTag {
        /// Underlying private target constructor method.
        target_ctor: MethodIdx,
    },
}

/// Witness proving a synthetic bridge method strictly forwards a single
/// private member access or constructor invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestBridgeWitness {
    /// Synthetic bridge method index.
    pub bridge_method: MethodIdx,
    /// Proven forwarding operation.
    pub kind: NestBridgeKind,
    /// Methods observed invoking the bridge.
    pub callers: Vec<MethodIdx>,
}

/// Witness proving a static synthetic helper is semantically equivalent to a
/// standard-library backported API method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackportWitness {
    /// Synthetic backport helper method index.
    pub helper_method: MethodIdx,
    /// Canonical standard-library target descriptor (e.g. `"Ljava/util/Objects;->equals"`).
    pub canonical_target: String,
}

/// Witness proving a `java.nio.Buffer` covariant-return narrowing cast.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferCastWitness {
    /// Method containing the narrowing cast instruction.
    pub method_idx: MethodIdx,
    /// Instruction performing the `check-cast` / `CastRefine`.
    pub inst_id: InstId,
    /// Target `java.nio.Buffer` subclass type index.
    pub target_type: TypeIdx,
}

/// Witness proving a synthetic companion class holds lowered default and/or
/// static methods belonging to an interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceCompanionWitness {
    /// Synthetic companion class index.
    pub companion_class: ClassIdx,
    /// Corresponding interface class index.
    pub interface_class: ClassIdx,
    /// Pairs of `(companion_method, interface_default_method)`.
    pub default_methods: Vec<(MethodIdx, MethodIdx)>,
    /// Static methods hosted in the companion class.
    pub static_methods: Vec<MethodIdx>,
}

/// Captured immutable field forwarded into a desugared lambda class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LambdaCapture {
    /// Final instance field storing the captured value.
    pub field_idx: FieldIdx,
    /// Optional debug parameter/local name hint.
    pub name_hint: Option<String>,
    /// Field type index.
    pub field_type: TypeIdx,
}

/// Witness proving a synthetic class or `invoke-custom` call site represents a
/// lambda expression or method reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LambdaWitness {
    /// Desugared synthetic lambda class (`None` for native `invoke-custom` lambdas).
    pub synthetic_class: Option<ClassIdx>,
    /// Target single-abstract-method (SAM) interface type.
    pub sam_interface: TypeIdx,
    /// Target SAM method reference index.
    pub sam_method: MethodIdx,
    /// Underlying implementation method invoked by the lambda body.
    pub impl_method: MethodIdx,
    /// Whether the desugared class uses a stateless singleton static field.
    pub is_static_instance: bool,
    /// Captured values stored as final instance fields.
    pub captures: Vec<LambdaCapture>,
    /// Native `invoke-custom` call sites `(method, invoke_inst)`.
    pub invoke_custom_sites: Vec<(MethodIdx, InstId)>,
}

/// Witness proving a non-escaping `StringBuilder` chain or
/// `StringConcatFactory` call site represents string concatenation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringConcatWitness {
    /// Method containing the concatenation sequence.
    pub method_idx: MethodIdx,
    /// First instruction in the concatenation chain (or `invoke-custom` instruction).
    pub start_inst: InstId,
    /// Terminal instruction producing the resulting `String`.
    pub end_inst: InstId,
    /// Dynamic SSA operand values appended in order.
    pub parts: Vec<SsaId>,
    /// Literal constant segments interleaved with dynamic parts.
    pub const_parts: Vec<String>,
}

/// Witness proving a final class is a native or tag-desugared Java `record`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordWitness {
    /// Record class definition index.
    pub class_idx: ClassIdx,
    /// `true` if lowered via `Lcom/android/tools/r8/RecordTag;` instead of `Ljava/lang/Record;`.
    pub is_desugared_tag: bool,
    /// Record components paired as `(backing_field, accessor_method)`.
    pub components: Vec<(FieldIdx, MethodIdx)>,
    /// Canonical constructor method index.
    pub canonical_ctor: MethodIdx,
}

/// Witness proving a `SwitchBootstraps` type/enum switch lowered site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeSwitchWitness {
    /// Method containing the switch dispatch.
    pub method_idx: MethodIdx,
    /// Basic block containing the dispatch instruction.
    pub block_id: BlockId,
    /// `invoke-custom` instruction targeting `SwitchBootstraps`.
    pub switch_inst: InstId,
}

/// Witness proving a scoped, non-reassigned resource is managed by a
/// try-with-resources close/suppression sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwrWitness {
    /// Method containing the try-with-resources region.
    pub method_idx: MethodIdx,
    /// Optional synthetic `closeResource(Throwable, AutoCloseable)` helper.
    pub helper_method: Option<MethodIdx>,
    /// SSA value holding the managed resource instance.
    pub resource_ssa: SsaId,
    /// Protected exception region covering the resource scope.
    pub try_region: ExcRegionId,
}

/// Witness proving a synthetic holder class implements lazy-initialized
/// constant-dynamic (`condy`) caching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CondyWitness {
    /// Synthetic holder class defining the cached value.
    pub holder_class: ClassIdx,
    /// Accessor method returning the lazily initialized constant.
    pub method_idx: MethodIdx,
}
