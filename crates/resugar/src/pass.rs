//! Inverse-pass framework, proof state, and reverse-order resugaring pipeline.

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::model::{ClassDef, DexModule, FieldDef, MethodDef, ProtoDef};
use dexutils_dex::types::{ClassIdx, FieldIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx};
use dexutils_ir::{
    BlockId, Cfg, CompilerProvenance, DiagnosticSink, InstId, SsaFunc, SsaId, SsaInst, SsaOp,
    TypeHierarchy, TypedSsaFunc,
};

use crate::desugar::{
    BackportedMethodPass, BufferCovariantReturnPass, ConstantDynamicPass,
    InterfaceMethodCompanionPass, LambdaPass, NestBasedAccessPass, RecordPass, StringConcatPass,
    TryWithResourcesPass, TypeSwitchPass,
};
use crate::ir_lower::{
    AssertionErrorTwoArgsPass, AssertionsPass, EnumSwitchMapPass, StringSwitchPass,
};
use crate::origin::OriginMap;
use crate::postlude::{
    OutlinedHelperPass, PrivateInterfaceMethodStaticizerPass, SyntheticHorizontalMergePass,
};
use crate::witnesses::{
    AssertionWitness, BackportWitness, BufferCastWitness, CondyWitness, EnumSwitchMapWitness,
    InterfaceCompanionWitness, LambdaWitness, NestBridgeWitness, OutlinedHelperWitness,
    RecordWitness, StaticizedMethodWitness, StringConcatWitness, StringSwitchWitness,
    SyntheticMergeWitness, TwrWitness, TypeSwitchWitness,
};

/// Result of attempting to prove an inverse transform precondition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Proof<W> {
    /// Structural, flag, and bytecode invariants were verified.
    Proven(W),
    /// Evidence was absent, incomplete, or ambiguous; no mutation may occur.
    Absent,
}

impl<W> Proof<W> {
    /// Returns `true` if the proof succeeded.
    #[inline]
    pub const fn is_proven(&self) -> bool {
        matches!(self, Self::Proven(_))
    }

    /// Returns `true` if no proof could be established.
    #[inline]
    pub const fn is_absent(&self) -> bool {
        matches!(self, Self::Absent)
    }

    /// Converts the proof into an `Option<W>`.
    #[inline]
    pub fn into_option(self) -> Option<W> {
        match self {
            Self::Proven(w) => Some(w),
            Self::Absent => None,
        }
    }
}

/// Evidence-gated pass that detects a lowering artifact and records its witness.
pub trait InversePass {
    /// Stable diagnostic identifier for this pass.
    fn name(&self) -> &'static str;

    /// Verified proof payload emitted by [`Self::detect`].
    type Witness;

    /// Inspects `ctx` read-only and returns [`Proof::Proven`] only when all
    /// required structural invariants hold without ambiguity.
    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness>;

    /// Applies the verified `witness` to `state`.
    fn apply(&self, state: &mut ResugarState, witness: Self::Witness);
}

/// Precomputed lookup tables shared across all inverse passes in one module run.
#[derive(Debug, Default)]
pub struct ResugarIndex<'a> {
    class_by_type: BTreeMap<TypeIdx, &'a ClassDef>,
    class_by_desc: BTreeMap<String, &'a ClassDef>,
    method_def: BTreeMap<MethodIdx, (&'a ClassDef, &'a MethodDef)>,
    field_def: BTreeMap<FieldIdx, (&'a ClassDef, &'a FieldDef)>,
    call_sites: BTreeMap<MethodIdx, Vec<(MethodIdx, InstId)>>,
}

impl<'a> ResugarIndex<'a> {
    /// Builds indexed lookups for classes, fields, methods, and invoke sites.
    pub fn build(module: &'a DexModule, typed_methods: &BTreeMap<MethodIdx, TypedSsaFunc>) -> Self {
        let mut class_by_type = BTreeMap::new();
        let mut class_by_desc = BTreeMap::new();
        let mut method_def = BTreeMap::new();
        let mut field_def = BTreeMap::new();
        for class in &module.classes {
            class_by_type.insert(class.type_idx, class);
            if let Ok(desc) = module.type_desc(class.type_idx) {
                class_by_desc.insert(desc.to_string_lossy(), class);
            }
            for f in class.static_fields.iter().chain(&class.instance_fields) {
                field_def.insert(f.field_idx, (class, f));
            }
            for m in class.direct_methods.iter().chain(&class.virtual_methods) {
                method_def.insert(m.method_idx, (class, m));
            }
        }
        let mut call_sites: BTreeMap<MethodIdx, Vec<(MethodIdx, InstId)>> = BTreeMap::new();
        for (&caller, typed) in typed_methods {
            for (inst_id, inst) in typed.ssa.insts.iter() {
                if let SsaOp::Invoke {
                    method: Some(target),
                    ..
                } = inst.op
                {
                    call_sites
                        .entry(target)
                        .or_default()
                        .push((caller, inst_id));
                }
            }
        }
        Self {
            class_by_type,
            class_by_desc,
            method_def,
            field_def,
            call_sites,
        }
    }
}

/// Read-only analysis context supplied to every [`InversePass`].
pub struct ResugarCtx<'a> {
    /// Parsed DEX module.
    pub module: &'a DexModule,
    /// Compiler marker provenance extracted from the module string pool.
    pub provenance: &'a CompilerProvenance,
    /// Resolved class/interface hierarchy.
    pub hierarchy: &'a TypeHierarchy,
    /// Per-method normalized control-flow graphs.
    pub cfgs: &'a BTreeMap<MethodIdx, Cfg>,
    /// Per-method typed SSA representations.
    pub typed_methods: &'a BTreeMap<MethodIdx, TypedSsaFunc>,
    /// Accumulated resugaring state from earlier passes in the reverse order.
    pub state: &'a ResugarState,
    /// Precomputed O(log N) module lookup tables.
    pub index: &'a ResugarIndex<'a>,
}

impl<'a> ResugarCtx<'a> {
    /// Looks up a class definition by its [`TypeIdx`].
    pub(crate) fn class_by_type(&self, type_idx: TypeIdx) -> Option<&'a ClassDef> {
        self.index.class_by_type.get(&type_idx).copied()
    }

    /// Looks up a class definition by descriptor string (e.g., `"Ljava/lang/Object;"`).
    pub(crate) fn class_by_desc(&self, desc: &str) -> Option<&'a ClassDef> {
        self.index.class_by_desc.get(desc).copied()
    }

    /// Looks up a string pool entry as lossy UTF-8.
    pub(crate) fn string(&self, idx: StringIdx) -> Option<String> {
        self.module.string(idx).ok().map(|s| s.to_string_lossy())
    }

    /// Looks up a type descriptor string as lossy UTF-8.
    pub(crate) fn type_desc(&self, idx: TypeIdx) -> Option<String> {
        self.module.type_desc(idx).ok().map(|s| s.to_string_lossy())
    }

    /// Looks up a method prototype.
    pub(crate) fn proto(&self, idx: ProtoIdx) -> Option<&'a ProtoDef> {
        self.module.proto(idx).ok()
    }

    /// Looks up a method name string.
    pub(crate) fn method_name(&self, idx: MethodIdx) -> Option<String> {
        let m = self.module.method(idx).ok()?;
        self.string(m.name_idx)
    }

    /// Looks up a field name string.
    pub(crate) fn field_name(&self, idx: FieldIdx) -> Option<String> {
        let f = self.module.field(idx).ok()?;
        self.string(f.name_idx)
    }

    /// Looks up `(owner_class, method_def)` for a defined method.
    pub(crate) fn method_def(&self, idx: MethodIdx) -> Option<(&'a ClassDef, &'a MethodDef)> {
        self.index.method_def.get(&idx).copied()
    }

    /// Looks up `(owner_class, field_def)` for a defined field.
    pub(crate) fn field_def(&self, idx: FieldIdx) -> Option<(&'a ClassDef, &'a FieldDef)> {
        self.index.field_def.get(&idx).copied()
    }

    /// Finds a class's `<clinit>` method definition, if present.
    pub(crate) fn clinit_of(&self, class: &'a ClassDef) -> Option<&'a MethodDef> {
        class.direct_methods.iter().find(|m| {
            self.method_name(m.method_idx).as_deref() == Some("<clinit>")
                && m.access_flags.is_static()
        })
    }

    /// Returns `true` if `method_idx` refers to a `<init>` constructor.
    pub(crate) fn is_init(&self, idx: MethodIdx) -> bool {
        self.method_name(idx).as_deref() == Some("<init>")
    }

    /// Returns `true` if `method_idx` refers to a `<clinit>` class initializer.
    pub(crate) fn is_clinit(&self, idx: MethodIdx) -> bool {
        self.method_name(idx).as_deref() == Some("<clinit>")
    }

    /// Formats a method reference as `"<owner>-><name>"`.
    pub(crate) fn method_sig_key(&self, idx: MethodIdx) -> Option<String> {
        let m = self.module.method(idx).ok()?;
        let owner = self.type_desc(m.class_idx)?;
        let name = self.string(m.name_idx)?;
        Some(format!("{owner}->{name}"))
    }

    /// Returns the return type descriptor of `method_idx`.
    pub(crate) fn method_return_desc(&self, idx: MethodIdx) -> Option<String> {
        let m = self.module.method(idx).ok()?;
        let p = self.proto(m.proto_idx)?;
        self.type_desc(p.return_type_idx)
    }

    /// Returns parameter type descriptors of `method_idx`.
    pub(crate) fn method_param_descs(&self, idx: MethodIdx) -> Option<Vec<String>> {
        let m = self.module.method(idx).ok()?;
        let p = self.proto(m.proto_idx)?;
        let mut out = Vec::with_capacity(p.parameters.len());
        for &t in &p.parameters {
            out.push(self.type_desc(t)?);
        }
        Some(out)
    }

    /// Returns the descriptor of a field's declared type.
    pub(crate) fn field_type_desc(&self, idx: FieldIdx) -> Option<String> {
        let f = self.module.field(idx).ok()?;
        self.type_desc(f.type_idx)
    }

    /// Collects all methods across the module that invoke `target`.
    pub(crate) fn callers_of(&self, target: MethodIdx) -> Vec<MethodIdx> {
        let Some(sites) = self.index.call_sites.get(&target) else {
            return Vec::new();
        };
        let mut seen = BTreeSet::new();
        let mut callers = Vec::new();
        for &(caller, _) in sites {
            if seen.insert(caller) {
                callers.push(caller);
            }
        }
        callers
    }

    /// Collects all call sites `(caller_method, invoke_inst)` invoking `target`.
    pub(crate) fn call_sites_of(&self, target: MethodIdx) -> Vec<(MethodIdx, InstId)> {
        self.index
            .call_sites
            .get(&target)
            .cloned()
            .unwrap_or_default()
    }

    /// Follows trivial `Move` copies to the defining SSA value.
    pub(crate) fn peel_moves(ssa: &SsaFunc, mut id: SsaId) -> SsaId {
        let mut seen = BTreeSet::new();
        while seen.insert(id) {
            let Some(var) = ssa.vars.get(id) else {
                break;
            };
            let Some(def_inst) = var.def_inst else {
                break;
            };
            let Some(inst) = ssa.insts.get(def_inst) else {
                break;
            };
            match &inst.op {
                SsaOp::Move { src, .. } => id = *src,
                _ => break,
            }
        }
        id
    }

    /// Resolves a narrow integer constant SSA value, following trivial moves.
    pub(crate) fn const_i32(ssa: &SsaFunc, id: SsaId) -> Option<i32> {
        let root = Self::peel_moves(ssa, id);
        let def_inst = ssa.vars.get(root)?.def_inst?;
        match &ssa.insts.get(def_inst)?.op {
            SsaOp::Const {
                bits,
                is_wide: false,
                ..
            } => Some(*bits as i32),
            _ => None,
        }
    }

    /// Resolves a `const-string` literal SSA value, following trivial moves.
    pub(crate) fn const_string(&self, ssa: &SsaFunc, id: SsaId) -> Option<String> {
        let root = Self::peel_moves(ssa, id);
        let def_inst = ssa.vars.get(root)?.def_inst?;
        match &ssa.insts.get(def_inst)?.op {
            SsaOp::ConstString { string_idx, .. } => self.string(*string_idx),
            _ => None,
        }
    }

    /// Resolves a `const-class` type index, following trivial moves.
    pub(crate) fn const_class(ssa: &SsaFunc, id: SsaId) -> Option<TypeIdx> {
        let root = Self::peel_moves(ssa, id);
        let def_inst = ssa.vars.get(root)?.def_inst?;
        match &ssa.insts.get(def_inst)?.op {
            SsaOp::ConstClass { type_idx, .. } => Some(*type_idx),
            _ => None,
        }
    }

    /// Returns all non-`Nop` instructions of a block in execution order.
    pub(crate) fn effective_block_insts(ssa: &SsaFunc, block_id: BlockId) -> Vec<&SsaInst> {
        let Some(block) = ssa.blocks.get(&block_id) else {
            return Vec::new();
        };
        block
            .insts
            .iter()
            .filter_map(|&id| ssa.insts.get(id))
            .filter(|inst| !matches!(inst.op, SsaOp::Nop))
            .collect()
    }

    /// Returns all non-`Nop`, non-`Goto` instructions across blocks in
    /// deterministic block order.
    pub(crate) fn single_body_insts(ssa: &SsaFunc) -> Option<Vec<&SsaInst>> {
        let mut out = Vec::new();
        for block in ssa.blocks.values() {
            for &id in &block.insts {
                let inst = ssa.insts.get(id)?;
                match inst.op {
                    SsaOp::Nop | SsaOp::Goto { .. } => {}
                    _ => out.push(inst),
                }
            }
        }
        Some(out)
    }

    /// Computes exact Java `String.hashCode()` over UTF-16 code units.
    pub(crate) fn java_string_hash(s: &str) -> i32 {
        s.encode_utf16()
            .fold(0i32, |h, c| h.wrapping_mul(31).wrapping_add(i32::from(c)))
    }
}

/// Accumulated witnesses, visibility suppressions, and diagnostics produced by
/// the reverse-order resugaring pipeline.
#[derive(Debug, Clone, Default)]
pub struct ResugarState {
    /// Proven staticized private interface methods.
    pub staticized_methods: Vec<StaticizedMethodWitness>,
    /// Proven horizontally merged synthetic classes.
    pub synthetic_merges: Vec<SyntheticMergeWitness>,
    /// Proven outlined helper and throw-helper methods.
    pub outlined_helpers: Vec<OutlinedHelperWitness>,
    /// Proven string switch sites.
    pub string_switches: Vec<StringSwitchWitness>,
    /// Proven two-argument `AssertionError` helper methods.
    pub assertion_error_two_args: Vec<OutlinedHelperWitness>,
    /// Proven enum switch lookup table maps.
    pub enum_switch_maps: Vec<EnumSwitchMapWitness>,
    /// Proven assertion-status fields and guard sites.
    pub assertions: Vec<AssertionWitness>,
    /// Proven nest-based access bridge methods.
    pub nest_bridges: Vec<NestBridgeWitness>,
    /// Proven backported standard-library helper methods.
    pub backports: Vec<BackportWitness>,
    /// Proven `java.nio.Buffer` covariant return casts.
    pub buffer_casts: Vec<BufferCastWitness>,
    /// Proven interface companion classes.
    pub interface_companions: Vec<InterfaceCompanionWitness>,
    /// Proven desugared and native lambda expressions.
    pub lambdas: Vec<LambdaWitness>,
    /// Proven string concatenation chains and `invoke-custom` sites.
    pub string_concats: Vec<StringConcatWitness>,
    /// Proven native and tag-desugared record classes.
    pub records: Vec<RecordWitness>,
    /// Proven `SwitchBootstraps` type/enum switch sites.
    pub type_switches: Vec<TypeSwitchWitness>,
    /// Proven try-with-resources close sequences.
    pub twrs: Vec<TwrWitness>,
    /// Proven lazy-initialized constant-dynamic holders.
    pub condys: Vec<CondyWitness>,
    /// Classes proven to be purely compiler-generated artifacts to omit from output.
    pub hidden_classes: BTreeSet<ClassIdx>,
    /// Methods proven to be purely compiler-generated artifacts to omit from output.
    pub hidden_methods: BTreeSet<MethodIdx>,
    /// Fields proven to be purely compiler-generated artifacts to omit from output.
    pub hidden_fields: BTreeSet<FieldIdx>,
    /// Companion methods logically reattached to their owning interface class.
    pub reattached_interface_methods: BTreeMap<ClassIdx, Vec<MethodIdx>>,
    /// Pipeline diagnostics emitted during resugaring.
    pub diagnostics: DiagnosticSink,
    /// Names of passes that produced at least one proven witness, in execution order.
    pub applied_passes: Vec<&'static str>,
    /// Class- and relationship-based compiler origin classifications.
    pub origins: OriginMap,
}

/// Finalized output of [`run_resugar_pipeline`] with typed lookup helpers.
#[derive(Debug, Clone, Default)]
pub struct ResugarResult {
    /// Accumulated resugaring state and witnesses.
    pub state: ResugarState,
}

impl ResugarResult {
    /// Returns the class- and relationship-based origin classification for `class_idx`.
    #[inline]
    pub fn origin_of(&self, class_idx: ClassIdx) -> Option<&crate::origin::ClassOrigin> {
        self.state.origins.get(class_idx)
    }

    /// Returns `true` if `class_idx` or its related class cluster carries R8 evidence.
    #[inline]
    pub fn has_r8_evidence(&self, class_idx: ClassIdx) -> bool {
        self.state.origins.has_r8_evidence(class_idx)
    }

    /// Returns `true` if `class_idx` should be suppressed as a proven artifact.
    #[inline]
    pub fn is_hidden_class(&self, class_idx: ClassIdx) -> bool {
        self.state.hidden_classes.contains(&class_idx)
    }

    /// Returns `true` if `method_idx` should be suppressed as a proven artifact.
    #[inline]
    pub fn is_hidden_method(&self, method_idx: MethodIdx) -> bool {
        self.state.hidden_methods.contains(&method_idx)
    }

    /// Returns `true` if `field_idx` should be suppressed as a proven artifact.
    #[inline]
    pub fn is_hidden_field(&self, field_idx: FieldIdx) -> bool {
        self.state.hidden_fields.contains(&field_idx)
    }

    /// Returns the proven nest-bridge witness for `method_idx`, if any.
    pub fn nest_bridge(&self, method_idx: MethodIdx) -> Option<&NestBridgeWitness> {
        self.state
            .nest_bridges
            .iter()
            .find(|w| w.bridge_method == method_idx)
    }

    /// Returns the proven backport witness for `method_idx`, if any.
    pub fn backport(&self, method_idx: MethodIdx) -> Option<&BackportWitness> {
        self.state
            .backports
            .iter()
            .find(|w| w.helper_method == method_idx)
    }

    /// Returns the proven lambda witness for synthetic `class_idx`, if any.
    pub fn lambda_for_class(&self, class_idx: ClassIdx) -> Option<&LambdaWitness> {
        self.state
            .lambdas
            .iter()
            .find(|w| w.synthetic_class == Some(class_idx))
    }

    /// Returns the proven lambda witness for an `invoke-custom` site, if any.
    pub fn lambda_for_call_site(
        &self,
        method_idx: MethodIdx,
        inst_id: InstId,
    ) -> Option<&LambdaWitness> {
        self.state
            .lambdas
            .iter()
            .find(|w| w.invoke_custom_sites.contains(&(method_idx, inst_id)))
    }

    /// Returns the proven record witness for `class_idx`, if any.
    pub fn record_for_class(&self, class_idx: ClassIdx) -> Option<&RecordWitness> {
        self.state.records.iter().find(|w| w.class_idx == class_idx)
    }

    /// Returns the proven assertion-status witness owning `field_idx`, if any.
    pub fn assertion_field(&self, field_idx: FieldIdx) -> Option<&AssertionWitness> {
        self.state
            .assertions
            .iter()
            .find(|w| w.field_idx == field_idx)
    }

    /// Returns the proven enum switch-map witness owning `field_idx`, if any.
    pub fn enum_switch_map(&self, field_idx: FieldIdx) -> Option<&EnumSwitchMapWitness> {
        self.state
            .enum_switch_maps
            .iter()
            .find(|w| w.map_field == field_idx)
    }

    /// Returns the proven string-switch witness at `(method_idx, block_id)`, if any.
    pub fn string_switch(
        &self,
        method_idx: MethodIdx,
        block_id: BlockId,
    ) -> Option<&StringSwitchWitness> {
        self.state
            .string_switches
            .iter()
            .find(|w| w.owner_method == method_idx && w.switch_block == block_id)
    }

    /// Returns the proven string-concat witness ending at `(method_idx, end_inst)`, if any.
    pub fn string_concat(
        &self,
        method_idx: MethodIdx,
        end_inst: InstId,
    ) -> Option<&StringConcatWitness> {
        self.state
            .string_concats
            .iter()
            .find(|w| w.method_idx == method_idx && w.end_inst == end_inst)
    }

    /// Returns the proven try-with-resources witness for `(method_idx, try_region)`, if any.
    pub fn twr(
        &self,
        method_idx: MethodIdx,
        try_region: dexutils_ir::ExcRegionId,
    ) -> Option<&TwrWitness> {
        self.state
            .twrs
            .iter()
            .find(|w| w.method_idx == method_idx && w.try_region == try_region)
    }

    /// Returns the proven interface-companion witness for `companion_class`, if any.
    pub fn interface_companion(
        &self,
        companion_class: ClassIdx,
    ) -> Option<&InterfaceCompanionWitness> {
        self.state
            .interface_companions
            .iter()
            .find(|w| w.companion_class == companion_class)
    }

    /// Returns the proven staticized interface-method witness for `method_idx`, if any.
    pub fn staticized(&self, method_idx: MethodIdx) -> Option<&StaticizedMethodWitness> {
        self.state
            .staticized_methods
            .iter()
            .find(|w| w.method_idx == method_idx)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pass<P: InversePass>(
    pass: &P,
    module: &DexModule,
    provenance: &CompilerProvenance,
    hierarchy: &TypeHierarchy,
    cfgs: &BTreeMap<MethodIdx, Cfg>,
    typed_methods: &BTreeMap<MethodIdx, TypedSsaFunc>,
    index: &ResugarIndex<'_>,
    state: &mut ResugarState,
) {
    let proof = {
        let ctx = ResugarCtx {
            module,
            provenance,
            hierarchy,
            cfgs,
            typed_methods,
            state,
            index,
        };
        pass.detect(&ctx)
    };
    if let Proof::Proven(witness) = proof {
        pass.apply(state, witness);
        state.applied_passes.push(pass.name());
    }
}

/// Runs the complete evidence-gated resugaring pipeline in exact reverse
/// compiler-lowering order:
///
/// 1. Phase A (`postlude`): private interface method staticization, synthetic
///    horizontal merging, outlined helpers.
/// 2. Phase B (`ir_lower`): string switch, two-arg `AssertionError`, enum
///    switch maps, assertion guards.
/// 3. Phase C (`desugar`): nest-based access, backported methods, `Buffer`
///    covariant returns, interface companions, lambdas, string concatenation,
///    records, type switches, try-with-resources, constant-dynamic holders.
pub fn run_resugar_pipeline(
    module: &DexModule,
    provenance: &CompilerProvenance,
    hierarchy: &TypeHierarchy,
    cfgs: &BTreeMap<MethodIdx, Cfg>,
    typed_methods: &BTreeMap<MethodIdx, TypedSsaFunc>,
) -> ResugarResult {
    let index = ResugarIndex::build(module, typed_methods);
    let mut state = ResugarState {
        origins: OriginMap::analyze(module, provenance, typed_methods),
        ..ResugarState::default()
    };

    if state.origins.any_r8_evidence() {
        state.diagnostics.info(
            "resugar",
            None,
            "class-level R8 structural evidence detected in one or more class clusters; lossy transforms are not heuristically reversed for affected clusters",
        );
    } else if provenance.has_r8() {
        let mode = if provenance.is_r8_full_mode() {
            "full"
        } else {
            "compatibility"
        };
        state.diagnostics.info(
            "resugar",
            None,
            format!(
                "module-level R8 marker present ({mode} mode) as secondary context; passes are gated per class cluster"
            ),
        );
    }

    // Phase A: postlude inversions.
    run_pass(
        &PrivateInterfaceMethodStaticizerPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &SyntheticHorizontalMergePass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &OutlinedHelperPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );

    // Phase B: IR lowering inversions.
    run_pass(
        &StringSwitchPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &AssertionErrorTwoArgsPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &EnumSwitchMapPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &AssertionsPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );

    // Phase C: language desugaring inversions.
    run_pass(
        &NestBasedAccessPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &BackportedMethodPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &BufferCovariantReturnPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &InterfaceMethodCompanionPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &LambdaPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &StringConcatPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &RecordPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &TypeSwitchPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &TryWithResourcesPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );
    run_pass(
        &ConstantDynamicPass,
        module,
        provenance,
        hierarchy,
        cfgs,
        typed_methods,
        &index,
        &mut state,
    );

    ResugarResult { state }
}
