//! Phase A (`postlude`) inverse passes.
//!
//! These passes invert post-lowering outlining, merging, and staticization
//! steps before IR-lowering and language-desugaring passes inspect the module.

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::model::{ClassDef, MethodDef};
use dexutils_dex::types::{AccessFlags, FieldIdx, MethodIdx};
use dexutils_ir::lift::InvokeKind;
use dexutils_ir::{Cfg, SsaFunc, SsaId, SsaOp};

use crate::pass::{InversePass, Proof, ResugarCtx, ResugarState};
use crate::witnesses::{OutlinedHelperWitness, StaticizedMethodWitness, SyntheticMergeWitness};

/// Detects private interface methods lowered to static synthetic methods with
/// an explicit leading receiver parameter.
#[derive(Debug, Default)]
pub struct PrivateInterfaceMethodStaticizerPass;

impl InversePass for PrivateInterfaceMethodStaticizerPass {
    fn name(&self) -> &'static str {
        "private_interface_method_staticizer"
    }

    type Witness = Vec<StaticizedMethodWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            if !class.access_flags.is_interface() {
                continue;
            }
            let Some(iface_desc) = ctx.type_desc(class.type_idx) else {
                continue;
            };
            for method in &class.direct_methods {
                let flags = method.access_flags;
                if !flags.contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC) {
                    continue;
                }
                if ctx.is_clinit(method.method_idx) || ctx.is_init(method.method_idx) {
                    continue;
                }
                let Some(params) = ctx.method_param_descs(method.method_idx) else {
                    continue;
                };
                if params.first().map(String::as_str) != Some(iface_desc.as_str()) {
                    continue;
                }
                let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                    continue;
                };
                let Some(&recv_ssa) = typed.ssa.params.first() else {
                    continue;
                };
                if !receiver_used_as_instance(ctx, &typed.ssa, recv_ssa, &iface_desc) {
                    continue;
                }
                witnesses.push(StaticizedMethodWitness {
                    interface_idx: class.class_def_idx,
                    method_idx: method.method_idx,
                    receiver_param: 0,
                });
            }
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        state.staticized_methods.extend(witness);
    }
}

fn receiver_used_as_instance(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    recv_ssa: SsaId,
    iface_desc: &str,
) -> bool {
    for (_, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::Invoke {
                kind,
                method: Some(target),
                args,
                ..
            } if !matches!(kind, InvokeKind::Static | InvokeKind::Custom) => {
                if let Some(&arg0) = args.first()
                    && ResugarCtx::peel_moves(ssa, arg0) == recv_ssa
                {
                    let owner = ctx
                        .module
                        .method(*target)
                        .ok()
                        .and_then(|m| ctx.type_desc(m.class_idx));
                    if owner
                        .as_deref()
                        .is_some_and(|o| ctx.hierarchy.is_subtype(iface_desc, o))
                    {
                        return true;
                    }
                }
            }
            SsaOp::Iget { object, .. } | SsaOp::Iput { object, .. }
                if ResugarCtx::peel_moves(ssa, *object) == recv_ssa =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Detects synthetic classes created by horizontal merging using an immutable
/// `int` discriminator field and top-level switch dispatch.
#[derive(Debug, Default)]
pub struct SyntheticHorizontalMergePass;

impl InversePass for SyntheticHorizontalMergePass {
    fn name(&self) -> &'static str {
        "synthetic_horizontal_merge"
    }

    type Witness = Vec<SyntheticMergeWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            // Restrict horizontal merge inversion per class cluster: classes
            // connected to R8-specific evidence may fold or drop invariants.
            if ctx.state.origins.has_r8_evidence(class.class_def_idx) {
                continue;
            }
            let flags = class.access_flags;
            if !flags.contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                || flags.is_interface()
                || flags.contains(AccessFlags::ENUM | AccessFlags::ANNOTATION)
            {
                continue;
            }

            let Some(witness) = detect_merged_class(ctx, class) else {
                continue;
            };
            witnesses.push(witness);
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        state.synthetic_merges.extend(witness);
    }
}

fn detect_merged_class(ctx: &ResugarCtx<'_>, class: &ClassDef) -> Option<SyntheticMergeWitness> {
    let inits: Vec<&MethodDef> = class
        .direct_methods
        .iter()
        .filter(|m| ctx.is_init(m.method_idx))
        .collect();
    if inits.is_empty() {
        return None;
    }

    let mut candidate_fields = Vec::new();
    for field in &class.instance_fields {
        if !field
            .access_flags
            .contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
        {
            continue;
        }
        if ctx.field_type_desc(field.field_idx).as_deref() != Some("I") {
            continue;
        }
        if !field_assigned_only_in_inits(ctx, field.field_idx, &inits) {
            continue;
        }
        candidate_fields.push(field.field_idx);
    }

    for id_field in candidate_fields {
        let mut dispatch_methods = Vec::new();
        for method in class
            .direct_methods
            .iter()
            .chain(class.virtual_methods.iter())
        {
            if ctx.is_init(method.method_idx) || ctx.is_clinit(method.method_idx) {
                continue;
            }
            if method.access_flags.is_static() {
                continue;
            }
            let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                continue;
            };
            let Some(cfg) = ctx.cfgs.get(&method.method_idx) else {
                continue;
            };
            if let Some(arms) = find_top_level_field_switch(cfg, &typed.ssa, id_field) {
                dispatch_methods.push((method.method_idx, arms));
            }
        }

        if !dispatch_methods.is_empty() {
            return Some(SyntheticMergeWitness {
                class_idx: class.class_def_idx,
                id_field,
                dispatch_methods,
            });
        }
    }

    None
}

fn field_assigned_only_in_inits(
    ctx: &ResugarCtx<'_>,
    field_idx: FieldIdx,
    inits: &[&MethodDef],
) -> bool {
    let init_set: BTreeSet<MethodIdx> = inits.iter().map(|m| m.method_idx).collect();
    let mut assigned_in: BTreeSet<MethodIdx> = BTreeSet::new();

    for (&method_idx, typed) in ctx.typed_methods {
        let mut writes_in_method = 0usize;
        for (_, inst) in typed.ssa.insts.iter() {
            if matches!(&inst.op, SsaOp::Iput { field_idx: f, .. } if *f == field_idx) {
                if !init_set.contains(&method_idx) {
                    return false;
                }
                writes_in_method += 1;
            }
        }
        if init_set.contains(&method_idx) {
            if writes_in_method != 1 {
                return false;
            }
            assigned_in.insert(method_idx);
        }
    }

    assigned_in.len() == init_set.len()
}

fn find_top_level_field_switch(
    cfg: &Cfg,
    ssa: &SsaFunc,
    id_field: FieldIdx,
) -> Option<Vec<(i32, usize)>> {
    let this_ssa = *ssa.params.first()?;
    let mut block_id = ssa.entry;
    let mut visited = BTreeSet::new();
    while visited.insert(block_id) {
        let insts = ResugarCtx::effective_block_insts(ssa, block_id);
        if insts.is_empty() {
            let mut succs = cfg.normal_succs(block_id);
            let (next, _) = succs.next()?;
            if succs.next().is_some() {
                return None;
            }
            block_id = next;
            continue;
        }
        if let Some(last) = insts.last() {
            match &last.op {
                SsaOp::Goto { target } => {
                    block_id = *target;
                    continue;
                }
                SsaOp::Switch { src, entries, .. } => {
                    if entries.is_empty() {
                        return None;
                    }
                    let root = ResugarCtx::peel_moves(ssa, *src);
                    let def_inst = ssa.vars.get(root)?.def_inst?;
                    let is_id_load = matches!(
                        &ssa.insts.get(def_inst)?.op,
                        SsaOp::Iget {
                            object,
                            field_idx,
                            ..
                        } if *field_idx == id_field && ResugarCtx::peel_moves(ssa, *object) == this_ssa
                    );
                    if !is_id_load {
                        return None;
                    }
                    let mut seen_keys = BTreeSet::new();
                    let mut arms = Vec::with_capacity(entries.len());
                    for (arm_idx, &(key, _target)) in entries.iter().enumerate() {
                        if !seen_keys.insert(key) {
                            return None;
                        }
                        arms.push((key, arm_idx));
                    }
                    return Some(arms);
                }
                _ => return None,
            }
        }
        break;
    }
    None
}

/// Detects pure single-return or single-throw static synthetic helper methods
/// produced by outlining.
#[derive(Debug, Default)]
pub struct OutlinedHelperPass;

impl InversePass for OutlinedHelperPass {
    fn name(&self) -> &'static str {
        "outlined_helper"
    }

    type Witness = Vec<OutlinedHelperWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();
        let mut seen_clinit_pure: BTreeMap<dexutils_dex::types::ClassIdx, bool> = BTreeMap::new();

        for class in &ctx.module.classes {
            for method in &class.direct_methods {
                let flags = method.access_flags;
                if !flags.contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC)
                    || flags.is_native()
                    || flags.is_abstract()
                {
                    continue;
                }
                if ctx.is_clinit(method.method_idx) || ctx.is_init(method.method_idx) {
                    continue;
                }
                let is_clinit_pure = *seen_clinit_pure
                    .entry(class.class_def_idx)
                    .or_insert_with(|| has_side_effect_free_clinit(ctx, class));
                if !is_clinit_pure {
                    continue;
                }
                let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                    continue;
                };
                let Some(cfg) = ctx.cfgs.get(&method.method_idx) else {
                    continue;
                };
                if has_back_edge(cfg) {
                    continue;
                }
                let Some(is_throw_helper) =
                    classify_outlined_helper(ctx, method.method_idx, &typed.ssa)
                else {
                    continue;
                };
                let call_sites = ctx.call_sites_of(method.method_idx);
                if call_sites.is_empty() {
                    continue;
                }
                witnesses.push(OutlinedHelperWitness {
                    method_idx: method.method_idx,
                    call_sites,
                    is_throw_helper,
                });
            }
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        for w in witness {
            state.hidden_methods.insert(w.method_idx);
            state.outlined_helpers.push(w);
        }
    }
}

fn has_side_effect_free_clinit(ctx: &ResugarCtx<'_>, class: &ClassDef) -> bool {
    let Some(clinit) = ctx.clinit_of(class) else {
        return true;
    };
    let Some(typed) = ctx.typed_methods.get(&clinit.method_idx) else {
        return false;
    };
    for (_, inst) in typed.ssa.insts.iter() {
        match &inst.op {
            SsaOp::Nop
            | SsaOp::Move { .. }
            | SsaOp::Const { .. }
            | SsaOp::ConstString { .. }
            | SsaOp::ConstClass { .. }
            | SsaOp::Goto { .. }
            | SsaOp::ReturnVoid
            | SsaOp::Sput { .. } => {}
            _ => return false,
        }
    }
    true
}

fn has_back_edge(cfg: &dexutils_ir::Cfg) -> bool {
    let rpo = cfg.rpo();
    let mut index = BTreeMap::new();
    for (i, &b) in rpo.iter().enumerate() {
        index.insert(b, i);
    }
    for &b in &rpo {
        let Some(&bi) = index.get(&b) else {
            continue;
        };
        for (succ, _) in cfg.all_succs(b) {
            if let Some(&si) = index.get(&succ)
                && si <= bi
            {
                return true;
            }
        }
    }
    false
}

fn classify_outlined_helper(
    ctx: &ResugarCtx<'_>,
    method_idx: MethodIdx,
    ssa: &SsaFunc,
) -> Option<bool> {
    let insts = ResugarCtx::single_body_insts(ssa)?;
    let meaningful: Vec<_> = insts
        .into_iter()
        .filter(|inst| !matches!(inst.op, SsaOp::Move { .. }))
        .collect();
    if meaningful.is_empty() {
        return None;
    }

    // Reject self-recursive methods.
    for inst in &meaningful {
        if matches!(&inst.op, SsaOp::Invoke { method: Some(target), .. } if *target == method_idx) {
            return None;
        }
    }

    // Must have exactly one terminal return or throw.
    let mut returns = 0usize;
    let mut throws = 0usize;
    for inst in &meaningful {
        match &inst.op {
            SsaOp::Return { .. } | SsaOp::ReturnVoid => returns += 1,
            SsaOp::Throw { .. } => throws += 1,
            _ => {}
        }
    }

    if throws == 1
        && returns == 0
        && matches!(meaningful.last().map(|i| &i.op), Some(SsaOp::Throw { .. }))
    {
        // Leave two-arg AssertionError helpers to `AssertionErrorTwoArgsPass`.
        let is_assertion_init_cause = meaningful.iter().any(|i| {
            matches!(
                &i.op,
                SsaOp::Invoke { method: Some(m), .. }
                    if ctx.method_sig_key(*m).as_deref() == Some("Ljava/lang/AssertionError;->initCause")
            )
        });
        if is_assertion_init_cause {
            return None;
        }
        // Only allow exception construction/argument formatting before throw; no field writes.
        let pure_throw = meaningful.iter().all(|i| {
            matches!(
                &i.op,
                SsaOp::Const { .. }
                    | SsaOp::ConstString { .. }
                    | SsaOp::ConstClass { .. }
                    | SsaOp::NewInstance { .. }
                    | SsaOp::Invoke { .. }
                    | SsaOp::Throw { .. }
            )
        });
        if pure_throw {
            return Some(true);
        }
        return None;
    }

    if returns == 1
        && throws == 0
        && matches!(
            meaningful.last().map(|i| &i.op),
            Some(SsaOp::Return { .. } | SsaOp::ReturnVoid)
        )
    {
        // Exclude single-instruction member forwards (handled by NestBasedAccessPass)
        // and trivial wrappers.
        let non_ret = meaningful.len() - 1;
        if non_ret < 2 {
            return None;
        }
        let pure = meaningful.iter().all(|i| {
            !matches!(
                &i.op,
                SsaOp::Iput { .. }
                    | SsaOp::Sput { .. }
                    | SsaOp::Aput { .. }
                    | SsaOp::MonitorEnter { .. }
                    | SsaOp::MonitorExit { .. }
                    | SsaOp::IfZero { .. }
                    | SsaOp::IfCmp { .. }
                    | SsaOp::Switch { .. }
                    | SsaOp::RawUnknown { .. }
            )
        });
        if !pure {
            return None;
        }
        // Exclude AssertionError.initCause factory helpers.
        let is_assertion_factory = meaningful.iter().any(|i| {
            matches!(
                &i.op,
                SsaOp::Invoke { method: Some(m), .. }
                    if ctx.method_sig_key(*m).as_deref() == Some("Ljava/lang/AssertionError;->initCause")
            )
        });
        if is_assertion_factory {
            return None;
        }
        return Some(false);
    }

    None
}
