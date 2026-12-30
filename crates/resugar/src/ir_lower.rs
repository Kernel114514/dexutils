//! Phase B (`ir_lower`) inverse passes.
//!
//! These passes invert IR-level lowering patterns such as string switches,
//! two-argument `AssertionError` helpers, enum switch lookup maps, and
//! assertion-status guards.

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::types::{AccessFlags, FieldIdx, MethodIdx, TypeIdx};
use dexutils_ir::lift::{BinaryOp, CondOp, InvokeKind};
use dexutils_ir::{BlockId, Cfg, InstId, SsaFunc, SsaId, SsaOp};

use crate::pass::{InversePass, Proof, ResugarCtx, ResugarState};
use crate::witnesses::{
    AssertionWitness, EnumSwitchMapWitness, OutlinedHelperWitness, StringSwitchWitness,
};

/// Detects `String.hashCode()` switches whose arms verify exact UTF-16 hash
/// equality via `String.equals("<literal>")`.
#[derive(Debug, Default)]
pub struct StringSwitchPass;

impl InversePass for StringSwitchPass {
    fn name(&self) -> &'static str {
        "string_switch"
    }

    type Witness = Vec<StringSwitchWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for (&method_idx, typed) in ctx.typed_methods {
            let ssa = &typed.ssa;
            for (&block_id, block) in &ssa.blocks {
                let Some(&last_id) = block.insts.last() else {
                    continue;
                };
                let Some(last) = ssa.insts.get(last_id) else {
                    continue;
                };
                let SsaOp::Switch {
                    src,
                    entries,
                    default_target,
                } = &last.op
                else {
                    continue;
                };
                if entries.is_empty() {
                    continue;
                }
                let Some(target_ssa) = find_string_hash_receiver(ctx, ssa, *src) else {
                    continue;
                };
                let Some(cases) =
                    verify_string_switch_arms(ctx, ssa, target_ssa, entries, *default_target)
                else {
                    continue;
                };
                witnesses.push(StringSwitchWitness {
                    owner_method: method_idx,
                    switch_block: block_id,
                    target_ssa,
                    cases,
                    default_block: *default_target,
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
        state.string_switches.extend(witness);
    }
}

fn find_string_hash_receiver(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    hash_ssa: SsaId,
) -> Option<SsaId> {
    let root = ResugarCtx::peel_moves(ssa, hash_ssa);
    let def_inst = ssa.vars.get(root)?.def_inst?;
    let SsaOp::Invoke {
        kind,
        method: Some(m),
        args,
        dst: Some(_),
        ..
    } = &ssa.insts.get(def_inst)?.op
    else {
        return None;
    };
    if !matches!(kind, InvokeKind::Virtual | InvokeKind::Interface) || args.len() != 1 {
        return None;
    }
    if ctx.method_sig_key(*m).as_deref() != Some("Ljava/lang/String;->hashCode") {
        return None;
    }
    Some(ResugarCtx::peel_moves(ssa, args[0]))
}

fn verify_string_switch_arms(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    target_ssa: SsaId,
    entries: &[(i32, BlockId)],
    default_target: BlockId,
) -> Option<Vec<(String, BlockId)>> {
    let mut cases = Vec::new();
    let mut seen_literals = BTreeSet::new();

    for &(key, start_block) in entries {
        let mut cur = start_block;
        let mut visited = BTreeSet::new();
        let mut arm_case_count = 0usize;

        loop {
            if !visited.insert(cur) {
                return None;
            }
            let insts = ResugarCtx::effective_block_insts(ssa, cur);
            if insts.is_empty() {
                return None;
            }
            // Allow forwarding goto to another check block before the equals test.
            if insts.len() == 1
                && let SsaOp::Goto { target } = insts[0].op
            {
                cur = target;
                continue;
            }

            let last = insts.last()?;
            let SsaOp::IfZero {
                op,
                src,
                then_target,
                else_target,
            } = last.op
            else {
                return None;
            };
            if !matches!(op, CondOp::Eq | CondOp::Ne) {
                return None;
            }

            let literal = match_string_equals_literal(ctx, ssa, src, target_ssa)?;
            // Strict hash equivalence check: every checked literal must hash
            // to the exact switch key guarding this arm.
            if ResugarCtx::java_string_hash(&literal) != key {
                return None;
            }
            if !seen_literals.insert(literal.clone()) {
                return None;
            }

            let (match_block, miss_block) = match op {
                CondOp::Ne => (then_target, else_target),
                CondOp::Eq => (else_target, then_target),
                _ => return None,
            };

            cases.push((literal, match_block));
            arm_case_count += 1;

            if is_default_target(ssa, miss_block, default_target) {
                break;
            }
            cur = miss_block;
        }

        if arm_case_count == 0 {
            return None;
        }
    }

    if cases.is_empty() { None } else { Some(cases) }
}

fn match_string_equals_literal(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    eq_ssa: SsaId,
    target_ssa: SsaId,
) -> Option<String> {
    let root = ResugarCtx::peel_moves(ssa, eq_ssa);
    let def_inst = ssa.vars.get(root)?.def_inst?;
    let SsaOp::Invoke {
        kind,
        method: Some(m),
        args,
        dst: Some(_),
        ..
    } = &ssa.insts.get(def_inst)?.op
    else {
        return None;
    };
    if !matches!(kind, InvokeKind::Virtual | InvokeKind::Interface) || args.len() != 2 {
        return None;
    }
    if ctx.method_sig_key(*m).as_deref() != Some("Ljava/lang/String;->equals") {
        return None;
    }
    let a0 = ResugarCtx::peel_moves(ssa, args[0]);
    let a1 = ResugarCtx::peel_moves(ssa, args[1]);
    if a0 == target_ssa {
        ctx.const_string(ssa, a1)
    } else if a1 == target_ssa {
        ctx.const_string(ssa, a0)
    } else {
        None
    }
}

fn is_default_target(ssa: &SsaFunc, block_id: BlockId, default_target: BlockId) -> bool {
    if block_id == default_target {
        return true;
    }
    let insts = ResugarCtx::effective_block_insts(ssa, block_id);
    matches!(insts.as_slice(), [only] if matches!(only.op, SsaOp::Goto { target } if target == default_target))
}

/// Detects static synthetic helpers synthesizing
/// `new AssertionError(msg).initCause(cause)`.
#[derive(Debug, Default)]
pub struct AssertionErrorTwoArgsPass;

impl InversePass for AssertionErrorTwoArgsPass {
    fn name(&self) -> &'static str {
        "assertion_error_two_args"
    }

    type Witness = Vec<OutlinedHelperWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            for method in &class.direct_methods {
                let flags = method.access_flags;
                if !flags.contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC) {
                    continue;
                }
                if ctx.is_clinit(method.method_idx) || ctx.is_init(method.method_idx) {
                    continue;
                }
                let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                    continue;
                };
                let Some(is_throw_helper) = is_assertion_error_two_args(ctx, &typed.ssa) else {
                    continue;
                };
                let call_sites = ctx.call_sites_of(method.method_idx);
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
            state.assertion_error_two_args.push(w);
        }
    }
}

fn is_assertion_error_two_args(ctx: &ResugarCtx<'_>, ssa: &SsaFunc) -> Option<bool> {
    if ssa.params.len() != 2 {
        return None;
    }
    let insts = ResugarCtx::single_body_insts(ssa)?;
    let ops: Vec<_> = insts
        .into_iter()
        .filter(|i| !matches!(i.op, SsaOp::Move { .. }))
        .collect();
    if ops.len() < 4 || ops.len() > 5 {
        return None;
    }

    let (ae_ssa, ctor_idx) = match &ops[0].op {
        SsaOp::NewInstance { dst, type_idx }
            if ctx.type_desc(*type_idx).as_deref() == Some("Ljava/lang/AssertionError;") =>
        {
            (*dst, 1usize)
        }
        _ => return None,
    };

    match &ops[ctor_idx].op {
        SsaOp::Invoke {
            kind: InvokeKind::Direct,
            method: Some(m),
            args,
            ..
        } if ctx.method_sig_key(*m).as_deref() == Some("Ljava/lang/AssertionError;-><init>")
            && args.len() == 2
            && ResugarCtx::peel_moves(ssa, args[0]) == ae_ssa
            && ResugarCtx::peel_moves(ssa, args[1]) == ssa.params[0] => {}
        _ => return None,
    }

    let init_cause_dst = match &ops[2].op {
        SsaOp::Invoke {
            kind: InvokeKind::Virtual,
            method: Some(m),
            args,
            dst,
            ..
        } if ctx.method_sig_key(*m).as_deref() == Some("Ljava/lang/AssertionError;->initCause")
            && args.len() == 2
            && ResugarCtx::peel_moves(ssa, args[0]) == ae_ssa
            && ResugarCtx::peel_moves(ssa, args[1]) == ssa.params[1] =>
        {
            *dst
        }
        _ => return None,
    };

    match &ops[3].op {
        SsaOp::Throw { exc }
            if ops.len() == 4
                && (ResugarCtx::peel_moves(ssa, *exc) == ae_ssa
                    || init_cause_dst.is_some_and(|d| ResugarCtx::peel_moves(ssa, *exc) == d)) =>
        {
            Some(true)
        }
        SsaOp::Return { src, .. }
            if ops.len() == 4
                && (ResugarCtx::peel_moves(ssa, *src) == ae_ssa
                    || init_cause_dst.is_some_and(|d| ResugarCtx::peel_moves(ssa, *src) == d)) =>
        {
            Some(false)
        }
        SsaOp::CastRefine { dst, src, type_idx }
            if ops.len() == 5
                && ctx.type_desc(*type_idx).as_deref() == Some("Ljava/lang/AssertionError;")
                && init_cause_dst.is_some_and(|d| ResugarCtx::peel_moves(ssa, *src) == d) =>
        {
            match &ops[4].op {
                SsaOp::Throw { exc } if ResugarCtx::peel_moves(ssa, *exc) == *dst => Some(true),
                SsaOp::Return { src: r, .. } if ResugarCtx::peel_moves(ssa, *r) == *dst => {
                    Some(false)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Detects synthetic `int[]` enum switch lookup tables initialized exclusively
/// via `new int[E.values().length]` and `try { arr[E.C.ordinal()] = K; } catch (NoSuchFieldError) {}`.
#[derive(Debug, Default)]
pub struct EnumSwitchMapPass;

impl InversePass for EnumSwitchMapPass {
    fn name(&self) -> &'static str {
        "enum_switch_map"
    }

    type Witness = Vec<EnumSwitchMapWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            let Some(clinit) = ctx.clinit_of(class) else {
                continue;
            };
            let Some(clinit_typed) = ctx.typed_methods.get(&clinit.method_idx) else {
                continue;
            };
            let Some(clinit_cfg) = ctx.cfgs.get(&clinit.method_idx) else {
                continue;
            };

            for field in &class.static_fields {
                if !field
                    .access_flags
                    .contains(AccessFlags::STATIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                {
                    continue;
                }
                if ctx.field_type_desc(field.field_idx).as_deref() != Some("[I") {
                    continue;
                }
                if !field_written_only_in_method(ctx, field.field_idx, clinit.method_idx) {
                    continue;
                }
                let Some((enum_class, mapping)) = verify_enum_switch_map_clinit(
                    ctx,
                    clinit_cfg,
                    &clinit_typed.ssa,
                    field.field_idx,
                ) else {
                    continue;
                };
                let call_sites = collect_switch_map_call_sites(ctx, field.field_idx);
                witnesses.push(EnumSwitchMapWitness {
                    holder_class: class.class_def_idx,
                    map_field: field.field_idx,
                    enum_class,
                    mapping,
                    call_sites,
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
            state.hidden_fields.insert(w.map_field);
            state.enum_switch_maps.push(w);
        }
    }
}

fn field_written_only_in_method(
    ctx: &ResugarCtx<'_>,
    field_idx: FieldIdx,
    allowed_method: MethodIdx,
) -> bool {
    let mut allowed_writes = 0usize;
    for (&method_idx, typed) in ctx.typed_methods {
        for (_, inst) in typed.ssa.insts.iter() {
            if matches!(&inst.op, SsaOp::Sput { field_idx: f, .. } if *f == field_idx) {
                if method_idx != allowed_method {
                    return false;
                }
                allowed_writes += 1;
            }
        }
    }
    allowed_writes == 1
}

fn verify_enum_switch_map_clinit(
    ctx: &ResugarCtx<'_>,
    cfg: &Cfg,
    ssa: &SsaFunc,
    map_field: FieldIdx,
) -> Option<(TypeIdx, BTreeMap<i32, FieldIdx>)> {
    // 1. Find the unique `sput map_field` storing `new int[E.values().length]`.
    let mut arr_ssa = None;
    for (_, inst) in ssa.insts.iter() {
        if let SsaOp::Sput { src, field_idx, .. } = inst.op
            && field_idx == map_field
        {
            arr_ssa = Some(ResugarCtx::peel_moves(ssa, src));
        }
    }
    let arr_ssa = arr_ssa?;
    let enum_class = match_new_enum_values_array(ctx, ssa, arr_ssa)?;
    let enum_desc = ctx.type_desc(enum_class)?;

    // 2. Collect every `aput` writing into this switch map array (either the
    //    allocated SSA value or a subsequent `sget map_field`).
    let mut mapping: BTreeMap<i32, FieldIdx> = BTreeMap::new();
    for (&block_id, block) in &ssa.blocks {
        for &inst_id in &block.insts {
            let Some(inst) = ssa.insts.get(inst_id) else {
                continue;
            };
            let SsaOp::Aput {
                src, array, index, ..
            } = inst.op
            else {
                continue;
            };
            if !is_switch_map_array(ssa, array, arr_ssa, map_field) {
                continue;
            }
            if !block_catches_no_such_field_error(ctx, cfg, block_id) {
                return None;
            }
            // In Java/DEX: arr[E.C.ordinal()] = K.
            let mapped_val = ResugarCtx::const_i32(ssa, src)?;
            if mapped_val <= 0 {
                return None;
            }
            let enum_field = match_enum_ordinal(ctx, ssa, index, enum_class, &enum_desc)?;
            if mapping.insert(mapped_val, enum_field).is_some() {
                return None;
            }
        }
    }

    if mapping.is_empty() {
        None
    } else {
        Some((enum_class, mapping))
    }
}

fn match_new_enum_values_array(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    arr_ssa: SsaId,
) -> Option<TypeIdx> {
    let def_inst = ssa.vars.get(arr_ssa)?.def_inst?;
    let SsaOp::NewArray { size, type_idx, .. } = ssa.insts.get(def_inst)?.op else {
        return None;
    };
    if ctx.type_desc(type_idx).as_deref() != Some("[I") {
        return None;
    }
    let size_root = ResugarCtx::peel_moves(ssa, size);
    let size_def = ssa.vars.get(size_root)?.def_inst?;
    let SsaOp::ArrayLength { array, .. } = ssa.insts.get(size_def)?.op else {
        return None;
    };
    let vals_root = ResugarCtx::peel_moves(ssa, array);
    let vals_def = ssa.vars.get(vals_root)?.def_inst?;
    let SsaOp::Invoke {
        kind: InvokeKind::Static,
        method: Some(values_m),
        args,
        dst: Some(_),
        ..
    } = &ssa.insts.get(vals_def)?.op
    else {
        return None;
    };
    if !args.is_empty() {
        return None;
    }
    let mref = ctx.module.method(*values_m).ok()?;
    if ctx.string(mref.name_idx).as_deref() != Some("values") {
        return None;
    }
    let enum_desc = ctx.type_desc(mref.class_idx)?;
    let ret_desc = ctx.method_return_desc(*values_m)?;
    if ret_desc != format!("[{enum_desc}") {
        return None;
    }
    Some(mref.class_idx)
}

fn is_switch_map_array(
    ssa: &SsaFunc,
    candidate: SsaId,
    arr_ssa: SsaId,
    map_field: FieldIdx,
) -> bool {
    let root = ResugarCtx::peel_moves(ssa, candidate);
    if root == arr_ssa {
        return true;
    }
    let Some(def_inst) = ssa.vars.get(root).and_then(|v| v.def_inst) else {
        return false;
    };
    matches!(
        ssa.insts.get(def_inst).map(|i| &i.op),
        Some(SsaOp::Sget { field_idx, .. }) if *field_idx == map_field
    )
}

fn block_catches_no_such_field_error(ctx: &ResugarCtx<'_>, cfg: &Cfg, block_id: BlockId) -> bool {
    let Some(block) = cfg.blocks.get(block_id) else {
        return false;
    };
    let mut region_id = block.exc_region;
    while let Some(rid) = region_id {
        let Some(region) = cfg.exc_regions.get(rid) else {
            break;
        };
        for handler in &region.handlers {
            if let Some(catch_type) = handler.catch_type
                && ctx.type_desc(catch_type).as_deref() == Some("Ljava/lang/NoSuchFieldError;")
            {
                return true;
            }
        }
        region_id = region.parent;
    }
    false
}

fn match_enum_ordinal(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    index_ssa: SsaId,
    enum_class: TypeIdx,
    enum_desc: &str,
) -> Option<FieldIdx> {
    let root = ResugarCtx::peel_moves(ssa, index_ssa);
    let def_inst = ssa.vars.get(root)?.def_inst?;
    let SsaOp::Invoke {
        kind: InvokeKind::Virtual,
        method: Some(ord_m),
        args,
        dst: Some(_),
        ..
    } = &ssa.insts.get(def_inst)?.op
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let mref = ctx.module.method(*ord_m).ok()?;
    if ctx.string(mref.name_idx).as_deref() != Some("ordinal") {
        return None;
    }
    let owner_desc = ctx.type_desc(mref.class_idx)?;
    if owner_desc != enum_desc && owner_desc != "Ljava/lang/Enum;" {
        return None;
    }
    let recv_root = ResugarCtx::peel_moves(ssa, args[0]);
    let recv_def = ssa.vars.get(recv_root)?.def_inst?;
    let SsaOp::Sget { field_idx, .. } = ssa.insts.get(recv_def)?.op else {
        return None;
    };
    let fref = ctx.module.field(field_idx).ok()?;
    if fref.class_idx != enum_class || fref.type_idx != enum_class {
        return None;
    }
    Some(field_idx)
}

fn collect_switch_map_call_sites(
    ctx: &ResugarCtx<'_>,
    map_field: FieldIdx,
) -> Vec<(MethodIdx, BlockId)> {
    let mut sites = Vec::new();
    for (&method_idx, typed) in ctx.typed_methods {
        for (&block_id, block) in &typed.ssa.blocks {
            let uses_map = block.insts.iter().any(|&id| {
                matches!(
                    typed.ssa.insts.get(id).map(|i| &i.op),
                    Some(SsaOp::Sget { field_idx, .. }) if *field_idx == map_field
                )
            });
            if uses_map {
                sites.push((method_idx, block_id));
            }
        }
    }
    sites
}

/// Detects compiler-generated assertion-status fields initialized once in
/// `<clinit>` from `!Cls.class.desiredAssertionStatus()`, together with their
/// guarded assertion throw sites.
#[derive(Debug, Default)]
pub struct AssertionsPass;

impl InversePass for AssertionsPass {
    fn name(&self) -> &'static str {
        "assertions"
    }

    type Witness = Vec<AssertionWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            let Some(clinit) = ctx.clinit_of(class) else {
                continue;
            };
            let Some(clinit_typed) = ctx.typed_methods.get(&clinit.method_idx) else {
                continue;
            };
            let Some(clinit_cfg) = ctx.cfgs.get(&clinit.method_idx) else {
                continue;
            };

            for field in &class.static_fields {
                if !field
                    .access_flags
                    .contains(AccessFlags::STATIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                {
                    continue;
                }
                if ctx.field_type_desc(field.field_idx).as_deref() != Some("Z") {
                    continue;
                }
                if !field_written_only_in_method(ctx, field.field_idx, clinit.method_idx) {
                    continue;
                }
                if !is_negated_desired_assertion_status(
                    ctx,
                    clinit_cfg,
                    &clinit_typed.ssa,
                    class.type_idx,
                    field.field_idx,
                ) {
                    continue;
                }
                let guards = collect_assertion_guards(ctx, field.field_idx);
                witnesses.push(AssertionWitness {
                    owner_class: class.class_def_idx,
                    field_idx: field.field_idx,
                    guards,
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
            state.hidden_fields.insert(w.field_idx);
            state.assertions.push(w);
        }
    }
}

fn is_negated_desired_assertion_status(
    ctx: &ResugarCtx<'_>,
    _cfg: &Cfg,
    ssa: &SsaFunc,
    owner_type: TypeIdx,
    field_idx: FieldIdx,
) -> bool {
    let mut stored_ssa = None;
    for (_, inst) in ssa.insts.iter() {
        if let SsaOp::Sput {
            src, field_idx: f, ..
        } = inst.op
            && f == field_idx
        {
            stored_ssa = Some(ResugarCtx::peel_moves(ssa, src));
        }
    }
    let Some(stored_ssa) = stored_ssa else {
        return false;
    };

    // Case 1: direct bitwise negation `xor-int/lit` with 1 (or `xor-int` with const 1).
    if let Some(def_inst) = ssa.vars.get(stored_ssa).and_then(|v| v.def_inst)
        && let Some(inst) = ssa.insts.get(def_inst)
    {
        match inst.op {
            SsaOp::BinaryLit {
                op: BinaryOp::XorInt,
                lhs,
                lit: 1,
                ..
            } => {
                return is_desired_assertion_status_call(ctx, ssa, lhs, owner_type);
            }
            SsaOp::Binary {
                op: BinaryOp::XorInt,
                lhs,
                rhs,
                ..
            } => {
                if ResugarCtx::const_i32(ssa, rhs) == Some(1) {
                    return is_desired_assertion_status_call(ctx, ssa, lhs, owner_type);
                }
                if ResugarCtx::const_i32(ssa, lhs) == Some(1) {
                    return is_desired_assertion_status_call(ctx, ssa, rhs, owner_type);
                }
            }
            _ => {}
        }
    }

    // Case 2: phi merging `(0, 1)` from a branch testing `desiredAssertionStatus()`.
    for block in ssa.blocks.values() {
        for phi in &block.phis {
            if phi.dst != stored_ssa || phi.inputs.len() != 2 {
                continue;
            }
            let (pred_a, val_a) = phi.inputs[0];
            let (pred_b, val_b) = phi.inputs[1];
            let (Some(ca), Some(cb)) = (
                ResugarCtx::const_i32(ssa, val_a),
                ResugarCtx::const_i32(ssa, val_b),
            ) else {
                continue;
            };
            if !((ca == 0 && cb == 1) || (ca == 1 && cb == 0)) {
                continue;
            }
            // Find the common branch block testing desiredAssertionStatus.
            for branch_block in ssa.blocks.values() {
                let Some(&last_id) = branch_block.insts.last() else {
                    continue;
                };
                let Some(last) = ssa.insts.get(last_id) else {
                    continue;
                };
                let SsaOp::IfZero {
                    op,
                    src,
                    then_target,
                    else_target,
                } = last.op
                else {
                    continue;
                };
                if !is_desired_assertion_status_call(ctx, ssa, src, owner_type) {
                    continue;
                }
                let matches_inverted = match op {
                    CondOp::Eq => {
                        // if (das == 0) -> 1 else -> 0
                        (then_target == pred_a && ca == 1 && else_target == pred_b && cb == 0)
                            || (then_target == pred_b
                                && cb == 1
                                && else_target == pred_a
                                && ca == 0)
                    }
                    CondOp::Ne => {
                        // if (das != 0) -> 0 else -> 1
                        (then_target == pred_a && ca == 0 && else_target == pred_b && cb == 1)
                            || (then_target == pred_b
                                && cb == 0
                                && else_target == pred_a
                                && ca == 1)
                    }
                    _ => false,
                };
                if matches_inverted {
                    return true;
                }
            }
        }
    }

    false
}

fn is_desired_assertion_status_call(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    val: SsaId,
    owner_type: TypeIdx,
) -> bool {
    let root = ResugarCtx::peel_moves(ssa, val);
    let Some(def_inst) = ssa.vars.get(root).and_then(|v| v.def_inst) else {
        return false;
    };
    let Some(SsaOp::Invoke {
        kind: InvokeKind::Virtual,
        method: Some(m),
        args,
        dst: Some(_),
        ..
    }) = ssa.insts.get(def_inst).map(|i| &i.op)
    else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    if ctx.method_sig_key(*m).as_deref() != Some("Ljava/lang/Class;->desiredAssertionStatus") {
        return false;
    }
    ResugarCtx::const_class(ssa, args[0]) == Some(owner_type)
}

fn collect_assertion_guards(
    ctx: &ResugarCtx<'_>,
    field_idx: FieldIdx,
) -> Vec<(MethodIdx, BlockId, InstId)> {
    let mut guards = Vec::new();
    for (&method_idx, typed) in ctx.typed_methods {
        let ssa = &typed.ssa;
        for (&block_id, block) in &ssa.blocks {
            let Some(&last_id) = block.insts.last() else {
                continue;
            };
            let Some(last) = ssa.insts.get(last_id) else {
                continue;
            };
            let SsaOp::IfZero {
                op,
                src,
                then_target,
                else_target,
            } = last.op
            else {
                continue;
            };
            let root = ResugarCtx::peel_moves(ssa, src);
            let is_field_load = ssa
                .vars
                .get(root)
                .and_then(|v| v.def_inst)
                .and_then(|id| ssa.insts.get(id))
                .is_some_and(
                    |inst| matches!(inst.op, SsaOp::Sget { field_idx: f, .. } if f == field_idx),
                );
            if !is_field_load {
                continue;
            }
            let assertion_branch = match op {
                CondOp::Eq => then_target,
                CondOp::Ne => else_target,
                _ => continue,
            };
            if branch_throws_assertion_error(ctx, ssa, assertion_branch, 0) {
                guards.push((method_idx, block_id, last_id));
            }
        }
    }
    guards
}

fn branch_throws_assertion_error(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    block_id: BlockId,
    depth: u8,
) -> bool {
    if depth > 2 {
        return false;
    }
    let insts = ResugarCtx::effective_block_insts(ssa, block_id);
    if insts.iter().any(|inst| {
        matches!(
            inst.op,
            SsaOp::NewInstance { type_idx, .. }
                if ctx.type_desc(type_idx).as_deref() == Some("Ljava/lang/AssertionError;")
        )
    }) && insts
        .iter()
        .any(|inst| matches!(inst.op, SsaOp::Throw { .. }))
    {
        return true;
    }
    if let Some(last) = insts.last() {
        match last.op {
            SsaOp::Goto { target } => {
                return branch_throws_assertion_error(ctx, ssa, target, depth + 1);
            }
            SsaOp::IfZero {
                then_target,
                else_target,
                ..
            }
            | SsaOp::IfCmp {
                then_target,
                else_target,
                ..
            } => {
                return branch_throws_assertion_error(ctx, ssa, then_target, depth + 1)
                    || branch_throws_assertion_error(ctx, ssa, else_target, depth + 1);
            }
            _ => {}
        }
    }
    false
}
