//! Monotone fixed-point type solver with hierarchy LUB and per-use-site casts.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use dexutils_dex::model::{DexModule, MethodDef};
use dexutils_dex::types::{CallSiteIdx, FieldIdx, MethodIdx, ProtoIdx, TypeIdx};

use crate::arena::{BlockId, InstId, SsaId};
use crate::diagnostics::DiagnosticSink;
use crate::hierarchy::TypeHierarchy;
use crate::lift::{BinaryOp, InvokeKind, MemKind, UnaryOp};
use crate::signature::MethodSignature;
use crate::ssa::{SsaFunc, SsaOp};
use crate::type_lattice::{IrType, UnknownKind};

/// SSA function annotated with inferred value types and per-use-site casts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedSsaFunc {
    /// Underlying pruned SSA function.
    pub ssa: SsaFunc,
    /// Inferred concrete type for every SSA value.
    pub types: BTreeMap<SsaId, IrType>,
    /// Required casts keyed by `(inst_id, operand_index)`.
    pub use_casts: BTreeMap<(InstId, u8), IrType>,
    /// Required casts on [`SsaOp::Return`] instructions keyed by `inst_id`.
    pub ret_casts: BTreeMap<InstId, IrType>,
    /// Accumulated diagnostics from SSA construction and type inference.
    pub diagnostics: DiagnosticSink,
}

/// Hint category observed at use sites of a [`SsaOp::Const`] value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ConstHintKind {
    Boolean,
    Byte,
    Short,
    Char,
    Int,
    Float,
    Long,
    Double,
    Ref,
}

#[derive(Debug, Clone, Copy)]
struct ConstMeta {
    bits: i64,
    is_wide: bool,
}

/// Runs monotone fixed-point type inference over `ssa` and records per-use-site casts.
pub fn infer_types(
    ssa: SsaFunc,
    module: &DexModule,
    hierarchy: &TypeHierarchy,
    class_type: TypeIdx,
    method: &MethodDef,
    method_sig: Option<&MethodSignature>,
) -> TypedSsaFunc {
    let mut diagnostics = ssa.diagnostics.clone();
    let mut types: BTreeMap<SsaId, IrType> = BTreeMap::new();
    let mut immutable: BTreeSet<SsaId> = BTreeSet::new();
    let mut const_meta: BTreeMap<SsaId, ConstMeta> = BTreeMap::new();
    let mut const_hints: BTreeMap<SsaId, BTreeSet<ConstHintKind>> = BTreeMap::new();

    for (id, _) in ssa.vars.iter() {
        types.insert(id, IrType::Bottom);
    }

    // Resolve method signature types (return + parameters).
    let (method_ret_type, param_types) =
        resolve_method_signature_types(module, class_type, method, method_sig);

    // Build handler catch type map from try/catch blocks keyed by handler code-unit address.
    let handler_types = build_handler_types(module, hierarchy, method);

    // Phase 1: Seed immutable known types and constant candidates.
    for (param_pos, &ssa_id) in ssa.params.iter().enumerate() {
        if let Some(ty) = param_types.get(param_pos) {
            types.insert(ssa_id, ty.clone());
            immutable.insert(ssa_id);
        }
    }

    // Collect propagation edges separately from the fixed-point loop.
    let mut forward_edges: BTreeMap<SsaId, Vec<SsaId>> = BTreeMap::new();
    let mut aget_edges: BTreeMap<SsaId, Vec<(SsaId, MemKind)>> = BTreeMap::new();
    let mut phi_peers: BTreeMap<SsaId, Vec<SsaId>> = BTreeMap::new();
    let mut hint_edges: Vec<(SsaId, IrType)> = Vec::new();
    let mut cmp_pairs: Vec<(SsaId, SsaId)> = Vec::new();
    let mut aput_hints: Vec<(SsaId, SsaId, MemKind)> = Vec::new();

    for block in ssa.blocks.values() {
        for phi in &block.phis {
            for &(_pred, input) in &phi.inputs {
                forward_edges.entry(input).or_default().push(phi.dst);
                phi_peers.entry(input).or_default().push(phi.dst);
                phi_peers.entry(phi.dst).or_default().push(input);
            }
            for i in 0..phi.inputs.len() {
                for j in (i + 1)..phi.inputs.len() {
                    let a = phi.inputs[i].1;
                    let b = phi.inputs[j].1;
                    phi_peers.entry(a).or_default().push(b);
                    phi_peers.entry(b).or_default().push(a);
                }
            }
        }
    }

    for (_inst_id, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::Move { dst, src, .. } => {
                forward_edges.entry(*src).or_default().push(*dst);
            }
            SsaOp::MoveException { dst } => {
                let ty = handler_types
                    .get(&inst.offset)
                    .cloned()
                    .unwrap_or_else(|| IrType::Ref("Ljava/lang/Throwable;".to_string()));
                types.insert(*dst, ty);
                immutable.insert(*dst);
            }
            SsaOp::CastRefine { dst, type_idx, .. } => {
                if let Some(ty) = type_from_idx(module, *type_idx) {
                    types.insert(*dst, ty);
                    immutable.insert(*dst);
                }
            }
            SsaOp::Const {
                dst,
                bits,
                is_wide,
                is_high16,
            } => {
                let init = initial_const_type(*bits, *is_wide, *is_high16);
                types.insert(*dst, init);
                const_meta.insert(
                    *dst,
                    ConstMeta {
                        bits: *bits,
                        is_wide: *is_wide,
                    },
                );
                const_hints.insert(*dst, BTreeSet::new());
            }
            SsaOp::ConstString { dst, .. } => {
                types.insert(*dst, IrType::Ref("Ljava/lang/String;".to_string()));
                immutable.insert(*dst);
            }
            SsaOp::ConstClass { dst, .. } => {
                types.insert(*dst, IrType::Ref("Ljava/lang/Class;".to_string()));
                immutable.insert(*dst);
            }
            SsaOp::ConstMethodHandle { dst, .. } => {
                types.insert(
                    *dst,
                    IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_string()),
                );
                immutable.insert(*dst);
            }
            SsaOp::ConstMethodType { dst, .. } => {
                types.insert(
                    *dst,
                    IrType::Ref("Ljava/lang/invoke/MethodType;".to_string()),
                );
                immutable.insert(*dst);
            }
            SsaOp::InstanceOf { dst, .. } => {
                types.insert(*dst, IrType::Boolean);
                immutable.insert(*dst);
            }
            SsaOp::ArrayLength { dst, array } => {
                types.insert(*dst, IrType::Int);
                immutable.insert(*dst);
                hint_edges.push((*array, IrType::Unknown(UnknownKind(UnknownKind::ARRAY))));
            }
            SsaOp::NewInstance { dst, type_idx } => {
                if let Some(ty) = type_from_idx(module, *type_idx) {
                    types.insert(*dst, ty);
                    immutable.insert(*dst);
                }
            }
            SsaOp::NewArray {
                dst,
                size,
                type_idx,
            } => {
                if let Some(ty) = type_from_idx(module, *type_idx) {
                    types.insert(*dst, ty);
                    immutable.insert(*dst);
                }
                hint_edges.push((*size, IrType::Int));
            }
            SsaOp::FilledNewArray {
                dst,
                type_idx,
                args,
            } => {
                let arr_ty = type_from_idx(module, *type_idx);
                if let (Some(d), Some(ty)) = (*dst, &arr_ty) {
                    types.insert(d, ty.clone());
                    immutable.insert(d);
                }
                if let Some(IrType::Array(elem)) = arr_ty {
                    for &arg in args {
                        hint_edges.push((arg, (*elem).clone()));
                    }
                }
            }
            SsaOp::FillArrayData { array, .. } => {
                hint_edges.push((*array, IrType::Unknown(UnknownKind(UnknownKind::ARRAY))));
            }
            SsaOp::Aget {
                dst,
                array,
                index,
                elem_kind,
            } => {
                hint_edges.push((*index, IrType::Int));
                match elem_kind {
                    MemKind::Boolean => {
                        types.insert(*dst, IrType::Boolean);
                        immutable.insert(*dst);
                    }
                    MemKind::Byte => {
                        types.insert(*dst, IrType::Byte);
                        immutable.insert(*dst);
                    }
                    MemKind::Char => {
                        types.insert(*dst, IrType::Char);
                        immutable.insert(*dst);
                    }
                    MemKind::Short => {
                        types.insert(*dst, IrType::Short);
                        immutable.insert(*dst);
                    }
                    MemKind::Word => {
                        types.insert(*dst, IrType::Unknown(UnknownKind::INT_FLOAT));
                    }
                    MemKind::Wide => {
                        types.insert(*dst, IrType::Unknown(UnknownKind::ANY_WIDE));
                    }
                    MemKind::Object => {}
                }
                // Propagate exact element type inside the fixed-point loop.
                aget_edges
                    .entry(*array)
                    .or_default()
                    .push((*dst, *elem_kind));
            }
            SsaOp::Aput {
                src,
                array,
                index,
                elem_kind,
            } => {
                hint_edges.push((*index, IrType::Int));
                if let Some(ty) = mem_kind_hint(*elem_kind) {
                    hint_edges.push((*src, ty));
                }
                aput_hints.push((*src, *array, *elem_kind));
            }
            SsaOp::Iget {
                dst,
                object,
                field_idx,
                ..
            } => {
                if let Some((owner, field_ty)) = field_types(module, *field_idx) {
                    types.insert(*dst, field_ty);
                    immutable.insert(*dst);
                    hint_edges.push((*object, owner));
                }
            }
            SsaOp::Iput {
                src,
                object,
                field_idx,
                ..
            } => {
                if let Some((owner, field_ty)) = field_types(module, *field_idx) {
                    hint_edges.push((*src, field_ty));
                    hint_edges.push((*object, owner));
                }
            }
            SsaOp::Sget { dst, field_idx, .. } => {
                if let Some((_owner, field_ty)) = field_types(module, *field_idx) {
                    types.insert(*dst, field_ty);
                    immutable.insert(*dst);
                }
            }
            SsaOp::Sput { src, field_idx, .. } => {
                if let Some((_owner, field_ty)) = field_types(module, *field_idx) {
                    hint_edges.push((*src, field_ty));
                }
            }
            SsaOp::Invoke {
                kind,
                method: callee,
                proto,
                call_site,
                args,
                dst,
                dst_is_wide,
                dst_is_object,
            } => {
                if let Some((expected_args, ret_ty)) =
                    invoke_types(module, *kind, *callee, *proto, *call_site)
                {
                    if let Some(d) = *dst
                        && ret_ty != IrType::Bottom
                    {
                        types.insert(d, ret_ty);
                        immutable.insert(d);
                    }
                    for (arg_id, expected) in match_invoke_args(args, &expected_args) {
                        hint_edges.push((arg_id, expected));
                    }
                } else if let Some(d) = *dst {
                    let fallback = if *dst_is_object {
                        IrType::Unknown(UnknownKind::ANY_REF)
                    } else if *dst_is_wide {
                        IrType::Unknown(UnknownKind::ANY_WIDE)
                    } else {
                        IrType::Unknown(UnknownKind::ANY_NARROW)
                    };
                    types.insert(d, fallback);
                }
            }
            SsaOp::Unary { op, dst, src } => {
                let (in_ty, out_ty) = unary_types(op);
                types.insert(*dst, out_ty);
                immutable.insert(*dst);
                hint_edges.push((*src, in_ty));
            }
            SsaOp::Binary { op, dst, lhs, rhs } => {
                let (l_ty, r_ty, out_ty) = binary_types(op);
                types.insert(*dst, out_ty);
                immutable.insert(*dst);
                hint_edges.push((*lhs, l_ty));
                hint_edges.push((*rhs, r_ty));
            }
            SsaOp::BinaryLit { dst, lhs, .. } => {
                types.insert(*dst, IrType::Int);
                immutable.insert(*dst);
                hint_edges.push((*lhs, IrType::Int));
            }
            SsaOp::MonitorEnter { obj } | SsaOp::MonitorExit { obj } => {
                hint_edges.push((*obj, IrType::Ref("Ljava/lang/Object;".to_string())));
            }
            SsaOp::Return { src, .. } => {
                if let Some(ret) = &method_ret_type
                    && *ret != IrType::Bottom
                {
                    hint_edges.push((*src, ret.clone()));
                }
            }
            SsaOp::Throw { exc } => {
                hint_edges.push((*exc, IrType::Ref("Ljava/lang/Throwable;".to_string())));
            }
            SsaOp::IfCmp { lhs, rhs, .. } => {
                cmp_pairs.push((*lhs, *rhs));
            }
            SsaOp::Nop
            | SsaOp::ReturnVoid
            | SsaOp::Goto { .. }
            | SsaOp::IfZero { .. }
            | SsaOp::Switch { .. }
            | SsaOp::RawUnknown { .. } => {}
        }
    }

    // Apply direct static use-site hints to Const values first.
    let mut worklist: VecDeque<SsaId> = VecDeque::new();
    let mut in_queue: BTreeSet<SsaId> = BTreeSet::new();

    for (id, _) in ssa.vars.iter() {
        let ty = types.get(&id).cloned().unwrap_or(IrType::Bottom);
        if ty != IrType::Bottom && in_queue.insert(id) {
            worklist.push_back(id);
        }
    }

    for (target, hint) in &hint_edges {
        if apply_const_hint(*target, hint, &const_meta, &mut const_hints, &mut types)
            && in_queue.insert(*target)
        {
            worklist.push_back(*target);
        }
    }

    // Phase 2: Deterministic, bounded monotone fixed-point worklist.
    let max_steps = ssa
        .vars
        .len()
        .max(1)
        .saturating_mul(16)
        .saturating_add(1024);
    let mut steps = 0usize;
    let mut hit_limit = false;

    while let Some(u) = worklist.pop_front() {
        in_queue.remove(&u);
        steps += 1;
        if steps > max_steps {
            hit_limit = true;
            break;
        }

        let u_ty = types.get(&u).cloned().unwrap_or(IrType::Bottom);
        if u_ty == IrType::Bottom {
            continue;
        }

        // Propagate Move / Phi forward joins.
        if let Some(targets) = forward_edges.get(&u) {
            for &v in targets {
                if immutable.contains(&v) {
                    continue;
                }
                if const_meta.contains_key(&v) {
                    continue;
                }
                let old_v = types.get(&v).cloned().unwrap_or(IrType::Bottom);
                // Avoid letting an unresolved const overwrite an already concrete peer or vice versa blindly.
                let new_v = if old_v == IrType::Bottom {
                    u_ty.clone()
                } else if matches!(old_v, IrType::Ref(_) | IrType::Array(_))
                    && is_zero_const_unknown(u, &u_ty, &const_meta)
                {
                    old_v.clone()
                } else if matches!(u_ty, IrType::Ref(_) | IrType::Array(_))
                    && is_zero_const_unknown(v, &old_v, &const_meta)
                {
                    u_ty.clone()
                } else {
                    old_v.join(&u_ty, hierarchy)
                };
                if new_v != old_v {
                    types.insert(v, new_v);
                    if in_queue.insert(v) {
                        worklist.push_back(v);
                    }
                }
            }
        }

        // Propagate aget-object (and narrow/wide aget) element type extraction inside the loop.
        if let Some(agets) = aget_edges.get(&u)
            && let IrType::Array(elem_ty) = &u_ty
        {
            for &(dst, elem_kind) in agets {
                if immutable.contains(&dst) {
                    continue;
                }
                let compatible = match elem_kind {
                    MemKind::Object => elem_ty.is_reference(),
                    MemKind::Word => matches!(
                        elem_ty.as_ref(),
                        IrType::Int | IrType::Float | IrType::Unknown(_)
                    ),
                    MemKind::Wide => matches!(
                        elem_ty.as_ref(),
                        IrType::Long | IrType::Double | IrType::Unknown(_)
                    ),
                    _ => false,
                };
                if !compatible {
                    continue;
                }
                let old_dst = types.get(&dst).cloned().unwrap_or(IrType::Bottom);
                let new_dst = match (&old_dst, elem_ty.as_ref()) {
                    (IrType::Bottom, e) => e.clone(),
                    (IrType::Unknown(k), e) if e.is_concrete() && k.intersects(e.kind_mask().0) => {
                        e.clone()
                    }
                    (old, e) => old.join(e, hierarchy),
                };
                if new_dst != old_dst {
                    types.insert(dst, new_dst);
                    if in_queue.insert(dst) {
                        worklist.push_back(dst);
                    }
                }
            }
        }

        // Refine const peers connected through phis.
        if u_ty.is_concrete()
            && u_ty != IrType::Null
            && let Some(peers) = phi_peers.get(&u)
        {
            for &peer in peers {
                if apply_const_hint(peer, &u_ty, &const_meta, &mut const_hints, &mut types)
                    && in_queue.insert(peer)
                {
                    worklist.push_back(peer);
                }
            }
        }

        // Check aput array-element hints for const src values.
        for &(src, array, _kind) in &aput_hints {
            if array == u
                && let IrType::Array(elem_ty) = &u_ty
                && apply_const_hint(src, elem_ty, &const_meta, &mut const_hints, &mut types)
                && in_queue.insert(src)
            {
                worklist.push_back(src);
            }
        }

        // Propagate reciprocal IfCmp hints for const operands.
        for &(lhs, rhs) in &cmp_pairs {
            if lhs == u && u_ty.is_concrete() {
                if apply_const_hint(rhs, &u_ty, &const_meta, &mut const_hints, &mut types)
                    && in_queue.insert(rhs)
                {
                    worklist.push_back(rhs);
                }
            } else if rhs == u
                && u_ty.is_concrete()
                && apply_const_hint(lhs, &u_ty, &const_meta, &mut const_hints, &mut types)
                && in_queue.insert(lhs)
            {
                worklist.push_back(lhs);
            }
        }

        // Re-check dynamic phi inputs if a const just refined to Null or Boolean.
        if const_meta.contains_key(&u)
            && let Some(targets) = forward_edges.get(&u)
        {
            for &v in targets {
                if immutable.contains(&v) {
                    continue;
                }
                if let Some(block_phi_ty) =
                    recompute_phi_type(v, &ssa, &types, &const_meta, hierarchy)
                {
                    let old_v = types.get(&v).cloned().unwrap_or(IrType::Bottom);
                    if block_phi_ty != old_v {
                        types.insert(v, block_phi_ty);
                        if in_queue.insert(v) {
                            worklist.push_back(v);
                        }
                    }
                }
            }
        }
    }

    if hit_limit {
        diagnostics.warn(
            "type_solver",
            None,
            format!("fixed-point iteration limit ({max_steps}) reached"),
        );
    }

    // Phase 3: Finalize remaining Unknown / Bottom types and report Top conflicts.
    for (id, var) in ssa.vars.iter() {
        let cur = types.get(&id).cloned().unwrap_or(IrType::Bottom);
        let finalized = match cur {
            IrType::Unknown(_) => cur.finalize_unknown(),
            IrType::Bottom => IrType::Int,
            IrType::Top => {
                let offset = var
                    .def_inst
                    .and_then(|iid| ssa.insts.get(iid).map(|i| i.offset));
                diagnostics.warn(
                    "type_solver",
                    offset,
                    format!(
                        "conflicting types (Top) inferred for {id} (orig v{})",
                        var.orig_reg
                    ),
                );
                IrType::Ref("Ljava/lang/Object;".to_string())
            }
            other => other.finalize_unknown(),
        };
        types.insert(id, finalized);
    }

    // Phase 4: Compute per-use-site casts.
    let mut use_casts: BTreeMap<(InstId, u8), IrType> = BTreeMap::new();
    let mut ret_casts: BTreeMap<InstId, IrType> = BTreeMap::new();

    for (inst_id, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::Invoke {
                kind,
                method: callee,
                proto,
                call_site,
                args,
                ..
            } => {
                if let Some((expected_args, _ret)) =
                    invoke_types(module, *kind, *callee, *proto, *call_site)
                {
                    for (arg_idx, (arg_id, expected)) in match_invoke_args(args, &expected_args)
                        .into_iter()
                        .enumerate()
                    {
                        if let Some(actual) = types.get(&arg_id)
                            && needs_cast(actual, &expected, hierarchy)
                            && let Ok(idx_u8) = u8::try_from(arg_idx)
                        {
                            use_casts.insert((inst_id, idx_u8), expected);
                        }
                    }
                }
            }
            SsaOp::Return { src, .. } => {
                if let Some(expected) = &method_ret_type
                    && *expected != IrType::Bottom
                    && let Some(actual) = types.get(src)
                    && needs_cast(actual, expected, hierarchy)
                {
                    ret_casts.insert(inst_id, expected.clone());
                }
            }
            SsaOp::Aput {
                src,
                array,
                elem_kind,
                ..
            } => {
                let expected = match types.get(array) {
                    Some(IrType::Array(elem)) => Some((**elem).clone()),
                    _ => mem_kind_hint(*elem_kind),
                };
                if let Some(exp) = expected
                    && let Some(actual) = types.get(src)
                    && needs_cast(actual, &exp, hierarchy)
                {
                    use_casts.insert((inst_id, 0), exp);
                }
            }
            SsaOp::Iput {
                src,
                object,
                field_idx,
                ..
            } => {
                if let Some((owner, field_ty)) = field_types(module, *field_idx) {
                    if let Some(actual_src) = types.get(src)
                        && needs_cast(actual_src, &field_ty, hierarchy)
                    {
                        use_casts.insert((inst_id, 0), field_ty);
                    }
                    if let Some(actual_obj) = types.get(object)
                        && needs_cast(actual_obj, &owner, hierarchy)
                    {
                        use_casts.insert((inst_id, 1), owner);
                    }
                }
            }
            SsaOp::Sput { src, field_idx, .. } => {
                if let Some((_owner, field_ty)) = field_types(module, *field_idx)
                    && let Some(actual_src) = types.get(src)
                    && needs_cast(actual_src, &field_ty, hierarchy)
                {
                    use_casts.insert((inst_id, 0), field_ty);
                }
            }
            SsaOp::Throw { exc } => {
                if let Some(actual) = types.get(exc) {
                    if *actual == IrType::Null {
                        use_casts.insert(
                            (inst_id, 0),
                            IrType::Ref("Ljava/lang/NullPointerException;".to_string()),
                        );
                    } else {
                        let throwable = IrType::Ref("Ljava/lang/Throwable;".to_string());
                        if needs_cast(actual, &throwable, hierarchy) {
                            use_casts.insert((inst_id, 0), throwable);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    TypedSsaFunc {
        ssa,
        types,
        use_casts,
        ret_casts,
        diagnostics,
    }
}

fn is_zero_const_unknown(id: SsaId, ty: &IrType, const_meta: &BTreeMap<SsaId, ConstMeta>) -> bool {
    matches!(ty, IrType::Unknown(_))
        && const_meta
            .get(&id)
            .is_some_and(|m| !m.is_wide && m.bits == 0)
}

fn recompute_phi_type(
    dst: SsaId,
    ssa: &SsaFunc,
    types: &BTreeMap<SsaId, IrType>,
    const_meta: &BTreeMap<SsaId, ConstMeta>,
    hierarchy: &TypeHierarchy,
) -> Option<IrType> {
    let var = ssa.vars.get(dst)?;
    if var.def_inst.is_some() || var.is_param {
        return None;
    }
    let block = ssa.blocks.get(&var.def_block)?;
    let phi = block.phis.iter().find(|p| p.dst == dst)?;
    let mut acc = IrType::Bottom;
    for &(_pred, input) in &phi.inputs {
        let Some(ty) = types.get(&input) else {
            continue;
        };
        if *ty == IrType::Bottom {
            continue;
        }
        if matches!(acc, IrType::Ref(_) | IrType::Array(_))
            && is_zero_const_unknown(input, ty, const_meta)
        {
            continue;
        }
        if matches!(ty, IrType::Ref(_) | IrType::Array(_)) && acc == IrType::Bottom {
            acc = ty.clone();
            continue;
        }
        acc = acc.join(ty, hierarchy);
    }
    Some(acc)
}

fn initial_const_type(bits: i64, is_wide: bool, is_high16: bool) -> IrType {
    if is_wide {
        return IrType::Unknown(UnknownKind::ANY_WIDE);
    }
    if bits == 0 {
        let _ = is_high16;
        return IrType::Unknown(UnknownKind(UnknownKind::ANY_NARROW.0 | UnknownKind::NULL));
    }
    if bits == 1 {
        return IrType::Unknown(UnknownKind::ANY_NARROW);
    }
    if (0..=127).contains(&bits) {
        IrType::Unknown(UnknownKind(
            UnknownKind::BYTE
                | UnknownKind::SHORT
                | UnknownKind::CHAR
                | UnknownKind::INT
                | UnknownKind::FLOAT,
        ))
    } else if (-128..=127).contains(&bits) {
        IrType::Unknown(UnknownKind(
            UnknownKind::BYTE | UnknownKind::SHORT | UnknownKind::INT | UnknownKind::FLOAT,
        ))
    } else if (0..=32767).contains(&bits) {
        IrType::Unknown(UnknownKind(
            UnknownKind::SHORT | UnknownKind::CHAR | UnknownKind::INT | UnknownKind::FLOAT,
        ))
    } else if (-32768..=32767).contains(&bits) {
        IrType::Unknown(UnknownKind(
            UnknownKind::SHORT | UnknownKind::INT | UnknownKind::FLOAT,
        ))
    } else if (0..=65535).contains(&bits) {
        IrType::Unknown(UnknownKind(
            UnknownKind::CHAR | UnknownKind::INT | UnknownKind::FLOAT,
        ))
    } else {
        IrType::Unknown(UnknownKind::INT_FLOAT)
    }
}

fn hint_kind_from_type(ty: &IrType) -> Option<ConstHintKind> {
    match ty {
        IrType::Boolean => Some(ConstHintKind::Boolean),
        IrType::Byte => Some(ConstHintKind::Byte),
        IrType::Short => Some(ConstHintKind::Short),
        IrType::Char => Some(ConstHintKind::Char),
        IrType::Int => Some(ConstHintKind::Int),
        IrType::Float => Some(ConstHintKind::Float),
        IrType::Long => Some(ConstHintKind::Long),
        IrType::Double => Some(ConstHintKind::Double),
        IrType::Null | IrType::Ref(_) | IrType::Array(_) => Some(ConstHintKind::Ref),
        IrType::Generic(_) if ty.is_reference() => Some(ConstHintKind::Ref),
        IrType::Unknown(k) if k.0 == UnknownKind::ARRAY || k.0 == UnknownKind::OBJECT => {
            Some(ConstHintKind::Ref)
        }
        _ => None,
    }
}

fn resolve_const_from_hints(meta: ConstMeta, hints: &BTreeSet<ConstHintKind>) -> IrType {
    if hints.is_empty() {
        return initial_const_type(meta.bits, meta.is_wide, false);
    }

    if hints.len() == 1
        && let Some(&only) = hints.iter().next()
    {
        return match only {
            ConstHintKind::Ref if !meta.is_wide && meta.bits == 0 => IrType::Null,
            ConstHintKind::Boolean if !meta.is_wide && (meta.bits == 0 || meta.bits == 1) => {
                IrType::Boolean
            }
            ConstHintKind::Byte if !meta.is_wide && (-128..=127).contains(&meta.bits) => {
                IrType::Byte
            }
            ConstHintKind::Short if !meta.is_wide && (-32768..=32767).contains(&meta.bits) => {
                IrType::Short
            }
            ConstHintKind::Char if !meta.is_wide && (0..=65535).contains(&meta.bits) => {
                IrType::Char
            }
            ConstHintKind::Int if !meta.is_wide => IrType::Int,
            ConstHintKind::Float if !meta.is_wide => IrType::Float,
            ConstHintKind::Long if meta.is_wide => IrType::Long,
            ConstHintKind::Double if meta.is_wide => IrType::Double,
            _ => initial_const_type(meta.bits, meta.is_wide, false),
        };
    }

    // Multiple hint kinds observed: build a deterministic union mask.
    let mut mask = 0u16;
    for &h in hints {
        let bit = match h {
            ConstHintKind::Boolean => UnknownKind::BOOLEAN,
            ConstHintKind::Byte => UnknownKind::BYTE,
            ConstHintKind::Short => UnknownKind::SHORT,
            ConstHintKind::Char => UnknownKind::CHAR,
            ConstHintKind::Int => UnknownKind::INT,
            ConstHintKind::Float => UnknownKind::FLOAT,
            ConstHintKind::Long => UnknownKind::LONG,
            ConstHintKind::Double => UnknownKind::DOUBLE,
            ConstHintKind::Ref => UnknownKind::NULL,
        };
        mask |= bit;
    }
    IrType::Unknown(UnknownKind(mask))
}

fn apply_const_hint(
    target: SsaId,
    hint: &IrType,
    const_meta: &BTreeMap<SsaId, ConstMeta>,
    const_hints: &mut BTreeMap<SsaId, BTreeSet<ConstHintKind>>,
    types: &mut BTreeMap<SsaId, IrType>,
) -> bool {
    let Some(&meta) = const_meta.get(&target) else {
        return false;
    };
    let Some(kind) = hint_kind_from_type(hint) else {
        return false;
    };
    // Reject impossible hint shapes for this constant bit pattern.
    let valid = match kind {
        ConstHintKind::Ref => !meta.is_wide && meta.bits == 0,
        ConstHintKind::Boolean => !meta.is_wide && (meta.bits == 0 || meta.bits == 1),
        ConstHintKind::Byte => !meta.is_wide && (-128..=127).contains(&meta.bits),
        ConstHintKind::Short => !meta.is_wide && (-32768..=32767).contains(&meta.bits),
        ConstHintKind::Char => !meta.is_wide && (0..=65535).contains(&meta.bits),
        ConstHintKind::Int | ConstHintKind::Float => !meta.is_wide,
        ConstHintKind::Long | ConstHintKind::Double => meta.is_wide,
    };
    if !valid {
        return false;
    }
    let set = const_hints.entry(target).or_default();
    if !set.insert(kind) {
        return false;
    }
    let resolved = resolve_const_from_hints(meta, set);
    let old = types.get(&target).cloned().unwrap_or(IrType::Bottom);
    if resolved != old {
        types.insert(target, resolved);
        true
    } else {
        false
    }
}

fn type_from_idx(module: &DexModule, idx: TypeIdx) -> Option<IrType> {
    let desc = module.type_desc(idx).ok()?.to_string_lossy();
    Some(IrType::from_descriptor(&desc))
}

fn field_types(module: &DexModule, field_idx: FieldIdx) -> Option<(IrType, IrType)> {
    let f = module.field(field_idx).ok()?;
    let owner = type_from_idx(module, f.class_idx)?;
    let fty = type_from_idx(module, f.type_idx)?;
    Some((owner, fty))
}

fn invoke_types(
    module: &DexModule,
    kind: InvokeKind,
    method: Option<MethodIdx>,
    proto_override: Option<ProtoIdx>,
    call_site: Option<CallSiteIdx>,
) -> Option<(Vec<IrType>, IrType)> {
    let proto_idx = proto_override
        .or_else(|| method.and_then(|m| module.method(m).ok().map(|mr| mr.proto_idx)))
        .or_else(|| {
            call_site.and_then(|c| module.call_site(c).ok().map(|cs| cs.method_proto_idx))
        })?;
    let proto = module.proto(proto_idx).ok()?;
    let ret = type_from_idx(module, proto.return_type_idx).unwrap_or(IrType::Bottom);

    let mut expected_args = Vec::with_capacity(proto.parameters.len() + 1);
    let has_receiver = !matches!(kind, InvokeKind::Static | InvokeKind::Custom);
    if has_receiver {
        let recv_ty = match kind {
            InvokeKind::Polymorphic => IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_string()),
            _ => method
                .and_then(|m| module.method(m).ok())
                .and_then(|mr| type_from_idx(module, mr.class_idx))
                .unwrap_or_else(|| IrType::Ref("Ljava/lang/Object;".to_string())),
        };
        expected_args.push(recv_ty);
    }
    for &p in &proto.parameters {
        expected_args
            .push(type_from_idx(module, p).unwrap_or(IrType::Unknown(UnknownKind::UNKNOWN)));
    }
    Some((expected_args, ret))
}

fn match_invoke_args(args: &[SsaId], expected: &[IrType]) -> Vec<(SsaId, IrType)> {
    if args.len() == expected.len() {
        return args.iter().copied().zip(expected.iter().cloned()).collect();
    }
    // Handle raw register lists where wide arguments occupy two consecutive slots.
    let mut out = Vec::with_capacity(expected.len());
    let mut idx = 0usize;
    for exp in expected {
        let Some(&arg_id) = args.get(idx) else {
            break;
        };
        out.push((arg_id, exp.clone()));
        idx += if exp.is_wide() { 2 } else { 1 };
    }
    out
}

fn resolve_method_signature_types(
    module: &DexModule,
    class_type: TypeIdx,
    method: &MethodDef,
    method_sig: Option<&MethodSignature>,
) -> (Option<IrType>, Vec<IrType>) {
    let mut params = Vec::new();
    let is_static = method.access_flags.is_static();

    if !is_static && let Some(this_ty) = type_from_idx(module, class_type) {
        params.push(this_ty);
    }

    let Ok(mref) = module.method(method.method_idx) else {
        return (None, params);
    };
    let Ok(proto) = module.proto(mref.proto_idx) else {
        return (None, params);
    };

    let ret_desc = module
        .type_desc(proto.return_type_idx)
        .ok()
        .map(|s| s.to_string_lossy());
    let ret_type = ret_desc.as_deref().map(|desc| {
        if let Some(sig) = method_sig
            && sig.return_type.to_descriptor() == desc
        {
            IrType::Generic(sig.return_type.clone())
        } else {
            IrType::from_descriptor(desc)
        }
    });

    let sig_params_match = method_sig.is_some_and(|sig| sig.params.len() == proto.parameters.len());
    for (i, &p_idx) in proto.parameters.iter().enumerate() {
        let desc = module.type_desc(p_idx).ok().map(|s| s.to_string_lossy());
        let ty = match desc.as_deref() {
            Some(d) if sig_params_match => {
                if let Some(sig) = method_sig
                    && let Some(gp) = sig.params.get(i)
                    && gp.to_descriptor() == d
                {
                    IrType::Generic(gp.clone())
                } else {
                    IrType::from_descriptor(d)
                }
            }
            Some(d) => IrType::from_descriptor(d),
            None => IrType::Unknown(UnknownKind::UNKNOWN),
        };
        params.push(ty);
    }

    (ret_type, params)
}

fn build_handler_types(
    module: &DexModule,
    hierarchy: &TypeHierarchy,
    method: &MethodDef,
) -> BTreeMap<u32, IrType> {
    let mut map: BTreeMap<u32, IrType> = BTreeMap::new();
    let Some(body) = &method.body else {
        return map;
    };
    for try_block in &body.try_blocks {
        for handler in &try_block.handlers {
            let ty = type_from_idx(module, handler.type_idx)
                .unwrap_or_else(|| IrType::Ref("Ljava/lang/Throwable;".to_string()));
            map.entry(handler.addr)
                .and_modify(|cur| *cur = cur.join(&ty, hierarchy))
                .or_insert(ty);
        }
        if let Some(addr) = try_block.catch_all_addr {
            let throwable = IrType::Ref("Ljava/lang/Throwable;".to_string());
            map.entry(addr)
                .and_modify(|cur| *cur = cur.join(&throwable, hierarchy))
                .or_insert(throwable);
        }
    }
    map
}

fn mem_kind_hint(kind: MemKind) -> Option<IrType> {
    match kind {
        MemKind::Boolean => Some(IrType::Boolean),
        MemKind::Byte => Some(IrType::Byte),
        MemKind::Char => Some(IrType::Char),
        MemKind::Short => Some(IrType::Short),
        MemKind::Word => Some(IrType::Unknown(UnknownKind::INT_FLOAT)),
        MemKind::Wide => Some(IrType::Unknown(UnknownKind::ANY_WIDE)),
        MemKind::Object => Some(IrType::Unknown(UnknownKind::ANY_REF)),
    }
}

fn unary_types(op: &UnaryOp) -> (IrType, IrType) {
    use UnaryOp::*;
    match op {
        NegInt | NotInt => (IrType::Int, IrType::Int),
        NegLong | NotLong => (IrType::Long, IrType::Long),
        NegFloat => (IrType::Float, IrType::Float),
        NegDouble => (IrType::Double, IrType::Double),
        IntToLong => (IrType::Int, IrType::Long),
        IntToFloat => (IrType::Int, IrType::Float),
        IntToDouble => (IrType::Int, IrType::Double),
        LongToInt => (IrType::Long, IrType::Int),
        LongToFloat => (IrType::Long, IrType::Float),
        LongToDouble => (IrType::Long, IrType::Double),
        FloatToInt => (IrType::Float, IrType::Int),
        FloatToLong => (IrType::Float, IrType::Long),
        FloatToDouble => (IrType::Float, IrType::Double),
        DoubleToInt => (IrType::Double, IrType::Int),
        DoubleToLong => (IrType::Double, IrType::Long),
        DoubleToFloat => (IrType::Double, IrType::Float),
        IntToByte => (IrType::Int, IrType::Byte),
        IntToChar => (IrType::Int, IrType::Char),
        IntToShort => (IrType::Int, IrType::Short),
    }
}

fn binary_types(op: &BinaryOp) -> (IrType, IrType, IrType) {
    use BinaryOp::*;
    match op {
        AddInt | SubInt | MulInt | DivInt | RemInt | AndInt | OrInt | XorInt | ShlInt | ShrInt
        | UshrInt => (IrType::Int, IrType::Int, IrType::Int),
        AddLong | SubLong | MulLong | DivLong | RemLong | AndLong | OrLong | XorLong => {
            (IrType::Long, IrType::Long, IrType::Long)
        }
        ShlLong | ShrLong | UshrLong => (IrType::Long, IrType::Int, IrType::Long),
        AddFloat | SubFloat | MulFloat | DivFloat | RemFloat => {
            (IrType::Float, IrType::Float, IrType::Float)
        }
        AddDouble | SubDouble | MulDouble | DivDouble | RemDouble => {
            (IrType::Double, IrType::Double, IrType::Double)
        }
        CmplFloat | CmpgFloat => (IrType::Float, IrType::Float, IrType::Int),
        CmplDouble | CmpgDouble => (IrType::Double, IrType::Double, IrType::Int),
        CmpLong => (IrType::Long, IrType::Long, IrType::Int),
    }
}

fn erased_ref_desc(ty: &IrType) -> Option<String> {
    match ty {
        IrType::Ref(d) => Some(d.clone()),
        IrType::Array(_) => Some(ty.to_descriptor()),
        IrType::Generic(g) if ty.is_reference() => Some(g.to_descriptor()),
        _ => None,
    }
}

fn needs_cast(actual: &IrType, expected: &IrType, hierarchy: &TypeHierarchy) -> bool {
    use IrType::*;
    if actual == expected {
        return false;
    }
    if matches!(actual, Bottom | Top | Unknown(_)) || matches!(expected, Bottom | Top | Unknown(_))
    {
        return false;
    }
    if *actual == Null && expected.is_reference() {
        return false;
    }
    if matches!(
        (actual, expected),
        (Int, Byte | Short | Char | Boolean)
            | (Boolean, Int | Byte | Short | Char)
            | (Short, Byte | Char)
            | (Byte, Char)
            | (Char, Byte | Short)
    ) {
        return true;
    }
    if let (Some(a_desc), Some(e_desc)) = (erased_ref_desc(actual), erased_ref_desc(expected)) {
        return !hierarchy.is_subtype(&a_desc, &e_desc);
    }
    actual.is_reference() != expected.is_reference()
}

// Keep unused import suppression clean when BlockId is referenced only indirectly.
const _: fn(BlockId) = |_| {};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{Arena, ArenaIndex, LocalId};
    use crate::ssa::{SsaBlock, SsaInst, SsaPhi, SsaVarInfo};
    use dexutils_dex::model::{DexProvenance, MethodRef, ProtoDef};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{AccessFlags, MethodIdx, ProtoIdx, StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;

    fn make_module_with_methods(
        descs: &[&str],
        protos: &[(&str, &[&str])],
        methods: &[(&str, usize, usize)],
    ) -> DexModule {
        let mut strings: Vec<Mutf8String> = Vec::new();
        let mut str_map: BTreeMap<String, StringIdx> = BTreeMap::new();
        let mut intern = |s: &str| -> StringIdx {
            if let Some(&idx) = str_map.get(s) {
                return idx;
            }
            let idx = StringIdx(strings.len() as u32);
            strings.push(Mutf8String::from_str_lossy(s));
            str_map.insert(s.to_string(), idx);
            idx
        };

        let shorty = intern("V");
        let mut types: Vec<StringIdx> = Vec::new();
        let mut type_map: BTreeMap<String, TypeIdx> = BTreeMap::new();
        let mut intern_type = |d: &str| -> TypeIdx {
            if let Some(&idx) = type_map.get(d) {
                return idx;
            }
            let s = intern(d);
            let idx = TypeIdx(types.len() as u32);
            types.push(s);
            type_map.insert(d.to_string(), idx);
            idx
        };

        for &d in descs {
            intern_type(d);
        }

        let mut proto_defs = Vec::new();
        for &(ret, params) in protos {
            let ret_idx = intern_type(ret);
            let p_idxs = params.iter().map(|&p| intern_type(p)).collect();
            proto_defs.push(ProtoDef {
                shorty_idx: shorty,
                return_type_idx: ret_idx,
                parameters: p_idxs,
            });
        }

        let mut method_refs = Vec::new();
        for &(name, cls_idx, proto_idx) in methods {
            method_refs.push(MethodRef {
                class_idx: TypeIdx(cls_idx as u32),
                proto_idx: ProtoIdx(proto_idx as u32),
                name_idx: intern(name),
            });
        }

        DexModule {
            provenance: DexProvenance {
                version: DexVersion::V035,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 0,
                container_size: 0,
                checksum_valid: None,
                signature_valid: None,
                map_item_count: 0,
            },
            strings,
            types,
            protos: proto_defs,
            fields: Vec::new(),
            methods: method_refs,
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        }
    }

    fn make_var(
        vars: &mut Arena<SsaId, SsaVarInfo>,
        reg: u16,
        block: BlockId,
        is_param: bool,
    ) -> SsaId {
        let id = SsaId::from_raw(vars.len());
        vars.push(SsaVarInfo {
            id,
            orig_reg: reg,
            local: LocalId::from_raw(id.raw()),
            def_block: block,
            def_inst: None,
            is_param,
            is_this: false,
            name_hint: None,
        });
        id
    }

    #[test]
    fn aget_object_fixed_point_propagation() {
        let module = make_module_with_methods(
            &["LTest;", "[[Ljava/lang/String;"],
            &[("V", &["[[Ljava/lang/String;"])],
            &[("foo", 0, 0)],
        );
        let hierarchy = crate::hierarchy::core_jdk_hierarchy();
        let b0 = BlockId::from_raw(0);
        let mut vars = Arena::new();
        let p0 = make_var(&mut vars, 0, b0, true);
        let idx = make_var(&mut vars, 1, b0, false);
        let row = make_var(&mut vars, 2, b0, false);
        let row_copy = make_var(&mut vars, 3, b0, false);
        let elem = make_var(&mut vars, 4, b0, false);

        let mut insts = Arena::new();
        let i0 = insts.push(SsaInst {
            id: InstId::from_raw(0),
            offset: 0,
            line: None,
            op: SsaOp::Const {
                dst: idx,
                bits: 0,
                is_wide: false,
                is_high16: false,
            },
        });
        let i1 = insts.push(SsaInst {
            id: InstId::from_raw(1),
            offset: 1,
            line: None,
            op: SsaOp::Aget {
                dst: row,
                array: p0,
                index: idx,
                elem_kind: MemKind::Object,
            },
        });
        let i2 = insts.push(SsaInst {
            id: InstId::from_raw(2),
            offset: 2,
            line: None,
            op: SsaOp::Move {
                dst: row_copy,
                src: row,
                is_object: true,
                is_wide: false,
            },
        });
        let i3 = insts.push(SsaInst {
            id: InstId::from_raw(3),
            offset: 3,
            line: None,
            op: SsaOp::Aget {
                dst: elem,
                array: row_copy,
                index: idx,
                elem_kind: MemKind::Object,
            },
        });

        let mut blocks = BTreeMap::new();
        blocks.insert(
            b0,
            SsaBlock {
                id: b0,
                phis: Vec::new(),
                insts: vec![i0, i1, i2, i3],
            },
        );
        let ssa = SsaFunc {
            entry: b0,
            exit: b0,
            vars,
            insts,
            blocks,
            params: vec![p0],
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        let method = MethodDef {
            method_idx: MethodIdx(0),
            access_flags: AccessFlags(AccessFlags::STATIC),
            hiddenapi: None,
            annotations: Vec::new(),
            parameter_annotations: Vec::new(),
            parameter_names: Vec::new(),
            body: None,
        };
        let typed = infer_types(ssa, &module, &hierarchy, TypeIdx(0), &method, None);
        assert_eq!(
            typed.types[&row],
            IrType::Array(Box::new(IrType::Ref("Ljava/lang/String;".to_string())))
        );
        assert_eq!(
            typed.types[&elem],
            IrType::Ref("Ljava/lang/String;".to_string())
        );
        assert_eq!(typed.types[&idx], IrType::Int);
    }

    #[test]
    fn const_zero_refines_to_null_false_and_int() {
        let module = make_module_with_methods(
            &["LTest;", "Ljava/lang/String;"],
            &[
                ("Ljava/lang/String;", &[]),
                ("V", &["Z"]),
                ("V", &["Ljava/lang/String;"]),
            ],
            &[("foo", 0, 0), ("takeBool", 0, 1), ("takeStr", 0, 2)],
        );
        let hierarchy = crate::hierarchy::core_jdk_hierarchy();
        let b0 = BlockId::from_raw(0);
        let mut vars = Arena::new();
        let c_null = make_var(&mut vars, 0, b0, false);
        let c_false = make_var(&mut vars, 1, b0, false);
        let c_int = make_var(&mut vars, 2, b0, false);
        let sum = make_var(&mut vars, 3, b0, false);

        let mut insts = Arena::new();
        let i0 = insts.push(SsaInst {
            id: InstId::from_raw(0),
            offset: 0,
            line: None,
            op: SsaOp::Const {
                dst: c_null,
                bits: 0,
                is_wide: false,
                is_high16: false,
            },
        });
        let i1 = insts.push(SsaInst {
            id: InstId::from_raw(1),
            offset: 1,
            line: None,
            op: SsaOp::Const {
                dst: c_false,
                bits: 0,
                is_wide: false,
                is_high16: false,
            },
        });
        let i2 = insts.push(SsaInst {
            id: InstId::from_raw(2),
            offset: 2,
            line: None,
            op: SsaOp::Const {
                dst: c_int,
                bits: 0,
                is_wide: false,
                is_high16: false,
            },
        });
        let i3 = insts.push(SsaInst {
            id: InstId::from_raw(3),
            offset: 3,
            line: None,
            op: SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(MethodIdx(1)),
                proto: None,
                call_site: None,
                args: vec![c_false],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        });
        let i4 = insts.push(SsaInst {
            id: InstId::from_raw(4),
            offset: 4,
            line: None,
            op: SsaOp::BinaryLit {
                op: BinaryOp::AddInt,
                dst: sum,
                lhs: c_int,
                lit: 5,
                is_rsub: false,
            },
        });
        let i5 = insts.push(SsaInst {
            id: InstId::from_raw(5),
            offset: 5,
            line: None,
            op: SsaOp::Return {
                src: c_null,
                is_wide: false,
                is_object: true,
            },
        });

        let mut blocks = BTreeMap::new();
        blocks.insert(
            b0,
            SsaBlock {
                id: b0,
                phis: Vec::new(),
                insts: vec![i0, i1, i2, i3, i4, i5],
            },
        );
        let ssa = SsaFunc {
            entry: b0,
            exit: b0,
            vars,
            insts,
            blocks,
            params: Vec::new(),
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        let method = MethodDef {
            method_idx: MethodIdx(0),
            access_flags: AccessFlags(AccessFlags::STATIC),
            hiddenapi: None,
            annotations: Vec::new(),
            parameter_annotations: Vec::new(),
            parameter_names: Vec::new(),
            body: None,
        };
        let typed = infer_types(ssa, &module, &hierarchy, TypeIdx(0), &method, None);
        assert_eq!(typed.types[&c_null], IrType::Null);
        assert_eq!(typed.types[&c_false], IrType::Boolean);
        assert_eq!(typed.types[&c_int], IrType::Int);
        assert!(typed.ret_casts.is_empty());
        assert!(typed.use_casts.is_empty());
    }

    #[test]
    fn use_site_casts_on_invoke_and_check_cast_refinement() {
        let module = make_module_with_methods(
            &["LTest;", "Ljava/lang/Object;", "Ljava/lang/String;"],
            &[
                ("V", &["Ljava/lang/Object;", "I"]),
                ("V", &["Ljava/lang/String;", "Z"]),
            ],
            &[("caller", 0, 0), ("target", 0, 1)],
        );
        let hierarchy = crate::hierarchy::core_jdk_hierarchy();
        let b0 = BlockId::from_raw(0);
        let mut vars = Arena::new();
        let p_obj = make_var(&mut vars, 0, b0, true);
        let p_int = make_var(&mut vars, 1, b0, true);
        let refined = make_var(&mut vars, 0, b0, false);

        let mut insts = Arena::new();
        let i0 = insts.push(SsaInst {
            id: InstId::from_raw(0),
            offset: 0,
            line: None,
            op: SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(MethodIdx(1)),
                proto: None,
                call_site: None,
                args: vec![p_obj, p_int],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        });
        let i1 = insts.push(SsaInst {
            id: InstId::from_raw(1),
            offset: 1,
            line: None,
            op: SsaOp::CastRefine {
                dst: refined,
                src: p_obj,
                type_idx: TypeIdx(2),
            },
        });

        let mut blocks = BTreeMap::new();
        blocks.insert(
            b0,
            SsaBlock {
                id: b0,
                phis: Vec::new(),
                insts: vec![i0, i1],
            },
        );
        let ssa = SsaFunc {
            entry: b0,
            exit: b0,
            vars,
            insts,
            blocks,
            params: vec![p_obj, p_int],
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        let method = MethodDef {
            method_idx: MethodIdx(0),
            access_flags: AccessFlags(AccessFlags::STATIC),
            hiddenapi: None,
            annotations: Vec::new(),
            parameter_annotations: Vec::new(),
            parameter_names: Vec::new(),
            body: None,
        };
        let typed = infer_types(ssa, &module, &hierarchy, TypeIdx(0), &method, None);
        assert_eq!(
            typed.types[&p_obj],
            IrType::Ref("Ljava/lang/Object;".to_string())
        );
        assert_eq!(
            typed.types[&refined],
            IrType::Ref("Ljava/lang/String;".to_string())
        );
        assert_eq!(
            typed.use_casts.get(&(i0, 0)),
            Some(&IrType::Ref("Ljava/lang/String;".to_string()))
        );
        assert_eq!(typed.use_casts.get(&(i0, 1)), Some(&IrType::Boolean));
    }

    #[test]
    fn phi_joins_with_hierarchy_lub_and_null() {
        let module = make_module_with_methods(
            &[
                "LTest;",
                "Ljava/io/IOException;",
                "Ljava/lang/RuntimeException;",
            ],
            &[(
                "V",
                &["Ljava/io/IOException;", "Ljava/lang/RuntimeException;"],
            )],
            &[("foo", 0, 0)],
        );
        let hierarchy = crate::hierarchy::core_jdk_hierarchy();
        let b0 = BlockId::from_raw(0);
        let b1 = BlockId::from_raw(1);
        let b2 = BlockId::from_raw(2);
        let mut vars = Arena::new();
        let p_io = make_var(&mut vars, 0, b0, true);
        let p_rt = make_var(&mut vars, 1, b0, true);
        let c_null = make_var(&mut vars, 2, b1, false);
        let joined = make_var(&mut vars, 3, b2, false);

        let mut insts = Arena::new();
        let i0 = insts.push(SsaInst {
            id: InstId::from_raw(0),
            offset: 0,
            line: None,
            op: SsaOp::Const {
                dst: c_null,
                bits: 0,
                is_wide: false,
                is_high16: false,
            },
        });
        let mut blocks = BTreeMap::new();
        blocks.insert(
            b0,
            SsaBlock {
                id: b0,
                phis: Vec::new(),
                insts: Vec::new(),
            },
        );
        blocks.insert(
            b1,
            SsaBlock {
                id: b1,
                phis: Vec::new(),
                insts: vec![i0],
            },
        );
        blocks.insert(
            b2,
            SsaBlock {
                id: b2,
                phis: vec![SsaPhi {
                    dst: joined,
                    orig_reg: 3,
                    inputs: vec![(b0, p_io), (b1, p_rt), (b1, c_null)],
                }],
                insts: Vec::new(),
            },
        );
        let ssa = SsaFunc {
            entry: b0,
            exit: b2,
            vars,
            insts,
            blocks,
            params: vec![p_io, p_rt],
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        let method = MethodDef {
            method_idx: MethodIdx(0),
            access_flags: AccessFlags(AccessFlags::STATIC),
            hiddenapi: None,
            annotations: Vec::new(),
            parameter_annotations: Vec::new(),
            parameter_names: Vec::new(),
            body: None,
        };
        let typed = infer_types(ssa, &module, &hierarchy, TypeIdx(0), &method, None);
        assert_eq!(typed.types[&c_null], IrType::Null);
        assert_eq!(
            typed.types[&joined],
            IrType::Ref("Ljava/lang/Exception;".to_string())
        );
    }
}
