//! Phase C (`desugar`) inverse passes.
//!
//! These passes invert Java language desugaring constructs strictly on proven
//! structural, access-flag, and dataflow evidence.

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::encoded_value::EncodedValue;
use dexutils_dex::model::{ClassDef, FieldDef, MethodDef, MethodHandleMember};
use dexutils_dex::types::{AccessFlags, CallSiteIdx, FieldIdx, MethodIdx, TypeIdx};
use dexutils_ir::lift::{CondOp, InvokeKind};
use dexutils_ir::{ExcRegionId, InstId, SsaFunc, SsaId, SsaOp};

use crate::pass::{InversePass, Proof, ResugarCtx, ResugarState};
use crate::witnesses::{
    BackportWitness, BufferCastWitness, CondyWitness, InterfaceCompanionWitness, LambdaCapture,
    LambdaWitness, NestBridgeKind, NestBridgeWitness, RecordWitness, StringConcatWitness,
    TwrWitness, TypeSwitchWitness,
};

const OBJECT_DESC: &str = "Ljava/lang/Object;";
const RECORD_DESC: &str = "Ljava/lang/Record;";
const RECORD_TAG_DESC: &str = "Lcom/android/tools/r8/RecordTag;";
const BUFFER_DESC: &str = "Ljava/nio/Buffer;";
const STRING_BUILDER_DESC: &str = "Ljava/lang/StringBuilder;";
const THROWABLE_DESC: &str = "Ljava/lang/Throwable;";
const AUTO_CLOSEABLE_DESC: &str = "Ljava/lang/AutoCloseable;";

/// Detects nest-based access bridge methods that strictly forward a single
/// private field access, private method call, or tagged constructor call.
#[derive(Debug, Default)]
pub struct NestBasedAccessPass;

impl InversePass for NestBasedAccessPass {
    fn name(&self) -> &'static str {
        "nest_based_access"
    }

    type Witness = Vec<NestBridgeWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            for method in &class.direct_methods {
                if ctx.is_clinit(method.method_idx) {
                    continue;
                }
                let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                    continue;
                };
                let kind = if ctx.is_init(method.method_idx) {
                    detect_constructor_tag_bridge(ctx, class, method, &typed.ssa)
                } else {
                    detect_member_forward_bridge(ctx, class, method, &typed.ssa)
                };
                let Some(kind) = kind else {
                    continue;
                };
                let callers = ctx.callers_of(method.method_idx);
                witnesses.push(NestBridgeWitness {
                    bridge_method: method.method_idx,
                    kind,
                    callers,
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
            state.hidden_methods.insert(w.bridge_method);
            state.nest_bridges.push(w);
        }
    }
}

fn detect_member_forward_bridge(
    ctx: &ResugarCtx<'_>,
    owner_class: &ClassDef,
    method: &MethodDef,
    ssa: &SsaFunc,
) -> Option<NestBridgeKind> {
    if !method
        .access_flags
        .contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC)
    {
        return None;
    }

    let insts = ResugarCtx::single_body_insts(ssa)?;
    let ops: Vec<_> = insts
        .into_iter()
        .filter(|i| !matches!(i.op, SsaOp::Move { .. }))
        .collect();
    if ops.len() != 2 {
        return None;
    }

    let params: Vec<SsaId> = ssa.params.clone();

    match (&ops[0].op, &ops[1].op) {
        (
            SsaOp::Iget {
                dst,
                object,
                field_idx,
                ..
            },
            SsaOp::Return { src, .. },
        ) if params.len() == 1
            && ResugarCtx::peel_moves(ssa, *object) == params[0]
            && ResugarCtx::peel_moves(ssa, *src) == *dst
            && is_private_field_on(ctx, *field_idx, owner_class.type_idx) =>
        {
            Some(NestBridgeKind::InstanceGet(*field_idx))
        }
        (SsaOp::Sget { dst, field_idx, .. }, SsaOp::Return { src, .. })
            if params.is_empty()
                && ResugarCtx::peel_moves(ssa, *src) == *dst
                && is_private_field_on(ctx, *field_idx, owner_class.type_idx) =>
        {
            Some(NestBridgeKind::StaticGet(*field_idx))
        }
        (
            SsaOp::Iput {
                src,
                object,
                field_idx,
                ..
            },
            ret,
        ) if params.len() == 2
            && ResugarCtx::peel_moves(ssa, *object) == params[0]
            && ResugarCtx::peel_moves(ssa, *src) == params[1]
            && match ret {
                SsaOp::ReturnVoid => true,
                SsaOp::Return { src: r, .. } => ResugarCtx::peel_moves(ssa, *r) == params[1],
                _ => false,
            }
            && is_private_field_on(ctx, *field_idx, owner_class.type_idx) =>
        {
            Some(NestBridgeKind::InstancePut(*field_idx))
        }
        (SsaOp::Sput { src, field_idx, .. }, ret)
            if params.len() == 1
                && ResugarCtx::peel_moves(ssa, *src) == params[0]
                && match ret {
                    SsaOp::ReturnVoid => true,
                    SsaOp::Return { src: r, .. } => ResugarCtx::peel_moves(ssa, *r) == params[0],
                    _ => false,
                }
                && is_private_field_on(ctx, *field_idx, owner_class.type_idx) =>
        {
            Some(NestBridgeKind::StaticPut(*field_idx))
        }
        (
            SsaOp::Invoke {
                kind,
                method: Some(target),
                args,
                dst,
                ..
            },
            ret,
        ) if args.len() == params.len()
            && args
                .iter()
                .zip(params.iter())
                .all(|(&a, &p)| ResugarCtx::peel_moves(ssa, a) == p)
            && match (dst, ret) {
                (None, SsaOp::ReturnVoid) => true,
                (Some(d), SsaOp::Return { src, .. }) => ResugarCtx::peel_moves(ssa, *src) == *d,
                _ => false,
            }
            && is_private_method_on(ctx, *target, owner_class.type_idx) =>
        {
            match kind {
                InvokeKind::Static => Some(NestBridgeKind::InvokeStatic(*target)),
                InvokeKind::Virtual | InvokeKind::Interface | InvokeKind::Super => {
                    Some(NestBridgeKind::InvokeInstance(*target))
                }
                InvokeKind::Direct => Some(NestBridgeKind::InvokeDirect(*target)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn is_private_field_on(ctx: &ResugarCtx<'_>, field_idx: FieldIdx, owner_type: TypeIdx) -> bool {
    let Ok(fref) = ctx.module.field(field_idx) else {
        return false;
    };
    if fref.class_idx != owner_type {
        return false;
    }
    ctx.field_def(field_idx)
        .is_some_and(|(_, def)| def.access_flags.contains(AccessFlags::PRIVATE))
}

fn is_private_method_on(ctx: &ResugarCtx<'_>, method_idx: MethodIdx, owner_type: TypeIdx) -> bool {
    let Ok(mref) = ctx.module.method(method_idx) else {
        return false;
    };
    if mref.class_idx != owner_type {
        return false;
    }
    ctx.method_def(method_idx)
        .is_some_and(|(_, def)| def.access_flags.contains(AccessFlags::PRIVATE))
}

fn detect_constructor_tag_bridge(
    ctx: &ResugarCtx<'_>,
    owner_class: &ClassDef,
    method: &MethodDef,
    ssa: &SsaFunc,
) -> Option<NestBridgeKind> {
    let flags = method.access_flags;
    if !flags.contains(AccessFlags::CONSTRUCTOR | AccessFlags::SYNTHETIC) {
        return None;
    }
    if flags.0 & (AccessFlags::PUBLIC | AccessFlags::PRIVATE | AccessFlags::PROTECTED) != 0 {
        return None;
    }
    let param_descs = ctx.method_param_descs(method.method_idx)?;
    let last_param_desc = param_descs.last()?;
    let tag_class = ctx.class_by_desc(last_param_desc)?;
    if !is_empty_synthetic_tag_class(ctx, tag_class) {
        return None;
    }
    if ssa.params.len() < 2 {
        return None;
    }
    let expected_args = &ssa.params[..ssa.params.len() - 1];

    let insts = ResugarCtx::single_body_insts(ssa)?;
    let ops: Vec<_> = insts
        .into_iter()
        .filter(|i| !matches!(i.op, SsaOp::Move { .. }))
        .collect();
    if ops.len() != 2 {
        return None;
    }
    match (&ops[0].op, &ops[1].op) {
        (
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(target_ctor),
                args,
                dst: None,
                ..
            },
            SsaOp::ReturnVoid,
        ) if ctx.is_init(*target_ctor)
            && is_private_method_on(ctx, *target_ctor, owner_class.type_idx)
            && args.len() == expected_args.len()
            && args
                .iter()
                .zip(expected_args.iter())
                .all(|(&a, &p)| ResugarCtx::peel_moves(ssa, a) == p) =>
        {
            Some(NestBridgeKind::ConstructorTag {
                target_ctor: *target_ctor,
            })
        }
        _ => None,
    }
}

fn is_empty_synthetic_tag_class(ctx: &ResugarCtx<'_>, class: &ClassDef) -> bool {
    if !class.access_flags.contains(AccessFlags::SYNTHETIC) {
        return false;
    }
    if class
        .superclass_idx
        .and_then(|t| ctx.type_desc(t))
        .as_deref()
        != Some(OBJECT_DESC)
    {
        return false;
    }
    class.interfaces.is_empty()
        && class.static_fields.is_empty()
        && class.instance_fields.is_empty()
        && class.direct_methods.is_empty()
        && class.virtual_methods.is_empty()
}

/// Detects static synthetic helper methods semantically equivalent to known
/// standard-library backports.
#[derive(Debug, Default)]
pub struct BackportedMethodPass;

impl InversePass for BackportedMethodPass {
    fn name(&self) -> &'static str {
        "backported_method"
    }

    type Witness = Vec<BackportWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            for method in &class.direct_methods {
                if !method
                    .access_flags
                    .contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC)
                {
                    continue;
                }
                if ctx.is_init(method.method_idx) || ctx.is_clinit(method.method_idx) {
                    continue;
                }
                let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                    continue;
                };
                if let Some(canonical_target) =
                    match_backport_body(ctx, method.method_idx, &typed.ssa)
                {
                    witnesses.push(BackportWitness {
                        helper_method: method.method_idx,
                        canonical_target: canonical_target.to_string(),
                    });
                }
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
            state.hidden_methods.insert(w.helper_method);
            state.backports.push(w);
        }
    }
}

fn match_backport_body(
    ctx: &ResugarCtx<'_>,
    method_idx: MethodIdx,
    ssa: &SsaFunc,
) -> Option<&'static str> {
    let params = ctx.method_param_descs(method_idx)?;
    let ret = ctx.method_return_desc(method_idx)?;

    // Long.hashCode(long) -> int: (int)(x ^ (x >>> 32))
    if params == ["J"] && ret == "I" && is_long_hash_code_body(ssa) {
        return Some("Ljava/lang/Long;->hashCode");
    }

    // Objects.equals(Object, Object) -> boolean
    if params == [OBJECT_DESC, OBJECT_DESC] && ret == "Z" && is_objects_equals_body(ctx, ssa) {
        return Some("Ljava/util/Objects;->equals");
    }

    // Integer.compare(int, int) -> int
    if params == ["I", "I"] && ret == "I" && is_integer_compare_body(ssa) {
        return Some("Ljava/lang/Integer;->compare");
    }

    // Objects.requireNonNullElse(Object, Object) -> Object
    if params == [OBJECT_DESC, OBJECT_DESC]
        && ret == OBJECT_DESC
        && is_require_non_null_else_body(ctx, ssa)
    {
        return Some("Ljava/util/Objects;->requireNonNullElse");
    }

    // Collections.singletonList(Object) -> List (via Arrays.asList/unmodifiableList)
    if params == [OBJECT_DESC] && ret == "Ljava/util/List;" && is_singleton_list_body(ctx, ssa) {
        return Some("Ljava/util/Collections;->singletonList");
    }

    None
}

fn is_long_hash_code_body(ssa: &SsaFunc) -> bool {
    let Some(insts) = ResugarCtx::single_body_insts(ssa) else {
        return false;
    };
    let ops: Vec<_> = insts
        .into_iter()
        .filter(|i| !matches!(i.op, SsaOp::Move { .. }))
        .collect();
    if ops.len() != 4 || ssa.params.len() != 1 {
        return false;
    }
    let p0 = ssa.params[0];
    let shifted = match &ops[0].op {
        SsaOp::BinaryLit {
            op: dexutils_ir::lift::BinaryOp::UshrLong,
            dst,
            lhs,
            lit: 32,
            ..
        } if ResugarCtx::peel_moves(ssa, *lhs) == p0 => *dst,
        _ => return false,
    };
    let xored = match &ops[1].op {
        SsaOp::Binary {
            op: dexutils_ir::lift::BinaryOp::XorLong,
            dst,
            lhs,
            rhs,
        } if (ResugarCtx::peel_moves(ssa, *lhs) == p0
            && ResugarCtx::peel_moves(ssa, *rhs) == shifted)
            || (ResugarCtx::peel_moves(ssa, *lhs) == shifted
                && ResugarCtx::peel_moves(ssa, *rhs) == p0) =>
        {
            *dst
        }
        _ => return false,
    };
    let narrowed = match &ops[2].op {
        SsaOp::Unary {
            op: dexutils_ir::lift::UnaryOp::LongToInt,
            dst,
            src,
        } if ResugarCtx::peel_moves(ssa, *src) == xored => *dst,
        _ => return false,
    };
    matches!(&ops[3].op, SsaOp::Return { src, .. } if ResugarCtx::peel_moves(ssa, *src) == narrowed)
}

fn is_objects_equals_body(ctx: &ResugarCtx<'_>, ssa: &SsaFunc) -> bool {
    if ssa.params.len() != 2 {
        return false;
    }
    let p0 = ssa.params[0];
    let p1 = ssa.params[1];
    let mut has_ref_cmp = false;
    let mut has_null_check = false;
    let mut has_equals_call = false;

    for (_, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::IfCmp {
                op: CondOp::Eq | CondOp::Ne,
                lhs,
                rhs,
                ..
            } => {
                let a = ResugarCtx::peel_moves(ssa, *lhs);
                let b = ResugarCtx::peel_moves(ssa, *rhs);
                if (a == p0 && b == p1) || (a == p1 && b == p0) {
                    has_ref_cmp = true;
                }
            }
            SsaOp::IfZero {
                op: CondOp::Eq | CondOp::Ne,
                src,
                ..
            } => {
                let s = ResugarCtx::peel_moves(ssa, *src);
                if s == p0 || s == p1 {
                    has_null_check = true;
                }
            }
            SsaOp::Invoke {
                kind: InvokeKind::Virtual,
                method: Some(m),
                args,
                ..
            } if ctx.method_sig_key(*m).as_deref() == Some("Ljava/lang/Object;->equals")
                && args.len() == 2 =>
            {
                let a = ResugarCtx::peel_moves(ssa, args[0]);
                let b = ResugarCtx::peel_moves(ssa, args[1]);
                if (a == p0 && b == p1) || (a == p1 && b == p0) {
                    has_equals_call = true;
                }
            }
            SsaOp::Nop
            | SsaOp::Move { .. }
            | SsaOp::Const { .. }
            | SsaOp::Goto { .. }
            | SsaOp::Return { .. } => {}
            _ => return false,
        }
    }

    has_ref_cmp && has_null_check && has_equals_call
}

fn is_integer_compare_body(ssa: &SsaFunc) -> bool {
    if ssa.params.len() != 2 {
        return false;
    }
    let p0 = ssa.params[0];
    let p1 = ssa.params[1];
    let mut cmp_count = 0usize;
    let mut const_returns = BTreeSet::new();

    for (_, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::IfCmp { lhs, rhs, .. } => {
                let a = ResugarCtx::peel_moves(ssa, *lhs);
                let b = ResugarCtx::peel_moves(ssa, *rhs);
                if (a == p0 && b == p1) || (a == p1 && b == p0) {
                    cmp_count += 1;
                } else {
                    return false;
                }
            }
            SsaOp::Const {
                bits,
                is_wide: false,
                ..
            } => {
                let v = *bits as i32;
                if !matches!(v, -1..=1) {
                    return false;
                }
                const_returns.insert(v);
            }
            SsaOp::Nop | SsaOp::Move { .. } | SsaOp::Goto { .. } | SsaOp::Return { .. } => {}
            _ => return false,
        }
    }

    cmp_count == 2 && const_returns.len() == 3
}

fn is_require_non_null_else_body(ctx: &ResugarCtx<'_>, ssa: &SsaFunc) -> bool {
    if ssa.params.len() != 2 {
        return false;
    }
    let p0 = ssa.params[0];
    let p1 = ssa.params[1];
    let mut has_null_check = false;
    let mut has_require_non_null = false;

    for (_, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::IfZero {
                op: CondOp::Eq | CondOp::Ne,
                src,
                ..
            } if ResugarCtx::peel_moves(ssa, *src) == p0 => {
                has_null_check = true;
            }
            SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(m),
                args,
                ..
            } if ctx.method_sig_key(*m).as_deref()
                == Some("Ljava/util/Objects;->requireNonNull")
                && args.len() == 1
                && ResugarCtx::peel_moves(ssa, args[0]) == p1 =>
            {
                has_require_non_null = true;
            }
            SsaOp::Nop | SsaOp::Move { .. } | SsaOp::Goto { .. } | SsaOp::Return { .. } => {}
            _ => return false,
        }
    }

    has_null_check && has_require_non_null
}

fn is_singleton_list_body(ctx: &ResugarCtx<'_>, ssa: &SsaFunc) -> bool {
    if ssa.params.len() != 1 {
        return false;
    }
    let mut has_as_list = false;
    let mut has_unmodifiable = false;
    for (_, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(m),
                ..
            } => match ctx.method_sig_key(*m).as_deref() {
                Some("Ljava/util/Arrays;->asList") => has_as_list = true,
                Some("Ljava/util/Collections;->unmodifiableList") => has_unmodifiable = true,
                _ => return false,
            },
            SsaOp::Nop
            | SsaOp::Move { .. }
            | SsaOp::Const { .. }
            | SsaOp::NewArray { .. }
            | SsaOp::Aput { .. }
            | SsaOp::FilledNewArray { .. }
            | SsaOp::Return { .. }
            | SsaOp::Goto { .. } => {}
            _ => return false,
        }
    }
    has_as_list && has_unmodifiable
}

/// Detects narrowing casts following `java.nio.Buffer` fluent methods when
/// the receiver already has the target subclass type.
#[derive(Debug, Default)]
pub struct BufferCovariantReturnPass;

impl InversePass for BufferCovariantReturnPass {
    fn name(&self) -> &'static str {
        "buffer_covariant_return"
    }

    type Witness = Vec<BufferCastWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for (&method_idx, typed) in ctx.typed_methods {
            let ssa = &typed.ssa;
            for (inst_id, inst) in ssa.insts.iter() {
                let SsaOp::CastRefine { src, type_idx, .. } = inst.op else {
                    continue;
                };
                let Some(target_desc) = ctx.type_desc(type_idx) else {
                    continue;
                };
                if target_desc == BUFFER_DESC
                    || !ctx.hierarchy.is_subtype(&target_desc, BUFFER_DESC)
                {
                    continue;
                }
                let src_root = ResugarCtx::peel_moves(ssa, src);
                let Some(src_def) = ssa.vars.get(src_root).and_then(|v| v.def_inst) else {
                    continue;
                };
                let Some(SsaOp::Invoke {
                    kind: InvokeKind::Virtual,
                    method: Some(m),
                    args,
                    ..
                }) = ssa.insts.get(src_def).map(|i| &i.op)
                else {
                    continue;
                };
                if args.is_empty() {
                    continue;
                }
                let Some(mref) = ctx.module.method(*m).ok() else {
                    continue;
                };
                let Some(name) = ctx.string(mref.name_idx) else {
                    continue;
                };
                if !matches!(
                    name.as_str(),
                    "position" | "limit" | "mark" | "reset" | "clear" | "flip" | "rewind"
                ) {
                    continue;
                }
                if ctx.method_return_desc(*m).as_deref() != Some(BUFFER_DESC) {
                    continue;
                }
                let recv_type = typed.types.get(&ResugarCtx::peel_moves(ssa, args[0]));
                let recv_matches = matches!(
                    recv_type,
                    Some(dexutils_ir::IrType::Ref(r)) if ctx.hierarchy.is_subtype(r, &target_desc)
                );
                if recv_matches {
                    witnesses.push(BufferCastWitness {
                        method_idx,
                        inst_id,
                        target_type: type_idx,
                    });
                }
            }
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        state.buffer_casts.extend(witness);
    }
}

/// Detects synthetic companion classes carrying lowered default and static
/// methods belonging to an interface.
#[derive(Debug, Default)]
pub struct InterfaceMethodCompanionPass;

impl InversePass for InterfaceMethodCompanionPass {
    fn name(&self) -> &'static str {
        "interface_method_companion"
    }

    type Witness = Vec<InterfaceCompanionWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            let flags = class.access_flags;
            if !flags.contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                || flags.is_interface()
                || flags.contains(AccessFlags::ENUM | AccessFlags::ANNOTATION)
            {
                continue;
            }
            if class
                .superclass_idx
                .and_then(|t| ctx.type_desc(t))
                .as_deref()
                != Some(OBJECT_DESC)
            {
                continue;
            }
            if !class.instance_fields.is_empty() || !class.virtual_methods.is_empty() {
                continue;
            }
            let methods: Vec<&MethodDef> = class
                .direct_methods
                .iter()
                .filter(|m| !ctx.is_init(m.method_idx) && !ctx.is_clinit(m.method_idx))
                .collect();
            if methods.is_empty() || !methods.iter().all(|m| m.access_flags.is_static()) {
                continue;
            }

            if let Some(witness) = match_companion_to_interface(ctx, class, &methods) {
                witnesses.push(witness);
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
            let mut reattached: Vec<MethodIdx> =
                w.default_methods.iter().map(|&(cm, _)| cm).collect();
            reattached.extend(w.static_methods.iter().copied());
            state
                .reattached_interface_methods
                .entry(w.interface_class)
                .or_default()
                .extend(reattached);
            state.hidden_classes.insert(w.companion_class);
            state.interface_companions.push(w);
        }
    }
}

fn match_companion_to_interface(
    ctx: &ResugarCtx<'_>,
    companion: &ClassDef,
    methods: &[&MethodDef],
) -> Option<InterfaceCompanionWitness> {
    // Infer candidate interface from leading receiver parameter of default methods.
    let mut candidate_iface_desc: Option<String> = None;
    for m in methods {
        let params = ctx.method_param_descs(m.method_idx)?;
        if let Some(first) = params.first()
            && ctx.hierarchy.is_interface(first)
            && ctx.class_by_desc(first).is_some()
        {
            match &candidate_iface_desc {
                None => candidate_iface_desc = Some(first.clone()),
                Some(prev) if prev == first => {}
                Some(_) => return None,
            }
        }
    }

    let iface_desc = candidate_iface_desc?;
    let iface = ctx.class_by_desc(&iface_desc)?;
    if !iface.access_flags.is_interface() {
        return None;
    }

    let mut default_methods = Vec::new();
    let mut static_methods = Vec::new();

    for m in methods {
        let mref = ctx.module.method(m.method_idx).ok()?;
        let name = ctx.string(mref.name_idx)?;
        let params = ctx.method_param_descs(m.method_idx)?;
        let ret = ctx.method_return_desc(m.method_idx)?;

        if params.first().map(String::as_str) == Some(iface_desc.as_str()) {
            let tail = &params[1..];
            if let Some(iface_m) = iface.virtual_methods.iter().find(|im| {
                ctx.method_name(im.method_idx).as_deref() == Some(name.as_str())
                    && ctx.method_param_descs(im.method_idx).as_deref() == Some(tail)
                    && ctx.method_return_desc(im.method_idx).as_deref() == Some(ret.as_str())
            }) {
                default_methods.push((m.method_idx, iface_m.method_idx));
                continue;
            }
        }

        // Reject if a static method with the exact same signature already exists on `iface`.
        let conflicts = iface.direct_methods.iter().any(|im| {
            im.access_flags.is_static()
                && ctx.method_name(im.method_idx).as_deref() == Some(name.as_str())
                && ctx.method_param_descs(im.method_idx).as_deref() == Some(params.as_slice())
        });
        if conflicts {
            return None;
        }
        static_methods.push(m.method_idx);
    }

    if default_methods.is_empty() && static_methods.is_empty() {
        None
    } else {
        Some(InterfaceCompanionWitness {
            companion_class: companion.class_def_idx,
            interface_class: iface.class_def_idx,
            default_methods,
            static_methods,
        })
    }
}

/// Detects native `LambdaMetafactory` call sites and desugared immutable SAM
/// lambda classes.
#[derive(Debug, Default)]
pub struct LambdaPass;

impl InversePass for LambdaPass {
    fn name(&self) -> &'static str {
        "lambda"
    }

    type Witness = Vec<LambdaWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        // (a) Native invoke-custom lambdas.
        witnesses.extend(detect_invoke_custom_lambdas(ctx));

        // (b) Desugared synthetic lambda classes.
        for class in &ctx.module.classes {
            if let Some(witness) = detect_desugared_lambda_class(ctx, class) {
                witnesses.push(witness);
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
            if let Some(cls) = w.synthetic_class {
                state.hidden_classes.insert(cls);
            }
            state.lambdas.push(w);
        }
    }
}

fn call_site_bootstrap_sig(ctx: &ResugarCtx<'_>, cs_idx: CallSiteIdx) -> Option<String> {
    let cs = ctx.module.call_site(cs_idx).ok()?;
    let mh = ctx.module.method_handle(cs.bootstrap_method).ok()?;
    let MethodHandleMember::Method(bs_method) = mh.member else {
        return None;
    };
    ctx.method_sig_key(bs_method)
}

fn detect_invoke_custom_lambdas(ctx: &ResugarCtx<'_>) -> Vec<LambdaWitness> {
    let mut out = Vec::new();

    for (&method_idx, typed) in ctx.typed_methods {
        for (inst_id, inst) in typed.ssa.insts.iter() {
            let SsaOp::Invoke {
                kind: InvokeKind::Custom,
                call_site: Some(cs_idx),
                ..
            } = inst.op
            else {
                continue;
            };
            let Some(sig) = call_site_bootstrap_sig(ctx, cs_idx) else {
                continue;
            };
            if !matches!(
                sig.as_str(),
                "Ljava/lang/invoke/LambdaMetafactory;->metafactory"
                    | "Ljava/lang/invoke/LambdaMetafactory;->altMetafactory"
            ) {
                continue;
            }
            let Ok(cs) = ctx.module.call_site(cs_idx) else {
                continue;
            };
            let Ok(proto) = ctx.module.proto(cs.method_proto_idx) else {
                continue;
            };
            let sam_interface = proto.return_type_idx;
            let Some(EncodedValue::MethodHandle(impl_mh_idx)) = cs.extra_args.get(1) else {
                continue;
            };
            let Ok(impl_mh) = ctx.module.method_handle(*impl_mh_idx) else {
                continue;
            };
            let MethodHandleMember::Method(impl_method) = impl_mh.member else {
                continue;
            };
            let sam_method = ctx
                .class_by_type(sam_interface)
                .and_then(|iface| {
                    let target_name = ctx.string(cs.method_name_idx)?;
                    iface
                        .virtual_methods
                        .iter()
                        .find(|m| ctx.method_name(m.method_idx).as_deref() == Some(&target_name))
                        .map(|m| m.method_idx)
                })
                .unwrap_or(impl_method);

            out.push(LambdaWitness {
                synthetic_class: None,
                sam_interface,
                sam_method,
                impl_method,
                is_static_instance: false,
                captures: Vec::new(),
                invoke_custom_sites: vec![(method_idx, inst_id)],
            });
        }
    }

    out
}

fn detect_desugared_lambda_class(ctx: &ResugarCtx<'_>, class: &ClassDef) -> Option<LambdaWitness> {
    let flags = class.access_flags;
    if !flags.contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
        || flags.is_interface()
        || flags.contains(AccessFlags::ENUM | AccessFlags::ANNOTATION)
    {
        return None;
    }
    if class
        .superclass_idx
        .and_then(|t| ctx.type_desc(t))
        .as_deref()
        != Some(OBJECT_DESC)
    {
        return None;
    }
    // Must implement exactly one SAM interface.
    if class.interfaces.len() != 1 {
        return None;
    }
    let sam_interface = class.interfaces[0];

    // If the interface is defined in this module, confirm it has a single abstract method.
    let resolved_sam_method = if let Some(iface) = ctx.class_by_type(sam_interface) {
        if !iface.access_flags.is_interface() {
            return None;
        }
        let abstract_methods: Vec<&MethodDef> = iface
            .virtual_methods
            .iter()
            .filter(|m| m.access_flags.is_abstract())
            .collect();
        if abstract_methods.len() != 1 {
            return None;
        }
        Some(abstract_methods[0].method_idx)
    } else {
        None
    };

    // Strict immutability: EVERY instance field must be `final`.
    for field in &class.instance_fields {
        if !field.access_flags.is_final() {
            return None;
        }
    }

    // All instance fields must only be assigned inside `<init>` directly from parameters.
    let inits: Vec<&MethodDef> = class
        .direct_methods
        .iter()
        .filter(|m| ctx.is_init(m.method_idx))
        .collect();
    if inits.len() != 1 {
        return None;
    }
    let init = inits[0];
    let init_typed = ctx.typed_methods.get(&init.method_idx)?;
    let captures = verify_lambda_init(ctx, class, &init_typed.ssa)?;

    // Check optional stateless singleton `INSTANCE` field.
    let is_static_instance = if captures.is_empty() {
        check_stateless_singleton(ctx, class)
    } else {
        false
    };
    if !class.static_fields.is_empty() && !is_static_instance {
        return None;
    }

    // Must have exactly one non-bridge virtual method implementing the SAM method.
    let non_bridge_virtuals: Vec<&MethodDef> = class
        .virtual_methods
        .iter()
        .filter(|m| !m.access_flags.contains(AccessFlags::BRIDGE))
        .collect();
    if non_bridge_virtuals.len() != 1 {
        return None;
    }
    let sam_impl = non_bridge_virtuals[0];
    let sam_method = resolved_sam_method.unwrap_or(sam_impl.method_idx);

    let typed = ctx.typed_methods.get(&sam_impl.method_idx)?;
    let capture_fields: BTreeSet<FieldIdx> = captures.iter().map(|c| c.field_idx).collect();
    let impl_method = verify_sam_forwarding_body(ctx, &typed.ssa, &capture_fields)?;

    Some(LambdaWitness {
        synthetic_class: Some(class.class_def_idx),
        sam_interface,
        sam_method,
        impl_method,
        is_static_instance,
        captures,
        invoke_custom_sites: Vec::new(),
    })
}

fn verify_lambda_init(
    ctx: &ResugarCtx<'_>,
    class: &ClassDef,
    ssa: &SsaFunc,
) -> Option<Vec<LambdaCapture>> {
    let this_ssa = *ssa.params.first()?;
    let param_set: BTreeSet<SsaId> = ssa.params.iter().skip(1).copied().collect();
    let mut assigned: BTreeMap<FieldIdx, SsaId> = BTreeMap::new();
    let mut saw_super_init = false;

    for (_, inst) in ssa.insts.iter() {
        match &inst.op {
            SsaOp::Nop | SsaOp::Move { .. } | SsaOp::Goto { .. } | SsaOp::ReturnVoid => {}
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(m),
                args,
                dst: None,
                ..
            } if ctx.method_sig_key(*m).as_deref() == Some("Ljava/lang/Object;-><init>")
                && args.len() == 1
                && ResugarCtx::peel_moves(ssa, args[0]) == this_ssa =>
            {
                saw_super_init = true;
            }
            SsaOp::Iput {
                src,
                object,
                field_idx,
                ..
            } if ResugarCtx::peel_moves(ssa, *object) == this_ssa => {
                let val = ResugarCtx::peel_moves(ssa, *src);
                if !param_set.contains(&val) {
                    return None;
                }
                if assigned.insert(*field_idx, val).is_some() {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if !saw_super_init || assigned.len() != class.instance_fields.len() {
        return None;
    }

    let mut captures = Vec::with_capacity(class.instance_fields.len());
    for field in &class.instance_fields {
        let &param_ssa = assigned.get(&field.field_idx)?;
        let Ok(fref) = ctx.module.field(field.field_idx) else {
            return None;
        };
        let name_hint = ssa.vars.get(param_ssa).and_then(|v| v.name_hint.clone());
        captures.push(LambdaCapture {
            field_idx: field.field_idx,
            name_hint,
            field_type: fref.type_idx,
        });
    }

    Some(captures)
}

fn check_stateless_singleton(ctx: &ResugarCtx<'_>, class: &ClassDef) -> bool {
    if class.static_fields.len() != 1 {
        return false;
    }
    let field = &class.static_fields[0];
    if !field
        .access_flags
        .contains(AccessFlags::STATIC | AccessFlags::FINAL)
    {
        return false;
    }
    let Ok(fref) = ctx.module.field(field.field_idx) else {
        return false;
    };
    if fref.type_idx != class.type_idx {
        return false;
    }
    let Some(clinit) = ctx.clinit_of(class) else {
        return false;
    };
    let Some(typed) = ctx.typed_methods.get(&clinit.method_idx) else {
        return false;
    };
    let mut saw_new = false;
    let mut saw_sput = false;
    for (_, inst) in typed.ssa.insts.iter() {
        match inst.op {
            SsaOp::NewInstance { type_idx, .. } if type_idx == class.type_idx => saw_new = true,
            SsaOp::Sput { field_idx, .. } if field_idx == field.field_idx => saw_sput = true,
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(m),
                ..
            } if ctx.is_init(m) => {}
            SsaOp::Nop | SsaOp::Move { .. } | SsaOp::Goto { .. } | SsaOp::ReturnVoid => {}
            _ => return false,
        }
    }
    saw_new && saw_sput
}

fn verify_sam_forwarding_body(
    ctx: &ResugarCtx<'_>,
    ssa: &SsaFunc,
    capture_fields: &BTreeSet<FieldIdx>,
) -> Option<MethodIdx> {
    let this_ssa = *ssa.params.first()?;
    let insts = ResugarCtx::single_body_insts(ssa)?;
    let mut target_call: Option<(MethodIdx, Option<SsaId>)> = None;
    let mut saw_return = false;

    for inst in insts {
        match &inst.op {
            SsaOp::Nop | SsaOp::Move { .. } => {}
            SsaOp::Iget {
                object, field_idx, ..
            } if ResugarCtx::peel_moves(ssa, *object) == this_ssa
                && capture_fields.contains(field_idx) => {}
            SsaOp::CastRefine { .. } => {}
            SsaOp::Invoke {
                method: Some(target),
                args,
                dst,
                ..
            } if target_call.is_none() => {
                // `this` must not escape directly as an argument to the target.
                if args
                    .iter()
                    .any(|&a| ResugarCtx::peel_moves(ssa, a) == this_ssa)
                {
                    return None;
                }
                let _ = ctx.module.method(*target).ok()?;
                target_call = Some((*target, *dst));
            }
            SsaOp::ReturnVoid if matches!(target_call, Some((_, None))) => {
                saw_return = true;
            }
            SsaOp::Return { src, .. } => {
                if let Some((_, Some(dst))) = target_call
                    && ResugarCtx::peel_moves(ssa, *src) == dst
                {
                    saw_return = true;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if saw_return {
        target_call.map(|(m, _)| m)
    } else {
        None
    }
}

/// Detects `StringConcatFactory` call sites and linear, non-escaping
/// single-block `StringBuilder` concatenation chains.
#[derive(Debug, Default)]
pub struct StringConcatPass;

impl InversePass for StringConcatPass {
    fn name(&self) -> &'static str {
        "string_concat"
    }

    type Witness = Vec<StringConcatWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for (&method_idx, typed) in ctx.typed_methods {
            witnesses.extend(detect_invoke_custom_concats(ctx, method_idx, &typed.ssa));
            witnesses.extend(detect_string_builder_chains(ctx, method_idx, &typed.ssa));
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        state.string_concats.extend(witness);
    }
}

fn detect_invoke_custom_concats(
    ctx: &ResugarCtx<'_>,
    method_idx: MethodIdx,
    ssa: &SsaFunc,
) -> Vec<StringConcatWitness> {
    let mut out = Vec::new();
    for (inst_id, inst) in ssa.insts.iter() {
        let SsaOp::Invoke {
            kind: InvokeKind::Custom,
            call_site: Some(cs_idx),
            args,
            ..
        } = &inst.op
        else {
            continue;
        };
        let Some(sig) = call_site_bootstrap_sig(ctx, *cs_idx) else {
            continue;
        };
        let const_parts = match sig.as_str() {
            "Ljava/lang/invoke/StringConcatFactory;->makeConcat" => Vec::new(),
            "Ljava/lang/invoke/StringConcatFactory;->makeConcatWithConstants" => {
                let Ok(cs) = ctx.module.call_site(*cs_idx) else {
                    continue;
                };
                match cs.extra_args.first() {
                    Some(EncodedValue::String(s_idx)) => ctx
                        .string(*s_idx)
                        .map(|recipe| recipe.split('\u{0001}').map(str::to_string).collect())
                        .unwrap_or_default(),
                    _ => continue,
                }
            }
            _ => continue,
        };
        out.push(StringConcatWitness {
            method_idx,
            start_inst: inst_id,
            end_inst: inst_id,
            parts: args.clone(),
            const_parts,
        });
    }
    out
}

fn detect_string_builder_chains(
    ctx: &ResugarCtx<'_>,
    method_idx: MethodIdx,
    ssa: &SsaFunc,
) -> Vec<StringConcatWitness> {
    let mut out = Vec::new();

    for block in ssa.blocks.values() {
        let insts: Vec<_> = block
            .insts
            .iter()
            .filter_map(|&id| ssa.insts.get(id))
            .filter(|i| !matches!(i.op, SsaOp::Nop))
            .collect();

        let mut i = 0usize;
        while i < insts.len() {
            let start_inst = insts[i];
            let SsaOp::NewInstance {
                dst: sb_new,
                type_idx,
            } = start_inst.op
            else {
                i += 1;
                continue;
            };
            if ctx.type_desc(type_idx).as_deref() != Some(STRING_BUILDER_DESC) {
                i += 1;
                continue;
            }

            let mut chain_inst_ids: BTreeSet<InstId> = BTreeSet::new();
            let mut sb_ssas: BTreeSet<SsaId> = BTreeSet::new();
            chain_inst_ids.insert(start_inst.id);
            sb_ssas.insert(sb_new);

            let mut parts: Vec<SsaId> = Vec::new();
            let mut const_parts: Vec<String> = Vec::new();
            let mut saw_init = false;
            let mut end_inst_id: Option<InstId> = None;
            let mut cur_sb = sb_new;
            let mut j = i + 1;

            while j < insts.len() {
                let inst = insts[j];
                match &inst.op {
                    SsaOp::Move { dst, src, .. } => {
                        if sb_ssas.contains(&ResugarCtx::peel_moves(ssa, *src)) {
                            chain_inst_ids.insert(inst.id);
                            sb_ssas.insert(*dst);
                        }
                        j += 1;
                    }
                    SsaOp::Const { .. } | SsaOp::ConstString { .. } => {
                        j += 1;
                    }
                    SsaOp::Invoke {
                        kind: InvokeKind::Direct,
                        method: Some(m),
                        args,
                        dst: None,
                        ..
                    } if !saw_init
                        && ctx.method_sig_key(*m).as_deref()
                            == Some("Ljava/lang/StringBuilder;-><init>")
                        && (args.len() == 1 || args.len() == 2)
                        && ResugarCtx::peel_moves(ssa, args[0]) == sb_new =>
                    {
                        saw_init = true;
                        chain_inst_ids.insert(inst.id);
                        if args.len() == 2 {
                            let arg = args[1];
                            if let Some(lit) = ctx.const_string(ssa, arg) {
                                const_parts.push(lit);
                            } else {
                                parts.push(arg);
                            }
                        }
                        j += 1;
                    }
                    SsaOp::Invoke {
                        kind: InvokeKind::Virtual,
                        method: Some(m),
                        args,
                        dst,
                        ..
                    } if saw_init
                        && ctx.method_sig_key(*m).as_deref()
                            == Some("Ljava/lang/StringBuilder;->append")
                        && args.len() == 2
                        && sb_ssas.contains(&ResugarCtx::peel_moves(ssa, args[0])) =>
                    {
                        chain_inst_ids.insert(inst.id);
                        let arg = args[1];
                        if let Some(lit) = ctx.const_string(ssa, arg) {
                            const_parts.push(lit);
                        } else {
                            parts.push(arg);
                        }
                        if let Some(ret_sb) = *dst {
                            sb_ssas.insert(ret_sb);
                            cur_sb = ret_sb;
                        }
                        j += 1;
                    }
                    SsaOp::Invoke {
                        kind: InvokeKind::Virtual,
                        method: Some(m),
                        args,
                        dst: Some(_),
                        ..
                    } if saw_init
                        && ctx.method_sig_key(*m).as_deref()
                            == Some("Ljava/lang/StringBuilder;->toString")
                        && args.len() == 1
                        && sb_ssas.contains(&ResugarCtx::peel_moves(ssa, args[0])) =>
                    {
                        let _ = cur_sb;
                        chain_inst_ids.insert(inst.id);
                        end_inst_id = Some(inst.id);
                        break;
                    }
                    _ => break,
                }
            }

            if let Some(end_inst) = end_inst_id
                && (!parts.is_empty() || !const_parts.is_empty())
                && all_sb_uses_confined_to_chain(ssa, &sb_ssas, &chain_inst_ids)
            {
                out.push(StringConcatWitness {
                    method_idx,
                    start_inst: start_inst.id,
                    end_inst,
                    parts,
                    const_parts,
                });
                i = j + 1;
                continue;
            }
            i += 1;
        }
    }

    out
}

fn all_sb_uses_confined_to_chain(
    ssa: &SsaFunc,
    sb_ssas: &BTreeSet<SsaId>,
    chain_inst_ids: &BTreeSet<InstId>,
) -> bool {
    for &sb_id in sb_ssas {
        // Any phi use means the builder escapes across control flow.
        if ssa.phi_uses.get(&sb_id).is_some_and(|v| !v.is_empty()) {
            return false;
        }
        if let Some(use_insts) = ssa.uses.get(&sb_id) {
            for &use_id in use_insts {
                if !chain_inst_ids.contains(&use_id) {
                    return false;
                }
            }
        }
    }
    true
}

/// Detects native (`java.lang.Record`) and tag-desugared
/// (`com.android.tools.r8.RecordTag`) record classes.
#[derive(Debug, Default)]
pub struct RecordPass;

impl InversePass for RecordPass {
    fn name(&self) -> &'static str {
        "record"
    }

    type Witness = Vec<RecordWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            if let Some(witness) = detect_record_class(ctx, class) {
                witnesses.push(witness);
            }
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        state.records.extend(witness);
    }
}

fn detect_record_class(ctx: &ResugarCtx<'_>, class: &ClassDef) -> Option<RecordWitness> {
    if !class.access_flags.is_final()
        || class.access_flags.is_interface()
        || class.access_flags.contains(AccessFlags::ENUM)
    {
        return None;
    }

    let super_desc = class.superclass_idx.and_then(|t| ctx.type_desc(t))?;
    let is_desugared_tag = match super_desc.as_str() {
        RECORD_DESC => false,
        RECORD_TAG_DESC => true,
        _ => return None,
    };

    // Every instance field must be `private final`.
    let mut components: Vec<(FieldIdx, MethodIdx)> = Vec::new();
    let mut component_types: Vec<String> = Vec::new();
    for field in &class.instance_fields {
        if !field
            .access_flags
            .contains(AccessFlags::PRIVATE | AccessFlags::FINAL)
        {
            return None;
        }
        let field_name = ctx.field_name(field.field_idx)?;
        let field_type = ctx.field_type_desc(field.field_idx)?;
        let accessor = find_record_accessor(ctx, class, field, &field_name, &field_type)?;
        components.push((field.field_idx, accessor.method_idx));
        component_types.push(field_type);
    }

    // Find matching canonical constructor taking all component types in order.
    let canonical_ctor = class
        .direct_methods
        .iter()
        .find(|m| {
            ctx.is_init(m.method_idx)
                && ctx.method_param_descs(m.method_idx).as_deref()
                    == Some(component_types.as_slice())
                && ctor_initializes_record_fields(ctx, &components, m.method_idx)
        })?
        .method_idx;

    Some(RecordWitness {
        class_idx: class.class_def_idx,
        is_desugared_tag,
        components,
        canonical_ctor,
    })
}

fn find_record_accessor<'a>(
    ctx: &ResugarCtx<'_>,
    class: &'a ClassDef,
    field: &FieldDef,
    field_name: &str,
    field_type: &str,
) -> Option<&'a MethodDef> {
    for method in &class.virtual_methods {
        if ctx.method_name(method.method_idx).as_deref() != Some(field_name) {
            continue;
        }
        if ctx.method_param_descs(method.method_idx).as_deref() != Some(&[][..]) {
            continue;
        }
        if ctx.method_return_desc(method.method_idx).as_deref() != Some(field_type) {
            continue;
        }
        let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
            continue;
        };
        let Some(insts) = ResugarCtx::single_body_insts(&typed.ssa) else {
            continue;
        };
        let ops: Vec<_> = insts
            .into_iter()
            .filter(|i| !matches!(i.op, SsaOp::Move { .. }))
            .collect();
        if ops.len() != 2 || typed.ssa.params.len() != 1 {
            continue;
        }
        let this_ssa = typed.ssa.params[0];
        if matches!(
            (&ops[0].op, &ops[1].op),
            (
                SsaOp::Iget { dst, object, field_idx, .. },
                SsaOp::Return { src, .. }
            ) if *field_idx == field.field_idx
                && ResugarCtx::peel_moves(&typed.ssa, *object) == this_ssa
                && ResugarCtx::peel_moves(&typed.ssa, *src) == *dst
        ) {
            return Some(method);
        }
    }
    None
}

fn ctor_initializes_record_fields(
    ctx: &ResugarCtx<'_>,
    components: &[(FieldIdx, MethodIdx)],
    ctor_idx: MethodIdx,
) -> bool {
    let Some(typed) = ctx.typed_methods.get(&ctor_idx) else {
        return false;
    };
    let ssa = &typed.ssa;
    if ssa.params.len() != components.len() + 1 {
        return false;
    }
    let this_ssa = ssa.params[0];
    let mut assigned = BTreeSet::new();
    for (_, inst) in ssa.insts.iter() {
        if let SsaOp::Iput {
            src,
            object,
            field_idx,
            ..
        } = inst.op
            && ResugarCtx::peel_moves(ssa, object) == this_ssa
            && let Some(pos) = components.iter().position(|(f, _)| *f == field_idx)
            && ResugarCtx::peel_moves(ssa, src) == ssa.params[pos + 1]
        {
            assigned.insert(field_idx);
        }
    }
    assigned.len() == components.len()
}

/// Detects `SwitchBootstraps.typeSwitch` and `enumSwitch` call sites.
#[derive(Debug, Default)]
pub struct TypeSwitchPass;

impl InversePass for TypeSwitchPass {
    fn name(&self) -> &'static str {
        "type_switch"
    }

    type Witness = Vec<TypeSwitchWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for (&method_idx, typed) in ctx.typed_methods {
            for (&block_id, block) in &typed.ssa.blocks {
                for &inst_id in &block.insts {
                    let Some(inst) = typed.ssa.insts.get(inst_id) else {
                        continue;
                    };
                    let SsaOp::Invoke {
                        kind: InvokeKind::Custom,
                        call_site: Some(cs_idx),
                        ..
                    } = inst.op
                    else {
                        continue;
                    };
                    let Some(sig) = call_site_bootstrap_sig(ctx, cs_idx) else {
                        continue;
                    };
                    if matches!(
                        sig.as_str(),
                        "Ljava/lang/runtime/SwitchBootstraps;->typeSwitch"
                            | "Ljava/lang/runtime/SwitchBootstraps;->enumSwitch"
                    ) {
                        witnesses.push(TypeSwitchWitness {
                            method_idx,
                            block_id,
                            switch_inst: inst_id,
                        });
                    }
                }
            }
        }

        if witnesses.is_empty() {
            Proof::Absent
        } else {
            Proof::Proven(witnesses)
        }
    }

    fn apply(&self, state: &mut ResugarState, witness: Self::Witness) {
        state.type_switches.extend(witness);
    }
}

/// Detects try-with-resources close/suppression helpers and scoped resource
/// regions.
#[derive(Debug, Default)]
pub struct TryWithResourcesPass;

impl InversePass for TryWithResourcesPass {
    fn name(&self) -> &'static str {
        "try_with_resources"
    }

    type Witness = Vec<TwrWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut helpers: BTreeSet<MethodIdx> = BTreeSet::new();
        for class in &ctx.module.classes {
            for method in &class.direct_methods {
                if is_twr_close_helper(ctx, method) {
                    helpers.insert(method.method_idx);
                }
            }
        }

        let mut witnesses = Vec::new();
        for (&method_idx, typed) in ctx.typed_methods {
            let Some(cfg) = ctx.cfgs.get(&method_idx) else {
                continue;
            };
            for (region_id, region) in cfg.exc_regions.iter() {
                if let Some((helper_method, resource_ssa)) =
                    match_twr_region(ctx, cfg, &typed.ssa, region_id, region, &helpers)
                {
                    witnesses.push(TwrWitness {
                        method_idx,
                        helper_method,
                        resource_ssa,
                        try_region: region_id,
                    });
                }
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
            if let Some(helper) = w.helper_method {
                state.hidden_methods.insert(helper);
            }
            state.twrs.push(w);
        }
    }
}

fn is_close_method(ctx: &ResugarCtx<'_>, method_idx: MethodIdx) -> bool {
    let Ok(mref) = ctx.module.method(method_idx) else {
        return false;
    };
    if ctx.string(mref.name_idx).as_deref() != Some("close") {
        return false;
    }
    let Some(proto) = ctx.proto(mref.proto_idx) else {
        return false;
    };
    if !proto.parameters.is_empty() || ctx.type_desc(proto.return_type_idx).as_deref() != Some("V")
    {
        return false;
    }
    let Some(owner) = ctx.type_desc(mref.class_idx) else {
        return false;
    };
    owner == AUTO_CLOSEABLE_DESC
        || owner == "Ljava/io/Closeable;"
        || ctx.hierarchy.is_subtype(&owner, AUTO_CLOSEABLE_DESC)
}

fn is_twr_close_helper(ctx: &ResugarCtx<'_>, method: &MethodDef) -> bool {
    if !method
        .access_flags
        .contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC)
    {
        return false;
    }
    let Some(params) = ctx.method_param_descs(method.method_idx) else {
        return false;
    };
    let Some(ret) = ctx.method_return_desc(method.method_idx) else {
        return false;
    };
    if params.len() != 2 || params[0] != THROWABLE_DESC || ret != "V" {
        return false;
    }
    if params[1] != AUTO_CLOSEABLE_DESC
        && !ctx.hierarchy.is_subtype(&params[1], AUTO_CLOSEABLE_DESC)
    {
        return false;
    }
    let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
        return false;
    };
    let ssa = &typed.ssa;
    if ssa.params.len() != 2 {
        return false;
    }
    let primary = ssa.params[0];
    let res = ssa.params[1];
    let mut has_close = false;
    let mut has_add_suppressed = false;
    for (_, inst) in ssa.insts.iter() {
        if let SsaOp::Invoke {
            method: Some(m),
            args,
            ..
        } = &inst.op
        {
            if is_close_method(ctx, *m)
                && args.len() == 1
                && ResugarCtx::peel_moves(ssa, args[0]) == res
            {
                has_close = true;
            } else if ctx.method_sig_key(*m).as_deref()
                == Some("Ljava/lang/Throwable;->addSuppressed")
                && args.len() == 2
                && ResugarCtx::peel_moves(ssa, args[0]) == primary
            {
                has_add_suppressed = true;
            }
        }
    }
    has_close && has_add_suppressed
}

fn match_twr_region(
    ctx: &ResugarCtx<'_>,
    cfg: &dexutils_ir::Cfg,
    ssa: &SsaFunc,
    _region_id: ExcRegionId,
    region: &dexutils_ir::ExceptionRegion,
    helpers: &BTreeSet<MethodIdx>,
) -> Option<(Option<MethodIdx>, SsaId)> {
    for handler in &region.handlers {
        if handler.catch_type.is_some() {
            continue;
        }
        let insts = ResugarCtx::effective_block_insts(ssa, handler.handler);
        let primary = insts.iter().find_map(|i| match i.op {
            SsaOp::MoveException { dst } => Some(dst),
            _ => None,
        });

        let mut scan_blocks = vec![handler.handler];
        if let Some((next, _)) = cfg.normal_succs(handler.handler).next()
            && next != cfg.exit
            && cfg.normal_succs(handler.handler).count() == 1
        {
            scan_blocks.push(next);
        }

        for bid in scan_blocks {
            for inst in ResugarCtx::effective_block_insts(ssa, bid) {
                if let SsaOp::Invoke {
                    method: Some(m),
                    args,
                    ..
                } = &inst.op
                {
                    if helpers.contains(m) && args.len() == 2 {
                        return Some((Some(*m), ResugarCtx::peel_moves(ssa, args[1])));
                    }
                    if is_close_method(ctx, *m) && args.len() == 1 {
                        let res = ResugarCtx::peel_moves(ssa, args[0]);
                        let has_add_suppressed = primary.is_some_and(|p| {
                            let p = ResugarCtx::peel_moves(ssa, p);
                            handler_calls_add_suppressed_and_rethrows(ctx, cfg, ssa, bid, p)
                        });
                        if has_add_suppressed {
                            return Some((None, res));
                        }
                    }
                }
            }
        }
    }
    None
}

fn handler_calls_add_suppressed_and_rethrows(
    ctx: &ResugarCtx<'_>,
    cfg: &dexutils_ir::Cfg,
    ssa: &SsaFunc,
    start: dexutils_ir::BlockId,
    primary: SsaId,
) -> bool {
    // Check the handler block and its immediate exception/normal successors
    // (bounded BFS) for `primary.addSuppressed(supp)` and `throw primary`.
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(start);
    queue.push_back(start);
    let mut saw_add_suppressed = false;
    let mut saw_rethrow = false;

    while let Some(bid) = queue.pop_front() {
        if visited.len() > 8 {
            break;
        }
        for inst in ResugarCtx::effective_block_insts(ssa, bid) {
            match &inst.op {
                SsaOp::Invoke {
                    method: Some(m),
                    args,
                    ..
                } if ctx.method_sig_key(*m).as_deref()
                    == Some("Ljava/lang/Throwable;->addSuppressed")
                    && args.len() == 2
                    && ResugarCtx::peel_moves(ssa, args[0]) == primary =>
                {
                    saw_add_suppressed = true;
                }
                SsaOp::Throw { exc } if ResugarCtx::peel_moves(ssa, *exc) == primary => {
                    saw_rethrow = true;
                }
                _ => {}
            }
        }
        if saw_add_suppressed && saw_rethrow {
            return true;
        }
        for (succ, _) in cfg.all_succs(bid) {
            if succ != cfg.exit && visited.insert(succ) {
                queue.push_back(succ);
            }
        }
    }
    saw_add_suppressed && saw_rethrow
}

/// Detects synthetic holder classes implementing lazy-initialized
/// constant-dynamic caching.
#[derive(Debug, Default)]
pub struct ConstantDynamicPass;

impl InversePass for ConstantDynamicPass {
    fn name(&self) -> &'static str {
        "constant_dynamic"
    }

    type Witness = Vec<CondyWitness>;

    fn detect(&self, ctx: &ResugarCtx<'_>) -> Proof<Self::Witness> {
        let mut witnesses = Vec::new();

        for class in &ctx.module.classes {
            if !class
                .access_flags
                .contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                || class.access_flags.is_interface()
            {
                continue;
            }
            if !class.instance_fields.is_empty() || !class.virtual_methods.is_empty() {
                continue;
            }
            if class.static_fields.len() != 1 && class.static_fields.len() != 2 {
                continue;
            }
            let Some(cache_field) = class.static_fields.iter().find(|f| {
                f.access_flags
                    .contains(AccessFlags::PRIVATE | AccessFlags::STATIC)
            }) else {
                continue;
            };
            for method in &class.direct_methods {
                if !method.access_flags.is_static() || ctx.is_clinit(method.method_idx) {
                    continue;
                }
                let Some(typed) = ctx.typed_methods.get(&method.method_idx) else {
                    continue;
                };
                if is_lazy_init_accessor(&typed.ssa, cache_field.field_idx) {
                    witnesses.push(CondyWitness {
                        holder_class: class.class_def_idx,
                        method_idx: method.method_idx,
                    });
                }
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
            state.hidden_classes.insert(w.holder_class);
            state.condys.push(w);
        }
    }
}

fn is_lazy_init_accessor(ssa: &SsaFunc, cache_field: FieldIdx) -> bool {
    if !ssa.params.is_empty() {
        return false;
    }
    let mut has_sget = false;
    let mut has_sput = false;
    let mut has_if = false;
    let mut has_ret = false;

    for (_, inst) in ssa.insts.iter() {
        match inst.op {
            SsaOp::Sget { field_idx, .. } if field_idx == cache_field => has_sget = true,
            SsaOp::Sput { field_idx, .. } if field_idx == cache_field => has_sput = true,
            SsaOp::IfZero { .. } => has_if = true,
            SsaOp::Return { .. } => has_ret = true,
            _ => {}
        }
    }

    has_sget && has_sput && has_if && has_ret
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use dexutils_dex::model::{
        ClassDef, DexModule, DexProvenance, FieldDef, FieldRef, MethodDef, MethodRef, ProtoDef,
    };
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{
        AccessFlags, ClassIdx, FieldIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx,
    };
    use dexutils_dex::version::DexVersion;
    use dexutils_ir::arena::ArenaIndex;
    use dexutils_ir::lift::{BinaryOp, CondOp, InvokeKind, MemKind};
    use dexutils_ir::ssa::{SsaBlock, SsaVarInfo};
    use dexutils_ir::{
        Arena, BasicBlock, BlockId, Cfg, CompilerProvenance, DiagnosticSink, SsaFunc, SsaInst,
        SsaOp, TypeHierarchy, TypedSsaFunc,
    };

    use super::*;
    use crate::ir_lower::{AssertionsPass, StringSwitchPass};
    use crate::pass::run_resugar_pipeline;

    struct TestBuilder {
        module: DexModule,
        cfgs: BTreeMap<MethodIdx, Cfg>,
        typed_methods: BTreeMap<MethodIdx, TypedSsaFunc>,
    }

    impl TestBuilder {
        fn new() -> Self {
            let provenance = DexProvenance {
                version: DexVersion::V039,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 0,
                container_size: 0,
                checksum_valid: None,
                signature_valid: None,
                map_item_count: 0,
            };
            Self {
                module: DexModule {
                    provenance,
                    strings: Vec::new(),
                    types: Vec::new(),
                    protos: Vec::new(),
                    fields: Vec::new(),
                    methods: Vec::new(),
                    call_sites: Vec::new(),
                    method_handles: Vec::new(),
                    classes: Vec::new(),
                    has_hiddenapi_section: false,
                    warnings: Vec::new(),
                },
                cfgs: BTreeMap::new(),
                typed_methods: BTreeMap::new(),
            }
        }

        fn str_id(&mut self, s: &str) -> StringIdx {
            if let Some(pos) = self
                .module
                .strings
                .iter()
                .position(|x| x.to_string_lossy() == s)
            {
                return StringIdx(pos as u32);
            }
            let idx = StringIdx(self.module.strings.len() as u32);
            self.module.strings.push(Mutf8String::from_str_lossy(s));
            idx
        }

        fn type_id(&mut self, desc: &str) -> TypeIdx {
            let s = self.str_id(desc);
            if let Some(pos) = self.module.types.iter().position(|&t| t == s) {
                return TypeIdx(pos as u32);
            }
            let idx = TypeIdx(self.module.types.len() as u32);
            self.module.types.push(s);
            idx
        }

        fn proto_id(&mut self, ret: &str, params: &[&str]) -> ProtoIdx {
            let ret_t = self.type_id(ret);
            let param_ts: Vec<TypeIdx> = params.iter().map(|p| self.type_id(p)).collect();
            let shorty = self.str_id("V");
            let idx = ProtoIdx(self.module.protos.len() as u32);
            self.module.protos.push(ProtoDef {
                shorty_idx: shorty,
                return_type_idx: ret_t,
                parameters: param_ts,
            });
            idx
        }

        fn field_id(&mut self, owner: &str, name: &str, ty: &str) -> FieldIdx {
            let class_idx = self.type_id(owner);
            let name_idx = self.str_id(name);
            let type_idx = self.type_id(ty);
            let idx = FieldIdx(self.module.fields.len() as u32);
            self.module.fields.push(FieldRef {
                class_idx,
                type_idx,
                name_idx,
            });
            idx
        }

        fn method_id(&mut self, owner: &str, name: &str, ret: &str, params: &[&str]) -> MethodIdx {
            let class_idx = self.type_id(owner);
            let name_idx = self.str_id(name);
            let proto_idx = self.proto_id(ret, params);
            let idx = MethodIdx(self.module.methods.len() as u32);
            self.module.methods.push(MethodRef {
                class_idx,
                proto_idx,
                name_idx,
            });
            idx
        }

        #[allow(clippy::too_many_arguments)]
        fn add_class(
            &mut self,
            desc: &str,
            flags: u32,
            super_desc: Option<&str>,
            ifaces: &[&str],
            static_fields: Vec<FieldDef>,
            instance_fields: Vec<FieldDef>,
            direct_methods: Vec<MethodDef>,
            virtual_methods: Vec<MethodDef>,
        ) -> ClassIdx {
            let type_idx = self.type_id(desc);
            let superclass_idx = super_desc.map(|s| self.type_id(s));
            let interfaces = ifaces.iter().map(|i| self.type_id(i)).collect();
            let class_def_idx = ClassIdx(self.module.classes.len() as u32);
            self.module.classes.push(ClassDef {
                class_def_idx,
                type_idx,
                access_flags: AccessFlags(flags),
                superclass_idx,
                interfaces,
                source_file_idx: None,
                annotations: Vec::new(),
                static_fields,
                instance_fields,
                direct_methods,
                virtual_methods,
            });
            class_def_idx
        }

        fn field_def(&self, field_idx: FieldIdx, flags: u32) -> FieldDef {
            FieldDef {
                field_idx,
                access_flags: AccessFlags(flags),
                hiddenapi: None,
                initial_value: None,
                annotations: Vec::new(),
            }
        }

        fn method_def(&self, method_idx: MethodIdx, flags: u32) -> MethodDef {
            MethodDef {
                method_idx,
                access_flags: AccessFlags(flags),
                hiddenapi: None,
                annotations: Vec::new(),
                parameter_annotations: Vec::new(),
                parameter_names: Vec::new(),
                body: None,
            }
        }

        fn insert_typed(&mut self, method_idx: MethodIdx, ssa: SsaFunc) {
            let mut cfg_blocks = Arena::new();
            for &bid in ssa.blocks.keys() {
                let real = cfg_blocks.push(BasicBlock {
                    id: bid,
                    start_offset: 0,
                    end_offset: 0,
                    insts: Vec::new(),
                    preds: Vec::new(),
                    succs: Vec::new(),
                    exc_region: None,
                });
                let _ = real;
            }
            let cfg = Cfg {
                entry: ssa.entry,
                exit: ssa.exit,
                blocks: cfg_blocks,
                exc_regions: Arena::new(),
                registers_size: 4,
                ins_size: ssa.params.len() as u16,
                diagnostics: DiagnosticSink::new(),
            };
            self.cfgs.insert(method_idx, cfg);
            self.typed_methods.insert(
                method_idx,
                TypedSsaFunc {
                    ssa,
                    types: BTreeMap::new(),
                    use_casts: BTreeMap::new(),
                    ret_casts: BTreeMap::new(),
                    diagnostics: DiagnosticSink::new(),
                },
            );
        }

        fn run_pass<P: InversePass>(&self, pass: &P) -> Proof<P::Witness> {
            let prov = CompilerProvenance::default();
            let hierarchy = TypeHierarchy::from_module(&self.module);
            let state = ResugarState::default();
            let index = crate::pass::ResugarIndex::build(&self.module, &self.typed_methods);
            let ctx = ResugarCtx {
                module: &self.module,
                provenance: &prov,
                hierarchy: &hierarchy,
                cfgs: &self.cfgs,
                typed_methods: &self.typed_methods,
                state: &state,
                index: &index,
            };
            pass.detect(&ctx)
        }
    }

    fn new_ssa(num_params: usize) -> (SsaFunc, BlockId) {
        let mut vars = Arena::new();
        let mut params = Vec::new();
        let entry = BlockId::from_raw(0);
        let exit = BlockId::from_raw(1);
        for i in 0..num_params {
            let id = SsaId::from_raw(i);
            vars.push(SsaVarInfo {
                id,
                orig_reg: i as u16,
                local: dexutils_ir::LocalId::from_raw(i),
                def_block: entry,
                def_inst: None,
                is_param: true,
                is_this: i == 0,
                name_hint: None,
            });
            params.push(id);
        }
        let mut blocks = BTreeMap::new();
        blocks.insert(
            entry,
            SsaBlock {
                id: entry,
                phis: Vec::new(),
                insts: Vec::new(),
            },
        );
        let ssa = SsaFunc {
            entry,
            exit,
            vars,
            insts: Arena::new(),
            blocks,
            params,
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        (ssa, entry)
    }

    fn push_block(ssa: &mut SsaFunc, raw: usize) -> BlockId {
        let id = BlockId::from_raw(raw);
        ssa.blocks.insert(
            id,
            SsaBlock {
                id,
                phis: Vec::new(),
                insts: Vec::new(),
            },
        );
        id
    }

    fn push_inst(ssa: &mut SsaFunc, block: BlockId, op: SsaOp) -> InstId {
        let dst = op.dst();
        let opnds = op.operands();
        let inst_id = ssa.insts.push(SsaInst {
            id: InstId::from_raw(0),
            offset: 0,
            line: None,
            op,
        });
        ssa.insts[inst_id].id = inst_id;
        for o in opnds {
            ssa.uses.entry(o).or_default().push(inst_id);
        }
        if let Some(d) = dst {
            let raw = d.raw();
            while ssa.vars.len() <= raw {
                let id = SsaId::from_raw(ssa.vars.len());
                ssa.vars.push(SsaVarInfo {
                    id,
                    orig_reg: 0,
                    local: dexutils_ir::LocalId::from_raw(0),
                    def_block: block,
                    def_inst: None,
                    is_param: false,
                    is_this: false,
                    name_hint: None,
                });
            }
            ssa.vars[d].def_block = block;
            ssa.vars[d].def_inst = Some(inst_id);
        }
        if let Some(b) = ssa.blocks.get_mut(&block) {
            b.insts.push(inst_id);
        }
        inst_id
    }

    #[test]
    fn negative_lambda_lookalike_with_mutable_field_is_absent() {
        let mut tb = TestBuilder::new();
        let iface_m = tb.method_id("Ljava/lang/Runnable;", "run", "V", &[]);
        tb.add_class(
            "Ljava/lang/Runnable;",
            AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
            Some(OBJECT_DESC),
            &[],
            vec![],
            vec![],
            vec![],
            vec![tb.method_def(iface_m, AccessFlags::PUBLIC | AccessFlags::ABSTRACT)],
        );
        // Mutable instance field despite lambda-like name!
        let mut_f = tb.field_id("LFoo$$ExternalSyntheticLambda0;", "f$0", "I");
        let init_m = tb.method_id("LFoo$$ExternalSyntheticLambda0;", "<init>", "V", &["I"]);
        let run_m = tb.method_id("LFoo$$ExternalSyntheticLambda0;", "run", "V", &[]);
        let target_m = tb.method_id("LFoo;", "work", "V", &["I"]);
        tb.add_class(
            "LFoo$$ExternalSyntheticLambda0;",
            AccessFlags::PUBLIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC,
            Some(OBJECT_DESC),
            &["Ljava/lang/Runnable;"],
            vec![],
            vec![tb.field_def(mut_f, AccessFlags::PRIVATE)],
            vec![tb.method_def(init_m, AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR)],
            vec![tb.method_def(run_m, AccessFlags::PUBLIC)],
        );
        let obj_init = tb.method_id(OBJECT_DESC, "<init>", "V", &[]);
        let (mut init_ssa, b0) = new_ssa(2);
        push_inst(
            &mut init_ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(obj_init),
                proto: None,
                call_site: None,
                args: vec![SsaId::from_raw(0)],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(
            &mut init_ssa,
            b0,
            SsaOp::Iput {
                src: SsaId::from_raw(1),
                object: SsaId::from_raw(0),
                field_idx: mut_f,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(&mut init_ssa, b0, SsaOp::ReturnVoid);
        tb.insert_typed(init_m, init_ssa);

        let (mut run_ssa, b0) = new_ssa(1);
        let v1 = SsaId::from_raw(1);
        push_inst(
            &mut run_ssa,
            b0,
            SsaOp::Iget {
                dst: v1,
                object: SsaId::from_raw(0),
                field_idx: mut_f,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(
            &mut run_ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(target_m),
                proto: None,
                call_site: None,
                args: vec![v1],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(&mut run_ssa, b0, SsaOp::ReturnVoid);
        tb.insert_typed(run_m, run_ssa);

        assert!(tb.run_pass(&LambdaPass).is_absent());
    }

    #[test]
    fn positive_valid_lambda_class_is_proven() {
        let mut tb = TestBuilder::new();
        let iface_m = tb.method_id("Ljava/lang/Runnable;", "run", "V", &[]);
        tb.add_class(
            "Ljava/lang/Runnable;",
            AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
            Some(OBJECT_DESC),
            &[],
            vec![],
            vec![],
            vec![],
            vec![tb.method_def(iface_m, AccessFlags::PUBLIC | AccessFlags::ABSTRACT)],
        );
        let cap_f = tb.field_id("LA;", "c0", "I");
        let init_m = tb.method_id("LA;", "<init>", "V", &["I"]);
        let run_m = tb.method_id("LA;", "run", "V", &[]);
        let target_m = tb.method_id("LHost;", "doIt", "V", &["I"]);
        // Unrelated obfuscated class name — proves detection is purely structural!
        let cls = tb.add_class(
            "LA;",
            AccessFlags::PUBLIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC,
            Some(OBJECT_DESC),
            &["Ljava/lang/Runnable;"],
            vec![],
            vec![tb.field_def(cap_f, AccessFlags::PRIVATE | AccessFlags::FINAL)],
            vec![tb.method_def(init_m, AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR)],
            vec![tb.method_def(run_m, AccessFlags::PUBLIC)],
        );
        let obj_init = tb.method_id(OBJECT_DESC, "<init>", "V", &[]);
        let (mut init_ssa, b0) = new_ssa(2);
        push_inst(
            &mut init_ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(obj_init),
                proto: None,
                call_site: None,
                args: vec![SsaId::from_raw(0)],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(
            &mut init_ssa,
            b0,
            SsaOp::Iput {
                src: SsaId::from_raw(1),
                object: SsaId::from_raw(0),
                field_idx: cap_f,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(&mut init_ssa, b0, SsaOp::ReturnVoid);
        tb.insert_typed(init_m, init_ssa);

        let (mut run_ssa, b0) = new_ssa(1);
        let v1 = SsaId::from_raw(1);
        push_inst(
            &mut run_ssa,
            b0,
            SsaOp::Iget {
                dst: v1,
                object: SsaId::from_raw(0),
                field_idx: cap_f,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(
            &mut run_ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(target_m),
                proto: None,
                call_site: None,
                args: vec![v1],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(&mut run_ssa, b0, SsaOp::ReturnVoid);
        tb.insert_typed(run_m, run_ssa);

        let proof = tb.run_pass(&LambdaPass).into_option().expect("proven");
        assert_eq!(proof.len(), 1);
        assert_eq!(proof[0].synthetic_class, Some(cls));
        assert_eq!(proof[0].impl_method, target_m);
        assert_eq!(proof[0].captures.len(), 1);
    }

    #[test]
    fn negative_nest_bridge_lookalike_with_arithmetic_is_absent() {
        let mut tb = TestBuilder::new();
        let priv_f = tb.field_id("LC;", "secret", "I");
        let bridge_m = tb.method_id("LC;", "access$000", "I", &["LC;"]);
        tb.add_class(
            "LC;",
            AccessFlags::PUBLIC,
            Some(OBJECT_DESC),
            &[],
            vec![],
            vec![tb.field_def(priv_f, AccessFlags::PRIVATE)],
            vec![tb.method_def(bridge_m, AccessFlags::STATIC | AccessFlags::SYNTHETIC)],
            vec![],
        );
        let (mut ssa, b0) = new_ssa(1);
        let v1 = SsaId::from_raw(1);
        let v2 = SsaId::from_raw(2);
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Iget {
                dst: v1,
                object: SsaId::from_raw(0),
                field_idx: priv_f,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::BinaryLit {
                op: BinaryOp::AddInt,
                dst: v2,
                lhs: v1,
                lit: 1,
                is_rsub: false,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Return {
                src: v2,
                is_wide: false,
                is_object: false,
            },
        );
        tb.insert_typed(bridge_m, ssa);

        assert!(tb.run_pass(&NestBasedAccessPass).is_absent());
    }

    #[test]
    fn positive_valid_nest_bridge_is_proven() {
        let mut tb = TestBuilder::new();
        let priv_f = tb.field_id("LC;", "secret", "I");
        let bridge_m = tb.method_id("LC;", "b0", "I", &["LC;"]);
        tb.add_class(
            "LC;",
            AccessFlags::PUBLIC,
            Some(OBJECT_DESC),
            &[],
            vec![],
            vec![tb.field_def(priv_f, AccessFlags::PRIVATE)],
            vec![tb.method_def(bridge_m, AccessFlags::STATIC | AccessFlags::SYNTHETIC)],
            vec![],
        );
        let (mut ssa, b0) = new_ssa(1);
        let v1 = SsaId::from_raw(1);
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Iget {
                dst: v1,
                object: SsaId::from_raw(0),
                field_idx: priv_f,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Return {
                src: v1,
                is_wide: false,
                is_object: false,
            },
        );
        tb.insert_typed(bridge_m, ssa);

        let proof = tb
            .run_pass(&NestBasedAccessPass)
            .into_option()
            .expect("proven");
        assert_eq!(proof.len(), 1);
        assert_eq!(proof[0].kind, NestBridgeKind::InstanceGet(priv_f));
    }

    #[test]
    fn negative_escaping_string_builder_is_absent() {
        let mut tb = TestBuilder::new();
        let sb_ty = tb.type_id(STRING_BUILDER_DESC);
        let sb_init = tb.method_id(STRING_BUILDER_DESC, "<init>", "V", &[]);
        let sb_append = tb.method_id(
            STRING_BUILDER_DESC,
            "append",
            STRING_BUILDER_DESC,
            &["Ljava/lang/String;"],
        );
        let sb_to_str = tb.method_id(STRING_BUILDER_DESC, "toString", "Ljava/lang/String;", &[]);
        let m = tb.method_id("LD;", "f", "Ljava/lang/String;", &["Ljava/lang/String;"]);
        let leak = tb.method_id("LD;", "leak", "V", &[STRING_BUILDER_DESC]);

        let (mut ssa, b0) = new_ssa(1);
        let v1 = SsaId::from_raw(1);
        let v2 = SsaId::from_raw(2);
        let v3 = SsaId::from_raw(3);
        push_inst(
            &mut ssa,
            b0,
            SsaOp::NewInstance {
                dst: v1,
                type_idx: sb_ty,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(sb_init),
                proto: None,
                call_site: None,
                args: vec![v1],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Virtual,
                method: Some(sb_append),
                proto: None,
                call_site: None,
                args: vec![v1, SsaId::from_raw(0)],
                dst: Some(v2),
                dst_is_wide: false,
                dst_is_object: true,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Virtual,
                method: Some(sb_to_str),
                proto: None,
                call_site: None,
                args: vec![v2],
                dst: Some(v3),
                dst_is_wide: false,
                dst_is_object: true,
            },
        );
        // Builder reused/escaped after toString()!
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(leak),
                proto: None,
                call_site: None,
                args: vec![v2],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(
            &mut ssa,
            b0,
            SsaOp::Return {
                src: v3,
                is_wide: false,
                is_object: true,
            },
        );
        tb.insert_typed(m, ssa);

        assert!(tb.run_pass(&StringConcatPass).is_absent());
    }

    #[test]
    fn string_switch_checks_exact_utf16_hash() {
        let mut tb = TestBuilder::new();
        let hash_m = tb.method_id("Ljava/lang/String;", "hashCode", "I", &[]);
        let eq_m = tb.method_id("Ljava/lang/String;", "equals", "Z", &[OBJECT_DESC]);
        let foo_s = tb.str_id("foo");
        let m = tb.method_id("LS;", "sw", "I", &["Ljava/lang/String;"]);

        let build = |tb: &mut TestBuilder, key: i32| {
            let (mut ssa, b0) = new_ssa(1);
            let b_arm = push_block(&mut ssa, 2);
            let b_hit = push_block(&mut ssa, 3);
            let b_def = push_block(&mut ssa, 4);
            let v1 = SsaId::from_raw(1);
            let v2 = SsaId::from_raw(2);
            let v3 = SsaId::from_raw(3);
            push_inst(
                &mut ssa,
                b0,
                SsaOp::Invoke {
                    kind: InvokeKind::Virtual,
                    method: Some(hash_m),
                    proto: None,
                    call_site: None,
                    args: vec![SsaId::from_raw(0)],
                    dst: Some(v1),
                    dst_is_wide: false,
                    dst_is_object: false,
                },
            );
            push_inst(
                &mut ssa,
                b0,
                SsaOp::Switch {
                    src: v1,
                    entries: vec![(key, b_arm)],
                    default_target: b_def,
                },
            );
            push_inst(
                &mut ssa,
                b_arm,
                SsaOp::ConstString {
                    dst: v2,
                    string_idx: foo_s,
                },
            );
            push_inst(
                &mut ssa,
                b_arm,
                SsaOp::Invoke {
                    kind: InvokeKind::Virtual,
                    method: Some(eq_m),
                    proto: None,
                    call_site: None,
                    args: vec![SsaId::from_raw(0), v2],
                    dst: Some(v3),
                    dst_is_wide: false,
                    dst_is_object: false,
                },
            );
            push_inst(
                &mut ssa,
                b_arm,
                SsaOp::IfZero {
                    op: CondOp::Ne,
                    src: v3,
                    then_target: b_hit,
                    else_target: b_def,
                },
            );
            push_inst(&mut ssa, b_def, SsaOp::ReturnVoid);
            push_inst(&mut ssa, b_hit, SsaOp::ReturnVoid);
            tb.typed_methods.clear();
            tb.cfgs.clear();
            tb.insert_typed(m, ssa);
        };

        // Negative: mismatched hash key.
        build(&mut tb, ResugarCtx::java_string_hash("foo").wrapping_add(1));
        assert!(tb.run_pass(&StringSwitchPass).is_absent());

        // Positive: exact UTF-16 hash key.
        build(&mut tb, ResugarCtx::java_string_hash("foo"));
        let proof = tb
            .run_pass(&StringSwitchPass)
            .into_option()
            .expect("proven");
        assert_eq!(proof.len(), 1);
        assert_eq!(proof[0].cases[0].0, "foo");
    }

    #[test]
    fn assertions_rejects_non_final_and_proves_final() {
        let build = |field_flags: u32| {
            let mut tb = TestBuilder::new();
            let owner_t = tb.type_id("LAs;");
            let f = tb.field_id("LAs;", "$assertionsDisabled", "Z");
            let clinit = tb.method_id("LAs;", "<clinit>", "V", &[]);
            let das_m = tb.method_id("Ljava/lang/Class;", "desiredAssertionStatus", "Z", &[]);
            tb.add_class(
                "LAs;",
                AccessFlags::PUBLIC,
                Some(OBJECT_DESC),
                &[],
                vec![tb.field_def(f, field_flags)],
                vec![],
                vec![tb.method_def(clinit, AccessFlags::STATIC | AccessFlags::CONSTRUCTOR)],
                vec![],
            );
            let (mut ssa, b0) = new_ssa(0);
            let v0 = SsaId::from_raw(0);
            let v1 = SsaId::from_raw(1);
            let v2 = SsaId::from_raw(2);
            push_inst(
                &mut ssa,
                b0,
                SsaOp::ConstClass {
                    dst: v0,
                    type_idx: owner_t,
                },
            );
            push_inst(
                &mut ssa,
                b0,
                SsaOp::Invoke {
                    kind: InvokeKind::Virtual,
                    method: Some(das_m),
                    proto: None,
                    call_site: None,
                    args: vec![v0],
                    dst: Some(v1),
                    dst_is_wide: false,
                    dst_is_object: false,
                },
            );
            push_inst(
                &mut ssa,
                b0,
                SsaOp::BinaryLit {
                    op: BinaryOp::XorInt,
                    dst: v2,
                    lhs: v1,
                    lit: 1,
                    is_rsub: false,
                },
            );
            push_inst(
                &mut ssa,
                b0,
                SsaOp::Sput {
                    src: v2,
                    field_idx: f,
                    elem_kind: MemKind::Boolean,
                },
            );
            push_inst(&mut ssa, b0, SsaOp::ReturnVoid);
            tb.insert_typed(clinit, ssa);
            tb
        };

        // Negative: non-final $assertionsDisabled.
        let neg = build(AccessFlags::STATIC | AccessFlags::SYNTHETIC);
        assert!(neg.run_pass(&AssertionsPass).is_absent());

        // Positive: static final synthetic initialized from !Cls.class.desiredAssertionStatus().
        let pos = build(AccessFlags::STATIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC);
        let proof = pos.run_pass(&AssertionsPass).into_option().expect("proven");
        assert_eq!(proof.len(), 1);
    }

    #[test]
    fn positive_record_tag_desugared_record_is_proven() {
        let mut tb = TestBuilder::new();
        let f_x = tb.field_id("LPoint;", "x", "I");
        let acc_x = tb.method_id("LPoint;", "x", "I", &[]);
        let ctor = tb.method_id("LPoint;", "<init>", "V", &["I"]);
        let cls = tb.add_class(
            "LPoint;",
            AccessFlags::PUBLIC | AccessFlags::FINAL,
            Some(RECORD_TAG_DESC),
            &[],
            vec![],
            vec![tb.field_def(f_x, AccessFlags::PRIVATE | AccessFlags::FINAL)],
            vec![tb.method_def(ctor, AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR)],
            vec![tb.method_def(acc_x, AccessFlags::PUBLIC)],
        );

        let (mut ctor_ssa, b0) = new_ssa(2);
        push_inst(
            &mut ctor_ssa,
            b0,
            SsaOp::Iput {
                src: SsaId::from_raw(1),
                object: SsaId::from_raw(0),
                field_idx: f_x,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(&mut ctor_ssa, b0, SsaOp::ReturnVoid);
        tb.insert_typed(ctor, ctor_ssa);

        let (mut acc_ssa, b0) = new_ssa(1);
        let v1 = SsaId::from_raw(1);
        push_inst(
            &mut acc_ssa,
            b0,
            SsaOp::Iget {
                dst: v1,
                object: SsaId::from_raw(0),
                field_idx: f_x,
                elem_kind: MemKind::Word,
            },
        );
        push_inst(
            &mut acc_ssa,
            b0,
            SsaOp::Return {
                src: v1,
                is_wide: false,
                is_object: false,
            },
        );
        tb.insert_typed(acc_x, acc_ssa);

        let prov = CompilerProvenance::default();
        let hierarchy = TypeHierarchy::from_module(&tb.module);
        let res = run_resugar_pipeline(&tb.module, &prov, &hierarchy, &tb.cfgs, &tb.typed_methods);
        let rec = res.record_for_class(cls).expect("record proven");
        assert!(rec.is_desugared_tag);
        assert_eq!(rec.components, vec![(f_x, acc_x)]);
        assert_eq!(rec.canonical_ctor, ctor);
    }
}
