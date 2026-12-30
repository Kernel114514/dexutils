//! SSA-to-Java expression folding with side-effect barriers and use-site casts.

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::ids::MethodHandleKind;
use dexutils_dex::model::{DexModule, MethodHandleMember};
use dexutils_dex::mutf8::Mutf8String;
use dexutils_dex::types::{CallSiteIdx, FieldIdx, MethodHandleIdx, MethodIdx, ProtoIdx, TypeIdx};
use dexutils_ir::arena::{ArenaIndex, BlockId, InstId, SsaId};
use dexutils_ir::cfg::Cfg;
use dexutils_ir::dom::DomInfo;
use dexutils_ir::lift::{
    BinaryOp as IrBinaryOp, CondOp as IrCondOp, InvokeKind, UnaryOp as IrUnaryOp,
};
use dexutils_ir::ssa::{SsaInst, SsaOp};
use dexutils_ir::type_lattice::IrType;
use dexutils_ir::type_solver::TypedSsaFunc;

use crate::ast::{BinaryOp, JavaExpr, JavaStmt, JavaType, Literal, UnaryOp};

/// Internal call marker emitted for Dalvik `monitor-enter` instructions.
pub const MONITOR_ENTER_MARKER: &str = "__dexutils_monitorenter";

/// Internal call marker emitted for Dalvik `monitor-exit` instructions.
pub const MONITOR_EXIT_MARKER: &str = "__dexutils_monitorexit";

/// Statements produced by folding a single basic block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedBlock {
    /// Ordered Java statements for the block.
    pub stmts: Vec<JavaStmt>,
}

/// Folded block terminator consumed by control-flow structuring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FoldedTerminator {
    Goto {
        target: BlockId,
    },
    Cond {
        cond: JavaExpr,
        then_target: BlockId,
        else_target: BlockId,
    },
    Switch {
        expr: JavaExpr,
        entries: Vec<(i32, BlockId)>,
        default_target: BlockId,
    },
}

/// Ordering/side-effect classification controlling expression inlining safety.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Effect {
    /// Pure value computation with no heap reads, traps, or side effects.
    Pure,
    /// Reads heap or array memory; cannot cross heap writes or calls.
    ReadsHeap,
    /// May throw a runtime exception (e.g., division, cast, allocation).
    MayThrow,
    /// Arbitrary side effect (invocation, monitor, object construction).
    Mutating,
}

#[derive(Debug, Clone)]
struct PendingDef {
    ssa_id: SsaId,
    name: String,
    expr: JavaExpr,
    effect: Effect,
}

#[derive(Debug, Clone)]
struct UninitNew {
    ty: JavaType,
    name: String,
}

/// Computes a deterministic, keyword-safe Java identifier for an SSA value.
pub fn ssa_var_name(typed: &TypedSsaFunc, id: SsaId) -> String {
    let Some(var) = typed.ssa.vars.get(id) else {
        return format!("v{}", id.raw());
    };
    if var.is_this {
        return "this".to_string();
    }
    if let Some(hint) = &var.name_hint
        && let Some(sanitized) = sanitize_ident(hint)
    {
        return sanitized;
    }
    if var.is_param {
        if let Some(pos) = typed.ssa.params.iter().position(|&pid| pid == id) {
            let has_this = typed
                .ssa
                .params
                .first()
                .and_then(|&first| typed.ssa.vars.get(first))
                .is_some_and(|v| v.is_this);
            let logical = if has_this { pos.saturating_sub(1) } else { pos };
            return format!("p{logical}");
        }
        return format!("p{}", var.orig_reg);
    }
    format!("v{}", id.raw())
}

fn sanitize_ident(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let mut chars = raw.chars();
    let first = chars.next()?;
    if !(first.is_ascii_alphabetic() || first == '_' || first == '$') {
        return None;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$') {
        return None;
    }
    if raw == "_" || raw == "__state" || raw == "__dispatch" {
        return None;
    }
    if is_java_keyword(raw) {
        return Some(format!("_{raw}"));
    }
    Some(raw.to_string())
}

fn is_java_keyword(s: &str) -> bool {
    matches!(
        s,
        "abstract"
            | "assert"
            | "boolean"
            | "break"
            | "byte"
            | "case"
            | "catch"
            | "char"
            | "class"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extends"
            | "false"
            | "final"
            | "finally"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "implements"
            | "import"
            | "instanceof"
            | "int"
            | "interface"
            | "long"
            | "native"
            | "new"
            | "null"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "short"
            | "static"
            | "strictfp"
            | "super"
            | "switch"
            | "synchronized"
            | "this"
            | "throw"
            | "throws"
            | "transient"
            | "true"
            | "try"
            | "var"
            | "void"
            | "volatile"
            | "while"
            | "yield"
            | "record"
            | "sealed"
            | "permits"
    )
}

/// Converts a block's SSA instructions into Java statements, applying safe
/// single-use expression folding, constructor/array-init pairing, and use-site casts.
pub fn fold_block_insts(
    block_id: BlockId,
    cfg: &Cfg,
    dom: &DomInfo,
    typed: &TypedSsaFunc,
    module: &DexModule,
    inst_ids: &[InstId],
) -> Vec<JavaStmt> {
    let (stmts, _term) = fold_block_with_term(block_id, cfg, dom, typed, module, inst_ids, None);
    stmts
}

/// Folds a block's instructions and optionally captures its branch terminator expression.
pub(crate) fn fold_block_with_term(
    _block_id: BlockId,
    _cfg: &Cfg,
    _dom: &DomInfo,
    typed: &TypedSsaFunc,
    module: &DexModule,
    inst_ids: &[InstId],
    skip_move_exception_for_catch: Option<SsaId>,
) -> (Vec<JavaStmt>, Option<FoldedTerminator>) {
    let mut folder = BlockFolder::new(typed, module);
    let mut terminator = None;

    for &inst_id in inst_ids {
        let Some(inst) = typed.ssa.insts.get(inst_id) else {
            continue;
        };
        if let SsaOp::MoveException { dst } = inst.op
            && skip_move_exception_for_catch == Some(dst)
        {
            continue;
        }
        if let Some(term) = folder.process_inst(inst) {
            terminator = Some(term);
        }
    }

    folder.flush_all();
    (folder.stmts, terminator)
}

/// Emits sequential copy assignments implementing parallel phi-edge transfers
/// from `pred` to `succ`, breaking cycles with temporary variables when needed.
pub(crate) fn fold_phi_edge_copies(
    typed: &TypedSsaFunc,
    pred: BlockId,
    succ: BlockId,
) -> Vec<JavaStmt> {
    let Some(succ_block) = typed.ssa.blocks.get(&succ) else {
        return Vec::new();
    };
    let mut pairs: Vec<(String, JavaExpr, JavaType)> = Vec::new();
    for phi in &succ_block.phis {
        let Some((_, src_id)) = phi.inputs.iter().find(|(p, _)| *p == pred) else {
            continue;
        };
        let dst_name = ssa_var_name(typed, phi.dst);
        let src_name = ssa_var_name(typed, *src_id);
        if dst_name == src_name {
            continue;
        }
        let ty = typed
            .types
            .get(&phi.dst)
            .map_or(JavaType::Int, JavaType::from_ir_type);
        let src_expr = if src_name == "this" {
            JavaExpr::This
        } else {
            JavaExpr::Local(src_name)
        };
        let src_expr =
            coerce_bool_int(src_expr, typed.types.get(src_id), typed.types.get(&phi.dst));
        pairs.push((dst_name, src_expr, ty));
    }

    if pairs.is_empty() {
        return Vec::new();
    }

    // Parallel copy scheduling: emit copies whose destination is not read by
    // any remaining copy; break remaining cycles using a fresh temporary.
    let mut stmts = Vec::with_capacity(pairs.len());
    let mut temp_counter = 0usize;
    let mut pending = pairs;

    while !pending.is_empty() {
        let reads: BTreeSet<String> = pending
            .iter()
            .filter_map(|(_, expr, _)| match expr {
                JavaExpr::Local(n) => Some(n.clone()),
                _ => None,
            })
            .collect();

        if let Some(pos) = pending.iter().position(|(dst, _, _)| !reads.contains(dst)) {
            let (dst, expr, _ty) = pending.remove(pos);
            stmts.push(assign_stmt(dst, expr));
        } else {
            let (dst, _expr, ty) = pending[0].clone();
            let tmp = format!("__phi_tmp_{temp_counter}");
            temp_counter += 1;
            stmts.push(JavaStmt::VarDecl {
                ty,
                name: tmp.clone(),
                is_final: false,
                init: Some(JavaExpr::Local(dst.clone())),
            });
            for (_, src_expr, _) in &mut pending {
                if let JavaExpr::Local(n) = src_expr
                    && *n == dst
                {
                    *n = tmp.clone();
                }
            }
        }
    }

    stmts
}

struct BlockFolder<'a> {
    typed: &'a TypedSsaFunc,
    module: &'a DexModule,
    stmts: Vec<JavaStmt>,
    pending: Vec<PendingDef>,
    uninit_new: BTreeMap<SsaId, UninitNew>,
    new_aliases: BTreeMap<SsaId, SsaId>,
}

impl<'a> BlockFolder<'a> {
    fn new(typed: &'a TypedSsaFunc, module: &'a DexModule) -> Self {
        Self {
            typed,
            module,
            stmts: Vec::new(),
            pending: Vec::new(),
            uninit_new: BTreeMap::new(),
            new_aliases: BTreeMap::new(),
        }
    }

    fn total_uses(&self, id: SsaId) -> usize {
        let inst_uses = self.typed.ssa.uses.get(&id).map_or(0, Vec::len);
        let phi_uses = self.typed.ssa.phi_uses.get(&id).map_or(0, Vec::len);
        inst_uses + phi_uses
    }

    fn can_inline(&self, id: SsaId) -> bool {
        let phi_uses = self.typed.ssa.phi_uses.get(&id).map_or(0, Vec::len);
        phi_uses == 0 && self.total_uses(id) == 1
    }

    fn resolve_new_root(&self, mut id: SsaId) -> SsaId {
        let mut hops = 0usize;
        while hops < 16 {
            if let Some(&prev) = self.new_aliases.get(&id) {
                id = prev;
                hops += 1;
            } else {
                break;
            }
        }
        id
    }

    /// Attempts to consume a pending single-use SSA definition while preserving
    /// strict evaluation ordering for impure expressions.
    fn take_operand(&mut self, id: SsaId) -> JavaExpr {
        if let Some(pos) = self.pending.iter().position(|p| p.ssa_id == id) {
            let effect = self.pending[pos].effect;
            if effect == Effect::Pure {
                let def = self.pending.remove(pos);
                return def.expr;
            }
            // Only inline an impure definition if no later impure definition sits
            // between it and this consumer.
            let blocked_by_later_impure = self.pending[pos + 1..]
                .iter()
                .any(|p| p.effect != Effect::Pure);
            if !blocked_by_later_impure {
                let def = self.pending.remove(pos);
                return def.expr;
            }
        }
        var_expr(self.typed, id)
    }

    /// Takes an ordered list of operands right-to-left only if contiguous from the
    /// end of the impure pending queue, otherwise falls back to locals for blocked ones.
    fn take_operands_ordered(&mut self, ids: &[SsaId]) -> Vec<JavaExpr> {
        let mut out: Vec<Option<JavaExpr>> = vec![None; ids.len()];
        // Match impure pending defs from right to left so evaluation order stays exact.
        for (i, &id) in ids.iter().enumerate().rev() {
            if let Some(pos) = self.pending.iter().position(|p| p.ssa_id == id) {
                let effect = self.pending[pos].effect;
                if effect == Effect::Pure {
                    out[i] = Some(self.pending.remove(pos).expr);
                } else {
                    let blocked = self.pending[pos + 1..]
                        .iter()
                        .any(|p| p.effect != Effect::Pure);
                    if !blocked {
                        out[i] = Some(self.pending.remove(pos).expr);
                    }
                }
            }
        }
        ids.iter()
            .enumerate()
            .map(|(i, &id)| out[i].take().unwrap_or_else(|| var_expr(self.typed, id)))
            .collect()
    }

    fn apply_use_cast(&self, inst_id: InstId, operand_idx: u8, expr: JavaExpr) -> JavaExpr {
        if let Some(ir_ty) = self.typed.use_casts.get(&(inst_id, operand_idx)) {
            let target_ty = JavaType::from_ir_type(ir_ty);
            wrap_cast(expr, target_ty)
        } else {
            expr
        }
    }

    fn apply_invoke_param_cast(
        &self,
        expr: JavaExpr,
        arg_ssa: Option<SsaId>,
        param_ty: &JavaType,
    ) -> JavaExpr {
        if *param_ty == JavaType::Int {
            let is_char_expr = matches!(expr, JavaExpr::Lit(Literal::Char(_)))
                || matches!(
                    &expr,
                    JavaExpr::Cast {
                        ty: JavaType::Char,
                        ..
                    }
                )
                || arg_ssa
                    .and_then(|id| self.typed.types.get(&id))
                    .is_some_and(|t| matches!(t, IrType::Char));
            if is_char_expr {
                return wrap_cast(expr, JavaType::Int);
            }
        }
        if matches!(expr, JavaExpr::Cast { .. }) {
            return expr;
        }
        if param_ty.is_reference() {
            let is_null_expr = matches!(expr, JavaExpr::Lit(Literal::Null))
                || (matches!(expr, JavaExpr::Local(_))
                    && arg_ssa
                        .and_then(|id| self.typed.types.get(&id))
                        .is_some_and(|t| matches!(t, IrType::Null)));
            if is_null_expr {
                return wrap_cast(expr, param_ty.clone());
            }
        }
        let is_int_lit = matches!(
            expr,
            JavaExpr::Lit(Literal::Int(_) | Literal::Byte(_) | Literal::Short(_))
        ) || matches!(
            &expr,
            JavaExpr::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } if matches!(
                inner.as_ref(),
                JavaExpr::Lit(Literal::Int(_) | Literal::Byte(_) | Literal::Short(_))
            )
        );
        if is_int_lit && matches!(param_ty, JavaType::Byte | JavaType::Short | JavaType::Char) {
            return wrap_cast(expr, param_ty.clone());
        }
        expr
    }

    fn apply_ret_cast(&self, inst_id: InstId, expr: JavaExpr) -> JavaExpr {
        if let Some(ir_ty) = self.typed.ret_casts.get(&inst_id) {
            let target_ty = JavaType::from_ir_type(ir_ty);
            wrap_cast(expr, target_ty)
        } else {
            expr
        }
    }

    fn flush_impure(&mut self) {
        let mut keep = Vec::new();
        let drained = std::mem::take(&mut self.pending);
        for def in drained {
            if def.effect == Effect::Pure {
                keep.push(def);
            } else {
                self.stmts.push(assign_stmt(def.name, def.expr));
            }
        }
        self.pending = keep;
    }

    fn flush_all(&mut self) {
        let drained = std::mem::take(&mut self.pending);
        for def in drained {
            self.stmts.push(assign_stmt(def.name, def.expr));
        }
        let uninit = std::mem::take(&mut self.uninit_new);
        for (_, info) in uninit {
            self.stmts.push(assign_stmt(
                info.name,
                JavaExpr::New {
                    ty: info.ty,
                    args: Vec::new(),
                },
            ));
        }
    }

    fn flush_if_uninit_used(&mut self, id: SsaId) {
        let root = self.resolve_new_root(id);
        if let Some(info) = self.uninit_new.remove(&root) {
            self.flush_impure();
            self.stmts.push(assign_stmt(
                info.name,
                JavaExpr::New {
                    ty: info.ty,
                    args: Vec::new(),
                },
            ));
        }
    }

    fn emit_def(&mut self, dst: SsaId, expr: JavaExpr, effect: Effect) {
        let name = ssa_var_name(self.typed, dst);
        if self.can_inline(dst) {
            self.pending.push(PendingDef {
                ssa_id: dst,
                name,
                expr,
                effect,
            });
        } else {
            if effect != Effect::Pure {
                self.flush_impure();
            }
            self.stmts.push(assign_stmt(name, expr));
        }
    }

    fn process_inst(&mut self, inst: &SsaInst) -> Option<FoldedTerminator> {
        let inst_id = inst.id;
        match &inst.op {
            SsaOp::Nop => None,
            SsaOp::Move { dst, src, .. } => {
                let root = self.resolve_new_root(*src);
                if self.uninit_new.contains_key(&root) {
                    self.new_aliases.insert(*dst, root);
                    return None;
                }
                let expr = self.take_operand(*src);
                let expr =
                    coerce_bool_int(expr, self.typed.types.get(src), self.typed.types.get(dst));
                self.emit_def(*dst, expr, Effect::Pure);
                None
            }
            SsaOp::MoveException { dst } => {
                self.flush_all();
                let name = ssa_var_name(self.typed, *dst);
                self.stmts
                    .push(JavaStmt::Comment(format!("caught exception -> {name}")));
                None
            }
            SsaOp::CastRefine { dst, src, type_idx } => {
                self.flush_if_uninit_used(*src);
                let inner = self.take_operand(*src);
                let ty = type_from_idx(self.module, *type_idx);
                let expr = wrap_cast(inner, ty);
                self.emit_def(*dst, expr, Effect::MayThrow);
                None
            }
            SsaOp::Const {
                dst,
                bits,
                is_wide,
                is_high16: _,
            } => {
                let ir_ty = self.typed.types.get(dst);
                let lit = format_const_literal(*bits, *is_wide, ir_ty);
                self.emit_def(*dst, JavaExpr::Lit(lit), Effect::Pure);
                None
            }
            SsaOp::ConstString { dst, string_idx } => {
                let s = self
                    .module
                    .string(*string_idx)
                    .cloned()
                    .unwrap_or_else(|_| Mutf8String::from_str_lossy(""));
                self.emit_def(*dst, JavaExpr::Lit(Literal::String(s)), Effect::Pure);
                None
            }
            SsaOp::ConstClass { dst, type_idx } => {
                let ty = type_from_idx(self.module, *type_idx);
                self.emit_def(*dst, JavaExpr::Lit(Literal::Class(ty)), Effect::Pure);
                None
            }
            SsaOp::ConstMethodHandle { dst, handle_idx } => {
                let desc = describe_method_handle(self.module, *handle_idx);
                self.emit_def(
                    *dst,
                    JavaExpr::RawComment(format!("/* method handle: {desc} */ null")),
                    Effect::Pure,
                );
                None
            }
            SsaOp::ConstMethodType { dst, proto_idx } => {
                let desc = describe_proto(self.module, *proto_idx);
                self.emit_def(
                    *dst,
                    JavaExpr::RawComment(format!("/* method type: {desc} */ null")),
                    Effect::Pure,
                );
                None
            }
            SsaOp::InstanceOf { dst, src, type_idx } => {
                self.flush_if_uninit_used(*src);
                let expr = self.take_operand(*src);
                let ty = type_from_idx(self.module, *type_idx);
                self.emit_def(
                    *dst,
                    JavaExpr::InstanceOf {
                        expr: Box::new(expr),
                        ty,
                    },
                    Effect::Pure,
                );
                None
            }
            SsaOp::ArrayLength { dst, array } => {
                self.flush_if_uninit_used(*array);
                let arr = self.take_operand(*array);
                self.emit_def(
                    *dst,
                    JavaExpr::ArrayLength(Box::new(arr)),
                    Effect::ReadsHeap,
                );
                None
            }
            SsaOp::NewInstance { dst, type_idx } => {
                self.flush_impure();
                let ty = type_from_idx(self.module, *type_idx);
                let name = ssa_var_name(self.typed, *dst);
                self.uninit_new.insert(*dst, UninitNew { ty, name });
                None
            }
            SsaOp::NewArray {
                dst,
                size,
                type_idx,
            } => {
                self.flush_if_uninit_used(*size);
                let size_expr = self.take_operand(*size);
                let arr_ty = type_from_idx(self.module, *type_idx);
                let elem_type = array_elem_type(arr_ty);
                self.emit_def(
                    *dst,
                    JavaExpr::NewArray {
                        elem_type,
                        size: Box::new(size_expr),
                    },
                    Effect::MayThrow,
                );
                None
            }
            SsaOp::FilledNewArray {
                dst,
                type_idx,
                args,
            } => {
                for &a in args {
                    self.flush_if_uninit_used(a);
                }
                let arr_ty = type_from_idx(self.module, *type_idx);
                let elem_type = array_elem_type(arr_ty);
                let mut elements = self.take_operands_ordered(args);
                for (idx, elem) in elements.iter_mut().enumerate() {
                    if let Ok(u) = u8::try_from(idx) {
                        let taken = std::mem::replace(elem, JavaExpr::Lit(Literal::Null));
                        *elem = self.apply_use_cast(inst_id, u, taken);
                    }
                }
                let expr = JavaExpr::ArrayInit {
                    elem_type,
                    elements,
                };
                if let Some(d) = dst {
                    self.emit_def(*d, expr, Effect::MayThrow);
                } else {
                    self.flush_impure();
                    self.stmts.push(JavaStmt::Expr(expr));
                }
                None
            }
            SsaOp::FillArrayData {
                array,
                element_width,
                data,
            } => {
                let elem_ty = self
                    .typed
                    .types
                    .get(array)
                    .and_then(|t| match t {
                        IrType::Array(inner) => Some(JavaType::from_ir_type(inner)),
                        _ => None,
                    })
                    .unwrap_or_else(|| default_elem_type_for_width(*element_width));
                let elements = decode_array_payload(*element_width, data, &elem_ty);

                // Replace pending NewArray definition when safe.
                if let Some(pos) = self.pending.iter().position(|p| p.ssa_id == *array)
                    && matches!(self.pending[pos].expr, JavaExpr::NewArray { .. })
                    && self.pending[pos + 1..]
                        .iter()
                        .all(|p| p.effect == Effect::Pure)
                {
                    let mut def = self.pending.remove(pos);
                    def.expr = JavaExpr::ArrayInit {
                        elem_type: elem_ty,
                        elements,
                    };
                    self.pending.push(def);
                    return None;
                }

                // Also replace immediately preceding assignment `arr = new T[n];`.
                let arr_name = ssa_var_name(self.typed, *array);
                if let Some(last) = self.stmts.last_mut()
                    && let JavaStmt::Expr(JavaExpr::Assign {
                        target,
                        op: None,
                        value,
                    }) = last
                    && matches!(target.as_ref(), JavaExpr::Local(n) if n == &arr_name)
                    && matches!(value.as_ref(), JavaExpr::NewArray { .. })
                {
                    **value = JavaExpr::ArrayInit {
                        elem_type: elem_ty,
                        elements,
                    };
                    return None;
                }

                self.flush_impure();
                for (i, lit_expr) in elements.into_iter().enumerate() {
                    let idx_i32 = i32::try_from(i).unwrap_or(i32::MAX);
                    self.stmts.push(JavaStmt::Expr(JavaExpr::Assign {
                        target: Box::new(JavaExpr::ArrayAccess {
                            array: Box::new(var_expr(self.typed, *array)),
                            index: Box::new(JavaExpr::Lit(Literal::Int(idx_i32))),
                        }),
                        op: None,
                        value: Box::new(lit_expr),
                    }));
                }
                None
            }
            SsaOp::Aget {
                dst, array, index, ..
            } => {
                self.flush_if_uninit_used(*array);
                self.flush_if_uninit_used(*index);
                let ops = self.take_operands_ordered(&[*array, *index]);
                let mut iter = ops.into_iter();
                let arr_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Null));
                let idx_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Int(0)));
                self.emit_def(
                    *dst,
                    JavaExpr::ArrayAccess {
                        array: Box::new(arr_expr),
                        index: Box::new(idx_expr),
                    },
                    Effect::ReadsHeap,
                );
                None
            }
            SsaOp::Aput {
                src, array, index, ..
            } => {
                self.flush_if_uninit_used(*src);
                self.flush_if_uninit_used(*array);
                self.flush_if_uninit_used(*index);
                let ops = self.take_operands_ordered(&[*src, *array, *index]);
                let mut iter = ops.into_iter();
                let raw_src = iter.next().unwrap_or(JavaExpr::Lit(Literal::Null));
                let arr_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Null));
                let idx_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Int(0)));
                let src_expr = self.apply_use_cast(inst_id, 0, raw_src);
                self.flush_impure();
                self.stmts.push(JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(JavaExpr::ArrayAccess {
                        array: Box::new(arr_expr),
                        index: Box::new(idx_expr),
                    }),
                    op: None,
                    value: Box::new(src_expr),
                }));
                None
            }
            SsaOp::Iget {
                dst,
                object,
                field_idx,
                ..
            } => {
                self.flush_if_uninit_used(*object);
                let recv = self.take_operand(*object);
                let (owner, name) = resolve_field(self.module, *field_idx);
                self.emit_def(
                    *dst,
                    JavaExpr::Field {
                        receiver: Some(Box::new(recv)),
                        owner,
                        name,
                    },
                    Effect::ReadsHeap,
                );
                None
            }
            SsaOp::Iput {
                src,
                object,
                field_idx,
                ..
            } => {
                self.flush_if_uninit_used(*src);
                self.flush_if_uninit_used(*object);
                let ops = self.take_operands_ordered(&[*src, *object]);
                let mut iter = ops.into_iter();
                let raw_src = iter.next().unwrap_or(JavaExpr::Lit(Literal::Null));
                let raw_obj = iter.next().unwrap_or(JavaExpr::Lit(Literal::Null));
                let src_expr = self.apply_use_cast(inst_id, 0, raw_src);
                let obj_expr = self.apply_use_cast(inst_id, 1, raw_obj);
                let (owner, name) = resolve_field(self.module, *field_idx);
                self.flush_impure();
                self.stmts.push(JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(JavaExpr::Field {
                        receiver: Some(Box::new(obj_expr)),
                        owner,
                        name,
                    }),
                    op: None,
                    value: Box::new(src_expr),
                }));
                None
            }
            SsaOp::Sget { dst, field_idx, .. } => {
                let (owner, name) = resolve_field(self.module, *field_idx);
                self.emit_def(
                    *dst,
                    JavaExpr::Field {
                        receiver: None,
                        owner,
                        name,
                    },
                    Effect::ReadsHeap,
                );
                None
            }
            SsaOp::Sput { src, field_idx, .. } => {
                self.flush_if_uninit_used(*src);
                let raw_src = self.take_operand(*src);
                let src_expr = self.apply_use_cast(inst_id, 0, raw_src);
                let (owner, name) = resolve_field(self.module, *field_idx);
                self.flush_impure();
                self.stmts.push(JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(JavaExpr::Field {
                        receiver: None,
                        owner,
                        name,
                    }),
                    op: None,
                    value: Box::new(src_expr),
                }));
                None
            }
            SsaOp::Invoke {
                kind,
                method,
                proto,
                call_site,
                args,
                dst,
                ..
            } => {
                self.handle_invoke(inst_id, *kind, *method, *proto, *call_site, args, *dst);
                None
            }
            SsaOp::Unary { op, dst, src } => {
                self.flush_if_uninit_used(*src);
                let operand = self.take_operand(*src);
                let expr = lower_unary(op, operand);
                self.emit_def(*dst, expr, Effect::Pure);
                None
            }
            SsaOp::Binary { op, dst, lhs, rhs } => {
                self.flush_if_uninit_used(*lhs);
                self.flush_if_uninit_used(*rhs);
                let ops = self.take_operands_ordered(&[*lhs, *rhs]);
                let mut iter = ops.into_iter();
                let mut lhs_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Int(0)));
                let mut rhs_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Int(0)));
                if !matches!(
                    op,
                    IrBinaryOp::AndInt | IrBinaryOp::OrInt | IrBinaryOp::XorInt
                ) {
                    if matches!(self.typed.types.get(lhs), Some(IrType::Boolean)) {
                        lhs_expr = bool_to_int_expr(lhs_expr);
                    }
                    if matches!(self.typed.types.get(rhs), Some(IrType::Boolean)) {
                        rhs_expr = bool_to_int_expr(rhs_expr);
                    }
                }
                let (expr, effect) = lower_binary(op, lhs_expr, rhs_expr);
                self.emit_def(*dst, expr, effect);
                None
            }
            SsaOp::BinaryLit {
                op,
                dst,
                lhs,
                lit,
                is_rsub,
            } => {
                self.flush_if_uninit_used(*lhs);
                let lhs_expr = self.take_operand(*lhs);
                let lit_expr = JavaExpr::Lit(Literal::Int(*lit));
                let (a, b) = if *is_rsub {
                    (lit_expr, lhs_expr)
                } else {
                    (lhs_expr, lit_expr)
                };
                let (expr, effect) = lower_binary(op, a, b);
                self.emit_def(*dst, expr, effect);
                None
            }
            SsaOp::MonitorEnter { obj } => {
                self.flush_if_uninit_used(*obj);
                let lock = self.take_operand(*obj);
                self.flush_impure();
                self.stmts.push(JavaStmt::Expr(JavaExpr::Invoke {
                    receiver: None,
                    owner: None,
                    name: MONITOR_ENTER_MARKER.to_string(),
                    args: vec![lock],
                    is_super: false,
                }));
                None
            }
            SsaOp::MonitorExit { obj } => {
                self.flush_if_uninit_used(*obj);
                let lock = self.take_operand(*obj);
                self.flush_impure();
                self.stmts.push(JavaStmt::Expr(JavaExpr::Invoke {
                    receiver: None,
                    owner: None,
                    name: MONITOR_EXIT_MARKER.to_string(),
                    args: vec![lock],
                    is_super: false,
                }));
                None
            }
            SsaOp::ReturnVoid => {
                self.flush_all();
                self.stmts.push(JavaStmt::Return(None));
                None
            }
            SsaOp::Return { src, .. } => {
                self.flush_if_uninit_used(*src);
                let raw = self.take_operand(*src);
                let expr = self.apply_ret_cast(inst_id, raw);
                self.flush_all();
                self.stmts.push(JavaStmt::Return(Some(expr)));
                None
            }
            SsaOp::Throw { exc } => {
                self.flush_if_uninit_used(*exc);
                let raw = self.take_operand(*exc);
                let expr = self.apply_use_cast(inst_id, 0, raw);
                self.flush_all();
                self.stmts.push(JavaStmt::Throw(expr));
                None
            }
            SsaOp::Goto { target } => {
                self.flush_all();
                Some(FoldedTerminator::Goto { target: *target })
            }
            SsaOp::IfZero {
                op,
                src,
                then_target,
                else_target,
            } => {
                self.flush_if_uninit_used(*src);
                let lhs = self.take_operand(*src);
                let ir_ty = self.typed.types.get(src);
                let cond = lower_if_zero(*op, lhs, ir_ty);
                self.flush_all();
                Some(FoldedTerminator::Cond {
                    cond,
                    then_target: *then_target,
                    else_target: *else_target,
                })
            }
            SsaOp::IfCmp {
                op,
                lhs,
                rhs,
                then_target,
                else_target,
            } => {
                self.flush_if_uninit_used(*lhs);
                self.flush_if_uninit_used(*rhs);
                let ops = self.take_operands_ordered(&[*lhs, *rhs]);
                let mut iter = ops.into_iter();
                let l_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Int(0)));
                let r_expr = iter.next().unwrap_or(JavaExpr::Lit(Literal::Int(0)));
                let cond = JavaExpr::Binary {
                    op: cond_to_binop(*op),
                    lhs: Box::new(l_expr),
                    rhs: Box::new(r_expr),
                };
                self.flush_all();
                Some(FoldedTerminator::Cond {
                    cond,
                    then_target: *then_target,
                    else_target: *else_target,
                })
            }
            SsaOp::Switch {
                src,
                entries,
                default_target,
            } => {
                self.flush_if_uninit_used(*src);
                let expr = self.take_operand(*src);
                self.flush_all();
                Some(FoldedTerminator::Switch {
                    expr,
                    entries: entries.clone(),
                    default_target: *default_target,
                })
            }
            SsaOp::RawUnknown { opcode } => {
                self.flush_all();
                self.stmts
                    .push(JavaStmt::Comment(format!("unknown opcode 0x{opcode:02x}")));
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_invoke(
        &mut self,
        inst_id: InstId,
        kind: InvokeKind,
        method: Option<MethodIdx>,
        proto: Option<ProtoIdx>,
        call_site: Option<CallSiteIdx>,
        raw_args: &[SsaId],
        dst: Option<SsaId>,
    ) {
        let logical_args =
            select_logical_invoke_args(self.module, kind, method, proto, call_site, raw_args);

        let (owner, method_name) = match kind {
            InvokeKind::Custom => {
                let cs_desc = call_site
                    .and_then(|c| self.module.call_site(c).ok())
                    .and_then(|cs| self.module.string(cs.method_name_idx).ok())
                    .map_or_else(|| "callSite".to_string(), Mutf8String::to_string_lossy);
                (None, cs_desc)
            }
            _ => resolve_method(self.module, method),
        };

        let has_receiver = !matches!(kind, InvokeKind::Static | InvokeKind::Custom);
        let proto_param_types: Vec<JavaType> = proto
            .or_else(|| {
                method
                    .and_then(|m| self.module.method(m).ok())
                    .map(|mr| mr.proto_idx)
            })
            .and_then(|pidx| self.module.proto(pidx).ok())
            .map(|p| {
                p.parameters
                    .iter()
                    .map(|&tidx| type_from_idx(self.module, tidx))
                    .collect()
            })
            .unwrap_or_default();

        // Pair `new-instance` + direct `<init>` invocation into `new T(args)`.
        if kind == InvokeKind::Direct
            && method_name == "<init>"
            && let Some(&first_arg) = logical_args.first()
        {
            let root = self.resolve_new_root(first_arg);
            if let Some(uninit) = self.uninit_new.remove(&root) {
                for &a in &logical_args[1..] {
                    self.flush_if_uninit_used(a);
                }
                let mut ctor_args = self.take_operands_ordered(&logical_args[1..]);
                for (i, expr) in ctor_args.iter_mut().enumerate() {
                    if let Ok(u) = u8::try_from(i + 1) {
                        let taken = std::mem::replace(expr, JavaExpr::Lit(Literal::Null));
                        let mut c = self.apply_use_cast(inst_id, u, taken);
                        if let Some(pty) = proto_param_types.get(i) {
                            c = self.apply_invoke_param_cast(
                                c,
                                logical_args.get(i + 1).copied(),
                                pty,
                            );
                        }
                        *expr = c;
                    }
                }
                let new_expr = JavaExpr::New {
                    ty: uninit.ty,
                    args: ctor_args,
                };
                self.flush_impure();
                let phi_uses = self.typed.ssa.phi_uses.get(&root).map_or(0, Vec::len);
                let remaining_uses = if first_arg == root {
                    let init_uses = self
                        .typed
                        .ssa
                        .uses
                        .get(&root)
                        .map_or(0, |u| u.iter().filter(|&&uid| uid == inst_id).count());
                    self.total_uses(root).saturating_sub(init_uses)
                } else {
                    self.total_uses(root)
                };
                if phi_uses == 0 && remaining_uses == 1 && dst.is_none() {
                    self.pending.push(PendingDef {
                        ssa_id: root,
                        name: uninit.name,
                        expr: new_expr,
                        effect: Effect::Mutating,
                    });
                } else {
                    self.stmts.push(assign_stmt(uninit.name, new_expr));
                }
                return;
            }
        }

        // Flush any uninitialized `new-instance` operand used in a non-constructor call.
        for &a in &logical_args {
            self.flush_if_uninit_used(a);
        }

        let mut arg_exprs = self.take_operands_ordered(&logical_args);
        for (i, expr) in arg_exprs.iter_mut().enumerate() {
            if let Ok(u) = u8::try_from(i) {
                let taken = std::mem::replace(expr, JavaExpr::Lit(Literal::Null));
                let mut c = self.apply_use_cast(inst_id, u, taken);
                let param_idx = if has_receiver {
                    i.checked_sub(1)
                } else {
                    Some(i)
                };
                if let Some(p_i) = param_idx
                    && let Some(pty) = proto_param_types.get(p_i)
                {
                    c = self.apply_invoke_param_cast(c, logical_args.get(i).copied(), pty);
                }
                *expr = c;
            }
        }

        let (receiver, call_args) = if has_receiver && !arg_exprs.is_empty() {
            let mut iter = arg_exprs.into_iter();
            let recv = iter.next().map(Box::new);
            (recv, iter.collect())
        } else {
            (None, arg_exprs)
        };

        let invoke_expr = match kind {
            InvokeKind::Polymorphic => JavaExpr::Invoke {
                receiver,
                owner,
                name: method_name,
                args: call_args,
                is_super: false,
            },
            InvokeKind::Custom => JavaExpr::Invoke {
                receiver: None,
                owner: None,
                name: format!("/* invokedynamic */ {method_name}"),
                args: call_args,
                is_super: false,
            },
            InvokeKind::Super => JavaExpr::Invoke {
                receiver,
                owner,
                name: method_name,
                args: call_args,
                is_super: true,
            },
            InvokeKind::Direct if method_name == "<init>" => {
                // Unpaired constructor invocation: `this(...)` when targeting the
                // current class, otherwise `super(...)`.
                let this_desc = self.typed.ssa.params.first().and_then(|&id| {
                    let v = self.typed.ssa.vars.get(id)?;
                    if !v.is_this {
                        return None;
                    }
                    self.typed
                        .types
                        .get(&id)
                        .map(dexutils_ir::IrType::to_descriptor)
                });
                let is_same_class = match (&owner, &this_desc) {
                    (Some(JavaType::Class { descriptor, .. }), Some(current)) => {
                        descriptor == current
                    }
                    _ => false,
                };
                let target = if matches!(receiver.as_deref(), Some(JavaExpr::This)) && is_same_class
                {
                    "this".to_string()
                } else {
                    "super".to_string()
                };
                JavaExpr::Invoke {
                    receiver: None,
                    owner: None,
                    name: target,
                    args: call_args,
                    is_super: false,
                }
            }
            _ => JavaExpr::Invoke {
                receiver,
                owner,
                name: method_name,
                args: call_args,
                is_super: false,
            },
        };

        if let Some(d) = dst {
            self.emit_def(d, invoke_expr, Effect::Mutating);
        } else {
            self.flush_impure();
            self.stmts.push(JavaStmt::Expr(invoke_expr));
        }
    }
}

/// Drops trailing wide-register duplicate slots when an invocation uses a raw `*Range` register list.
fn select_logical_invoke_args(
    module: &DexModule,
    kind: InvokeKind,
    method: Option<MethodIdx>,
    proto_override: Option<ProtoIdx>,
    call_site: Option<CallSiteIdx>,
    args: &[SsaId],
) -> Vec<SsaId> {
    let proto_idx = proto_override
        .or_else(|| method.and_then(|m| module.method(m).ok().map(|mr| mr.proto_idx)))
        .or_else(|| call_site.and_then(|c| module.call_site(c).ok().map(|cs| cs.method_proto_idx)));
    let Some(proto_idx) = proto_idx else {
        return args.to_vec();
    };
    let Ok(proto) = module.proto(proto_idx) else {
        return args.to_vec();
    };
    let has_receiver = !matches!(kind, InvokeKind::Static | InvokeKind::Custom);
    let expected_len = proto.parameters.len() + usize::from(has_receiver);
    if args.len() == expected_len {
        return args.to_vec();
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut idx = 0usize;
    if has_receiver {
        if let Some(&recv) = args.get(idx) {
            out.push(recv);
        }
        idx += 1;
    }
    for &p in &proto.parameters {
        let Some(&arg) = args.get(idx) else {
            break;
        };
        out.push(arg);
        let is_wide = module
            .type_desc(p)
            .ok()
            .is_some_and(|d| matches!(d.to_string_lossy().as_str(), "J" | "D"));
        idx += if is_wide { 2 } else { 1 };
    }
    out
}

fn var_expr(typed: &TypedSsaFunc, id: SsaId) -> JavaExpr {
    let name = ssa_var_name(typed, id);
    if name == "this" {
        JavaExpr::This
    } else {
        JavaExpr::Local(name)
    }
}

fn assign_stmt(name: String, value: JavaExpr) -> JavaStmt {
    JavaStmt::Expr(JavaExpr::Assign {
        target: Box::new(JavaExpr::Local(name)),
        op: None,
        value: Box::new(value),
    })
}

fn bool_to_int_expr(expr: JavaExpr) -> JavaExpr {
    match expr {
        JavaExpr::Lit(Literal::Boolean(b)) => JavaExpr::Lit(Literal::Int(i32::from(b))),
        other => JavaExpr::Ternary {
            cond: Box::new(other),
            then_expr: Box::new(JavaExpr::Lit(Literal::Int(1))),
            else_expr: Box::new(JavaExpr::Lit(Literal::Int(0))),
        },
    }
}

fn coerce_bool_int(expr: JavaExpr, src_ty: Option<&IrType>, dst_ty: Option<&IrType>) -> JavaExpr {
    match (src_ty, dst_ty) {
        (
            Some(IrType::Boolean),
            Some(IrType::Byte | IrType::Short | IrType::Char | IrType::Int | IrType::Long),
        ) => bool_to_int_expr(expr),
        (
            Some(IrType::Byte | IrType::Short | IrType::Char | IrType::Int),
            Some(IrType::Boolean),
        ) => wrap_cast(expr, JavaType::Boolean),
        _ => expr,
    }
}

fn wrap_cast(expr: JavaExpr, ty: JavaType) -> JavaExpr {
    if let JavaExpr::Cast { ty: existing, .. } = &expr
        && *existing == ty
    {
        return expr;
    }
    if ty == JavaType::Boolean {
        return match expr {
            JavaExpr::Lit(Literal::Boolean(_)) => expr,
            JavaExpr::Lit(Literal::Int(v)) => JavaExpr::Lit(Literal::Boolean(v != 0)),
            JavaExpr::Lit(Literal::Byte(v)) => JavaExpr::Lit(Literal::Boolean(v != 0)),
            JavaExpr::Lit(Literal::Short(v)) => JavaExpr::Lit(Literal::Boolean(v != 0)),
            JavaExpr::Lit(Literal::Char(v)) => JavaExpr::Lit(Literal::Boolean(v != 0)),
            JavaExpr::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::LogAnd
                    | BinaryOp::LogOr,
                ..
            } => expr,
            JavaExpr::Unary {
                op: UnaryOp::LogNot,
                ..
            }
            | JavaExpr::InstanceOf { .. } => expr,
            other => JavaExpr::Binary {
                op: BinaryOp::Ne,
                lhs: Box::new(other),
                rhs: Box::new(JavaExpr::Lit(Literal::Int(0))),
            },
        };
    }
    JavaExpr::Cast {
        ty,
        expr: Box::new(expr),
    }
}

fn type_from_idx(module: &DexModule, idx: TypeIdx) -> JavaType {
    module.type_desc(idx).ok().map_or_else(
        || JavaType::from_descriptor("Ljava/lang/Object;"),
        |s| JavaType::from_descriptor(&s.to_string_lossy()),
    )
}

fn array_elem_type(arr_ty: JavaType) -> JavaType {
    match arr_ty {
        JavaType::Array(inner) => *inner,
        other => other,
    }
}

fn resolve_field(module: &DexModule, idx: FieldIdx) -> (JavaType, String) {
    let Ok(f) = module.field(idx) else {
        return (
            JavaType::from_descriptor("Ljava/lang/Object;"),
            format!("field_{}", idx.0),
        );
    };
    let owner = type_from_idx(module, f.class_idx);
    let name = module
        .string(f.name_idx)
        .ok()
        .map_or_else(|| format!("field_{}", idx.0), Mutf8String::to_string_lossy);
    (owner, name)
}

fn resolve_method(module: &DexModule, idx: Option<MethodIdx>) -> (Option<JavaType>, String) {
    let Some(midx) = idx else {
        return (None, "unknownMethod".to_string());
    };
    let Ok(m) = module.method(midx) else {
        return (None, format!("method_{}", midx.0));
    };
    let owner = Some(type_from_idx(module, m.class_idx));
    let name = module.string(m.name_idx).ok().map_or_else(
        || format!("method_{}", midx.0),
        Mutf8String::to_string_lossy,
    );
    (owner, name)
}

fn describe_proto(module: &DexModule, idx: ProtoIdx) -> String {
    let Ok(proto) = module.proto(idx) else {
        return String::new();
    };
    let mut s = String::from("(");
    for &p in &proto.parameters {
        if let Ok(d) = module.type_desc(p) {
            s.push_str(&d.to_string_lossy());
        }
    }
    s.push(')');
    if let Ok(r) = module.type_desc(proto.return_type_idx) {
        s.push_str(&r.to_string_lossy());
    }
    s
}

fn describe_method_handle(module: &DexModule, idx: MethodHandleIdx) -> String {
    let Ok(mh) = module.method_handle(idx) else {
        return format!("handle_{}", idx.0);
    };
    let kind_name = match mh.kind {
        MethodHandleKind::StaticPut => "static-put",
        MethodHandleKind::StaticGet => "static-get",
        MethodHandleKind::InstancePut => "instance-put",
        MethodHandleKind::InstanceGet => "instance-get",
        MethodHandleKind::InvokeStatic => "invoke-static",
        MethodHandleKind::InvokeInstance => "invoke-instance",
        MethodHandleKind::InvokeConstructor => "invoke-constructor",
        MethodHandleKind::InvokeDirect => "invoke-direct",
        MethodHandleKind::InvokeInterface => "invoke-interface",
    };
    let target = match mh.member {
        MethodHandleMember::Field(f) => {
            let (owner, name) = resolve_field(module, f);
            format!("{}.{name}", owner.simple_name())
        }
        MethodHandleMember::Method(m) => {
            let (owner, name) = resolve_method(module, Some(m));
            let o = owner.map_or_else(|| "?".to_string(), |t| t.simple_name().to_string());
            format!("{o}.{name}")
        }
    };
    format!("{kind_name} {target}")
}

fn format_const_literal(bits: i64, is_wide: bool, ty: Option<&IrType>) -> Literal {
    match ty {
        Some(IrType::Boolean) => Literal::Boolean(bits != 0),
        Some(IrType::Null) if !is_wide && bits == 0 => Literal::Null,
        Some(IrType::Float) if !is_wide => Literal::FloatBits(bits as u32),
        Some(IrType::Double) if is_wide => Literal::DoubleBits(bits as u64),
        Some(IrType::Long) => Literal::Long(bits),
        Some(IrType::Char) if !is_wide => Literal::Char(bits as u16),
        Some(IrType::Byte) if !is_wide => Literal::Byte(bits as i8),
        Some(IrType::Short) if !is_wide => Literal::Short(bits as i16),
        Some(IrType::Int) if !is_wide => Literal::Int(bits as i32),
        Some(IrType::Ref(_) | IrType::Array(_)) if !is_wide && bits == 0 => Literal::Null,
        _ if is_wide => Literal::Long(bits),
        _ => Literal::Int(bits as i32),
    }
}

fn default_elem_type_for_width(width: u16) -> JavaType {
    match width {
        1 => JavaType::Byte,
        2 => JavaType::Short,
        8 => JavaType::Long,
        _ => JavaType::Int,
    }
}

fn decode_array_payload(width: u16, data: &[u8], elem_type: &JavaType) -> Vec<JavaExpr> {
    let w = usize::from(width.max(1));
    let mut out = Vec::with_capacity(data.len() / w);
    for chunk in data.chunks_exact(w) {
        let lit = match width {
            1 => {
                let b = chunk[0] as i8;
                if *elem_type == JavaType::Boolean {
                    Literal::Boolean(b != 0)
                } else {
                    Literal::Byte(b)
                }
            }
            2 => {
                let v = i16::from_le_bytes([chunk[0], chunk[1]]);
                if *elem_type == JavaType::Char {
                    Literal::Char(v as u16)
                } else {
                    Literal::Short(v)
                }
            }
            4 => {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if *elem_type == JavaType::Float {
                    Literal::FloatBits(v)
                } else {
                    Literal::Int(v as i32)
                }
            }
            8 => {
                let v = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if *elem_type == JavaType::Double {
                    Literal::DoubleBits(v)
                } else {
                    Literal::Long(v as i64)
                }
            }
            _ => Literal::Int(0),
        };
        out.push(JavaExpr::Lit(lit));
    }
    out
}

fn lower_unary(op: &IrUnaryOp, operand: JavaExpr) -> JavaExpr {
    match op {
        IrUnaryOp::NegInt | IrUnaryOp::NegLong | IrUnaryOp::NegFloat | IrUnaryOp::NegDouble => {
            JavaExpr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(operand),
            }
        }
        IrUnaryOp::NotInt | IrUnaryOp::NotLong => JavaExpr::Unary {
            op: UnaryOp::BitNot,
            expr: Box::new(operand),
        },
        IrUnaryOp::IntToLong | IrUnaryOp::FloatToLong | IrUnaryOp::DoubleToLong => {
            wrap_cast(operand, JavaType::Long)
        }
        IrUnaryOp::IntToFloat | IrUnaryOp::LongToFloat | IrUnaryOp::DoubleToFloat => {
            wrap_cast(operand, JavaType::Float)
        }
        IrUnaryOp::IntToDouble | IrUnaryOp::LongToDouble | IrUnaryOp::FloatToDouble => {
            wrap_cast(operand, JavaType::Double)
        }
        IrUnaryOp::LongToInt | IrUnaryOp::FloatToInt | IrUnaryOp::DoubleToInt => {
            wrap_cast(operand, JavaType::Int)
        }
        IrUnaryOp::IntToByte => wrap_cast(operand, JavaType::Byte),
        IrUnaryOp::IntToChar => wrap_cast(operand, JavaType::Char),
        IrUnaryOp::IntToShort => wrap_cast(operand, JavaType::Short),
    }
}

fn is_repeatable_expr(expr: &JavaExpr) -> bool {
    matches!(
        expr,
        JavaExpr::Lit(_) | JavaExpr::Local(_) | JavaExpr::This | JavaExpr::Super
    )
}

fn lower_binary(op: &IrBinaryOp, lhs: JavaExpr, rhs: JavaExpr) -> (JavaExpr, Effect) {
    let (bin_op, effect) = match op {
        IrBinaryOp::AddInt | IrBinaryOp::AddLong | IrBinaryOp::AddFloat | IrBinaryOp::AddDouble => {
            (BinaryOp::Add, Effect::Pure)
        }
        IrBinaryOp::SubInt | IrBinaryOp::SubLong | IrBinaryOp::SubFloat | IrBinaryOp::SubDouble => {
            (BinaryOp::Sub, Effect::Pure)
        }
        IrBinaryOp::MulInt | IrBinaryOp::MulLong | IrBinaryOp::MulFloat | IrBinaryOp::MulDouble => {
            (BinaryOp::Mul, Effect::Pure)
        }
        IrBinaryOp::DivInt | IrBinaryOp::DivLong => (BinaryOp::Div, Effect::MayThrow),
        IrBinaryOp::DivFloat | IrBinaryOp::DivDouble => (BinaryOp::Div, Effect::Pure),
        IrBinaryOp::RemInt | IrBinaryOp::RemLong => (BinaryOp::Rem, Effect::MayThrow),
        IrBinaryOp::RemFloat | IrBinaryOp::RemDouble => (BinaryOp::Rem, Effect::Pure),
        IrBinaryOp::AndInt | IrBinaryOp::AndLong => (BinaryOp::BitAnd, Effect::Pure),
        IrBinaryOp::OrInt | IrBinaryOp::OrLong => (BinaryOp::BitOr, Effect::Pure),
        IrBinaryOp::XorInt | IrBinaryOp::XorLong => (BinaryOp::BitXor, Effect::Pure),
        IrBinaryOp::ShlInt | IrBinaryOp::ShlLong => (BinaryOp::Shl, Effect::Pure),
        IrBinaryOp::ShrInt | IrBinaryOp::ShrLong => (BinaryOp::Shr, Effect::Pure),
        IrBinaryOp::UshrInt | IrBinaryOp::UshrLong => (BinaryOp::Ushr, Effect::Pure),
        IrBinaryOp::CmplFloat | IrBinaryOp::CmplDouble => {
            if is_repeatable_expr(&lhs) && is_repeatable_expr(&rhs) {
                let expr = JavaExpr::Ternary {
                    cond: Box::new(JavaExpr::Binary {
                        op: BinaryOp::Gt,
                        lhs: Box::new(lhs.clone()),
                        rhs: Box::new(rhs.clone()),
                    }),
                    then_expr: Box::new(JavaExpr::Lit(Literal::Int(1))),
                    else_expr: Box::new(JavaExpr::Ternary {
                        cond: Box::new(JavaExpr::Binary {
                            op: BinaryOp::Eq,
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }),
                        then_expr: Box::new(JavaExpr::Lit(Literal::Int(0))),
                        else_expr: Box::new(JavaExpr::Lit(Literal::Int(-1))),
                    }),
                };
                return (expr, Effect::Pure);
            }
            let owner = if matches!(op, IrBinaryOp::CmplFloat) {
                JavaType::from_descriptor("Ljava/lang/Float;")
            } else {
                JavaType::from_descriptor("Ljava/lang/Double;")
            };
            return (
                JavaExpr::Invoke {
                    receiver: None,
                    owner: Some(owner),
                    name: "compare".to_string(),
                    args: vec![lhs, rhs],
                    is_super: false,
                },
                Effect::Pure,
            );
        }
        IrBinaryOp::CmpgFloat | IrBinaryOp::CmpgDouble => {
            if is_repeatable_expr(&lhs) && is_repeatable_expr(&rhs) {
                let expr = JavaExpr::Ternary {
                    cond: Box::new(JavaExpr::Binary {
                        op: BinaryOp::Lt,
                        lhs: Box::new(lhs.clone()),
                        rhs: Box::new(rhs.clone()),
                    }),
                    then_expr: Box::new(JavaExpr::Lit(Literal::Int(-1))),
                    else_expr: Box::new(JavaExpr::Ternary {
                        cond: Box::new(JavaExpr::Binary {
                            op: BinaryOp::Eq,
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }),
                        then_expr: Box::new(JavaExpr::Lit(Literal::Int(0))),
                        else_expr: Box::new(JavaExpr::Lit(Literal::Int(1))),
                    }),
                };
                return (expr, Effect::Pure);
            }
            let owner = if matches!(op, IrBinaryOp::CmpgFloat) {
                JavaType::from_descriptor("Ljava/lang/Float;")
            } else {
                JavaType::from_descriptor("Ljava/lang/Double;")
            };
            return (
                JavaExpr::Invoke {
                    receiver: None,
                    owner: Some(owner),
                    name: "compare".to_string(),
                    args: vec![lhs, rhs],
                    is_super: false,
                },
                Effect::Pure,
            );
        }
        IrBinaryOp::CmpLong => {
            return (
                JavaExpr::Invoke {
                    receiver: None,
                    owner: Some(JavaType::from_descriptor("Ljava/lang/Long;")),
                    name: "compare".to_string(),
                    args: vec![lhs, rhs],
                    is_super: false,
                },
                Effect::Pure,
            );
        }
    };
    (
        JavaExpr::Binary {
            op: bin_op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        effect,
    )
}

fn cond_to_binop(op: IrCondOp) -> BinaryOp {
    match op {
        IrCondOp::Eq => BinaryOp::Eq,
        IrCondOp::Ne => BinaryOp::Ne,
        IrCondOp::Lt => BinaryOp::Lt,
        IrCondOp::Ge => BinaryOp::Ge,
        IrCondOp::Gt => BinaryOp::Gt,
        IrCondOp::Le => BinaryOp::Le,
    }
}

fn lower_if_zero(op: IrCondOp, lhs: JavaExpr, ty: Option<&IrType>) -> JavaExpr {
    if matches!(ty, Some(IrType::Boolean)) {
        return match op {
            IrCondOp::Ne => lhs,
            IrCondOp::Eq => JavaExpr::Unary {
                op: UnaryOp::LogNot,
                expr: Box::new(lhs),
            },
            other => JavaExpr::Binary {
                op: cond_to_binop(other),
                lhs: Box::new(lhs),
                rhs: Box::new(JavaExpr::Lit(Literal::Int(0))),
            },
        };
    }
    let rhs = if matches!(ty, Some(IrType::Ref(_) | IrType::Array(_) | IrType::Null)) {
        JavaExpr::Lit(Literal::Null)
    } else {
        JavaExpr::Lit(Literal::Int(0))
    };
    JavaExpr::Binary {
        op: cond_to_binop(op),
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dexutils_dex::model::{DexProvenance, FieldRef, MethodRef, ProtoDef};
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::StringIdx;
    use dexutils_dex::version::DexVersion;
    use dexutils_ir::arena::{Arena, LocalId};
    use dexutils_ir::cfg::build_cfg;
    use dexutils_ir::diagnostics::DiagnosticSink;
    use dexutils_ir::dom::compute_dom_info;
    use dexutils_ir::lift::TacFunc;
    use dexutils_ir::ssa::{SsaBlock, SsaFunc, SsaVarInfo};

    fn empty_module() -> DexModule {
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
            strings: vec![
                Mutf8String::from_str_lossy("Ljava/lang/Object;"),
                Mutf8String::from_str_lossy("LTest;"),
                Mutf8String::from_str_lossy("<init>"),
                Mutf8String::from_str_lossy("V"),
                Mutf8String::from_str_lossy("I"),
                Mutf8String::from_str_lossy("J"),
                Mutf8String::from_str_lossy("f"),
                Mutf8String::from_str_lossy("call"),
            ],
            types: vec![
                StringIdx(0), // 0: Object
                StringIdx(1), // 1: Test
                StringIdx(3), // 2: V
                StringIdx(4), // 3: I
                StringIdx(5), // 4: J
            ],
            protos: vec![
                ProtoDef {
                    shorty_idx: StringIdx(3),
                    return_type_idx: TypeIdx(2),
                    parameters: Vec::new(),
                },
                ProtoDef {
                    shorty_idx: StringIdx(3),
                    return_type_idx: TypeIdx(2),
                    parameters: vec![TypeIdx(4), TypeIdx(3)],
                },
            ],
            fields: vec![FieldRef {
                class_idx: TypeIdx(1),
                type_idx: TypeIdx(3),
                name_idx: StringIdx(6),
            }],
            methods: vec![
                MethodRef {
                    class_idx: TypeIdx(1),
                    proto_idx: ProtoIdx(0),
                    name_idx: StringIdx(2),
                },
                MethodRef {
                    class_idx: TypeIdx(1),
                    proto_idx: ProtoIdx(1),
                    name_idx: StringIdx(7),
                },
            ],
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        }
    }

    fn make_ssa() -> (Cfg, DomInfo, SsaFunc) {
        let cfg = build_cfg(TacFunc {
            registers_size: 4,
            ins_size: 0,
            insts: Vec::new(),
            tries: Vec::new(),
            diagnostics: DiagnosticSink::new(),
        });
        let dom = compute_dom_info(&cfg);
        let mut blocks = BTreeMap::new();
        blocks.insert(
            cfg.entry,
            SsaBlock {
                id: cfg.entry,
                phis: Vec::new(),
                insts: Vec::new(),
            },
        );
        let ssa = SsaFunc {
            entry: cfg.entry,
            exit: cfg.exit,
            vars: Arena::new(),
            insts: Arena::new(),
            blocks,
            params: Vec::new(),
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        (cfg, dom, ssa)
    }

    fn push_var(ssa: &mut SsaFunc, def_block: BlockId, reg: u16, hint: Option<&str>) -> SsaId {
        let id = SsaId::from_raw(ssa.vars.len());
        ssa.vars.push(SsaVarInfo {
            id,
            orig_reg: reg,
            local: LocalId::from_raw(reg as usize),
            def_block,
            def_inst: None,
            is_param: false,
            is_this: false,
            name_hint: hint.map(str::to_string),
        });
        id
    }

    fn push_inst(ssa: &mut SsaFunc, block: BlockId, op: SsaOp) -> InstId {
        let id = InstId::from_raw(ssa.insts.len());
        if let Some(d) = op.dst() {
            ssa.vars[d].def_inst = Some(id);
        }
        for u in op.operands() {
            ssa.uses.entry(u).or_default().push(id);
        }
        ssa.insts.push(SsaInst {
            id,
            offset: id.raw() as u32,
            line: None,
            op,
        });
        if let Some(b) = ssa.blocks.get_mut(&block) {
            b.insts.push(id);
        }
        id
    }

    #[test]
    fn single_use_fold_respects_side_effect_barrier() {
        let module = empty_module();
        let (cfg, dom, mut ssa) = make_ssa();
        let b = cfg.entry;
        let obj = push_var(&mut ssa, b, 0, None);
        let read_val = push_var(&mut ssa, b, 1, None);
        let write_val = push_var(&mut ssa, b, 2, None);

        push_inst(
            &mut ssa,
            b,
            SsaOp::Iget {
                dst: read_val,
                object: obj,
                field_idx: FieldIdx(0),
                elem_kind: dexutils_ir::lift::MemKind::Word,
            },
        );
        push_inst(
            &mut ssa,
            b,
            SsaOp::Const {
                dst: write_val,
                bits: 42,
                is_wide: false,
                is_high16: false,
            },
        );
        push_inst(
            &mut ssa,
            b,
            SsaOp::Iput {
                src: write_val,
                object: obj,
                field_idx: FieldIdx(0),
                elem_kind: dexutils_ir::lift::MemKind::Word,
            },
        );
        push_inst(
            &mut ssa,
            b,
            SsaOp::Return {
                src: read_val,
                is_wide: false,
                is_object: false,
            },
        );

        let inst_ids = ssa.blocks[&b].insts.clone();
        let typed = TypedSsaFunc {
            ssa,
            types: BTreeMap::from([(write_val, IrType::Int), (read_val, IrType::Int)]),
            use_casts: BTreeMap::new(),
            ret_casts: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };

        let stmts = fold_block_insts(b, &cfg, &dom, &typed, &module, &inst_ids);
        // `read_val = v0.f` MUST be materialized before `v0.f = 42`!
        assert_eq!(stmts.len(), 3);
        assert!(matches!(
            &stmts[0],
            JavaStmt::Expr(JavaExpr::Assign { target, .. })
                if matches!(target.as_ref(), JavaExpr::Local(n) if n == "v1")
        ));
        assert!(matches!(
            &stmts[1],
            JavaStmt::Expr(JavaExpr::Assign { target, value, .. })
                if matches!(target.as_ref(), JavaExpr::Field { name, .. } if name == "f")
                    && matches!(value.as_ref(), JavaExpr::Lit(Literal::Int(42)))
        ));
        assert!(matches!(
            &stmts[2],
            JavaStmt::Return(Some(JavaExpr::Local(n))) if n == "v1"
        ));
    }

    #[test]
    fn pairs_new_instance_with_init() {
        let module = empty_module();
        let (cfg, dom, mut ssa) = make_ssa();
        let b = cfg.entry;
        let obj = push_var(&mut ssa, b, 0, None);

        push_inst(
            &mut ssa,
            b,
            SsaOp::NewInstance {
                dst: obj,
                type_idx: TypeIdx(1),
            },
        );
        push_inst(
            &mut ssa,
            b,
            SsaOp::Invoke {
                kind: InvokeKind::Direct,
                method: Some(MethodIdx(0)),
                proto: None,
                call_site: None,
                args: vec![obj],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );
        push_inst(
            &mut ssa,
            b,
            SsaOp::Return {
                src: obj,
                is_wide: false,
                is_object: true,
            },
        );

        let inst_ids = ssa.blocks[&b].insts.clone();
        let typed = TypedSsaFunc {
            ssa,
            types: BTreeMap::new(),
            use_casts: BTreeMap::new(),
            ret_casts: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };

        let stmts = fold_block_insts(b, &cfg, &dom, &typed, &module, &inst_ids);
        // `return new Test();`
        assert_eq!(stmts.len(), 1);
        assert!(matches!(
            &stmts[0],
            JavaStmt::Return(Some(JavaExpr::New { ty, args }))
                if ty.simple_name() == "Test" && args.is_empty()
        ));
    }

    #[test]
    fn applies_range_invoke_use_site_casts() {
        let module = empty_module();
        let (cfg, dom, mut ssa) = make_ssa();
        let b = cfg.entry;
        let wide_lo = push_var(&mut ssa, b, 0, None);
        let wide_hi = push_var(&mut ssa, b, 1, None);
        let narrow = push_var(&mut ssa, b, 2, None);

        // Raw *Range register list: [wide_lo, wide_hi, narrow] for proto (J, I)V.
        let inv = push_inst(
            &mut ssa,
            b,
            SsaOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(MethodIdx(1)),
                proto: None,
                call_site: None,
                args: vec![wide_lo, wide_hi, narrow],
                dst: None,
                dst_is_wide: false,
                dst_is_object: false,
            },
        );

        let inst_ids = ssa.blocks[&b].insts.clone();
        let typed = TypedSsaFunc {
            ssa,
            types: BTreeMap::new(),
            use_casts: BTreeMap::from([((inv, 1), IrType::Int)]),
            ret_casts: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };

        let stmts = fold_block_insts(b, &cfg, &dom, &typed, &module, &inst_ids);
        assert_eq!(stmts.len(), 1);
        match &stmts[0] {
            JavaStmt::Expr(JavaExpr::Invoke { args, .. }) => {
                assert_eq!(args.len(), 2);
                assert!(matches!(
                    &args[1],
                    JavaExpr::Cast { ty: JavaType::Int, expr }
                        if matches!(expr.as_ref(), JavaExpr::Local(n) if n == "v2")
                ));
            }
            other => panic!("expected invoke, got {other:?}"),
        }
    }

    #[test]
    fn sanitizes_java_keywords_in_name_hints() {
        let (_cfg, _dom, mut ssa) = make_ssa();
        let entry = ssa.entry;
        let kw = push_var(&mut ssa, entry, 0, Some("class"));
        let typed = TypedSsaFunc {
            ssa,
            types: BTreeMap::new(),
            use_casts: BTreeMap::new(),
            ret_casts: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        assert_eq!(ssa_var_name(&typed, kw), "_class");
    }
}
