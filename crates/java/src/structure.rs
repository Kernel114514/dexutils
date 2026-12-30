//! Dominance-based control-flow structuring with partition-before-recurse
//! exception regions and guaranteed state-machine dispatcher fallback.

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::model::DexModule;
use dexutils_ir::arena::{ArenaIndex, BlockId, ExcRegionId, SsaId};
use dexutils_ir::cfg::Cfg;
use dexutils_ir::diagnostics::DiagnosticSink;
use dexutils_ir::dom::{DomInfo, PostDom};
use dexutils_ir::ssa::SsaOp;
use dexutils_ir::type_solver::TypedSsaFunc;

use crate::ast::{CatchClause, JavaExpr, JavaStmt, JavaType, Literal, SwitchCase, UnaryOp};
use crate::expr_fold::{
    FoldedTerminator, fold_block_with_term, fold_phi_edge_copies, ssa_var_name,
};
use crate::options::JavaOptions;

/// Result of structuring a method's CFG into Java AST statements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredMethod {
    /// Structured statement list representing the method body.
    pub stmts: Vec<JavaStmt>,
    /// `true` if any subgraph fell back to a labeled state-machine dispatcher.
    pub used_dispatcher_fallback: bool,
    /// Diagnostics accumulated during structuring.
    pub diagnostics: DiagnosticSink,
}

#[derive(Debug, Clone, Copy)]
struct LoopCtx {
    header: BlockId,
    exit: Option<BlockId>,
}

/// Structures a typed SSA method into a Java AST statement list.
///
/// Exception regions are partitioned strictly by containment before reducing
/// control flow inside each region. Any irreducible, multi-entry, or
/// over-budget subgraph falls back to a semantics-preserving labeled
/// `while (true) { switch (__state) { ... } }` state machine without dropping
/// any reachable basic block.
pub fn structure_method(
    cfg: &Cfg,
    dom: &DomInfo,
    typed: &TypedSsaFunc,
    module: &DexModule,
    options: &JavaOptions,
) -> StructuredMethod {
    let max_steps = cfg.blocks.len().saturating_mul(64).max(256);
    let mut structurer = Structurer {
        cfg,
        dom,
        typed,
        module,
        options,
        max_steps,
        steps: 0,
        used_dispatcher_fallback: false,
        diagnostics: typed.diagnostics.clone(),
        emitted_exc_regions: BTreeSet::new(),
    };

    let all_real: BTreeSet<BlockId> = cfg
        .blocks
        .ids()
        .filter(|&id| id != cfg.exit && (id != cfg.entry || !block_insts(typed, id).is_empty()))
        .collect();

    let start = if all_real.contains(&cfg.entry) {
        cfg.entry
    } else if let Some((first, _)) = cfg.normal_succs(cfg.entry).next() {
        if first == cfg.exit {
            return StructuredMethod {
                stmts: Vec::new(),
                used_dispatcher_fallback: false,
                diagnostics: structurer.diagnostics,
            };
        }
        first
    } else {
        return StructuredMethod {
            stmts: Vec::new(),
            used_dispatcher_fallback: false,
            diagnostics: structurer.diagnostics,
        };
    };

    let stmts = structurer.structure_region(start, &all_real, Some(cfg.exit), None, None, 0);

    StructuredMethod {
        stmts,
        used_dispatcher_fallback: structurer.used_dispatcher_fallback,
        diagnostics: structurer.diagnostics,
    }
}

struct Structurer<'a> {
    cfg: &'a Cfg,
    dom: &'a DomInfo,
    typed: &'a TypedSsaFunc,
    module: &'a DexModule,
    options: &'a JavaOptions,
    max_steps: usize,
    steps: usize,
    used_dispatcher_fallback: bool,
    diagnostics: DiagnosticSink,
    emitted_exc_regions: BTreeSet<ExcRegionId>,
}

impl<'a> Structurer<'a> {
    fn structure_region(
        &mut self,
        start: BlockId,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        exc_scope: Option<ExcRegionId>,
        depth: usize,
    ) -> Vec<JavaStmt> {
        let mut out = Vec::new();
        let mut current = Some(start);
        let mut visited_in_seq: BTreeSet<BlockId> = BTreeSet::new();

        while let Some(bid) = current {
            if Some(bid) == exit_target || bid == self.cfg.exit {
                break;
            }
            if !scope.contains(&bid) {
                if let Some(lp) = loop_ctx {
                    if bid == lp.header {
                        out.push(JavaStmt::Continue(None));
                    } else if Some(bid) == lp.exit {
                        out.push(JavaStmt::Break(None));
                    }
                }
                break;
            }

            if depth > self.options.max_region_depth || self.steps >= self.max_steps {
                let remaining = reachable_in_scope(self.cfg, bid, scope, exit_target);
                out.extend(self.emit_dispatcher(bid, &remaining, exit_target, None));
                break;
            }
            self.steps += 1;

            if !visited_in_seq.insert(bid) {
                // Unexpected cycle not captured as a natural loop: emit dispatcher.
                let remaining = reachable_in_scope(self.cfg, bid, scope, exit_target);
                out.extend(self.emit_dispatcher(bid, &remaining, exit_target, None));
                break;
            }

            // 1. Partition-before-recurse for nested exception regions.
            if let Some(child_rid) = self.find_unemitted_child_exc_region(bid, exc_scope, scope) {
                let (try_stmts, next_block) = self.structure_exc_region(
                    bid,
                    child_rid,
                    scope,
                    exit_target,
                    loop_ctx,
                    depth + 1,
                );
                out.extend(try_stmts);
                current = next_block;
                continue;
            }

            // 2. Natural loop detection (skip if `bid` is already the active loop header).
            if loop_ctx.is_none_or(|lp| lp.header != bid)
                && let Some(loop_idx) = self.find_matching_loop(bid, scope)
            {
                let (loop_stmts, next_block) =
                    self.structure_loop(loop_idx, scope, exit_target, exc_scope, depth + 1);
                out.extend(loop_stmts);
                current = next_block;
                continue;
            }

            // 3. Fold the block's instructions and terminator.
            let inst_ids = block_insts(self.typed, bid);
            let skip_exc = self.catch_move_exc_dst_if_needed(bid, false);
            let (mut b_stmts, term) = fold_block_with_term(
                bid,
                self.cfg,
                self.dom,
                self.typed,
                self.module,
                inst_ids,
                skip_exc,
            );
            out.append(&mut b_stmts);

            match term {
                Some(FoldedTerminator::Goto { target }) => {
                    out.extend(fold_phi_edge_copies(self.typed, bid, target));
                    if let Some(lp) = loop_ctx {
                        if target == lp.header {
                            out.push(JavaStmt::Continue(None));
                            break;
                        }
                        if Some(target) == lp.exit {
                            out.push(JavaStmt::Break(None));
                            break;
                        }
                    }
                    if Some(target) == exit_target
                        || target == self.cfg.exit
                        || !scope.contains(&target)
                    {
                        break;
                    }
                    current = Some(target);
                }
                Some(FoldedTerminator::Cond {
                    cond,
                    then_target,
                    else_target,
                }) => {
                    let (if_stmts, next_block) = self.structure_branch(
                        bid,
                        cond,
                        then_target,
                        else_target,
                        scope,
                        exit_target,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    );
                    out.extend(if_stmts);
                    current = next_block;
                }
                Some(FoldedTerminator::Switch {
                    expr,
                    entries,
                    default_target,
                }) => {
                    let (sw_stmts, next_block) = self.structure_switch(
                        bid,
                        expr,
                        entries,
                        default_target,
                        scope,
                        exit_target,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    );
                    out.extend(sw_stmts);
                    current = next_block;
                }
                None => {
                    // Explicit return/throw already terminated, or fallthrough.
                    let normal_succs: Vec<BlockId> =
                        self.cfg.normal_succs(bid).map(|(s, _)| s).collect();
                    if normal_succs.len() == 1 {
                        let succ = normal_succs[0];
                        out.extend(fold_phi_edge_copies(self.typed, bid, succ));
                        if let Some(lp) = loop_ctx {
                            if succ == lp.header {
                                out.push(JavaStmt::Continue(None));
                                break;
                            }
                            if Some(succ) == lp.exit {
                                out.push(JavaStmt::Break(None));
                                break;
                            }
                        }
                        if Some(succ) == exit_target
                            || succ == self.cfg.exit
                            || !scope.contains(&succ)
                        {
                            break;
                        }
                        current = Some(succ);
                    } else {
                        break;
                    }
                }
            }
        }

        out
    }

    fn find_unemitted_child_exc_region(
        &self,
        bid: BlockId,
        current_scope: Option<ExcRegionId>,
        scope: &BTreeSet<BlockId>,
    ) -> Option<ExcRegionId> {
        let mut cur = self.cfg.blocks[bid].exc_region;
        let mut candidate = None;
        while let Some(rid) = cur {
            let region = self.cfg.exc_regions.get(rid)?;
            if region.parent == current_scope {
                if !self.emitted_exc_regions.contains(&rid)
                    && region.protected_blocks.iter().any(|b| scope.contains(b))
                {
                    candidate = Some(rid);
                }
                break;
            }
            cur = region.parent;
        }
        candidate
    }

    fn find_shared_exc_region(
        &self,
        then_reach: &BTreeSet<BlockId>,
        else_reach: &BTreeSet<BlockId>,
        current_scope: Option<ExcRegionId>,
    ) -> Option<ExcRegionId> {
        for (rid, region) in self.cfg.exc_regions.iter() {
            if region.parent != current_scope || self.emitted_exc_regions.contains(&rid) {
                continue;
            }
            if region.handlers.is_empty() {
                continue;
            }
            let in_then = region
                .protected_blocks
                .iter()
                .any(|b| then_reach.contains(b));
            let in_else = region
                .protected_blocks
                .iter()
                .any(|b| else_reach.contains(b));
            if in_then && in_else {
                return Some(rid);
            }
        }
        None
    }

    fn structure_exc_region(
        &mut self,
        entry: BlockId,
        rid: ExcRegionId,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        depth: usize,
    ) -> (Vec<JavaStmt>, Option<BlockId>) {
        let region = self.cfg.exc_regions[rid].clone();
        let raw_protected: BTreeSet<BlockId> = region
            .protected_blocks
            .intersection(scope)
            .copied()
            .collect();
        let protected = reachable_in_scope(self.cfg, entry, &raw_protected, None);
        self.structure_exc_region_with_protected(
            entry,
            rid,
            protected,
            scope,
            exit_target,
            loop_ctx,
            depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn structure_exc_region_with_protected(
        &mut self,
        entry: BlockId,
        rid: ExcRegionId,
        protected: BTreeSet<BlockId>,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        depth: usize,
    ) -> (Vec<JavaStmt>, Option<BlockId>) {
        let region = self.cfg.exc_regions[rid].clone();

        // Verify single entry into the protected set.
        let has_other_entry = protected.iter().any(|&b| {
            b != entry
                && self
                    .cfg
                    .normal_preds(b)
                    .any(|(p, _)| scope.contains(&p) && !protected.contains(&p))
        });
        if has_other_entry || region.handlers.is_empty() {
            let remaining = reachable_in_scope(self.cfg, entry, scope, exit_target);
            return (
                self.emit_dispatcher(entry, &remaining, exit_target, None),
                exit_target,
            );
        }

        let handler_entries: BTreeSet<BlockId> =
            region.handlers.iter().map(|h| h.handler).collect();

        // Determine a clean post-try continuation block outside `protected`.
        let mut after_candidates: BTreeSet<BlockId> = BTreeSet::new();
        for &b in &protected {
            for (s, _) in self.cfg.normal_succs(b) {
                if !protected.contains(&s) && !handler_entries.contains(&s) && scope.contains(&s) {
                    after_candidates.insert(s);
                }
            }
        }
        let after_try = if after_candidates.len() == 1 {
            after_candidates.iter().next().copied()
        } else {
            let non_throw: Vec<BlockId> = after_candidates
                .iter()
                .copied()
                .filter(|&b| !is_throw_tail_block(self.cfg, self.typed, b))
                .collect();
            if non_throw.len() == 1 {
                Some(non_throw[0])
            } else {
                self.dom
                    .ipdom
                    .get(&entry)
                    .and_then(|pd| match pd {
                        PostDom::Node(n)
                            if !protected.contains(n)
                                && !handler_entries.contains(n)
                                && scope.contains(n) =>
                        {
                            Some(*n)
                        }
                        _ => None,
                    })
                    .or(exit_target)
            }
        };

        let has_dropped_exit = after_candidates.iter().any(|&b| {
            b != self.cfg.exit
                && Some(b) != after_try
                && Some(b) != exit_target
                && scope.contains(&b)
                && !is_throw_tail_block(self.cfg, self.typed, b)
        });
        if has_dropped_exit {
            let remaining = reachable_in_scope(self.cfg, entry, scope, exit_target);
            return (
                self.emit_dispatcher(entry, &remaining, exit_target, None),
                exit_target,
            );
        }

        self.emitted_exc_regions.insert(rid);

        let try_body =
            self.structure_region(entry, &protected, after_try, loop_ctx, Some(rid), depth + 1);

        // Group consecutive handlers that share the same entry block.
        let mut grouped_handlers: Vec<(Vec<JavaType>, BlockId)> = Vec::new();
        for h in &region.handlers {
            let ty = match h.catch_type {
                Some(tidx) => self.module.type_desc(tidx).ok().map_or_else(
                    || JavaType::from_descriptor("Ljava/lang/Throwable;"),
                    |d| JavaType::from_descriptor(&d.to_string_lossy()),
                ),
                None => JavaType::from_descriptor("Ljava/lang/Throwable;"),
            };
            if let Some((types, last_block)) = grouped_handlers.last_mut()
                && *last_block == h.handler
            {
                if !types.contains(&ty) {
                    types.push(ty);
                }
            } else {
                grouped_handlers.push((vec![ty], h.handler));
            }
        }

        let mut outer_handlers = BTreeSet::new();
        let mut p_opt = region.parent;
        while let Some(prid) = p_opt {
            if let Some(preg) = self.cfg.exc_regions.get(prid) {
                for ph in &preg.handlers {
                    outer_handlers.insert(ph.handler);
                }
                p_opt = preg.parent;
            } else {
                break;
            }
        }

        let trailing_catchall = grouped_handlers.last().and_then(|(types, bid)| {
            (grouped_handlers.len() > 1
                && types.len() == 1
                && matches!(&types[0], JavaType::Class { descriptor, .. } if descriptor == "Ljava/lang/Throwable;"))
                .then_some(*bid)
        });
        let split_catchall = trailing_catchall.filter(|&ca_bid| {
            grouped_handlers[..grouped_handlers.len() - 1]
                .iter()
                .any(|(_, spec_bid)| {
                    self.cfg.exc_regions.iter().any(|(_, r)| {
                        (r.protected_blocks.contains(spec_bid)
                            || self
                                .cfg
                                .normal_succs(*spec_bid)
                                .any(|(s, _)| r.protected_blocks.contains(&s)))
                            && r.handlers.iter().any(|h| h.handler == ca_bid)
                    })
                })
        });

        let mut catches = Vec::with_capacity(grouped_handlers.len());
        let mut outer_catchall: Option<CatchClause> = None;
        for (idx, (exc_types, handler_bid)) in grouped_handlers.into_iter().enumerate() {
            let is_split_outer = split_catchall == Some(handler_bid) && idx > 0;
            let mut handler_scope: BTreeSet<BlockId> = scope
                .difference(&protected)
                .copied()
                .filter(|&b| {
                    Some(b) != after_try
                        && (b == handler_bid
                            || (!handler_entries.contains(&b) && !outer_handlers.contains(&b)))
                })
                .collect();
            handler_scope.insert(handler_bid);
            let reachable_handler =
                reachable_with_exc_in_scope(self.cfg, handler_bid, &handler_scope, after_try);

            let exc_dst = self.first_move_exc_dst(handler_bid);
            let var_name = exc_dst.map_or_else(
                || format!("__ex_{}", handler_bid.raw()),
                |id| ssa_var_name(self.typed, id),
            );

            let body = self.structure_handler_body(
                handler_bid,
                exc_dst,
                &reachable_handler,
                after_try,
                loop_ctx,
                region.parent,
                depth + 1,
            );
            let clause = CatchClause {
                exc_types,
                var_name,
                body,
            };
            if is_split_outer {
                outer_catchall = Some(clause);
            } else {
                catches.push(clause);
            }
        }

        let inner_try = JavaStmt::Try {
            resources: Vec::new(),
            body: try_body,
            catches,
            finally: Vec::new(),
        };
        let try_stmt = if let Some(outer_ca) = outer_catchall {
            JavaStmt::Try {
                resources: Vec::new(),
                body: vec![inner_try],
                catches: vec![outer_ca],
                finally: Vec::new(),
            }
        } else {
            inner_try
        };

        let next = after_try
            .filter(|n| Some(*n) != exit_target && *n != self.cfg.exit && scope.contains(n));
        (vec![try_stmt], next)
    }

    #[allow(clippy::too_many_arguments)]
    fn structure_handler_body(
        &mut self,
        handler_bid: BlockId,
        exc_dst: Option<SsaId>,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        exc_scope: Option<ExcRegionId>,
        depth: usize,
    ) -> Vec<JavaStmt> {
        let inst_ids = block_insts(self.typed, handler_bid);
        let (mut stmts, term) = fold_block_with_term(
            handler_bid,
            self.cfg,
            self.dom,
            self.typed,
            self.module,
            inst_ids,
            exc_dst,
        );

        let rest_scope: BTreeSet<BlockId> = scope
            .iter()
            .copied()
            .filter(|&b| b != handler_bid)
            .collect();
        match term {
            Some(FoldedTerminator::Goto { target }) => {
                stmts.extend(fold_phi_edge_copies(self.typed, handler_bid, target));
                if Some(target) != exit_target && rest_scope.contains(&target) {
                    stmts.extend(self.structure_region(
                        target,
                        &rest_scope,
                        exit_target,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    ));
                }
            }
            Some(FoldedTerminator::Cond {
                cond,
                then_target,
                else_target,
            }) => {
                let (if_stmts, next) = self.structure_branch(
                    handler_bid,
                    cond,
                    then_target,
                    else_target,
                    &rest_scope,
                    exit_target,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                );
                stmts.extend(if_stmts);
                if let Some(n) = next
                    && rest_scope.contains(&n)
                {
                    stmts.extend(self.structure_region(
                        n,
                        &rest_scope,
                        exit_target,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    ));
                }
            }
            Some(FoldedTerminator::Switch {
                expr,
                entries,
                default_target,
            }) => {
                let (sw_stmts, next) = self.structure_switch(
                    handler_bid,
                    expr,
                    entries,
                    default_target,
                    &rest_scope,
                    exit_target,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                );
                stmts.extend(sw_stmts);
                if let Some(n) = next
                    && rest_scope.contains(&n)
                {
                    stmts.extend(self.structure_region(
                        n,
                        &rest_scope,
                        exit_target,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    ));
                }
            }
            None => {
                let succs: Vec<BlockId> =
                    self.cfg.normal_succs(handler_bid).map(|(s, _)| s).collect();
                if succs.len() == 1 {
                    let s = succs[0];
                    stmts.extend(fold_phi_edge_copies(self.typed, handler_bid, s));
                    if Some(s) != exit_target && rest_scope.contains(&s) {
                        stmts.extend(self.structure_region(
                            s,
                            &rest_scope,
                            exit_target,
                            loop_ctx,
                            exc_scope,
                            depth + 1,
                        ));
                    }
                }
            }
        }
        stmts
    }

    fn first_move_exc_dst(&self, bid: BlockId) -> Option<SsaId> {
        let &first_id = block_insts(self.typed, bid).first()?;
        let inst = self.typed.ssa.insts.get(first_id)?;
        match inst.op {
            SsaOp::MoveException { dst } => Some(dst),
            _ => None,
        }
    }

    fn catch_move_exc_dst_if_needed(&self, _bid: BlockId, is_catch: bool) -> Option<SsaId> {
        if is_catch {
            self.first_move_exc_dst(_bid)
        } else {
            None
        }
    }

    fn find_matching_loop(&self, header: BlockId, scope: &BTreeSet<BlockId>) -> Option<usize> {
        // Choose the widest natural loop headed at `header` that fits inside `scope`.
        self.dom
            .loops
            .iter()
            .enumerate()
            .filter(|(_, lp)| lp.header == header && lp.body.is_subset(scope))
            .max_by_key(|(_, lp)| lp.body.len())
            .map(|(idx, _)| idx)
    }

    fn structure_loop(
        &mut self,
        loop_idx: usize,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        exc_scope: Option<ExcRegionId>,
        depth: usize,
    ) -> (Vec<JavaStmt>, Option<BlockId>) {
        let lp = self.dom.loops[loop_idx].clone();
        let header = lp.header;

        // Verify single entry into the loop body.
        let multi_entry = lp.body.iter().any(|&b| {
            b != header
                && self
                    .cfg
                    .normal_preds(b)
                    .any(|(p, _)| scope.contains(&p) && !lp.body.contains(&p))
        });
        if multi_entry {
            let remaining = reachable_in_scope(self.cfg, header, scope, exit_target);
            return (
                self.emit_dispatcher(header, &remaining, exit_target, None),
                exit_target,
            );
        }

        let unique_exits: BTreeSet<BlockId> = lp.exits.iter().map(|&(_, dst)| dst).collect();
        let (abrupt_exits, normal_exits): (BTreeSet<BlockId>, BTreeSet<BlockId>) =
            unique_exits.iter().copied().partition(|&b| {
                scope.contains(&b)
                    && is_throw_tail_block(self.cfg, self.typed, b)
                    && !self
                        .cfg
                        .exc_regions
                        .iter()
                        .any(|(rid, r)| Some(rid) != exc_scope && r.protected_blocks.contains(&b))
            });

        let normal_in_scope: Vec<BlockId> = normal_exits
            .iter()
            .copied()
            .filter(|b| scope.contains(b))
            .collect();
        let loop_exit = if normal_exits.len() == 1 {
            normal_exits.iter().next().copied()
        } else if normal_in_scope.len() == 1 {
            Some(normal_in_scope[0])
        } else if unique_exits.len() == 1 {
            unique_exits.iter().next().copied()
        } else {
            None
        };

        // If the loop has multiple distinct non-abrupt exit targets inside `scope`,
        // fall back to a dispatcher covering the loop + exits.
        if normal_in_scope.len() > 1 {
            let remaining = reachable_in_scope(self.cfg, header, scope, exit_target);
            return (
                self.emit_dispatcher(header, &remaining, exit_target, None),
                exit_target,
            );
        }

        let inner_ctx = Some(LoopCtx {
            header,
            exit: loop_exit,
        });

        let mut body_scope = lp.body.clone();
        body_scope.extend(abrupt_exits);
        let body = self.structure_loop_body(
            header,
            &body_scope,
            loop_exit,
            inner_ctx,
            exc_scope,
            depth + 1,
        );
        let while_stmt = JavaStmt::While {
            label: None,
            cond: JavaExpr::Lit(Literal::Boolean(true)),
            body,
        };

        let next = loop_exit
            .filter(|e| Some(*e) != exit_target && *e != self.cfg.exit && scope.contains(e));
        (vec![while_stmt], next)
    }

    fn structure_loop_body(
        &mut self,
        header: BlockId,
        loop_body: &BTreeSet<BlockId>,
        loop_exit: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        exc_scope: Option<ExcRegionId>,
        depth: usize,
    ) -> Vec<JavaStmt> {
        // Structure starting from header while permitting back-edges to header to emit `continue`.
        let inst_ids = block_insts(self.typed, header);
        let (mut out, term) = fold_block_with_term(
            header,
            self.cfg,
            self.dom,
            self.typed,
            self.module,
            inst_ids,
            None,
        );

        match term {
            Some(FoldedTerminator::Cond {
                cond,
                then_target,
                else_target,
            }) => {
                // Header test exiting loop immediately produces `if (!cond) break;`.
                if Some(else_target) == loop_exit && loop_body.contains(&then_target) {
                    let mut exit_stmts = fold_phi_edge_copies(self.typed, header, else_target);
                    exit_stmts.push(JavaStmt::Break(None));
                    out.push(JavaStmt::If {
                        cond: JavaExpr::Unary {
                            op: UnaryOp::LogNot,
                            expr: Box::new(cond),
                        },
                        then_body: exit_stmts,
                        else_body: Vec::new(),
                    });
                    out.extend(fold_phi_edge_copies(self.typed, header, then_target));
                    if then_target != header {
                        out.extend(self.structure_region(
                            then_target,
                            loop_body,
                            loop_exit,
                            loop_ctx,
                            exc_scope,
                            depth + 1,
                        ));
                    }
                    return out;
                }
                if Some(then_target) == loop_exit && loop_body.contains(&else_target) {
                    let mut exit_stmts = fold_phi_edge_copies(self.typed, header, then_target);
                    exit_stmts.push(JavaStmt::Break(None));
                    out.push(JavaStmt::If {
                        cond,
                        then_body: exit_stmts,
                        else_body: Vec::new(),
                    });
                    out.extend(fold_phi_edge_copies(self.typed, header, else_target));
                    if else_target != header {
                        out.extend(self.structure_region(
                            else_target,
                            loop_body,
                            loop_exit,
                            loop_ctx,
                            exc_scope,
                            depth + 1,
                        ));
                    }
                    return out;
                }
                let (if_stmts, next) = self.structure_branch(
                    header,
                    cond,
                    then_target,
                    else_target,
                    loop_body,
                    loop_exit,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                );
                out.extend(if_stmts);
                if let Some(n) = next
                    && n != header
                    && loop_body.contains(&n)
                {
                    out.extend(self.structure_region(
                        n,
                        loop_body,
                        loop_exit,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    ));
                }
            }
            Some(FoldedTerminator::Goto { target }) => {
                out.extend(fold_phi_edge_copies(self.typed, header, target));
                if target != header && loop_body.contains(&target) {
                    out.extend(self.structure_region(
                        target,
                        loop_body,
                        loop_exit,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    ));
                }
            }
            Some(FoldedTerminator::Switch {
                expr,
                entries,
                default_target,
            }) => {
                let (sw_stmts, next) = self.structure_switch(
                    header,
                    expr,
                    entries,
                    default_target,
                    loop_body,
                    loop_exit,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                );
                out.extend(sw_stmts);
                if let Some(n) = next
                    && n != header
                    && loop_body.contains(&n)
                {
                    out.extend(self.structure_region(
                        n,
                        loop_body,
                        loop_exit,
                        loop_ctx,
                        exc_scope,
                        depth + 1,
                    ));
                }
            }
            None => {
                let succs: Vec<BlockId> = self.cfg.normal_succs(header).map(|(s, _)| s).collect();
                if succs.len() == 1 {
                    let s = succs[0];
                    out.extend(fold_phi_edge_copies(self.typed, header, s));
                    if s != header && loop_body.contains(&s) {
                        out.extend(self.structure_region(
                            s,
                            loop_body,
                            loop_exit,
                            loop_ctx,
                            exc_scope,
                            depth + 1,
                        ));
                    }
                }
            }
        }

        out
    }

    #[allow(clippy::too_many_arguments)]
    fn structure_branch(
        &mut self,
        bid: BlockId,
        cond: JavaExpr,
        then_target: BlockId,
        else_target: BlockId,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        exc_scope: Option<ExcRegionId>,
        depth: usize,
    ) -> (Vec<JavaStmt>, Option<BlockId>) {
        // Compute immediate post-dominator join point.
        let mut join = self
            .dom
            .ipdom
            .get(&bid)
            .and_then(|pd| match pd {
                PostDom::Node(n) if scope.contains(n) || Some(*n) == exit_target => Some(*n),
                PostDom::Exit => exit_target.or(Some(self.cfg.exit)),
                _ => None,
            })
            .or(exit_target);

        let mut then_in_scope = scope.contains(&then_target) && Some(then_target) != join;
        let mut else_in_scope = scope.contains(&else_target) && Some(else_target) != join;

        let mut then_reach = if then_in_scope {
            reachable_with_exc_in_scope(self.cfg, then_target, scope, join)
        } else {
            BTreeSet::new()
        };
        let mut else_reach = if else_in_scope {
            reachable_with_exc_in_scope(self.cfg, else_target, scope, join)
        } else {
            BTreeSet::new()
        };

        // Handle asymmetric short-circuit / one-armed guards strictly when the
        // narrowed branch cannot escape to any block other than the other arm.
        let can_narrow_to_else = then_in_scope
            && else_in_scope
            && then_reach.contains(&else_target)
            && !else_reach.contains(&then_target)
            && {
                let narrowed = reachable_in_scope(self.cfg, then_target, scope, Some(else_target));
                !narrowed.is_empty()
                    && !narrowed.iter().any(|&b| {
                        self.cfg
                            .normal_succs(b)
                            .any(|(s, _)| s != else_target && !narrowed.contains(&s))
                    })
            };
        let can_narrow_to_then = !can_narrow_to_else
            && then_in_scope
            && else_in_scope
            && else_reach.contains(&then_target)
            && !then_reach.contains(&else_target)
            && {
                let narrowed = reachable_in_scope(self.cfg, else_target, scope, Some(then_target));
                !narrowed.is_empty()
                    && !narrowed.iter().any(|&b| {
                        self.cfg
                            .normal_succs(b)
                            .any(|(s, _)| s != then_target && !narrowed.contains(&s))
                    })
            };

        if can_narrow_to_else {
            join = Some(else_target);
            then_in_scope = scope.contains(&then_target) && Some(then_target) != join;
            else_in_scope = false;
            then_reach = if then_in_scope {
                reachable_in_scope(self.cfg, then_target, scope, join)
            } else {
                BTreeSet::new()
            };
            else_reach.clear();
        } else if can_narrow_to_then {
            join = Some(then_target);
            else_in_scope = scope.contains(&else_target) && Some(else_target) != join;
            then_in_scope = false;
            else_reach = if else_in_scope {
                reachable_in_scope(self.cfg, else_target, scope, join)
            } else {
                BTreeSet::new()
            };
            then_reach.clear();
        }

        // Check if `then` and `else` subgraphs stay disjoint before `join`.
        // Shared single-block abrupt exits (`return`/`throw`) can be duplicated inline.
        let overlap: BTreeSet<BlockId> = then_reach.intersection(&else_reach).copied().collect();
        let has_real_overlap = overlap
            .iter()
            .any(|&b| !is_abrupt_leaf_block(self.cfg, self.typed, b, exc_scope));
        let entangled = has_real_overlap
            || (then_in_scope
                && then_reach.contains(&else_target)
                && !is_abrupt_leaf_block(self.cfg, self.typed, else_target, exc_scope))
            || (else_in_scope
                && else_reach.contains(&then_target)
                && !is_abrupt_leaf_block(self.cfg, self.typed, then_target, exc_scope));

        if entangled {
            // When both arms share an unemitted exception region (e.g., D8
            // narrowed a try block around two `throw` arms inside an `if`),
            // wrap this branch in that `try/catch` instead of emitting a
            // catch-less dispatcher.
            if let Some(rid) = self.find_shared_exc_region(&then_reach, &else_reach, exc_scope) {
                let mut merged_protected = self.cfg.exc_regions[rid]
                    .protected_blocks
                    .intersection(scope)
                    .copied()
                    .collect::<BTreeSet<_>>();
                merged_protected.insert(bid);
                let handler_entries: BTreeSet<BlockId> = self.cfg.exc_regions[rid]
                    .handlers
                    .iter()
                    .map(|h| h.handler)
                    .collect();
                for &b in then_reach.union(&else_reach) {
                    if !handler_entries.contains(&b) && !overlap.contains(&b) {
                        merged_protected.insert(b);
                    }
                }
                let reach_from_bid = reachable_in_scope(self.cfg, bid, &merged_protected, None);
                if reach_from_bid.contains(&bid)
                    && self.cfg.exc_regions[rid]
                        .protected_blocks
                        .iter()
                        .any(|b| reach_from_bid.contains(b))
                {
                    return self.structure_exc_region_with_protected(
                        bid,
                        rid,
                        reach_from_bid,
                        scope,
                        exit_target,
                        loop_ctx,
                        depth + 1,
                    );
                }
            }
            let normal_then = if then_in_scope {
                reachable_in_scope(self.cfg, then_target, scope, join)
            } else {
                BTreeSet::new()
            };
            let normal_else = if else_in_scope {
                reachable_in_scope(self.cfg, else_target, scope, join)
            } else {
                BTreeSet::new()
            };
            let normal_entangled = normal_then.intersection(&normal_else).next().is_some()
                || (then_in_scope && normal_then.contains(&else_target))
                || (else_in_scope && normal_else.contains(&then_target));
            if !normal_entangled {
                then_reach = normal_then;
                else_reach = normal_else;
            } else {
                let remaining = reachable_in_scope(self.cfg, bid, scope, exit_target);
                return (
                    self.emit_dispatcher(bid, &remaining, exit_target, None),
                    exit_target,
                );
            }
        }

        let mut then_body = fold_phi_edge_copies(self.typed, bid, then_target);
        if let Some(lp) = loop_ctx {
            if then_target == lp.header {
                then_body.push(JavaStmt::Continue(None));
            } else if Some(then_target) == lp.exit {
                then_body.push(JavaStmt::Break(None));
            } else if then_in_scope {
                then_body.extend(self.structure_region(
                    then_target,
                    &then_reach,
                    join,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                ));
            }
        } else if then_in_scope {
            then_body.extend(self.structure_region(
                then_target,
                &then_reach,
                join,
                loop_ctx,
                exc_scope,
                depth + 1,
            ));
        }

        let mut else_body = fold_phi_edge_copies(self.typed, bid, else_target);
        if let Some(lp) = loop_ctx {
            if else_target == lp.header {
                else_body.push(JavaStmt::Continue(None));
            } else if Some(else_target) == lp.exit {
                else_body.push(JavaStmt::Break(None));
            } else if else_in_scope {
                else_body.extend(self.structure_region(
                    else_target,
                    &else_reach,
                    join,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                ));
            }
        } else if else_in_scope {
            else_body.extend(self.structure_region(
                else_target,
                &else_reach,
                join,
                loop_ctx,
                exc_scope,
                depth + 1,
            ));
        }

        let stmt = if then_body.is_empty() && !else_body.is_empty() {
            JavaStmt::If {
                cond: JavaExpr::Unary {
                    op: UnaryOp::LogNot,
                    expr: Box::new(cond),
                },
                then_body: else_body,
                else_body: Vec::new(),
            }
        } else {
            JavaStmt::If {
                cond,
                then_body,
                else_body,
            }
        };

        let next =
            join.filter(|j| Some(*j) != exit_target && *j != self.cfg.exit && scope.contains(j));
        (vec![stmt], next)
    }

    #[allow(clippy::too_many_arguments)]
    fn structure_switch(
        &mut self,
        bid: BlockId,
        expr: JavaExpr,
        entries: Vec<(i32, BlockId)>,
        default_target: BlockId,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        exc_scope: Option<ExcRegionId>,
        depth: usize,
    ) -> (Vec<JavaStmt>, Option<BlockId>) {
        let join = self
            .dom
            .ipdom
            .get(&bid)
            .and_then(|pd| match pd {
                PostDom::Node(n) if scope.contains(n) || Some(*n) == exit_target => Some(*n),
                PostDom::Exit => exit_target.or(Some(self.cfg.exit)),
                _ => None,
            })
            .or(exit_target);

        // Group keys targeting the same block while preserving deterministic key order.
        let mut by_target: BTreeMap<BlockId, Vec<i32>> = BTreeMap::new();
        for (key, target) in entries {
            by_target.entry(target).or_default().push(key);
        }

        // Check for entangled arms (a block reachable from two distinct arms before `join`).
        let mut arm_reaches: Vec<(BlockId, BTreeSet<BlockId>)> = Vec::new();
        for &target in by_target.keys() {
            if scope.contains(&target) && Some(target) != join {
                arm_reaches.push((target, reachable_in_scope(self.cfg, target, scope, join)));
            }
        }
        if scope.contains(&default_target) && Some(default_target) != join {
            arm_reaches.push((
                default_target,
                reachable_in_scope(self.cfg, default_target, scope, join),
            ));
        }

        let mut seen_blocks: BTreeSet<BlockId> = BTreeSet::new();
        let mut entangled = false;
        for (_, reach) in &arm_reaches {
            for &b in reach {
                if !seen_blocks.insert(b) {
                    entangled = true;
                    break;
                }
            }
            if entangled {
                break;
            }
        }

        if entangled {
            let remaining = reachable_in_scope(self.cfg, bid, scope, exit_target);
            return (
                self.emit_dispatcher(bid, &remaining, exit_target, None),
                exit_target,
            );
        }

        let mut cases = Vec::new();
        let mut default_included = false;
        for (target, keys) in by_target {
            let is_default = target == default_target;
            if is_default {
                default_included = true;
            }
            let labels = keys
                .into_iter()
                .map(|k| JavaExpr::Lit(Literal::Int(k)))
                .collect();
            let mut body = fold_phi_edge_copies(self.typed, bid, target);
            if scope.contains(&target) && Some(target) != join {
                let arm_scope = reachable_in_scope(self.cfg, target, scope, join);
                body.extend(self.structure_region(
                    target,
                    &arm_scope,
                    join,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                ));
            }
            if !ends_abruptly(&body) {
                body.push(JavaStmt::Break(None));
            }
            cases.push(SwitchCase {
                labels,
                is_default,
                body,
            });
        }

        if !default_included {
            let mut body = fold_phi_edge_copies(self.typed, bid, default_target);
            if scope.contains(&default_target) && Some(default_target) != join {
                let arm_scope = reachable_in_scope(self.cfg, default_target, scope, join);
                body.extend(self.structure_region(
                    default_target,
                    &arm_scope,
                    join,
                    loop_ctx,
                    exc_scope,
                    depth + 1,
                ));
            }
            if !body.is_empty() || Some(default_target) != join {
                if !ends_abruptly(&body) {
                    body.push(JavaStmt::Break(None));
                }
                cases.push(SwitchCase {
                    labels: Vec::new(),
                    is_default: true,
                    body,
                });
            }
        }

        let sw = JavaStmt::Switch {
            label: None,
            expr,
            cases,
        };
        let next =
            join.filter(|j| Some(*j) != exit_target && *j != self.cfg.exit && scope.contains(j));
        (vec![sw], next)
    }

    fn emit_dispatcher(
        &mut self,
        entry: BlockId,
        scope: &BTreeSet<BlockId>,
        exit_target: Option<BlockId>,
        skip_move_exc: Option<SsaId>,
    ) -> Vec<JavaStmt> {
        self.used_dispatcher_fallback = true;
        self.diagnostics.warn(
            "structure",
            Some(self.cfg.blocks[entry].start_offset),
            "unstructured CFG lowered to state-machine dispatcher",
        );

        let mut out = Vec::new();
        if self.options.emit_diagnostics_comments {
            out.push(JavaStmt::Comment(
                "warning: unstructured CFG lowered to state-machine dispatcher".to_string(),
            ));
        }

        let state_var = "__state";
        let label = "__dispatch";
        let entry_state = i32::try_from(entry.raw()).unwrap_or(0);

        out.push(JavaStmt::VarDecl {
            ty: JavaType::Int,
            name: state_var.to_string(),
            is_final: false,
            init: Some(JavaExpr::Lit(Literal::Int(entry_state))),
        });

        let mut work_scope = scope.clone();
        let mut covering_rids: BTreeSet<ExcRegionId> = BTreeSet::new();
        loop {
            let mut added = false;
            let current_blocks: Vec<BlockId> = work_scope.iter().copied().collect();
            for &bid in &current_blocks {
                for (rid, region) in self.cfg.exc_regions.iter() {
                    if self.emitted_exc_regions.contains(&rid)
                        || !region.protected_blocks.contains(&bid)
                        || covering_rids.contains(&rid)
                    {
                        continue;
                    }
                    covering_rids.insert(rid);
                    added = true;
                    for h in &region.handlers {
                        let mut queue = std::collections::VecDeque::new();
                        if h.handler != self.cfg.exit
                            && Some(h.handler) != exit_target
                            && work_scope.insert(h.handler)
                        {
                            queue.push_back(h.handler);
                        }
                        while let Some(cur) = queue.pop_front() {
                            for (succ, _) in self.cfg.normal_succs(cur) {
                                if succ != self.cfg.exit
                                    && Some(succ) != exit_target
                                    && work_scope.insert(succ)
                                {
                                    queue.push_back(succ);
                                }
                            }
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }

        let mut handler_move_exc: BTreeMap<BlockId, SsaId> = BTreeMap::new();
        for &rid in &covering_rids {
            for h in &self.cfg.exc_regions[rid].handlers {
                if let Some(sb) = self.typed.ssa.blocks.get(&h.handler)
                    && let Some(&first_iid) = sb.insts.first()
                    && let SsaOp::MoveException { dst } = &self.typed.ssa.insts[first_iid].op
                {
                    handler_move_exc.insert(h.handler, *dst);
                }
            }
        }

        // Guarantee every block in `work_scope` gets a case arm (zero dropped blocks).
        let mut cases = Vec::with_capacity(work_scope.len());
        for &bid in &work_scope {
            if bid == self.cfg.exit {
                continue;
            }
            let inst_ids = block_insts(self.typed, bid);
            let skip = if bid == entry {
                skip_move_exc
            } else {
                handler_move_exc.get(&bid).copied()
            };
            let (mut body, term) = fold_block_with_term(
                bid,
                self.cfg,
                self.dom,
                self.typed,
                self.module,
                inst_ids,
                skip,
            );

            match term {
                Some(FoldedTerminator::Goto { target }) => {
                    body.extend(fold_phi_edge_copies(self.typed, bid, target));
                    body.extend(dispatch_transition(
                        target,
                        &work_scope,
                        exit_target,
                        self.cfg.exit,
                    ));
                }
                Some(FoldedTerminator::Cond {
                    cond,
                    then_target,
                    else_target,
                }) => {
                    let mut then_body = fold_phi_edge_copies(self.typed, bid, then_target);
                    then_body.extend(dispatch_transition(
                        then_target,
                        &work_scope,
                        exit_target,
                        self.cfg.exit,
                    ));
                    let mut else_body = fold_phi_edge_copies(self.typed, bid, else_target);
                    else_body.extend(dispatch_transition(
                        else_target,
                        &work_scope,
                        exit_target,
                        self.cfg.exit,
                    ));
                    body.push(JavaStmt::If {
                        cond,
                        then_body,
                        else_body,
                    });
                }
                Some(FoldedTerminator::Switch {
                    expr,
                    entries,
                    default_target,
                }) => {
                    let mut by_target: BTreeMap<BlockId, Vec<i32>> = BTreeMap::new();
                    for (k, t) in entries {
                        by_target.entry(t).or_default().push(k);
                    }
                    let mut inner_cases = Vec::new();
                    let mut def_done = false;
                    for (t, keys) in by_target {
                        let is_default = t == default_target;
                        if is_default {
                            def_done = true;
                        }
                        let mut arm = fold_phi_edge_copies(self.typed, bid, t);
                        arm.extend(dispatch_transition(
                            t,
                            &work_scope,
                            exit_target,
                            self.cfg.exit,
                        ));
                        inner_cases.push(SwitchCase {
                            labels: keys
                                .into_iter()
                                .map(|k| JavaExpr::Lit(Literal::Int(k)))
                                .collect(),
                            is_default,
                            body: arm,
                        });
                    }
                    if !def_done {
                        let mut arm = fold_phi_edge_copies(self.typed, bid, default_target);
                        arm.extend(dispatch_transition(
                            default_target,
                            &work_scope,
                            exit_target,
                            self.cfg.exit,
                        ));
                        inner_cases.push(SwitchCase {
                            labels: Vec::new(),
                            is_default: true,
                            body: arm,
                        });
                    }
                    body.push(JavaStmt::Switch {
                        label: None,
                        expr,
                        cases: inner_cases,
                    });
                }
                None => {
                    let succs: Vec<BlockId> = self.cfg.normal_succs(bid).map(|(s, _)| s).collect();
                    if !ends_abruptly(&body) {
                        if succs.len() == 1 {
                            let s = succs[0];
                            body.extend(fold_phi_edge_copies(self.typed, bid, s));
                            body.extend(dispatch_transition(
                                s,
                                &work_scope,
                                exit_target,
                                self.cfg.exit,
                            ));
                        } else {
                            body.push(JavaStmt::Break(Some(label.to_string())));
                        }
                    }
                }
            }

            // Preserve any unemitted exception handlers covering this case block.
            let mut active_rids: Vec<ExcRegionId> = covering_rids
                .iter()
                .copied()
                .filter(|&rid| self.cfg.exc_regions[rid].protected_blocks.contains(&bid))
                .collect();
            active_rids.sort_by_key(|&rid| {
                let mut depth = 0usize;
                let mut p = self.cfg.exc_regions[rid].parent;
                while let Some(prid) = p {
                    depth += 1;
                    p = self.cfg.exc_regions[prid].parent;
                }
                (std::cmp::Reverse(depth), rid.raw())
            });
            let mut catches = Vec::new();
            let mut seen_types: BTreeSet<Option<String>> = BTreeSet::new();
            let mut caught_all = false;
            for (r_idx, rid) in active_rids.into_iter().enumerate() {
                if caught_all {
                    break;
                }
                for (h_idx, h) in self.cfg.exc_regions[rid].handlers.iter().enumerate() {
                    if caught_all {
                        break;
                    }
                    let key = h.catch_type.and_then(|tidx| {
                        self.module
                            .type_desc(tidx)
                            .ok()
                            .map(|s| s.to_string_lossy())
                    });
                    if !seen_types.insert(key.clone()) {
                        continue;
                    }
                    if h.catch_type.is_none() {
                        caught_all = true;
                    }
                    let exc_ty = key.map_or_else(
                        || JavaType::from_descriptor("Ljava/lang/Throwable;"),
                        |d| JavaType::from_descriptor(&d),
                    );
                    let var_name = format!("__exc_{}_{}_{}", bid.raw(), r_idx, h_idx);
                    let mut catch_body = Vec::new();
                    if let Some(&dst_ssa) = handler_move_exc.get(&h.handler) {
                        catch_body.push(JavaStmt::Expr(JavaExpr::Assign {
                            target: Box::new(JavaExpr::Local(ssa_var_name(self.typed, dst_ssa))),
                            op: None,
                            value: Box::new(JavaExpr::Local(var_name.clone())),
                        }));
                    }
                    catch_body.extend(fold_phi_edge_copies(self.typed, bid, h.handler));
                    catch_body.extend(dispatch_transition(
                        h.handler,
                        &work_scope,
                        exit_target,
                        self.cfg.exit,
                    ));
                    catches.push(CatchClause {
                        exc_types: vec![exc_ty],
                        var_name,
                        body: catch_body,
                    });
                }
            }
            if !catches.is_empty() {
                body = vec![JavaStmt::Try {
                    resources: Vec::new(),
                    body,
                    catches,
                    finally: Vec::new(),
                }];
            }

            let case_val = i32::try_from(bid.raw()).unwrap_or(0);
            cases.push(SwitchCase {
                labels: vec![JavaExpr::Lit(Literal::Int(case_val))],
                is_default: false,
                body,
            });
        }

        out.push(JavaStmt::While {
            label: Some(label.to_string()),
            cond: JavaExpr::Lit(Literal::Boolean(true)),
            body: vec![JavaStmt::Switch {
                label: None,
                expr: JavaExpr::Local(state_var.to_string()),
                cases,
            }],
        });

        out
    }
}

fn dispatch_transition(
    target: BlockId,
    scope: &BTreeSet<BlockId>,
    _exit_target: Option<BlockId>,
    cfg_exit: BlockId,
) -> Vec<JavaStmt> {
    if scope.contains(&target) && target != cfg_exit {
        let val = i32::try_from(target.raw()).unwrap_or(0);
        vec![
            JavaStmt::Expr(JavaExpr::Assign {
                target: Box::new(JavaExpr::Local("__state".to_string())),
                op: None,
                value: Box::new(JavaExpr::Lit(Literal::Int(val))),
            }),
            JavaStmt::Continue(Some("__dispatch".to_string())),
        ]
    } else {
        vec![JavaStmt::Break(Some("__dispatch".to_string()))]
    }
}

fn block_insts(typed: &TypedSsaFunc, bid: BlockId) -> &[dexutils_ir::arena::InstId] {
    typed
        .ssa
        .blocks
        .get(&bid)
        .map_or(&[], |b| b.insts.as_slice())
}

fn reachable_in_scope(
    cfg: &Cfg,
    start: BlockId,
    scope: &BTreeSet<BlockId>,
    stop: Option<BlockId>,
) -> BTreeSet<BlockId> {
    let mut visited = BTreeSet::new();
    if Some(start) == stop || !scope.contains(&start) {
        return visited;
    }
    let mut stack = vec![start];
    visited.insert(start);
    while let Some(node) = stack.pop() {
        for (succ, _) in cfg.normal_succs(node) {
            if Some(succ) == stop || !scope.contains(&succ) {
                continue;
            }
            if visited.insert(succ) {
                stack.push(succ);
            }
        }
    }
    visited
}

fn reachable_with_exc_in_scope(
    cfg: &Cfg,
    start: BlockId,
    scope: &BTreeSet<BlockId>,
    stop: Option<BlockId>,
) -> BTreeSet<BlockId> {
    let mut visited = BTreeSet::new();
    if Some(start) == stop || !scope.contains(&start) {
        return visited;
    }
    let mut stack = vec![start];
    visited.insert(start);
    while let Some(node) = stack.pop() {
        for (succ, _) in cfg.all_succs(node) {
            if Some(succ) == stop || !scope.contains(&succ) {
                continue;
            }
            if visited.insert(succ) {
                stack.push(succ);
            }
        }
    }
    visited
}

fn is_throw_tail_block(cfg: &Cfg, typed: &TypedSsaFunc, bid: BlockId) -> bool {
    if cfg.normal_succs(bid).any(|(s, _)| s != cfg.exit) {
        return false;
    }
    block_insts(typed, bid).last().is_some_and(|&iid| {
        typed
            .ssa
            .insts
            .get(iid)
            .is_some_and(|inst| matches!(inst.op, SsaOp::Throw { .. }))
    })
}

fn is_abrupt_leaf_block(
    cfg: &Cfg,
    typed: &TypedSsaFunc,
    bid: BlockId,
    exc_scope: Option<ExcRegionId>,
) -> bool {
    if bid == cfg.exit || cfg.normal_succs(bid).any(|(s, _)| s != cfg.exit) {
        return false;
    }
    let insts = block_insts(typed, bid);
    let ends_return_or_throw = insts.last().is_some_and(|&iid| {
        typed.ssa.insts.get(iid).is_some_and(|inst| {
            matches!(
                inst.op,
                SsaOp::Throw { .. } | SsaOp::Return { .. } | SsaOp::ReturnVoid
            )
        })
    });
    if !ends_return_or_throw {
        return false;
    }
    // Keep duplication sound when exception coverage differs from the enclosing scope.
    !cfg.exc_regions
        .iter()
        .any(|(rid, r)| Some(rid) != exc_scope && r.protected_blocks.contains(&bid))
}

fn ends_abruptly(stmts: &[JavaStmt]) -> bool {
    matches!(
        stmts.last(),
        Some(JavaStmt::Return(_) | JavaStmt::Throw(_) | JavaStmt::Break(_) | JavaStmt::Continue(_))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use dexutils_dex::model::{DexProvenance, MethodRef, ProtoDef};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{MethodIdx, ProtoIdx, StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;
    use dexutils_ir::arena::{Arena, InstId, LocalId};
    use dexutils_ir::cfg::build_cfg;
    use dexutils_ir::dom::compute_dom_info;
    use dexutils_ir::lift::{CondOp, InvokeKind, TacFunc, TacInst, TacOp, TacSwitchEntry, TacTry};
    use dexutils_ir::ssa::{SsaBlock, SsaFunc, SsaInst, SsaVarInfo};
    use dexutils_ir::type_lattice::IrType;

    fn test_module() -> DexModule {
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
                Mutf8String::from_str_lossy("Ljava/lang/Exception;"),
                Mutf8String::from_str_lossy("LTest;"),
                Mutf8String::from_str_lossy("V"),
                Mutf8String::from_str_lossy("foo"),
            ],
            types: vec![StringIdx(0), StringIdx(1), StringIdx(2)],
            protos: vec![ProtoDef {
                shorty_idx: StringIdx(2),
                return_type_idx: TypeIdx(2),
                parameters: Vec::new(),
            }],
            fields: Vec::new(),
            methods: vec![MethodRef {
                class_idx: TypeIdx(1),
                proto_idx: ProtoIdx(0),
                name_idx: StringIdx(3),
            }],
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        }
    }

    fn tac_inst(offset: u32, op: TacOp) -> TacInst {
        TacInst {
            offset,
            line: None,
            op,
        }
    }

    fn build_typed_from_cfg(cfg: &Cfg) -> TypedSsaFunc {
        let mut ssa = SsaFunc {
            entry: cfg.entry,
            exit: cfg.exit,
            vars: Arena::new(),
            insts: Arena::new(),
            blocks: BTreeMap::new(),
            params: Vec::new(),
            uses: BTreeMap::new(),
            phi_uses: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };
        let mut offset_to_block = BTreeMap::new();
        for (bid, b) in cfg.blocks.iter() {
            offset_to_block.insert(b.start_offset, bid);
            ssa.blocks.insert(
                bid,
                SsaBlock {
                    id: bid,
                    phis: Vec::new(),
                    insts: Vec::new(),
                },
            );
        }

        let mut reg_var: BTreeMap<u16, SsaId> = BTreeMap::new();
        let mut get_var = |ssa: &mut SsaFunc, reg: u16, bid: BlockId| -> SsaId {
            *reg_var.entry(reg).or_insert_with(|| {
                let id = SsaId::from_raw(ssa.vars.len());
                ssa.vars.push(SsaVarInfo {
                    id,
                    orig_reg: reg,
                    local: LocalId::from_raw(reg as usize),
                    def_block: bid,
                    def_inst: None,
                    is_param: true,
                    is_this: false,
                    name_hint: None,
                });
                id
            })
        };

        for (bid, b) in cfg.blocks.iter() {
            let normal_succs: Vec<BlockId> = cfg.normal_succs(bid).map(|(s, _)| s).collect();
            for inst in &b.insts {
                let op = match &inst.op {
                    TacOp::Goto { target_offset } => {
                        let target = offset_to_block
                            .get(target_offset)
                            .copied()
                            .unwrap_or(cfg.exit);
                        SsaOp::Goto { target }
                    }
                    TacOp::IfZero {
                        op,
                        src,
                        target_offset,
                    } => {
                        let s = get_var(&mut ssa, *src, bid);
                        let then_t = offset_to_block
                            .get(target_offset)
                            .copied()
                            .unwrap_or(cfg.exit);
                        let else_t = normal_succs
                            .iter()
                            .copied()
                            .find(|&n| n != then_t)
                            .unwrap_or(cfg.exit);
                        SsaOp::IfZero {
                            op: *op,
                            src: s,
                            then_target: then_t,
                            else_target: else_t,
                        }
                    }
                    TacOp::Switch {
                        src,
                        entries,
                        default_offset,
                    } => {
                        let s = get_var(&mut ssa, *src, bid);
                        let mapped = entries
                            .iter()
                            .filter_map(|e| {
                                offset_to_block.get(&e.target_offset).map(|&t| (e.key, t))
                            })
                            .collect();
                        let def_t = offset_to_block
                            .get(default_offset)
                            .copied()
                            .unwrap_or(cfg.exit);
                        SsaOp::Switch {
                            src: s,
                            entries: mapped,
                            default_target: def_t,
                        }
                    }
                    TacOp::Invoke { method, .. } => SsaOp::Invoke {
                        kind: InvokeKind::Static,
                        method: *method,
                        proto: None,
                        call_site: None,
                        args: Vec::new(),
                        dst: None,
                        dst_is_wide: false,
                        dst_is_object: false,
                    },
                    TacOp::MoveException { dst } => {
                        let d = get_var(&mut ssa, *dst, bid);
                        SsaOp::MoveException { dst: d }
                    }
                    TacOp::ReturnVoid => SsaOp::ReturnVoid,
                    _ => SsaOp::Nop,
                };
                let iid = InstId::from_raw(ssa.insts.len());
                for u in op.operands() {
                    ssa.uses.entry(u).or_default().push(iid);
                }
                ssa.insts.push(SsaInst {
                    id: iid,
                    offset: inst.offset,
                    line: None,
                    op,
                });
                if let Some(sb) = ssa.blocks.get_mut(&bid) {
                    sb.insts.push(iid);
                }
            }
        }

        let types = ssa.vars.ids().map(|id| (id, IrType::Int)).collect();
        TypedSsaFunc {
            ssa,
            types,
            use_casts: BTreeMap::new(),
            ret_casts: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        }
    }

    #[test]
    fn structures_diamond_if_else() {
        let module = test_module();
        let cfg = build_cfg(TacFunc {
            registers_size: 2,
            ins_size: 1,
            insts: vec![
                tac_inst(
                    0,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 0,
                        target_offset: 6,
                    },
                ),
                tac_inst(
                    2,
                    TacOp::Invoke {
                        kind: InvokeKind::Static,
                        method: Some(MethodIdx(0)),
                        proto: None,
                        call_site: None,
                        args: Vec::new(),
                        dst: None,
                        dst_is_wide: false,
                        dst_is_object: false,
                    },
                ),
                tac_inst(4, TacOp::Goto { target_offset: 8 }),
                tac_inst(6, TacOp::Nop),
                tac_inst(8, TacOp::ReturnVoid),
            ],
            tries: Vec::new(),
            diagnostics: DiagnosticSink::new(),
        });
        let dom = compute_dom_info(&cfg);
        let typed = build_typed_from_cfg(&cfg);
        let res = structure_method(&cfg, &dom, &typed, &module, &JavaOptions::default());
        assert!(!res.used_dispatcher_fallback);
        assert!(res.stmts.iter().any(|s| matches!(s, JavaStmt::If { .. })));
    }

    #[test]
    fn structures_nested_loops() {
        let module = test_module();
        let cfg = build_cfg(TacFunc {
            registers_size: 2,
            ins_size: 2,
            insts: vec![
                tac_inst(
                    0,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 0,
                        target_offset: 8,
                    },
                ),
                tac_inst(
                    2,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 1,
                        target_offset: 6,
                    },
                ),
                tac_inst(4, TacOp::Goto { target_offset: 2 }),
                tac_inst(6, TacOp::Goto { target_offset: 0 }),
                tac_inst(8, TacOp::ReturnVoid),
            ],
            tries: Vec::new(),
            diagnostics: DiagnosticSink::new(),
        });
        let dom = compute_dom_info(&cfg);
        let typed = build_typed_from_cfg(&cfg);
        let res = structure_method(&cfg, &dom, &typed, &module, &JavaOptions::default());
        assert!(!res.used_dispatcher_fallback);
        let Some(outer) = res.stmts.iter().find_map(|s| match s {
            JavaStmt::While { body, .. } => Some(body),
            _ => None,
        }) else {
            panic!("expected outer while");
        };
        assert!(outer.iter().any(|s| matches!(s, JavaStmt::While { .. })));
    }

    #[test]
    fn structures_switch() {
        let module = test_module();
        let cfg = build_cfg(TacFunc {
            registers_size: 2,
            ins_size: 1,
            insts: vec![
                tac_inst(
                    0,
                    TacOp::Switch {
                        src: 0,
                        entries: vec![
                            TacSwitchEntry {
                                key: 1,
                                target_offset: 4,
                            },
                            TacSwitchEntry {
                                key: 2,
                                target_offset: 6,
                            },
                        ],
                        default_offset: 3,
                    },
                ),
                tac_inst(3, TacOp::Goto { target_offset: 8 }),
                tac_inst(4, TacOp::Goto { target_offset: 8 }),
                tac_inst(6, TacOp::Nop),
                tac_inst(8, TacOp::ReturnVoid),
            ],
            tries: Vec::new(),
            diagnostics: DiagnosticSink::new(),
        });
        let dom = compute_dom_info(&cfg);
        let typed = build_typed_from_cfg(&cfg);
        let res = structure_method(&cfg, &dom, &typed, &module, &JavaOptions::default());
        assert!(!res.used_dispatcher_fallback);
        assert!(
            res.stmts
                .iter()
                .any(|s| matches!(s, JavaStmt::Switch { .. }))
        );
    }

    #[test]
    fn structures_try_catch_partition_before_recurse() {
        let module = test_module();
        let cfg = build_cfg(TacFunc {
            registers_size: 2,
            ins_size: 0,
            insts: vec![
                tac_inst(
                    0,
                    TacOp::Invoke {
                        kind: InvokeKind::Static,
                        method: Some(MethodIdx(0)),
                        proto: None,
                        call_site: None,
                        args: Vec::new(),
                        dst: None,
                        dst_is_wide: false,
                        dst_is_object: false,
                    },
                ),
                tac_inst(3, TacOp::Goto { target_offset: 6 }),
                tac_inst(4, TacOp::MoveException { dst: 0 }),
                tac_inst(5, TacOp::Nop),
                tac_inst(6, TacOp::ReturnVoid),
            ],
            tries: vec![TacTry {
                start_offset: 0,
                end_offset: 3,
                handlers: vec![(Some(TypeIdx(0)), 4)],
            }],
            diagnostics: DiagnosticSink::new(),
        });
        let dom = compute_dom_info(&cfg);
        let typed = build_typed_from_cfg(&cfg);
        let res = structure_method(&cfg, &dom, &typed, &module, &JavaOptions::default());
        assert!(!res.used_dispatcher_fallback);
        assert!(
            res.stmts
                .iter()
                .any(|s| matches!(s, JavaStmt::Try { catches, .. } if catches.len() == 1))
        );
    }

    #[test]
    fn irreducible_cfg_uses_dispatcher_without_dropping_blocks() {
        let module = test_module();
        let cfg = build_cfg(TacFunc {
            registers_size: 3,
            ins_size: 3,
            insts: vec![
                tac_inst(
                    0,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 0,
                        target_offset: 4,
                    },
                ),
                tac_inst(
                    2,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 1,
                        target_offset: 4,
                    },
                ),
                tac_inst(3, TacOp::Goto { target_offset: 6 }),
                tac_inst(
                    4,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 2,
                        target_offset: 2,
                    },
                ),
                tac_inst(6, TacOp::ReturnVoid),
            ],
            tries: Vec::new(),
            diagnostics: DiagnosticSink::new(),
        });
        let dom = compute_dom_info(&cfg);
        let typed = build_typed_from_cfg(&cfg);
        let res = structure_method(&cfg, &dom, &typed, &module, &JavaOptions::default());

        assert!(res.used_dispatcher_fallback);
        assert!(
            res.diagnostics
                .items()
                .iter()
                .any(|d| d.stage == "structure")
        );
        assert!(
            res.stmts
                .iter()
                .any(|s| matches!(s, JavaStmt::Comment(c) if c.contains("dispatcher")))
        );

        let Some(dispatch_cases) = res.stmts.iter().find_map(|s| match s {
            JavaStmt::While {
                label: Some(lbl),
                body,
                ..
            } if lbl == "__dispatch" => body.iter().find_map(|inner| match inner {
                JavaStmt::Switch { cases, .. } => Some(cases.len()),
                _ => None,
            }),
            _ => None,
        }) else {
            panic!("expected dispatcher switch");
        };

        let real_block_count = cfg
            .blocks
            .ids()
            .filter(|&id| {
                id != cfg.exit && (id != cfg.entry || !block_insts(&typed, id).is_empty())
            })
            .count();
        assert_eq!(dispatch_cases, real_block_count);
    }
}
