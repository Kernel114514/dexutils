//! Basic-block control-flow graph construction and exception-region normalization.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::types::TypeIdx;

use crate::arena::{Arena, ArenaIndex, BlockId, ExcRegionId};
use crate::diagnostics::DiagnosticSink;
use crate::lift::{TacFunc, TacInst, TacOp, tac_op_may_throw};

/// Kind of directed control-flow edge between two basic blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// Sequential fallthrough edge.
    FallThrough,
    /// Unconditional or taken conditional branch edge.
    Branch,
    /// Switch case arm matching the given integer key.
    SwitchCase(i32),
    /// Switch default fallthrough arm.
    SwitchDefault,
    /// Exceptional transfer to a catch (`Some(type_idx)`) or catch-all (`None`) handler.
    Exception(Option<TypeIdx>),
}

impl EdgeKind {
    /// Returns `true` if this edge represents an exceptional control transfer.
    #[must_use]
    pub const fn is_exception(self) -> bool {
        matches!(self, Self::Exception(_))
    }
}

/// Resolved handler edge attached to an [`ExceptionRegion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExceptionHandlerEdge {
    /// Caught exception type, or `None` for a catch-all handler.
    pub catch_type: Option<TypeIdx>,
    /// Handler entry block.
    pub handler: BlockId,
}

/// Normalized try/catch exception region with nesting metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExceptionRegion {
    /// Region identifier within [`Cfg::exc_regions`].
    pub id: ExcRegionId,
    /// Basic blocks covered by this region.
    pub protected_blocks: BTreeSet<BlockId>,
    /// Handlers in declaration order.
    pub handlers: Vec<ExceptionHandlerEdge>,
    /// Immediate strictly enclosing exception region, if any.
    pub parent: Option<ExcRegionId>,
    /// Inclusive bytecode start offset in 16-bit code units.
    pub start_offset: u32,
    /// Exclusive bytecode end offset in 16-bit code units.
    pub end_offset: u32,
}

/// Single basic block inside a [`Cfg`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    /// Block identifier within [`Cfg::blocks`].
    pub id: BlockId,
    /// Inclusive start offset in 16-bit code units.
    pub start_offset: u32,
    /// Exclusive end offset in 16-bit code units.
    pub end_offset: u32,
    /// Instructions contained in this block (empty for synthetic `entry`/`exit`).
    pub insts: Vec<TacInst>,
    /// Incoming edges `(predecessor, kind)` in deterministic order.
    pub preds: Vec<(BlockId, EdgeKind)>,
    /// Outgoing edges `(successor, kind)` in deterministic order.
    pub succs: Vec<(BlockId, EdgeKind)>,
    /// Innermost enclosing exception region covering this block, if any.
    pub exc_region: Option<ExcRegionId>,
}

/// Basic-block control-flow graph with normalized exception regions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cfg {
    /// Synthetic entry block with no instructions.
    pub entry: BlockId,
    /// Synthetic exit block with no instructions.
    pub exit: BlockId,
    /// Arena of reachable basic blocks (plus `entry` and `exit`).
    pub blocks: Arena<BlockId, BasicBlock>,
    /// Arena of normalized exception regions.
    pub exc_regions: Arena<ExcRegionId, ExceptionRegion>,
    /// Total register count from the source method body.
    pub registers_size: u16,
    /// Incoming argument register count from the source method body.
    pub ins_size: u16,
    /// Accumulated lifting and CFG construction diagnostics.
    pub diagnostics: DiagnosticSink,
}

impl Cfg {
    /// Iterates over non-exception outgoing edges from `block`.
    pub fn normal_succs(&self, block: BlockId) -> impl Iterator<Item = (BlockId, EdgeKind)> + '_ {
        self.blocks[block]
            .succs
            .iter()
            .copied()
            .filter(|(_, k)| !k.is_exception())
    }

    /// Iterates over non-exception incoming edges to `block`.
    pub fn normal_preds(&self, block: BlockId) -> impl Iterator<Item = (BlockId, EdgeKind)> + '_ {
        self.blocks[block]
            .preds
            .iter()
            .copied()
            .filter(|(_, k)| !k.is_exception())
    }

    /// Iterates over exception outgoing edges from `block`.
    pub fn exc_succs(&self, block: BlockId) -> impl Iterator<Item = (BlockId, EdgeKind)> + '_ {
        self.blocks[block]
            .succs
            .iter()
            .copied()
            .filter(|(_, k)| k.is_exception())
    }

    /// Iterates over all outgoing edges (normal and exception) from `block`.
    pub fn all_succs(&self, block: BlockId) -> impl Iterator<Item = (BlockId, EdgeKind)> + '_ {
        self.blocks[block].succs.iter().copied()
    }

    /// Iterates over all incoming edges (normal and exception) to `block`.
    pub fn all_preds(&self, block: BlockId) -> impl Iterator<Item = (BlockId, EdgeKind)> + '_ {
        self.blocks[block].preds.iter().copied()
    }

    /// Computes a deterministic reverse postorder (RPO) over all edges from `self.entry`.
    #[must_use]
    pub fn rpo(&self) -> Vec<BlockId> {
        let mut visited: BTreeSet<BlockId> = BTreeSet::new();
        let mut postorder = Vec::with_capacity(self.blocks.len());
        let mut stack: Vec<(BlockId, usize)> = Vec::new();

        if self.blocks.get(self.entry).is_some() {
            visited.insert(self.entry);
            stack.push((self.entry, 0));
        }

        while let Some((node, next_idx)) = stack.last_mut() {
            let succs = &self.blocks[*node].succs;
            if *next_idx < succs.len() {
                let succ = succs[*next_idx].0;
                *next_idx += 1;
                if visited.insert(succ) {
                    stack.push((succ, 0));
                }
            } else {
                postorder.push(*node);
                stack.pop();
            }
        }

        postorder.reverse();
        postorder
    }
}

/// Builds a normalized [`Cfg`] from a lifted [`TacFunc`].
pub fn build_cfg(tac: TacFunc) -> Cfg {
    let TacFunc {
        registers_size,
        ins_size,
        insts,
        tries,
        mut diagnostics,
    } = tac;

    let mut blocks: Arena<BlockId, BasicBlock> = Arena::new();
    let entry = blocks.push(BasicBlock {
        id: BlockId::from_raw(0),
        start_offset: 0,
        end_offset: 0,
        insts: Vec::new(),
        preds: Vec::new(),
        succs: Vec::new(),
        exc_region: None,
    });
    blocks[entry].id = entry;

    let method_end = insts.last().map_or(0, |i| i.offset.saturating_add(1));
    let exit = blocks.push(BasicBlock {
        id: BlockId::from_raw(1),
        start_offset: method_end,
        end_offset: method_end,
        insts: Vec::new(),
        preds: Vec::new(),
        succs: Vec::new(),
        exc_region: None,
    });
    blocks[exit].id = exit;

    if insts.is_empty() {
        add_edge(&mut blocks, entry, exit, EdgeKind::FallThrough);
        return Cfg {
            entry,
            exit,
            blocks,
            exc_regions: Arena::new(),
            registers_size,
            ins_size,
            diagnostics,
        };
    }

    // Map instruction offsets to their slice index.
    let mut offset_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, inst) in insts.iter().enumerate() {
        offset_to_idx.insert(inst.offset, idx);
    }

    // Collect basic-block leader offsets deterministically.
    let mut leaders: BTreeSet<u32> = BTreeSet::new();
    leaders.insert(insts[0].offset);

    for (idx, inst) in insts.iter().enumerate() {
        let next_off = insts.get(idx + 1).map(|n| n.offset);
        match &inst.op {
            TacOp::Goto { target_offset } => {
                if offset_to_idx.contains_key(target_offset) {
                    leaders.insert(*target_offset);
                }
                if let Some(n) = next_off {
                    leaders.insert(n);
                }
            }
            TacOp::IfZero { target_offset, .. } | TacOp::IfCmp { target_offset, .. } => {
                if offset_to_idx.contains_key(target_offset) {
                    leaders.insert(*target_offset);
                }
                if let Some(n) = next_off {
                    leaders.insert(n);
                }
            }
            TacOp::Switch {
                entries,
                default_offset,
                ..
            } => {
                for e in entries {
                    if offset_to_idx.contains_key(&e.target_offset) {
                        leaders.insert(e.target_offset);
                    }
                }
                if offset_to_idx.contains_key(default_offset) {
                    leaders.insert(*default_offset);
                }
                if let Some(n) = next_off {
                    leaders.insert(n);
                }
            }
            TacOp::ReturnVoid | TacOp::Return { .. } | TacOp::Throw { .. } => {
                if let Some(n) = next_off {
                    leaders.insert(n);
                }
            }
            TacOp::MoveException { .. }
            | TacOp::MonitorEnter { .. }
            | TacOp::MonitorExit { .. } => {
                // Single-instruction isolation.
                leaders.insert(inst.offset);
                if let Some(n) = next_off {
                    leaders.insert(n);
                }
            }
            _ => {}
        }
    }

    // Add try start/end boundaries and handler targets.
    for t in &tries {
        if t.start_offset >= t.end_offset {
            continue;
        }
        if let Some((&off, _)) = offset_to_idx.range(t.start_offset..).next() {
            leaders.insert(off);
        }
        if let Some((&off, _)) = offset_to_idx.range(t.end_offset..).next() {
            leaders.insert(off);
        }
        for &(_, h_off) in &t.handlers {
            if offset_to_idx.contains_key(&h_off) {
                leaders.insert(h_off);
            }
        }
    }

    // Partition instructions into basic blocks ordered by leader offset.
    let leader_indices: Vec<usize> = leaders
        .into_iter()
        .filter_map(|off| offset_to_idx.get(&off).copied())
        .collect();

    let mut offset_to_block: BTreeMap<u32, BlockId> = BTreeMap::new();
    let mut real_blocks: Vec<BlockId> = Vec::with_capacity(leader_indices.len());

    let mut inst_iter = insts.into_iter().peekable();
    for (pos, &start_idx) in leader_indices.iter().enumerate() {
        let end_idx = leader_indices.get(pos + 1).copied().unwrap_or(usize::MAX);
        let mut block_insts = Vec::new();
        let count = if end_idx == usize::MAX {
            usize::MAX
        } else {
            end_idx.saturating_sub(start_idx)
        };
        for _ in 0..count {
            match inst_iter.next() {
                Some(inst) => block_insts.push(inst),
                None => break,
            }
        }
        if block_insts.is_empty() {
            continue;
        }
        let start_offset = block_insts[0].offset;
        let end_offset = inst_iter.peek().map_or_else(
            || {
                block_insts
                    .last()
                    .map_or(start_offset, |i| i.offset.saturating_add(1))
            },
            |next| next.offset,
        );
        let next_id = BlockId::from_raw(blocks.len());
        let id = blocks.push(BasicBlock {
            id: next_id,
            start_offset,
            end_offset,
            insts: block_insts,
            preds: Vec::new(),
            succs: Vec::new(),
            exc_region: None,
        });
        offset_to_block.insert(start_offset, id);
        real_blocks.push(id);
    }

    type TryHandlerList = Vec<(Option<TypeIdx>, u32)>;
    // Normalize exception regions: drop empty ranges, merge identical (start, end).
    let mut merged_tries: BTreeMap<(u32, u32), TryHandlerList> = BTreeMap::new();
    for t in tries {
        if t.start_offset >= t.end_offset {
            continue;
        }
        let list = merged_tries
            .entry((t.start_offset, t.end_offset))
            .or_default();
        for handler in t.handlers {
            if !list.contains(&handler) {
                list.push(handler);
            }
        }
    }

    let mut sorted_tries: Vec<((u32, u32), TryHandlerList)> = merged_tries.into_iter().collect();
    sorted_tries.sort_by_key(|&((start, end), _)| (start, Reverse(end)));

    let mut exc_regions: Arena<ExcRegionId, ExceptionRegion> = Arena::new();
    for ((start_offset, end_offset), raw_handlers) in sorted_tries {
        let mut protected_blocks = BTreeSet::new();
        for &bid in &real_blocks {
            let b_start = blocks[bid].start_offset;
            if b_start >= start_offset && b_start < end_offset {
                protected_blocks.insert(bid);
            }
        }

        let mut handlers = Vec::with_capacity(raw_handlers.len());
        for (catch_type, h_off) in raw_handlers {
            if let Some(&handler) = offset_to_block.get(&h_off) {
                handlers.push(ExceptionHandlerEdge {
                    catch_type,
                    handler,
                });
            } else {
                diagnostics.warn(
                    "cfg",
                    Some(h_off),
                    format!(
                        "exception handler offset {h_off:#x} for region [{start_offset:#x}, {end_offset:#x}) does not match any instruction"
                    ),
                );
            }
        }

        let next_rid = ExcRegionId::from_raw(exc_regions.len());
        exc_regions.push(ExceptionRegion {
            id: next_rid,
            protected_blocks,
            handlers,
            parent: None,
            start_offset,
            end_offset,
        });
    }

    // Compute strict parent nesting (smallest strictly enclosing region).
    let region_ids: Vec<ExcRegionId> = exc_regions.ids().collect();
    for &rid in &region_ids {
        let r_start = exc_regions[rid].start_offset;
        let r_end = exc_regions[rid].end_offset;
        let mut best_parent: Option<(u32, ExcRegionId)> = None;
        for &cand in &region_ids {
            if cand == rid {
                continue;
            }
            let c_start = exc_regions[cand].start_offset;
            let c_end = exc_regions[cand].end_offset;
            let strictly_encloses =
                c_start <= r_start && r_end <= c_end && (c_start != r_start || c_end != r_end);
            if strictly_encloses {
                let span = c_end.saturating_sub(c_start);
                if best_parent.is_none_or(|(best_span, _)| span < best_span) {
                    best_parent = Some((span, cand));
                }
            }
        }
        exc_regions[rid].parent = best_parent.map(|(_, pid)| pid);
    }

    // Assign each real block its innermost enclosing exception region.
    for &bid in &real_blocks {
        let b_start = blocks[bid].start_offset;
        let mut best: Option<(u32, ExcRegionId)> = None;
        for &rid in &region_ids {
            let r = &exc_regions[rid];
            if b_start >= r.start_offset && b_start < r.end_offset {
                let span = r.end_offset.saturating_sub(r.start_offset);
                if best.is_none_or(|(best_span, _)| span < best_span) {
                    best = Some((span, rid));
                }
            }
        }
        blocks[bid].exc_region = best.map(|(_, rid)| rid);
    }

    // Wire entry -> first real block.
    if let Some(&first) = real_blocks.first() {
        add_edge(&mut blocks, entry, first, EdgeKind::FallThrough);
    }

    // Wire normal edges and exception edges for every real block.
    for (pos, &bid) in real_blocks.iter().enumerate() {
        let next_block = real_blocks.get(pos + 1).copied();
        let may_throw = blocks[bid].insts.iter().any(|i| tac_op_may_throw(&i.op));
        let last_op = blocks[bid].insts.last().map(|i| (i.offset, i.op.clone()));

        if let Some((last_off, op)) = last_op {
            match op {
                TacOp::Goto { target_offset } => {
                    if let Some(&target) = offset_to_block.get(&target_offset) {
                        add_edge(&mut blocks, bid, target, EdgeKind::Branch);
                    } else {
                        diagnostics.warn(
                            "cfg",
                            Some(last_off),
                            format!("goto target offset {target_offset:#x} not found"),
                        );
                    }
                }
                TacOp::IfZero { target_offset, .. } | TacOp::IfCmp { target_offset, .. } => {
                    if let Some(&target) = offset_to_block.get(&target_offset) {
                        add_edge(&mut blocks, bid, target, EdgeKind::Branch);
                    } else {
                        diagnostics.warn(
                            "cfg",
                            Some(last_off),
                            format!(
                                "conditional branch target offset {target_offset:#x} not found"
                            ),
                        );
                    }
                    let fall = next_block.unwrap_or(exit);
                    add_edge(&mut blocks, bid, fall, EdgeKind::FallThrough);
                }
                TacOp::Switch {
                    entries,
                    default_offset,
                    ..
                } => {
                    for e in entries {
                        if let Some(&target) = offset_to_block.get(&e.target_offset) {
                            add_edge(&mut blocks, bid, target, EdgeKind::SwitchCase(e.key));
                        } else {
                            diagnostics.warn(
                                "cfg",
                                Some(last_off),
                                format!(
                                    "switch target offset {:#x} for key {} not found",
                                    e.target_offset, e.key
                                ),
                            );
                        }
                    }
                    if let Some(&default_target) = offset_to_block.get(&default_offset) {
                        add_edge(&mut blocks, bid, default_target, EdgeKind::SwitchDefault);
                    } else {
                        let fall = next_block.unwrap_or(exit);
                        add_edge(&mut blocks, bid, fall, EdgeKind::SwitchDefault);
                    }
                }
                TacOp::ReturnVoid | TacOp::Return { .. } => {
                    add_edge(&mut blocks, bid, exit, EdgeKind::FallThrough);
                }
                TacOp::Throw { .. } => {
                    // Abrupt exit: only exception edges leave a throw block.
                }
                _ => {
                    let fall = next_block.unwrap_or(exit);
                    add_edge(&mut blocks, bid, fall, EdgeKind::FallThrough);
                }
            }
        }

        if may_throw {
            let b_start = blocks[bid].start_offset;
            let mut covering: Vec<(u32, Reverse<u32>, ExcRegionId)> = region_ids
                .iter()
                .copied()
                .filter_map(|rid| {
                    let r = &exc_regions[rid];
                    if b_start >= r.start_offset && b_start < r.end_offset {
                        Some((
                            r.end_offset.saturating_sub(r.start_offset),
                            Reverse(r.start_offset),
                            rid,
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            covering.sort();

            for (_, _, rid) in covering {
                let mut hit_catch_all = false;
                let handlers: Vec<(Option<TypeIdx>, BlockId)> = exc_regions[rid]
                    .handlers
                    .iter()
                    .map(|h| (h.catch_type, h.handler))
                    .collect();
                for (catch_type, handler) in handlers {
                    add_edge(&mut blocks, bid, handler, EdgeKind::Exception(catch_type));
                    if catch_type.is_none() {
                        hit_catch_all = true;
                    }
                }
                if hit_catch_all {
                    break;
                }
            }
        }
    }

    // Trim blocks unreachable from entry (preserving synthetic entry and exit).
    let mut reachable: BTreeSet<BlockId> = BTreeSet::new();
    let mut worklist = vec![entry];
    reachable.insert(entry);
    while let Some(bid) = worklist.pop() {
        for &(succ, _) in &blocks[bid].succs {
            if reachable.insert(succ) {
                worklist.push(succ);
            }
        }
    }
    reachable.insert(exit);

    let dropped_non_empty = blocks
        .iter()
        .filter(|(id, b)| !reachable.contains(id) && !b.insts.is_empty())
        .count();

    if reachable.len() == blocks.len() {
        return Cfg {
            entry,
            exit,
            blocks,
            exc_regions,
            registers_size,
            ins_size,
            diagnostics,
        };
    }

    if dropped_non_empty > 0 {
        diagnostics.info(
            "cfg",
            None,
            format!("trimmed {dropped_non_empty} unreachable basic block(s)"),
        );
    }

    compact_cfg(
        entry,
        exit,
        blocks,
        exc_regions,
        &reachable,
        registers_size,
        ins_size,
        diagnostics,
    )
}

fn add_edge(blocks: &mut Arena<BlockId, BasicBlock>, from: BlockId, to: BlockId, kind: EdgeKind) {
    if !blocks[from].succs.contains(&(to, kind)) {
        blocks[from].succs.push((to, kind));
    }
    if !blocks[to].preds.contains(&(from, kind)) {
        blocks[to].preds.push((from, kind));
    }
}

#[allow(clippy::too_many_arguments)]
fn compact_cfg(
    old_entry: BlockId,
    old_exit: BlockId,
    old_blocks: Arena<BlockId, BasicBlock>,
    old_regions: Arena<ExcRegionId, ExceptionRegion>,
    reachable: &BTreeSet<BlockId>,
    registers_size: u16,
    ins_size: u16,
    diagnostics: DiagnosticSink,
) -> Cfg {
    let mut block_map: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    let mut new_blocks: Arena<BlockId, BasicBlock> = Arena::with_capacity(reachable.len());

    for &old_id in reachable {
        let new_id = BlockId::from_raw(new_blocks.len());
        block_map.insert(old_id, new_id);
        let old_b = &old_blocks[old_id];
        new_blocks.push(BasicBlock {
            id: new_id,
            start_offset: old_b.start_offset,
            end_offset: old_b.end_offset,
            insts: old_b.insts.clone(),
            preds: Vec::new(),
            succs: Vec::new(),
            exc_region: None,
        });
    }

    for &old_id in reachable {
        let new_from = block_map[&old_id];
        for &(old_succ, kind) in &old_blocks[old_id].succs {
            if let Some(&new_to) = block_map.get(&old_succ) {
                add_edge(&mut new_blocks, new_from, new_to, kind);
            }
        }
    }

    // Compact exception regions, keeping only those with at least one reachable block.
    let mut region_map: BTreeMap<ExcRegionId, ExcRegionId> = BTreeMap::new();
    let mut kept_old_regions: Vec<ExcRegionId> = Vec::new();
    let mut new_regions: Arena<ExcRegionId, ExceptionRegion> = Arena::new();

    for (old_rid, old_r) in old_regions.iter() {
        let protected_blocks: BTreeSet<BlockId> = old_r
            .protected_blocks
            .iter()
            .filter_map(|old_bid| block_map.get(old_bid).copied())
            .collect();
        if protected_blocks.is_empty() {
            continue;
        }
        let handlers: Vec<ExceptionHandlerEdge> = old_r
            .handlers
            .iter()
            .filter_map(|h| {
                block_map
                    .get(&h.handler)
                    .copied()
                    .map(|handler| ExceptionHandlerEdge {
                        catch_type: h.catch_type,
                        handler,
                    })
            })
            .collect();
        let new_rid = ExcRegionId::from_raw(new_regions.len());
        region_map.insert(old_rid, new_rid);
        kept_old_regions.push(old_rid);
        new_regions.push(ExceptionRegion {
            id: new_rid,
            protected_blocks,
            handlers,
            parent: None,
            start_offset: old_r.start_offset,
            end_offset: old_r.end_offset,
        });
    }

    // Remap region parents, walking upward if an intermediate region was pruned.
    for (new_idx, &old_rid) in kept_old_regions.iter().enumerate() {
        let new_rid = ExcRegionId::from_raw(new_idx);
        let mut cursor = old_regions[old_rid].parent;
        let mut mapped_parent = None;
        while let Some(pid) = cursor {
            if let Some(&new_pid) = region_map.get(&pid) {
                mapped_parent = Some(new_pid);
                break;
            }
            cursor = old_regions[pid].parent;
        }
        new_regions[new_rid].parent = mapped_parent;
    }

    // Remap each block's innermost exception region.
    for &old_id in reachable {
        let new_id = block_map[&old_id];
        let mut cursor = old_blocks[old_id].exc_region;
        let mut mapped = None;
        while let Some(rid) = cursor {
            if let Some(&new_rid) = region_map.get(&rid) {
                mapped = Some(new_rid);
                break;
            }
            cursor = old_regions[rid].parent;
        }
        new_blocks[new_id].exc_region = mapped;
    }

    Cfg {
        entry: block_map[&old_entry],
        exit: block_map[&old_exit],
        blocks: new_blocks,
        exc_regions: new_regions,
        registers_size,
        ins_size,
        diagnostics,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::lift::{CondOp, InvokeKind, TacSwitchEntry, TacTry};
    use dexutils_dex::types::MethodIdx;

    fn inst(offset: u32, op: TacOp) -> TacInst {
        TacInst {
            offset,
            line: None,
            op,
        }
    }

    fn tac(insts: Vec<TacInst>, tries: Vec<TacTry>) -> TacFunc {
        TacFunc {
            registers_size: 4,
            ins_size: 0,
            insts,
            tries,
            diagnostics: DiagnosticSink::new(),
        }
    }

    #[test]
    fn empty_method_connects_entry_to_exit() {
        let cfg = build_cfg(tac(Vec::new(), Vec::new()));
        assert_eq!(cfg.blocks.len(), 2);
        let succs: Vec<_> = cfg.normal_succs(cfg.entry).collect();
        assert_eq!(succs, vec![(cfg.exit, EdgeKind::FallThrough)]);
        assert_eq!(cfg.rpo(), vec![cfg.entry, cfg.exit]);
    }

    #[test]
    fn diamond_if_creates_branch_and_fallthrough() {
        let cfg = build_cfg(tac(
            vec![
                inst(
                    0,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 0,
                        target_offset: 4,
                    },
                ),
                inst(2, TacOp::Goto { target_offset: 6 }),
                inst(4, TacOp::Nop),
                inst(6, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        // entry, b(0), b(2), b(4), b(6), exit
        assert_eq!(cfg.blocks.len(), 6);
        let rpo = cfg.rpo();
        assert_eq!(rpo[0], cfg.entry);
        assert!(rpo.contains(&cfg.exit));
    }

    #[test]
    fn isolates_move_exception_and_monitors() {
        let cfg = build_cfg(tac(
            vec![
                inst(0, TacOp::MonitorEnter { obj: 0 }),
                inst(1, TacOp::Nop),
                inst(2, TacOp::MonitorExit { obj: 0 }),
                inst(3, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        let real_lens: Vec<usize> = cfg
            .blocks
            .iter()
            .filter(|(id, _)| *id != cfg.entry && *id != cfg.exit)
            .map(|(_, b)| b.insts.len())
            .collect();
        assert_eq!(real_lens, vec![1, 1, 1, 1]);
    }

    #[test]
    fn normalizes_nested_try_regions_and_wires_exception_edges() {
        let cfg = build_cfg(tac(
            vec![
                inst(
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
                inst(3, TacOp::ReturnVoid),
                inst(4, TacOp::MoveException { dst: 0 }),
                inst(5, TacOp::ReturnVoid),
                inst(6, TacOp::MoveException { dst: 0 }),
                inst(7, TacOp::ReturnVoid),
            ],
            vec![
                // Outer try [0, 4)
                TacTry {
                    start_offset: 0,
                    end_offset: 4,
                    handlers: vec![(Some(TypeIdx(1)), 4)],
                },
                // Inner try [0, 3)
                TacTry {
                    start_offset: 0,
                    end_offset: 3,
                    handlers: vec![(None, 6)],
                },
                // Empty try (dropped)
                TacTry {
                    start_offset: 2,
                    end_offset: 2,
                    handlers: vec![(None, 4)],
                },
            ],
        ));

        assert_eq!(cfg.exc_regions.len(), 2);
        let outer = ExcRegionId::from_raw(0);
        let inner = ExcRegionId::from_raw(1);
        assert_eq!(cfg.exc_regions[outer].parent, None);
        assert_eq!(cfg.exc_regions[inner].parent, Some(outer));

        // Block at offset 0 is inside inner catch-all, so it must ONLY connect to handler at 6.
        let b0 = cfg
            .blocks
            .iter()
            .find(|(_, b)| b.start_offset == 0 && !b.insts.is_empty())
            .map(|(id, _)| id)
            .expect("b0");
        assert_eq!(cfg.blocks[b0].exc_region, Some(inner));
        let exc_edges: Vec<_> = cfg.exc_succs(b0).collect();
        assert_eq!(exc_edges.len(), 1);
        assert_eq!(exc_edges[0].1, EdgeKind::Exception(None));
        assert_eq!(cfg.blocks[exc_edges[0].0].start_offset, 6);
    }

    #[test]
    fn trims_unreachable_blocks_and_records_info() {
        let cfg = build_cfg(tac(
            vec![
                inst(0, TacOp::ReturnVoid),
                inst(1, TacOp::Nop),
                inst(2, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        assert_eq!(cfg.blocks.len(), 3); // entry, b(0), exit
        assert!(!cfg.diagnostics.is_empty());
    }

    #[test]
    fn switch_creates_case_and_default_edges() {
        let cfg = build_cfg(tac(
            vec![
                inst(
                    0,
                    TacOp::Switch {
                        src: 0,
                        entries: vec![TacSwitchEntry {
                            key: 1,
                            target_offset: 4,
                        }],
                        default_offset: 3,
                    },
                ),
                inst(3, TacOp::ReturnVoid),
                inst(4, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        let b0 = cfg
            .blocks
            .iter()
            .find(|(_, b)| b.start_offset == 0 && !b.insts.is_empty())
            .map(|(id, _)| id)
            .expect("b0");
        let succs: Vec<_> = cfg.normal_succs(b0).collect();
        assert_eq!(succs.len(), 2);
        assert!(succs.iter().any(|(_, k)| *k == EdgeKind::SwitchCase(1)));
        assert!(succs.iter().any(|(_, k)| *k == EdgeKind::SwitchDefault));
    }
}
