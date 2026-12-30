//! Dominators, post-dominators, dominance frontiers, and natural loop detection.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use crate::arena::BlockId;
use crate::cfg::Cfg;

/// Immediate post-dominator target, distinguishing concrete blocks from the virtual exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PostDom {
    /// Concrete basic block inside the CFG.
    Node(BlockId),
    /// Synthetic method exit root.
    Exit,
}

/// Natural loop discovered from normal back-edges sharing a common header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NaturalLoop {
    /// Loop header dominating every back-edge tail.
    pub header: BlockId,
    /// All blocks belonging to the loop body (including `header`).
    pub body: BTreeSet<BlockId>,
    /// Source blocks of normal back-edges targeting `header`.
    pub back_edges: Vec<BlockId>,
    /// Normal edges `(inside, outside)` exiting the loop body.
    pub exits: Vec<(BlockId, BlockId)>,
    /// Index of the immediate enclosing loop in [`DomInfo::loops`], if any.
    pub parent: Option<usize>,
    /// Indices of immediately nested child loops in [`DomInfo::loops`].
    pub children: Vec<usize>,
}

/// Complete dominator, post-dominator, dominance-frontier, and loop-nesting analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomInfo {
    /// Reverse postorder of blocks reachable from `cfg.entry` (over all edges).
    pub rpo: Vec<BlockId>,
    /// Immediate dominator map (`idom[entry] == entry`).
    pub idom: BTreeMap<BlockId, BlockId>,
    /// Dominator tree children in deterministic order.
    pub dom_children: BTreeMap<BlockId, Vec<BlockId>>,
    /// Dominance frontier sets for every reachable block.
    pub dom_frontier: BTreeMap<BlockId, BTreeSet<BlockId>>,
    /// Immediate post-dominators for blocks that can reach `cfg.exit`.
    pub ipdom: BTreeMap<BlockId, PostDom>,
    /// Natural loops ordered deterministically with nesting links populated.
    pub loops: Vec<NaturalLoop>,
}

impl DomInfo {
    /// Returns `true` if `a` dominates `b` (reflexive: `dominates(x, x) == true` for reachable `x`).
    #[must_use]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if !self.idom.contains_key(&a) || !self.idom.contains_key(&b) {
            return false;
        }
        let mut cur = b;
        loop {
            if cur == a {
                return true;
            }
            let Some(&parent) = self.idom.get(&cur) else {
                return false;
            };
            if parent == cur {
                return false;
            }
            cur = parent;
        }
    }

    /// Returns `true` if concrete block `a` post-dominates `b`.
    #[must_use]
    pub fn post_dominates(&self, a: BlockId, b: BlockId) -> bool {
        if a == b {
            return true;
        }
        let mut cur = b;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            match self.ipdom.get(&cur) {
                Some(&PostDom::Node(next)) => {
                    if next == a {
                        return true;
                    }
                    cur = next;
                }
                Some(&PostDom::Exit) | None => return false,
            }
        }
        false
    }

    /// Verifies structural invariants of dominators, frontiers, post-dominators, and loops.
    pub fn verify_invariants(&self, cfg: &Cfg) -> Result<(), String> {
        if self.rpo.is_empty() {
            return Err("rpo must not be empty".to_string());
        }
        if self.rpo[0] != cfg.entry {
            return Err(format!(
                "rpo[0] is {}, expected entry {}",
                self.rpo[0], cfg.entry
            ));
        }

        let rpo_set: BTreeSet<BlockId> = self.rpo.iter().copied().collect();
        if rpo_set.len() != self.rpo.len() {
            return Err("rpo contains duplicate block ids".to_string());
        }

        if self.idom.get(&cfg.entry).copied() != Some(cfg.entry) {
            return Err("idom[entry] must equal entry".to_string());
        }

        for &b in &self.rpo {
            let Some(&d) = self.idom.get(&b) else {
                return Err(format!("missing idom for reachable block {b}"));
            };
            if !rpo_set.contains(&d) {
                return Err(format!("idom[{b}] = {d} is not reachable"));
            }
            if b != cfg.entry {
                if d == b {
                    return Err(format!("non-entry block {b} has self idom"));
                }
                for (p, _) in cfg.all_preds(b) {
                    if rpo_set.contains(&p) && !self.dominates(d, p) {
                        return Err(format!("idom[{b}] = {d} does not dominate predecessor {p}"));
                    }
                }
            }
        }

        // Verify dom_children matches idom exactly.
        let mut expected_children: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
        for &b in &self.rpo {
            expected_children.entry(b).or_default();
            if b != cfg.entry
                && let Some(&d) = self.idom.get(&b)
            {
                expected_children.entry(d).or_default().insert(b);
            }
        }
        for (&parent, expected) in &expected_children {
            let actual: BTreeSet<BlockId> = self
                .dom_children
                .get(&parent)
                .map(|v| v.iter().copied().collect())
                .unwrap_or_default();
            if actual != *expected {
                return Err(format!("dom_children mismatch for {parent}"));
            }
        }

        // Verify dominance frontiers.
        for (&x, frontier) in &self.dom_frontier {
            for &y in frontier {
                let dom_some_pred = cfg
                    .all_preds(y)
                    .any(|(p, _)| rpo_set.contains(&p) && self.dominates(x, p));
                if !dom_some_pred {
                    return Err(format!(
                        "df[{x}] contains {y} without dominating a predecessor"
                    ));
                }
                if x != y && self.dominates(x, y) {
                    return Err(format!("df[{x}] contains {y} which {x} strictly dominates"));
                }
            }
        }

        // Verify ipdom acyclicity.
        for &b in self.ipdom.keys() {
            let mut cur = b;
            let mut visited = BTreeSet::new();
            while visited.insert(cur) {
                match self.ipdom.get(&cur) {
                    Some(&PostDom::Node(next)) => cur = next,
                    Some(&PostDom::Exit) | None => break,
                }
            }
            if matches!(self.ipdom.get(&cur), Some(&PostDom::Node(_))) && visited.contains(&cur) {
                return Err(format!("ipdom cycle detected involving {cur}"));
            }
        }

        // Verify natural loops and nesting tree.
        for (idx, lp) in self.loops.iter().enumerate() {
            if !lp.body.contains(&lp.header) {
                return Err(format!("loop {idx} header {} not in body", lp.header));
            }
            for &tail in &lp.back_edges {
                if !lp.body.contains(&tail) {
                    return Err(format!("loop {idx} back-edge tail {tail} not in body"));
                }
                if !self.dominates(lp.header, tail) {
                    return Err(format!(
                        "loop {idx} header {} does not dominate back-edge tail {tail}",
                        lp.header
                    ));
                }
            }
            for &(src, dst) in &lp.exits {
                if !lp.body.contains(&src) || lp.body.contains(&dst) {
                    return Err(format!("loop {idx} invalid exit edge ({src} -> {dst})"));
                }
            }
            if let Some(pidx) = lp.parent {
                let parent = self
                    .loops
                    .get(pidx)
                    .ok_or_else(|| format!("loop {idx} parent index {pidx} out of bounds"))?;
                if !parent.children.contains(&idx) {
                    return Err(format!("loop {idx} missing from parent {pidx} children"));
                }
                if !lp.body.is_subset(&parent.body) || lp.body.len() >= parent.body.len() {
                    return Err(format!(
                        "loop {idx} body not a proper subset of parent {pidx}"
                    ));
                }
            }
            for &cidx in &lp.children {
                let child = self
                    .loops
                    .get(cidx)
                    .ok_or_else(|| format!("loop {idx} child index {cidx} out of bounds"))?;
                if child.parent != Some(idx) {
                    return Err(format!("loop {idx} child {cidx} parent mismatch"));
                }
            }
        }

        Ok(())
    }
}

/// Computes dominators, dominance frontiers, post-dominators, and natural loops for `cfg`.
#[must_use]
pub fn compute_dom_info(cfg: &Cfg) -> DomInfo {
    let rpo = cfg.rpo();
    if rpo.is_empty() {
        return DomInfo {
            rpo,
            idom: BTreeMap::new(),
            dom_children: BTreeMap::new(),
            dom_frontier: BTreeMap::new(),
            ipdom: BTreeMap::new(),
            loops: Vec::new(),
        };
    }

    let rpo_num: BTreeMap<BlockId, usize> = rpo.iter().enumerate().map(|(i, &b)| (b, i)).collect();

    // Cooper-Harvey-Kennedy iterative dominators over all edges (normal + exception).
    let mut idom: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    idom.insert(cfg.entry, cfg.entry);

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<BlockId> = None;
            for (p, _) in cfg.all_preds(b) {
                if !idom.contains_key(&p) {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(cur, p, &idom, &rpo_num),
                });
            }
            if let Some(d) = new_idom
                && idom.get(&b).copied() != Some(d)
            {
                idom.insert(b, d);
                changed = true;
            }
        }
    }

    // Dominator tree children.
    let mut dom_children: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for &b in &rpo {
        dom_children.entry(b).or_default();
        if b != cfg.entry
            && let Some(&d) = idom.get(&b)
        {
            dom_children.entry(d).or_default().push(b);
        }
    }

    // Dominance frontiers.
    let mut dom_frontier: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for &b in &rpo {
        dom_frontier.entry(b).or_default();
    }
    for &b in &rpo {
        let Some(&b_idom) = idom.get(&b) else {
            continue;
        };
        let preds: Vec<BlockId> = cfg
            .all_preds(b)
            .map(|(p, _)| p)
            .filter(|p| idom.contains_key(p))
            .collect();
        if preds.len() < 2 {
            continue;
        }
        for p in preds {
            let mut runner = p;
            while runner != b_idom {
                dom_frontier.entry(runner).or_default().insert(b);
                let Some(&next) = idom.get(&runner) else {
                    break;
                };
                if next == runner {
                    break;
                }
                runner = next;
            }
        }
    }

    // Post-dominators over reverse graph rooted at cfg.exit.
    let ipdom = compute_post_dominators(cfg);

    let mut info = DomInfo {
        rpo,
        idom,
        dom_children,
        dom_frontier,
        ipdom,
        loops: Vec::new(),
    };

    // Natural loops over normal back-edges only.
    let loops = detect_natural_loops(cfg, &info, &rpo_num);
    info.loops = loops;
    info
}

fn intersect(
    mut b1: BlockId,
    mut b2: BlockId,
    idom: &BTreeMap<BlockId, BlockId>,
    rpo_num: &BTreeMap<BlockId, usize>,
) -> BlockId {
    while b1 != b2 {
        while rpo_num.get(&b1).copied().unwrap_or(0) > rpo_num.get(&b2).copied().unwrap_or(0) {
            let Some(&next) = idom.get(&b1) else {
                return b1;
            };
            if next == b1 {
                return b1;
            }
            b1 = next;
        }
        while rpo_num.get(&b2).copied().unwrap_or(0) > rpo_num.get(&b1).copied().unwrap_or(0) {
            let Some(&next) = idom.get(&b2) else {
                return b2;
            };
            if next == b2 {
                return b2;
            }
            b2 = next;
        }
    }
    b1
}

fn compute_post_dominators(cfg: &Cfg) -> BTreeMap<BlockId, PostDom> {
    if cfg.blocks.get(cfg.exit).is_none() {
        return BTreeMap::new();
    }

    // Iterative reverse postorder starting from exit, walking predecessor edges.
    let mut visited: BTreeSet<BlockId> = BTreeSet::new();
    let mut postorder = Vec::with_capacity(cfg.blocks.len());
    let mut stack: Vec<(BlockId, usize)> = vec![(cfg.exit, 0)];
    visited.insert(cfg.exit);

    while let Some((node, next_idx)) = stack.last_mut() {
        let preds = &cfg.blocks[*node].preds;
        if *next_idx < preds.len() {
            let pred = preds[*next_idx].0;
            *next_idx += 1;
            if visited.insert(pred) {
                stack.push((pred, 0));
            }
        } else {
            postorder.push(*node);
            stack.pop();
        }
    }
    postorder.reverse();

    let rev_rpo_num: BTreeMap<BlockId, usize> =
        postorder.iter().enumerate().map(|(i, &b)| (b, i)).collect();

    let mut raw_ipdom: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    raw_ipdom.insert(cfg.exit, cfg.exit);

    let mut changed = true;
    while changed {
        changed = false;
        for &b in postorder.iter().skip(1) {
            let mut new_ipdom: Option<BlockId> = None;
            for (s, _) in cfg.all_succs(b) {
                if !raw_ipdom.contains_key(&s) {
                    continue;
                }
                new_ipdom = Some(match new_ipdom {
                    None => s,
                    Some(cur) => intersect(cur, s, &raw_ipdom, &rev_rpo_num),
                });
            }
            if let Some(d) = new_ipdom
                && raw_ipdom.get(&b).copied() != Some(d)
            {
                raw_ipdom.insert(b, d);
                changed = true;
            }
        }
    }

    let mut ipdom = BTreeMap::new();
    for &b in &postorder {
        if let Some(&pd) = raw_ipdom.get(&b) {
            let target = if pd == cfg.exit {
                PostDom::Exit
            } else {
                PostDom::Node(pd)
            };
            ipdom.insert(b, target);
        }
    }
    ipdom
}

fn detect_natural_loops(
    cfg: &Cfg,
    dom: &DomInfo,
    rpo_num: &BTreeMap<BlockId, usize>,
) -> Vec<NaturalLoop> {
    let mut back_edges_by_header: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();

    for &src in &dom.rpo {
        for (dst, _) in cfg.normal_succs(src) {
            if dom.dominates(dst, src) {
                back_edges_by_header.entry(dst).or_default().insert(src);
            }
        }
    }

    let mut loops: Vec<NaturalLoop> = Vec::new();
    for (header, tails) in back_edges_by_header {
        let mut body: BTreeSet<BlockId> = BTreeSet::new();
        body.insert(header);

        let mut worklist = Vec::new();
        for &tail in &tails {
            if body.insert(tail) {
                worklist.push(tail);
            }
        }

        while let Some(node) = worklist.pop() {
            for (pred, _) in cfg.normal_preds(node) {
                if dom.dominates(header, pred) && body.insert(pred) {
                    worklist.push(pred);
                }
            }
        }

        let mut exit_set: BTreeSet<(BlockId, BlockId)> = BTreeSet::new();
        for &b in &body {
            for (succ, _) in cfg.normal_succs(b) {
                if !body.contains(&succ) {
                    exit_set.insert((b, succ));
                }
            }
        }

        loops.push(NaturalLoop {
            header,
            body,
            back_edges: tails.into_iter().collect(),
            exits: exit_set.into_iter().collect(),
            parent: None,
            children: Vec::new(),
        });
    }

    // Order loops deterministically: outer headers first, wider bodies before narrower.
    loops.sort_by_key(|lp| {
        (
            rpo_num.get(&lp.header).copied().unwrap_or(usize::MAX),
            Reverse(lp.body.len()),
        )
    });

    // Build loop nesting tree (smallest strict superset body is the immediate parent).
    let loop_count = loops.len();
    for i in 0..loop_count {
        let mut best_parent: Option<(usize, usize)> = None;
        for j in 0..loop_count {
            if i == j {
                continue;
            }
            if loops[j].body.len() > loops[i].body.len() && loops[i].body.is_subset(&loops[j].body)
            {
                let size = loops[j].body.len();
                if best_parent.is_none_or(|(best_size, _)| size < best_size) {
                    best_parent = Some((size, j));
                }
            }
        }
        if let Some((_, pidx)) = best_parent {
            loops[i].parent = Some(pidx);
            loops[pidx].children.push(i);
        }
    }

    loops
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::cfg::build_cfg;
    use crate::diagnostics::DiagnosticSink;
    use crate::lift::{CondOp, InvokeKind, TacFunc, TacInst, TacOp, TacSwitchEntry, TacTry};
    use dexutils_dex::types::{MethodIdx, TypeIdx};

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

    /// Naive O(N^3) reachability dominator oracle:
    /// `a` dominates `b` iff removing `a` makes `b` unreachable from `cfg.entry`.
    fn oracle_dominates(cfg: &Cfg, a: BlockId, b: BlockId) -> bool {
        if a == b {
            return true;
        }
        if a == cfg.entry {
            return true;
        }
        if b == cfg.entry {
            return false;
        }
        let mut visited = BTreeSet::new();
        let mut stack = vec![cfg.entry];
        visited.insert(cfg.entry);
        while let Some(node) = stack.pop() {
            for (succ, _) in cfg.all_succs(node) {
                if succ == a {
                    continue;
                }
                if succ == b {
                    return false;
                }
                if visited.insert(succ) {
                    stack.push(succ);
                }
            }
        }
        true
    }

    fn assert_matches_oracle(cfg: &Cfg, info: &DomInfo) {
        info.verify_invariants(cfg).expect("invariants valid");
        for &a in &info.rpo {
            for &b in &info.rpo {
                let expected = oracle_dominates(cfg, a, b);
                let actual = info.dominates(a, b);
                assert_eq!(
                    actual, expected,
                    "dominates({a}, {b}) mismatch: got {actual}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn diamond_and_branching_match_oracle() {
        let cfg = build_cfg(tac(
            vec![
                inst(
                    0,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 0,
                        target_offset: 5,
                    },
                ),
                inst(2, TacOp::Nop),
                inst(3, TacOp::Goto { target_offset: 6 }),
                inst(5, TacOp::Nop),
                inst(6, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        let info = compute_dom_info(&cfg);
        assert_matches_oracle(&cfg, &info);
        assert!(info.loops.is_empty());

        let b0 = cfg
            .blocks
            .iter()
            .find(|(_, b)| b.start_offset == 0 && !b.insts.is_empty())
            .map(|(id, _)| id)
            .expect("b0");
        let b6 = cfg
            .blocks
            .iter()
            .find(|(_, b)| b.start_offset == 6)
            .map(|(id, _)| id)
            .expect("b6");
        assert!(info.post_dominates(b6, b0));
    }

    #[test]
    fn nested_loops_match_oracle_and_build_tree() {
        // Outer loop header at 0, inner loop header at 2.
        // 0: if-eqz v0 -> 8 (exit)
        // 2: if-eqz v1 -> 6 (outer back)
        // 4: goto 2 (inner back)
        // 6: goto 0 (outer back)
        // 8: return-void
        let cfg = build_cfg(tac(
            vec![
                inst(
                    0,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 0,
                        target_offset: 8,
                    },
                ),
                inst(
                    2,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 1,
                        target_offset: 6,
                    },
                ),
                inst(4, TacOp::Goto { target_offset: 2 }),
                inst(6, TacOp::Goto { target_offset: 0 }),
                inst(8, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        let info = compute_dom_info(&cfg);
        assert_matches_oracle(&cfg, &info);
        assert_eq!(info.loops.len(), 2);

        let outer_idx = info
            .loops
            .iter()
            .position(|lp| lp.parent.is_none())
            .expect("outer loop");
        let inner_idx = info
            .loops
            .iter()
            .position(|lp| lp.parent == Some(outer_idx))
            .expect("inner loop");
        assert_eq!(info.loops[outer_idx].children, vec![inner_idx]);
    }

    #[test]
    fn switch_matches_oracle() {
        let cfg = build_cfg(tac(
            vec![
                inst(
                    0,
                    TacOp::Switch {
                        src: 0,
                        entries: vec![
                            TacSwitchEntry {
                                key: 0,
                                target_offset: 4,
                            },
                            TacSwitchEntry {
                                key: 1,
                                target_offset: 6,
                            },
                        ],
                        default_offset: 3,
                    },
                ),
                inst(3, TacOp::Goto { target_offset: 8 }),
                inst(4, TacOp::Goto { target_offset: 8 }),
                inst(6, TacOp::Nop),
                inst(8, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        let info = compute_dom_info(&cfg);
        assert_matches_oracle(&cfg, &info);
    }

    #[test]
    fn try_catch_matches_oracle() {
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
                inst(3, TacOp::Goto { target_offset: 6 }),
                inst(4, TacOp::MoveException { dst: 0 }),
                inst(5, TacOp::Nop),
                inst(6, TacOp::ReturnVoid),
            ],
            vec![TacTry {
                start_offset: 0,
                end_offset: 3,
                handlers: vec![(Some(TypeIdx(0)), 4)],
            }],
        ));
        let info = compute_dom_info(&cfg);
        assert_matches_oracle(&cfg, &info);
    }

    #[test]
    fn irreducible_cfg_matches_oracle_with_no_natural_loops() {
        // entry -> 0 (if -> 4 else -> 2)
        // 2 -> if -> 4 else -> 6
        // 4 -> if -> 2 else -> 6
        // 6 -> return-void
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
                inst(
                    2,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 1,
                        target_offset: 4,
                    },
                ),
                inst(3, TacOp::Goto { target_offset: 6 }),
                inst(
                    4,
                    TacOp::IfZero {
                        op: CondOp::Eq,
                        src: 2,
                        target_offset: 2,
                    },
                ),
                inst(6, TacOp::ReturnVoid),
            ],
            Vec::new(),
        ));
        let info = compute_dom_info(&cfg);
        assert_matches_oracle(&cfg, &info);
        assert!(info.loops.is_empty());
    }

    #[test]
    fn infinite_loop_has_no_ipdom_without_panicking() {
        let cfg = build_cfg(tac(
            vec![inst(0, TacOp::Goto { target_offset: 0 })],
            Vec::new(),
        ));
        let info = compute_dom_info(&cfg);
        assert_matches_oracle(&cfg, &info);
        let b0 = cfg
            .blocks
            .iter()
            .find(|(_, b)| !b.insts.is_empty())
            .map(|(id, _)| id)
            .expect("b0");
        assert!(!info.ipdom.contains_key(&b0));
        assert_eq!(info.loops.len(), 1);
        assert_eq!(info.loops[0].header, b0);
        assert_eq!(info.loops[0].back_edges, vec![b0]);
    }
}
