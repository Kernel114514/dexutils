//! Pruned sparse SSA construction and union-find variable splitting.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use dexutils_dex::model::{DexModule, MethodDef};
use dexutils_dex::types::{
    CallSiteIdx, FieldIdx, MethodHandleIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx,
};

use crate::arena::{Arena, ArenaIndex, BlockId, InstId, LocalId, SsaId};
use crate::cfg::{Cfg, EdgeKind};
use crate::diagnostics::DiagnosticSink;
use crate::dom::DomInfo;
use crate::lift::{BinaryOp, CondOp, InvokeKind, MemKind, TacOp, UnaryOp};

/// Lightweight SSA value reference paired with its originating Dalvik register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SsaValue {
    /// Unique SSA version identifier.
    pub id: SsaId,
    /// Original Dalvik virtual register number.
    pub orig_reg: u16,
}

/// SSA phi node merging incoming values from predecessor blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaPhi {
    /// Destination SSA value defined by this phi node.
    pub dst: SsaId,
    /// Original Dalvik virtual register merged by this phi node.
    pub orig_reg: u16,
    /// Incoming `(predecessor_block, value)` pairs.
    pub inputs: Vec<(BlockId, SsaId)>,
}

/// Single SSA instruction operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsaOp {
    /// No-operation.
    Nop,
    /// Copy `src` into `dst`.
    Move {
        /// Destination SSA value.
        dst: SsaId,
        /// Source SSA value.
        src: SsaId,
        /// Whether this move originated from an object move opcode.
        is_object: bool,
        /// Whether this move originated from a wide (64-bit) move opcode.
        is_wide: bool,
    },
    /// Materialize the caught exception into `dst`.
    MoveException {
        /// Destination SSA value.
        dst: SsaId,
    },
    /// Type refinement emitted for `check-cast`, producing a new SSA version so
    /// pre-cast and post-cast types remain independent.
    CastRefine {
        /// Refined destination SSA value.
        dst: SsaId,
        /// Pre-cast source SSA value.
        src: SsaId,
        /// Target cast type index.
        type_idx: TypeIdx,
    },
    /// Numeric or null constant load.
    Const {
        /// Destination SSA value.
        dst: SsaId,
        /// Raw constant bits (sign-extended to 64 bits for narrow constants).
        bits: i64,
        /// Whether this constant is 64-bit (`long` / `double`).
        is_wide: bool,
        /// Whether this constant originated from a `const/high16` or `const-wide/high16`.
        is_high16: bool,
    },
    /// String literal load.
    ConstString {
        /// Destination SSA value.
        dst: SsaId,
        /// DEX string pool index.
        string_idx: StringIdx,
    },
    /// Class literal load.
    ConstClass {
        /// Destination SSA value.
        dst: SsaId,
        /// DEX type pool index.
        type_idx: TypeIdx,
    },
    /// Method handle constant load.
    ConstMethodHandle {
        /// Destination SSA value.
        dst: SsaId,
        /// DEX method handle index.
        handle_idx: MethodHandleIdx,
    },
    /// Method type constant load.
    ConstMethodType {
        /// Destination SSA value.
        dst: SsaId,
        /// DEX prototype index.
        proto_idx: ProtoIdx,
    },
    /// Runtime `instanceof` check producing a boolean.
    InstanceOf {
        /// Destination SSA value.
        dst: SsaId,
        /// Tested reference SSA value.
        src: SsaId,
        /// Target type index.
        type_idx: TypeIdx,
    },
    /// Array length query.
    ArrayLength {
        /// Destination SSA value.
        dst: SsaId,
        /// Array reference SSA value.
        array: SsaId,
    },
    /// Object allocation.
    NewInstance {
        /// Destination SSA value.
        dst: SsaId,
        /// Allocated class type index.
        type_idx: TypeIdx,
    },
    /// Array allocation.
    NewArray {
        /// Destination SSA value.
        dst: SsaId,
        /// Array length SSA value.
        size: SsaId,
        /// Array type index.
        type_idx: TypeIdx,
    },
    /// Filled array creation.
    FilledNewArray {
        /// Optional destination SSA value (populated by a following `move-result-object`).
        dst: Option<SsaId>,
        /// Array type index.
        type_idx: TypeIdx,
        /// Element SSA values.
        args: Vec<SsaId>,
    },
    /// Bulk primitive array initialization payload.
    FillArrayData {
        /// Target array SSA value.
        array: SsaId,
        /// Element width in bytes.
        element_width: u16,
        /// Raw payload bytes.
        data: Vec<u8>,
    },
    /// Array element load.
    Aget {
        /// Destination SSA value.
        dst: SsaId,
        /// Array reference SSA value.
        array: SsaId,
        /// Element index SSA value.
        index: SsaId,
        /// Element memory kind.
        elem_kind: MemKind,
    },
    /// Array element store.
    Aput {
        /// Value SSA value being stored.
        src: SsaId,
        /// Array reference SSA value.
        array: SsaId,
        /// Element index SSA value.
        index: SsaId,
        /// Element memory kind.
        elem_kind: MemKind,
    },
    /// Instance field load.
    Iget {
        /// Destination SSA value.
        dst: SsaId,
        /// Receiver object SSA value.
        object: SsaId,
        /// Field reference index.
        field_idx: FieldIdx,
        /// Field memory kind.
        elem_kind: MemKind,
    },
    /// Instance field store.
    Iput {
        /// Value SSA value being stored.
        src: SsaId,
        /// Receiver object SSA value.
        object: SsaId,
        /// Field reference index.
        field_idx: FieldIdx,
        /// Field memory kind.
        elem_kind: MemKind,
    },
    /// Static field load.
    Sget {
        /// Destination SSA value.
        dst: SsaId,
        /// Field reference index.
        field_idx: FieldIdx,
        /// Field memory kind.
        elem_kind: MemKind,
    },
    /// Static field store.
    Sput {
        /// Value SSA value being stored.
        src: SsaId,
        /// Field reference index.
        field_idx: FieldIdx,
        /// Field memory kind.
        elem_kind: MemKind,
    },
    /// Method or call-site invocation (unifies standard and range encodings).
    Invoke {
        /// Invocation dispatch kind.
        kind: InvokeKind,
        /// Target method index, when applicable.
        method: Option<MethodIdx>,
        /// Call-site prototype override (used for polymorphic invocations).
        proto: Option<ProtoIdx>,
        /// Call-site index (used for custom invocations).
        call_site: Option<CallSiteIdx>,
        /// Argument SSA values (receiver first for non-static invocations).
        args: Vec<SsaId>,
        /// Optional destination SSA value (captured from a following `move-result*`).
        dst: Option<SsaId>,
        /// Whether the result is 64-bit (`move-result-wide`).
        dst_is_wide: bool,
        /// Whether the result is a reference (`move-result-object`).
        dst_is_object: bool,
    },
    /// Unary arithmetic, bitwise, or conversion operation.
    Unary {
        /// Unary opcode kind.
        op: UnaryOp,
        /// Destination SSA value.
        dst: SsaId,
        /// Operand SSA value.
        src: SsaId,
    },
    /// Binary arithmetic, bitwise, shift, or comparison operation.
    Binary {
        /// Binary opcode kind.
        op: BinaryOp,
        /// Destination SSA value.
        dst: SsaId,
        /// Left-hand operand SSA value.
        lhs: SsaId,
        /// Right-hand operand SSA value.
        rhs: SsaId,
    },
    /// Binary operation with an immediate 32-bit literal.
    BinaryLit {
        /// Binary opcode kind.
        op: BinaryOp,
        /// Destination SSA value.
        dst: SsaId,
        /// Register operand SSA value.
        lhs: SsaId,
        /// Immediate literal value.
        lit: i32,
        /// Whether the operation is reverse subtraction (`lit - lhs`).
        is_rsub: bool,
    },
    /// Monitor enter (`synchronized` entry).
    MonitorEnter {
        /// Monitor object SSA value.
        obj: SsaId,
    },
    /// Monitor exit (`synchronized` exit).
    MonitorExit {
        /// Monitor object SSA value.
        obj: SsaId,
    },
    /// Return without value.
    ReturnVoid,
    /// Return with value.
    Return {
        /// Returned SSA value.
        src: SsaId,
        /// Whether the returned value is 64-bit.
        is_wide: bool,
        /// Whether the returned value is a reference.
        is_object: bool,
    },
    /// Throw an exception object.
    Throw {
        /// Thrown exception SSA value.
        exc: SsaId,
    },
    /// Unconditional branch to `target`.
    Goto {
        /// Target basic block.
        target: BlockId,
    },
    /// Conditional branch comparing `src` against zero/null.
    IfZero {
        /// Comparison condition.
        op: CondOp,
        /// Tested SSA value.
        src: SsaId,
        /// Block taken when condition holds.
        then_target: BlockId,
        /// Block taken when condition fails.
        else_target: BlockId,
    },
    /// Conditional branch comparing `lhs` and `rhs`.
    IfCmp {
        /// Comparison condition.
        op: CondOp,
        /// Left-hand operand SSA value.
        lhs: SsaId,
        /// Right-hand operand SSA value.
        rhs: SsaId,
        /// Block taken when condition holds.
        then_target: BlockId,
        /// Block taken when condition fails.
        else_target: BlockId,
    },
    /// Multi-way switch branch.
    Switch {
        /// Selector SSA value.
        src: SsaId,
        /// `(case_key, target_block)` pairs in declaration order.
        entries: Vec<(i32, BlockId)>,
        /// Fallthrough/default target block.
        default_target: BlockId,
    },
    /// Unrecognized opcode retained losslessly.
    RawUnknown {
        /// Raw Dalvik opcode byte.
        opcode: u8,
    },
}

impl SsaOp {
    /// Returns the SSA value defined by this instruction, if any.
    pub fn dst(&self) -> Option<SsaId> {
        match self {
            Self::Move { dst, .. }
            | Self::MoveException { dst }
            | Self::CastRefine { dst, .. }
            | Self::Const { dst, .. }
            | Self::ConstString { dst, .. }
            | Self::ConstClass { dst, .. }
            | Self::ConstMethodHandle { dst, .. }
            | Self::ConstMethodType { dst, .. }
            | Self::InstanceOf { dst, .. }
            | Self::ArrayLength { dst, .. }
            | Self::NewInstance { dst, .. }
            | Self::NewArray { dst, .. }
            | Self::Aget { dst, .. }
            | Self::Iget { dst, .. }
            | Self::Sget { dst, .. }
            | Self::Unary { dst, .. }
            | Self::Binary { dst, .. }
            | Self::BinaryLit { dst, .. } => Some(*dst),
            Self::FilledNewArray { dst, .. } | Self::Invoke { dst, .. } => *dst,
            Self::Nop
            | Self::FillArrayData { .. }
            | Self::Aput { .. }
            | Self::Iput { .. }
            | Self::Sput { .. }
            | Self::MonitorEnter { .. }
            | Self::MonitorExit { .. }
            | Self::ReturnVoid
            | Self::Return { .. }
            | Self::Throw { .. }
            | Self::Goto { .. }
            | Self::IfZero { .. }
            | Self::IfCmp { .. }
            | Self::Switch { .. }
            | Self::RawUnknown { .. } => None,
        }
    }

    /// Returns all SSA value operands read by this instruction, in operand order.
    pub fn operands(&self) -> Vec<SsaId> {
        match self {
            Self::Move { src, .. }
            | Self::CastRefine { src, .. }
            | Self::InstanceOf { src, .. }
            | Self::Unary { src, .. }
            | Self::Return { src, .. }
            | Self::IfZero { src, .. }
            | Self::Switch { src, .. } => vec![*src],
            Self::ArrayLength { array, .. } | Self::FillArrayData { array, .. } => vec![*array],
            Self::NewArray { size, .. } => vec![*size],
            Self::FilledNewArray { args, .. } | Self::Invoke { args, .. } => args.clone(),
            Self::Aget { array, index, .. } => vec![*array, *index],
            Self::Aput {
                src, array, index, ..
            } => vec![*src, *array, *index],
            Self::Iget { object, .. } => vec![*object],
            Self::Iput { src, object, .. } => vec![*src, *object],
            Self::Sput { src, .. } => vec![*src],
            Self::Binary { lhs, rhs, .. } | Self::IfCmp { lhs, rhs, .. } => vec![*lhs, *rhs],
            Self::BinaryLit { lhs, .. } => vec![*lhs],
            Self::MonitorEnter { obj } | Self::MonitorExit { obj } => vec![*obj],
            Self::Throw { exc } => vec![*exc],
            Self::Nop
            | Self::MoveException { .. }
            | Self::Const { .. }
            | Self::ConstString { .. }
            | Self::ConstClass { .. }
            | Self::ConstMethodHandle { .. }
            | Self::ConstMethodType { .. }
            | Self::NewInstance { .. }
            | Self::Sget { .. }
            | Self::ReturnVoid
            | Self::Goto { .. }
            | Self::RawUnknown { .. } => Vec::new(),
        }
    }
}

/// Positioned SSA instruction inside an [`SsaFunc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaInst {
    /// Arena identifier of this instruction.
    pub id: InstId,
    /// Original bytecode offset in 16-bit code units.
    pub offset: u32,
    /// Optional source line number from debug info.
    pub line: Option<u32>,
    /// Operation payload.
    pub op: SsaOp,
}

/// Definition metadata for a single SSA value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaVarInfo {
    /// SSA value identifier.
    pub id: SsaId,
    /// Originating Dalvik virtual register number.
    pub orig_reg: u16,
    /// Split local variable identifier shared by phi-connected SSA versions.
    pub local: LocalId,
    /// Basic block containing the definition.
    pub def_block: BlockId,
    /// Instruction defining this value (`None` for parameters, phis, or recovered reads).
    pub def_inst: Option<InstId>,
    /// Whether this value represents an incoming method parameter (including `this`).
    pub is_param: bool,
    /// Whether this value is the implicit receiver `this`.
    pub is_this: bool,
    /// Optional variable name attached from debug metadata.
    pub name_hint: Option<String>,
}

/// Basic block in SSA form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaBlock {
    /// Block identifier matching the source [`Cfg`].
    pub id: BlockId,
    /// Phi nodes placed at block entry.
    pub phis: Vec<SsaPhi>,
    /// Ordered SSA instruction identifiers in this block.
    pub insts: Vec<InstId>,
}

/// Complete pruned SSA representation of a method body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaFunc {
    /// Entry block identifier.
    pub entry: BlockId,
    /// Exit block identifier.
    pub exit: BlockId,
    /// SSA value definition arena.
    pub vars: Arena<SsaId, SsaVarInfo>,
    /// SSA instruction arena.
    pub insts: Arena<InstId, SsaInst>,
    /// Basic blocks indexed deterministically by [`BlockId`].
    pub blocks: BTreeMap<BlockId, SsaBlock>,
    /// Parameter SSA values in declaration order (`this` first for instance methods).
    pub params: Vec<SsaId>,
    /// Def-use index mapping each SSA value to instructions that read it.
    pub uses: BTreeMap<SsaId, Vec<InstId>>,
    /// Def-use index mapping each SSA value to `(block, phi_index)` sites that read it.
    pub phi_uses: BTreeMap<SsaId, Vec<(BlockId, usize)>>,
    /// Diagnostics emitted during SSA construction.
    pub diagnostics: DiagnosticSink,
}

/// Builds pruned sparse SSA form from a lifted [`Cfg`] and its [`DomInfo`].
pub fn build_ssa(
    cfg: &Cfg,
    dom: &DomInfo,
    module: &DexModule,
    _class_type: TypeIdx,
    method: &MethodDef,
) -> SsaFunc {
    let mut diagnostics = cfg.diagnostics.clone();

    // Map bytecode offsets to block ids for branch target resolution.
    let mut offset_to_block: BTreeMap<u32, BlockId> = BTreeMap::new();
    for (id, block) in cfg.blocks.iter() {
        offset_to_block.insert(block.start_offset, id);
    }

    // 1. Collect per-block use/kill sets and def blocks per Dalvik register.
    let mut ue_var: BTreeMap<BlockId, BTreeSet<u16>> = BTreeMap::new();
    let mut var_kill: BTreeMap<BlockId, BTreeSet<u16>> = BTreeMap::new();
    let mut def_blocks: BTreeMap<u16, BTreeSet<BlockId>> = BTreeMap::new();
    let mut all_regs: BTreeSet<u16> = BTreeSet::new();

    // Record entry definitions for parameters.
    let param_specs = compute_param_specs(cfg, module, method);
    for &(reg, _is_this) in &param_specs {
        def_blocks.entry(reg).or_default().insert(cfg.entry);
        all_regs.insert(reg);
    }

    for (block_id, block) in cfg.blocks.iter() {
        let mut ue = BTreeSet::new();
        let mut kill = BTreeSet::new();
        for inst in &block.insts {
            for r in tac_reads(&inst.op, module) {
                all_regs.insert(r);
                if !kill.contains(&r) {
                    ue.insert(r);
                }
            }
            if let Some(d) = tac_def(&inst.op) {
                all_regs.insert(d);
                kill.insert(d);
                def_blocks.entry(d).or_default().insert(block_id);
            }
        }
        ue_var.insert(block_id, ue);
        var_kill.insert(block_id, kill);
    }

    // 2. Compute backward register liveness over all CFG edges (including exceptions).
    let live_in = compute_liveness(cfg, dom, &ue_var, &var_kill);

    // 3. Pruned SSA phi placement at dominance frontiers where register is live-in.
    let mut phi_regs: BTreeMap<BlockId, BTreeSet<u16>> = BTreeMap::new();
    for &reg in &all_regs {
        let Some(defs) = def_blocks.get(&reg) else {
            continue;
        };
        let mut worklist: VecDeque<BlockId> = defs.iter().copied().collect();
        let mut queued: BTreeSet<BlockId> = defs.clone();
        let mut has_phi: BTreeSet<BlockId> = BTreeSet::new();

        while let Some(b) = worklist.pop_front() {
            let Some(frontier) = dom.dom_frontier.get(&b) else {
                continue;
            };
            for &df in frontier {
                if has_phi.contains(&df) {
                    continue;
                }
                let is_live = live_in.get(&df).is_some_and(|set| set.contains(&reg));
                if !is_live {
                    continue;
                }
                phi_regs.entry(df).or_default().insert(reg);
                has_phi.insert(df);
                if queued.insert(df) {
                    worklist.push_back(df);
                }
            }
        }
    }

    // 4. Dominator-tree DFS renaming.
    let mut renamer = Renamer {
        cfg,
        dom,
        module,
        offset_to_block,
        phi_regs,
        vars: Arena::new(),
        insts: Arena::new(),
        blocks: BTreeMap::new(),
        stacks: BTreeMap::new(),
        params: Vec::new(),
        diagnostics: &mut diagnostics,
    };

    renamer.seed_params(&param_specs);
    renamer.rename_block(cfg.entry);

    let Renamer {
        vars,
        insts,
        blocks,
        params,
        ..
    } = renamer;

    // 5. Build def-use indices from the finalized SSA IR.
    let mut uses: BTreeMap<SsaId, Vec<InstId>> = BTreeMap::new();
    let mut phi_uses: BTreeMap<SsaId, Vec<(BlockId, usize)>> = BTreeMap::new();
    for (&block_id, block) in &blocks {
        for (phi_idx, phi) in block.phis.iter().enumerate() {
            for &(_pred, val) in &phi.inputs {
                phi_uses.entry(val).or_default().push((block_id, phi_idx));
            }
        }
        for &inst_id in &block.insts {
            if let Some(inst) = insts.get(inst_id) {
                for opnd in inst.op.operands() {
                    uses.entry(opnd).or_default().push(inst_id);
                }
            }
        }
    }

    let mut ssa = SsaFunc {
        entry: cfg.entry,
        exit: cfg.exit,
        vars,
        insts,
        blocks,
        params,
        uses,
        phi_uses,
        diagnostics,
    };

    // 6. Union-find variable splitting: phi-connected SSA versions share a LocalId.
    assign_split_locals(&mut ssa);

    ssa
}

fn compute_param_specs(cfg: &Cfg, module: &DexModule, method: &MethodDef) -> Vec<(u16, bool)> {
    let mut specs = Vec::new();
    let mut cur_reg = cfg.registers_size.saturating_sub(cfg.ins_size);
    let is_static = method.access_flags.is_static();

    if !is_static && cur_reg < cfg.registers_size {
        specs.push((cur_reg, true));
        cur_reg = cur_reg.saturating_add(1);
    }

    if let Ok(mref) = module.method(method.method_idx)
        && let Ok(proto) = module.proto(mref.proto_idx)
    {
        for &param_type in &proto.parameters {
            if cur_reg >= cfg.registers_size {
                break;
            }
            specs.push((cur_reg, false));
            let is_wide = module
                .type_desc(param_type)
                .ok()
                .map(|s| s.to_string_lossy())
                .is_some_and(|d| d == "J" || d == "D");
            cur_reg = cur_reg.saturating_add(if is_wide { 2 } else { 1 });
        }
    }

    specs
}

fn compute_liveness(
    cfg: &Cfg,
    dom: &DomInfo,
    ue_var: &BTreeMap<BlockId, BTreeSet<u16>>,
    var_kill: &BTreeMap<BlockId, BTreeSet<u16>>,
) -> BTreeMap<BlockId, BTreeSet<u16>> {
    let mut live_in: BTreeMap<BlockId, BTreeSet<u16>> = BTreeMap::new();
    for (id, _) in cfg.blocks.iter() {
        live_in.insert(id, BTreeSet::new());
    }

    let order: Vec<BlockId> = if dom.rpo.is_empty() {
        cfg.blocks.ids().collect()
    } else {
        dom.rpo.iter().copied().rev().collect()
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            let mut live_out = BTreeSet::new();
            for (succ, _) in cfg.all_succs(b) {
                if let Some(succ_in) = live_in.get(&succ) {
                    live_out.extend(succ_in.iter().copied());
                }
            }

            let mut new_in = ue_var.get(&b).cloned().unwrap_or_default();
            if let Some(kill) = var_kill.get(&b) {
                for reg in live_out {
                    if !kill.contains(&reg) {
                        new_in.insert(reg);
                    }
                }
            } else {
                new_in.extend(live_out);
            }

            if live_in.get(&b) != Some(&new_in) {
                live_in.insert(b, new_in);
                changed = true;
            }
        }
    }

    live_in
}

struct Renamer<'a> {
    cfg: &'a Cfg,
    dom: &'a DomInfo,
    module: &'a DexModule,
    offset_to_block: BTreeMap<u32, BlockId>,
    phi_regs: BTreeMap<BlockId, BTreeSet<u16>>,
    vars: Arena<SsaId, SsaVarInfo>,
    insts: Arena<InstId, SsaInst>,
    blocks: BTreeMap<BlockId, SsaBlock>,
    stacks: BTreeMap<u16, Vec<SsaId>>,
    params: Vec<SsaId>,
    diagnostics: &'a mut DiagnosticSink,
}

impl<'a> Renamer<'a> {
    fn fresh_var(
        &mut self,
        orig_reg: u16,
        def_block: BlockId,
        def_inst: Option<InstId>,
        is_param: bool,
        is_this: bool,
    ) -> SsaId {
        let placeholder_local = LocalId::from_raw(0);
        let id = SsaId::from_raw(self.vars.len());
        self.vars.push(SsaVarInfo {
            id,
            orig_reg,
            local: placeholder_local,
            def_block,
            def_inst,
            is_param,
            is_this,
            name_hint: None,
        });
        id
    }

    fn seed_params(&mut self, param_specs: &[(u16, bool)]) {
        for &(reg, is_this) in param_specs {
            let id = self.fresh_var(reg, self.cfg.entry, None, true, is_this);
            self.stacks.entry(reg).or_default().push(id);
            self.params.push(id);
        }
    }

    fn read_reg(&mut self, reg: u16, block_id: BlockId, offset: u32) -> SsaId {
        if let Some(&id) = self.stacks.get(&reg).and_then(|s| s.last()) {
            return id;
        }
        self.diagnostics.warn(
            "ssa",
            Some(offset),
            format!("read of uninitialized register v{reg} in {block_id}"),
        );
        self.fresh_var(reg, block_id, None, false, false)
    }

    fn ensure_block(&mut self, block_id: BlockId) {
        if self.blocks.contains_key(&block_id) {
            return;
        }
        let mut phis = Vec::new();
        if let Some(regs) = self.phi_regs.get(&block_id).cloned() {
            for reg in regs {
                let dst = self.fresh_var(reg, block_id, None, false, false);
                phis.push(SsaPhi {
                    dst,
                    orig_reg: reg,
                    inputs: Vec::new(),
                });
            }
        }
        self.blocks.insert(
            block_id,
            SsaBlock {
                id: block_id,
                phis,
                insts: Vec::new(),
            },
        );
    }

    fn resolve_target(
        &mut self,
        target_offset: u32,
        fallback: BlockId,
        cur_offset: u32,
    ) -> BlockId {
        if let Some(&bid) = self.offset_to_block.get(&target_offset) {
            bid
        } else {
            self.diagnostics.warn(
                "ssa",
                Some(cur_offset),
                format!("unresolved branch target offset {target_offset:#x}"),
            );
            fallback
        }
    }

    fn rename_block(&mut self, block_id: BlockId) {
        self.ensure_block(block_id);
        let mut pushed_regs = Vec::new();

        // Push phi definitions for this block.
        if let Some(block) = self.blocks.get(&block_id) {
            for phi in &block.phis {
                self.stacks.entry(phi.orig_reg).or_default().push(phi.dst);
                pushed_regs.push(phi.orig_reg);
            }
        }

        // Rename instructions in order.
        let (tac_insts, fallthrough, switch_default) = {
            let Some(cfg_block) = self.cfg.blocks.get(block_id) else {
                for reg in pushed_regs.into_iter().rev() {
                    if let Some(stack) = self.stacks.get_mut(&reg) {
                        stack.pop();
                    }
                }
                return;
            };
            let ft = cfg_block
                .succs
                .iter()
                .find(|(_, kind)| matches!(kind, EdgeKind::FallThrough))
                .map(|&(id, _)| id);
            let sd = cfg_block
                .succs
                .iter()
                .find(|(_, kind)| matches!(kind, EdgeKind::SwitchDefault))
                .map(|&(id, _)| id);
            (cfg_block.insts.clone(), ft, sd)
        };

        let mut emitted = Vec::with_capacity(tac_insts.len());
        for tac in tac_insts {
            let off = tac.offset;
            let op = match tac.op {
                TacOp::Nop => SsaOp::Nop,
                TacOp::Move {
                    dst,
                    src,
                    is_object,
                    is_wide,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Move {
                        dst: d,
                        src: s,
                        is_object,
                        is_wide,
                    }
                }
                TacOp::MoveException { dst } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::MoveException { dst: d }
                }
                TacOp::CheckCast { reg, type_idx } => {
                    let s = self.read_reg(reg, block_id, off);
                    let d = self.fresh_var(reg, block_id, None, false, false);
                    self.stacks.entry(reg).or_default().push(d);
                    pushed_regs.push(reg);
                    SsaOp::CastRefine {
                        dst: d,
                        src: s,
                        type_idx,
                    }
                }
                TacOp::Const {
                    dst,
                    bits,
                    is_wide,
                    is_high16,
                } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Const {
                        dst: d,
                        bits,
                        is_wide,
                        is_high16,
                    }
                }
                TacOp::ConstString { dst, string_idx } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::ConstString { dst: d, string_idx }
                }
                TacOp::ConstClass { dst, type_idx } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::ConstClass { dst: d, type_idx }
                }
                TacOp::ConstMethodHandle { dst, handle_idx } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::ConstMethodHandle { dst: d, handle_idx }
                }
                TacOp::ConstMethodType { dst, proto_idx } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::ConstMethodType { dst: d, proto_idx }
                }
                TacOp::InstanceOf { dst, src, type_idx } => {
                    let s = self.read_reg(src, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::InstanceOf {
                        dst: d,
                        src: s,
                        type_idx,
                    }
                }
                TacOp::ArrayLength { dst, array } => {
                    let a = self.read_reg(array, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::ArrayLength { dst: d, array: a }
                }
                TacOp::NewInstance { dst, type_idx } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::NewInstance { dst: d, type_idx }
                }
                TacOp::NewArray {
                    dst,
                    size,
                    type_idx,
                } => {
                    let sz = self.read_reg(size, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::NewArray {
                        dst: d,
                        size: sz,
                        type_idx,
                    }
                }
                TacOp::FilledNewArray {
                    dst,
                    type_idx,
                    args,
                } => {
                    let renamed_args = args
                        .into_iter()
                        .map(|r| self.read_reg(r, block_id, off))
                        .collect();
                    let d = dst.map(|reg| {
                        let v = self.fresh_var(reg, block_id, None, false, false);
                        self.stacks.entry(reg).or_default().push(v);
                        pushed_regs.push(reg);
                        v
                    });
                    SsaOp::FilledNewArray {
                        dst: d,
                        type_idx,
                        args: renamed_args,
                    }
                }
                TacOp::FillArrayData {
                    array,
                    element_width,
                    data,
                } => {
                    let a = self.read_reg(array, block_id, off);
                    SsaOp::FillArrayData {
                        array: a,
                        element_width,
                        data,
                    }
                }
                TacOp::Aget {
                    dst,
                    array,
                    index,
                    elem_kind,
                } => {
                    let a = self.read_reg(array, block_id, off);
                    let idx = self.read_reg(index, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Aget {
                        dst: d,
                        array: a,
                        index: idx,
                        elem_kind,
                    }
                }
                TacOp::Aput {
                    src,
                    array,
                    index,
                    elem_kind,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    let a = self.read_reg(array, block_id, off);
                    let idx = self.read_reg(index, block_id, off);
                    SsaOp::Aput {
                        src: s,
                        array: a,
                        index: idx,
                        elem_kind,
                    }
                }
                TacOp::Iget {
                    dst,
                    object,
                    field_idx,
                    elem_kind,
                } => {
                    let o = self.read_reg(object, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Iget {
                        dst: d,
                        object: o,
                        field_idx,
                        elem_kind,
                    }
                }
                TacOp::Iput {
                    src,
                    object,
                    field_idx,
                    elem_kind,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    let o = self.read_reg(object, block_id, off);
                    SsaOp::Iput {
                        src: s,
                        object: o,
                        field_idx,
                        elem_kind,
                    }
                }
                TacOp::Sget {
                    dst,
                    field_idx,
                    elem_kind,
                } => {
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Sget {
                        dst: d,
                        field_idx,
                        elem_kind,
                    }
                }
                TacOp::Sput {
                    src,
                    field_idx,
                    elem_kind,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    SsaOp::Sput {
                        src: s,
                        field_idx,
                        elem_kind,
                    }
                }
                TacOp::Invoke {
                    kind,
                    method,
                    proto,
                    call_site,
                    args,
                    dst,
                    dst_is_wide,
                    dst_is_object,
                } => {
                    let logical_args =
                        filter_invoke_args(kind, method, proto, call_site, &args, self.module);
                    let renamed_args = logical_args
                        .into_iter()
                        .map(|r| self.read_reg(r, block_id, off))
                        .collect();
                    let d = dst.map(|reg| {
                        let v = self.fresh_var(reg, block_id, None, false, false);
                        self.stacks.entry(reg).or_default().push(v);
                        pushed_regs.push(reg);
                        v
                    });
                    SsaOp::Invoke {
                        kind,
                        method,
                        proto,
                        call_site,
                        args: renamed_args,
                        dst: d,
                        dst_is_wide,
                        dst_is_object,
                    }
                }
                TacOp::Unary { op, dst, src } => {
                    let s = self.read_reg(src, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Unary { op, dst: d, src: s }
                }
                TacOp::Binary { op, dst, lhs, rhs } => {
                    let l = self.read_reg(lhs, block_id, off);
                    let r = self.read_reg(rhs, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::Binary {
                        op,
                        dst: d,
                        lhs: l,
                        rhs: r,
                    }
                }
                TacOp::BinaryLit {
                    op,
                    dst,
                    lhs,
                    lit,
                    is_rsub,
                } => {
                    let l = self.read_reg(lhs, block_id, off);
                    let d = self.fresh_var(dst, block_id, None, false, false);
                    self.stacks.entry(dst).or_default().push(d);
                    pushed_regs.push(dst);
                    SsaOp::BinaryLit {
                        op,
                        dst: d,
                        lhs: l,
                        lit,
                        is_rsub,
                    }
                }
                TacOp::MonitorEnter { obj } => {
                    let o = self.read_reg(obj, block_id, off);
                    SsaOp::MonitorEnter { obj: o }
                }
                TacOp::MonitorExit { obj } => {
                    let o = self.read_reg(obj, block_id, off);
                    SsaOp::MonitorExit { obj: o }
                }
                TacOp::ReturnVoid => SsaOp::ReturnVoid,
                TacOp::Return {
                    src,
                    is_wide,
                    is_object,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    SsaOp::Return {
                        src: s,
                        is_wide,
                        is_object,
                    }
                }
                TacOp::Throw { exc } => {
                    let e = self.read_reg(exc, block_id, off);
                    SsaOp::Throw { exc: e }
                }
                TacOp::Goto { target_offset } => {
                    let target = self.resolve_target(target_offset, self.cfg.exit, off);
                    SsaOp::Goto { target }
                }
                TacOp::IfZero {
                    op,
                    src,
                    target_offset,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    let then_target = self.resolve_target(target_offset, self.cfg.exit, off);
                    let else_target = fallthrough.unwrap_or(then_target);
                    SsaOp::IfZero {
                        op,
                        src: s,
                        then_target,
                        else_target,
                    }
                }
                TacOp::IfCmp {
                    op,
                    lhs,
                    rhs,
                    target_offset,
                } => {
                    let l = self.read_reg(lhs, block_id, off);
                    let r = self.read_reg(rhs, block_id, off);
                    let then_target = self.resolve_target(target_offset, self.cfg.exit, off);
                    let else_target = fallthrough.unwrap_or(then_target);
                    SsaOp::IfCmp {
                        op,
                        lhs: l,
                        rhs: r,
                        then_target,
                        else_target,
                    }
                }
                TacOp::Switch {
                    src,
                    entries,
                    default_offset,
                } => {
                    let s = self.read_reg(src, block_id, off);
                    let mut resolved = Vec::with_capacity(entries.len());
                    for entry in entries {
                        let target = self.resolve_target(entry.target_offset, self.cfg.exit, off);
                        resolved.push((entry.key, target));
                    }
                    let fallback = switch_default.or(fallthrough).unwrap_or(self.cfg.exit);
                    let default_target = self.resolve_target(default_offset, fallback, off);
                    SsaOp::Switch {
                        src: s,
                        entries: resolved,
                        default_target,
                    }
                }
                TacOp::RawUnknown { opcode } => SsaOp::RawUnknown { opcode },
            };

            let inst_id = InstId::from_raw(self.insts.len());
            if let Some(dst) = op.dst()
                && let Some(var) = self.vars.get_mut(dst)
            {
                var.def_inst = Some(inst_id);
            }
            self.insts.push(SsaInst {
                id: inst_id,
                offset: off,
                line: tac.line,
                op,
            });
            emitted.push(inst_id);
        }

        if let Some(block) = self.blocks.get_mut(&block_id) {
            block.insts = emitted;
        }

        // Fill phi inputs in successor blocks (deduplicated per predecessor block).
        let succs: Vec<BlockId> = self.cfg.all_succs(block_id).map(|(id, _)| id).collect();
        let mut seen_succs = BTreeSet::new();
        for succ in succs {
            if !seen_succs.insert(succ) {
                continue;
            }
            self.ensure_block(succ);
            let phi_regs: Vec<u16> = self
                .blocks
                .get(&succ)
                .map(|b| b.phis.iter().map(|p| p.orig_reg).collect())
                .unwrap_or_default();
            let mut resolved_inputs = Vec::with_capacity(phi_regs.len());
            let succ_offset = self.cfg.blocks.get(succ).map_or(0, |b| b.start_offset);
            for reg in phi_regs {
                let val = self.read_reg(reg, block_id, succ_offset);
                resolved_inputs.push(val);
            }
            if let Some(succ_block) = self.blocks.get_mut(&succ) {
                for (phi, val) in succ_block.phis.iter_mut().zip(resolved_inputs) {
                    phi.inputs.push((block_id, val));
                }
            }
        }

        // Recurse into dominator-tree children.
        let children = self
            .dom
            .dom_children
            .get(&block_id)
            .cloned()
            .unwrap_or_default();
        for child in children {
            self.rename_block(child);
        }

        // Pop definitions pushed in this block.
        for reg in pushed_regs.into_iter().rev() {
            if let Some(stack) = self.stacks.get_mut(&reg) {
                stack.pop();
            }
        }
    }
}

fn filter_invoke_args(
    kind: InvokeKind,
    method: Option<MethodIdx>,
    proto_override: Option<ProtoIdx>,
    call_site: Option<CallSiteIdx>,
    raw_args: &[u16],
    module: &DexModule,
) -> Vec<u16> {
    let proto_idx = proto_override
        .or_else(|| method.and_then(|m| module.method(m).ok().map(|mr| mr.proto_idx)))
        .or_else(|| call_site.and_then(|c| module.call_site(c).ok().map(|cs| cs.method_proto_idx)));
    let Some(proto_idx) = proto_idx else {
        return raw_args.to_vec();
    };
    let Ok(proto) = module.proto(proto_idx) else {
        return raw_args.to_vec();
    };

    let has_receiver = !matches!(kind, InvokeKind::Static | InvokeKind::Custom);
    let mut out = Vec::with_capacity(proto.parameters.len() + usize::from(has_receiver));
    let mut idx = 0usize;
    if has_receiver {
        let Some(&recv) = raw_args.get(idx) else {
            return raw_args.to_vec();
        };
        out.push(recv);
        idx += 1;
    }

    for &param_ty in &proto.parameters {
        let Some(&reg) = raw_args.get(idx) else {
            return raw_args.to_vec();
        };
        out.push(reg);
        let is_wide = module
            .type_desc(param_ty)
            .ok()
            .map(|s| s.to_string_lossy())
            .is_some_and(|d| d == "J" || d == "D");
        idx += if is_wide { 2 } else { 1 };
    }

    if idx != raw_args.len() {
        return raw_args.to_vec();
    }
    out
}

fn tac_reads(op: &TacOp, module: &DexModule) -> Vec<u16> {
    match op {
        TacOp::Move { src, .. }
        | TacOp::CheckCast { reg: src, .. }
        | TacOp::InstanceOf { src, .. }
        | TacOp::Unary { src, .. }
        | TacOp::Return { src, .. }
        | TacOp::IfZero { src, .. }
        | TacOp::Switch { src, .. } => vec![*src],
        TacOp::ArrayLength { array, .. } | TacOp::FillArrayData { array, .. } => vec![*array],
        TacOp::NewArray { size, .. } => vec![*size],
        TacOp::FilledNewArray { args, .. } => args.clone(),
        TacOp::Invoke {
            kind,
            method,
            proto,
            call_site,
            args,
            ..
        } => filter_invoke_args(*kind, *method, *proto, *call_site, args, module),
        TacOp::Aget { array, index, .. } => vec![*array, *index],
        TacOp::Aput {
            src, array, index, ..
        } => vec![*src, *array, *index],
        TacOp::Iget { object, .. } => vec![*object],
        TacOp::Iput { src, object, .. } => vec![*src, *object],
        TacOp::Sput { src, .. } => vec![*src],
        TacOp::Binary { lhs, rhs, .. } | TacOp::IfCmp { lhs, rhs, .. } => vec![*lhs, *rhs],
        TacOp::BinaryLit { lhs, .. } => vec![*lhs],
        TacOp::MonitorEnter { obj } | TacOp::MonitorExit { obj } => vec![*obj],
        TacOp::Throw { exc } => vec![*exc],
        TacOp::Nop
        | TacOp::MoveException { .. }
        | TacOp::Const { .. }
        | TacOp::ConstString { .. }
        | TacOp::ConstClass { .. }
        | TacOp::ConstMethodHandle { .. }
        | TacOp::ConstMethodType { .. }
        | TacOp::NewInstance { .. }
        | TacOp::Sget { .. }
        | TacOp::ReturnVoid
        | TacOp::Goto { .. }
        | TacOp::RawUnknown { .. } => Vec::new(),
    }
}

fn tac_def(op: &TacOp) -> Option<u16> {
    match op {
        TacOp::Move { dst, .. }
        | TacOp::MoveException { dst }
        | TacOp::CheckCast { reg: dst, .. }
        | TacOp::Const { dst, .. }
        | TacOp::ConstString { dst, .. }
        | TacOp::ConstClass { dst, .. }
        | TacOp::ConstMethodHandle { dst, .. }
        | TacOp::ConstMethodType { dst, .. }
        | TacOp::InstanceOf { dst, .. }
        | TacOp::ArrayLength { dst, .. }
        | TacOp::NewInstance { dst, .. }
        | TacOp::NewArray { dst, .. }
        | TacOp::Aget { dst, .. }
        | TacOp::Iget { dst, .. }
        | TacOp::Sget { dst, .. }
        | TacOp::Unary { dst, .. }
        | TacOp::Binary { dst, .. }
        | TacOp::BinaryLit { dst, .. } => Some(*dst),
        TacOp::FilledNewArray { dst, .. } | TacOp::Invoke { dst, .. } => *dst,
        TacOp::Nop
        | TacOp::FillArrayData { .. }
        | TacOp::Aput { .. }
        | TacOp::Iput { .. }
        | TacOp::Sput { .. }
        | TacOp::MonitorEnter { .. }
        | TacOp::MonitorExit { .. }
        | TacOp::ReturnVoid
        | TacOp::Return { .. }
        | TacOp::Throw { .. }
        | TacOp::Goto { .. }
        | TacOp::IfZero { .. }
        | TacOp::IfCmp { .. }
        | TacOp::Switch { .. }
        | TacOp::RawUnknown { .. } => None,
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

fn assign_split_locals(ssa: &mut SsaFunc) {
    let mut uf = UnionFind::new(ssa.vars.len());
    for block in ssa.blocks.values() {
        for phi in &block.phis {
            for &(_pred, input) in &phi.inputs {
                uf.union(phi.dst.raw(), input.raw());
            }
        }
    }

    let mut root_to_local: BTreeMap<usize, LocalId> = BTreeMap::new();
    let mut next_local = 0usize;
    for idx in 0..ssa.vars.len() {
        let root = uf.find(idx);
        let local = *root_to_local.entry(root).or_insert_with(|| {
            let id = LocalId::from_raw(next_local);
            next_local += 1;
            id
        });
        if let Some(var) = ssa.vars.get_mut(SsaId::from_raw(idx)) {
            var.local = local;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::{BasicBlock, EdgeKind};
    use crate::dom::PostDom;
    use dexutils_dex::model::{DexProvenance, MethodRef, ProtoDef};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{AccessFlags, MethodIdx, ProtoIdx, StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;

    fn minimal_module(param_descs: &[&str], ret_desc: &str) -> (DexModule, TypeIdx, MethodDef) {
        let mut strings = vec![
            Mutf8String::from_str_lossy("LTest;"),
            Mutf8String::from_str_lossy("foo"),
            Mutf8String::from_str_lossy("V"),
            Mutf8String::from_str_lossy(ret_desc),
        ];
        let mut types = vec![StringIdx(0), StringIdx(3)];
        let mut params = Vec::new();
        for &d in param_descs {
            let s_idx = StringIdx(strings.len() as u32);
            strings.push(Mutf8String::from_str_lossy(d));
            let t_idx = TypeIdx(types.len() as u32);
            types.push(s_idx);
            params.push(t_idx);
        }
        let module = DexModule {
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
            protos: vec![ProtoDef {
                shorty_idx: StringIdx(2),
                return_type_idx: TypeIdx(1),
                parameters: params,
            }],
            fields: Vec::new(),
            methods: vec![MethodRef {
                class_idx: TypeIdx(0),
                proto_idx: ProtoIdx(0),
                name_idx: StringIdx(1),
            }],
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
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
        (module, TypeIdx(0), method)
    }

    fn make_diamond_cfg(
        entry_insts: Vec<crate::lift::TacInst>,
        then_insts: Vec<crate::lift::TacInst>,
        else_insts: Vec<crate::lift::TacInst>,
        merge_insts: Vec<crate::lift::TacInst>,
        registers_size: u16,
        ins_size: u16,
    ) -> (Cfg, DomInfo) {
        let mut blocks = Arena::new();
        let b0 = blocks.push(BasicBlock {
            id: BlockId::from_raw(0),
            start_offset: 0,
            end_offset: 2,
            insts: entry_insts,
            preds: Vec::new(),
            succs: vec![
                (BlockId::from_raw(1), EdgeKind::Branch),
                (BlockId::from_raw(2), EdgeKind::FallThrough),
            ],
            exc_region: None,
        });
        let b1 = blocks.push(BasicBlock {
            id: BlockId::from_raw(1),
            start_offset: 2,
            end_offset: 4,
            insts: then_insts,
            preds: vec![(b0, EdgeKind::Branch)],
            succs: vec![(BlockId::from_raw(3), EdgeKind::Branch)],
            exc_region: None,
        });
        let b2 = blocks.push(BasicBlock {
            id: BlockId::from_raw(2),
            start_offset: 4,
            end_offset: 6,
            insts: else_insts,
            preds: vec![(b0, EdgeKind::FallThrough)],
            succs: vec![(BlockId::from_raw(3), EdgeKind::FallThrough)],
            exc_region: None,
        });
        let b3 = blocks.push(BasicBlock {
            id: BlockId::from_raw(3),
            start_offset: 6,
            end_offset: 8,
            insts: merge_insts,
            preds: vec![(b1, EdgeKind::Branch), (b2, EdgeKind::FallThrough)],
            succs: Vec::new(),
            exc_region: None,
        });

        let cfg = Cfg {
            entry: b0,
            exit: b3,
            blocks,
            exc_regions: Arena::new(),
            registers_size,
            ins_size,
            diagnostics: DiagnosticSink::new(),
        };

        let mut idom = BTreeMap::new();
        idom.insert(b1, b0);
        idom.insert(b2, b0);
        idom.insert(b3, b0);
        let mut dom_children = BTreeMap::new();
        dom_children.insert(b0, vec![b1, b2, b3]);
        let mut dom_frontier = BTreeMap::new();
        dom_frontier.insert(b1, [b3].into_iter().collect());
        dom_frontier.insert(b2, [b3].into_iter().collect());
        let mut ipdom = BTreeMap::new();
        ipdom.insert(b0, PostDom::Exit);
        let dom = DomInfo {
            rpo: vec![b0, b1, b2, b3],
            idom,
            dom_children,
            dom_frontier,
            ipdom,
            loops: Vec::new(),
        };
        (cfg, dom)
    }

    #[test]
    fn pruned_ssa_places_phi_only_for_live_regs() {
        use crate::lift::TacInst;
        let (module, cls, method) = minimal_module(&["Z"], "I");
        let (cfg, dom) = make_diamond_cfg(
            vec![TacInst {
                offset: 0,
                line: None,
                op: TacOp::IfZero {
                    op: CondOp::Eq,
                    src: 2,
                    target_offset: 2,
                },
            }],
            vec![
                TacInst {
                    offset: 2,
                    line: None,
                    op: TacOp::Const {
                        dst: 0,
                        bits: 1,
                        is_wide: false,
                        is_high16: false,
                    },
                },
                TacInst {
                    offset: 3,
                    line: None,
                    op: TacOp::Const {
                        dst: 1,
                        bits: 10,
                        is_wide: false,
                        is_high16: false,
                    },
                },
            ],
            vec![
                TacInst {
                    offset: 4,
                    line: None,
                    op: TacOp::Const {
                        dst: 0,
                        bits: 2,
                        is_wide: false,
                        is_high16: false,
                    },
                },
                TacInst {
                    offset: 5,
                    line: None,
                    op: TacOp::Const {
                        dst: 1,
                        bits: 20,
                        is_wide: false,
                        is_high16: false,
                    },
                },
            ],
            vec![TacInst {
                offset: 6,
                line: None,
                op: TacOp::Return {
                    src: 0,
                    is_wide: false,
                    is_object: false,
                },
            }],
            3,
            1,
        );
        let ssa = build_ssa(&cfg, &dom, &module, cls, &method);
        let merge = &ssa.blocks[&BlockId::from_raw(3)];
        assert_eq!(
            merge.phis.len(),
            1,
            "only live register v0 should get a phi"
        );
        assert_eq!(merge.phis[0].orig_reg, 0);
        assert_eq!(merge.phis[0].inputs.len(), 2);

        // Phi dst and both inputs share one LocalId.
        let dst_local = ssa.vars[merge.phis[0].dst].local;
        for &(_pred, input) in &merge.phis[0].inputs {
            assert_eq!(ssa.vars[input].local, dst_local);
        }
    }

    #[test]
    fn disjoint_register_reuse_and_cast_refine_split_locals() {
        use crate::lift::TacInst;
        let (module, cls, method) = minimal_module(&[], "V");
        let mut blocks = Arena::new();
        let b0 = blocks.push(BasicBlock {
            id: BlockId::from_raw(0),
            start_offset: 0,
            end_offset: 5,
            insts: vec![
                TacInst {
                    offset: 0,
                    line: None,
                    op: TacOp::Const {
                        dst: 0,
                        bits: 42,
                        is_wide: false,
                        is_high16: false,
                    },
                },
                TacInst {
                    offset: 1,
                    line: None,
                    op: TacOp::NewInstance {
                        dst: 0,
                        type_idx: TypeIdx(0),
                    },
                },
                TacInst {
                    offset: 2,
                    line: None,
                    op: TacOp::CheckCast {
                        reg: 0,
                        type_idx: TypeIdx(0),
                    },
                },
                TacInst {
                    offset: 3,
                    line: None,
                    op: TacOp::ReturnVoid,
                },
            ],
            preds: Vec::new(),
            succs: Vec::new(),
            exc_region: None,
        });
        let cfg = Cfg {
            entry: b0,
            exit: b0,
            blocks,
            exc_regions: Arena::new(),
            registers_size: 1,
            ins_size: 0,
            diagnostics: DiagnosticSink::new(),
        };
        let dom = DomInfo {
            rpo: vec![b0],
            idom: BTreeMap::new(),
            dom_children: BTreeMap::new(),
            dom_frontier: BTreeMap::new(),
            ipdom: BTreeMap::new(),
            loops: Vec::new(),
        };
        let ssa = build_ssa(&cfg, &dom, &module, cls, &method);
        let blk = &ssa.blocks[&b0];
        let v_const = ssa.insts[blk.insts[0]].op.dst();
        let v_new = ssa.insts[blk.insts[1]].op.dst();
        let v_cast = ssa.insts[blk.insts[2]].op.dst();
        assert!(matches!(
            ssa.insts[blk.insts[2]].op,
            SsaOp::CastRefine { .. }
        ));
        let (Some(v0), Some(v1), Some(v2)) = (v_const, v_new, v_cast) else {
            panic!("expected dsts for const, new-instance, and check-cast");
        };
        assert_ne!(ssa.vars[v0].local, ssa.vars[v1].local);
        assert_ne!(ssa.vars[v1].local, ssa.vars[v2].local);
    }

    #[test]
    fn uninitialized_read_warns_without_panicking() {
        use crate::lift::TacInst;
        let (module, cls, method) = minimal_module(&[], "I");
        let mut blocks = Arena::new();
        let b0 = blocks.push(BasicBlock {
            id: BlockId::from_raw(0),
            start_offset: 0,
            end_offset: 1,
            insts: vec![TacInst {
                offset: 0,
                line: None,
                op: TacOp::Return {
                    src: 0,
                    is_wide: false,
                    is_object: false,
                },
            }],
            preds: Vec::new(),
            succs: Vec::new(),
            exc_region: None,
        });
        let cfg = Cfg {
            entry: b0,
            exit: b0,
            blocks,
            exc_regions: Arena::new(),
            registers_size: 1,
            ins_size: 0,
            diagnostics: DiagnosticSink::new(),
        };
        let dom = DomInfo {
            rpo: vec![b0],
            idom: BTreeMap::new(),
            dom_children: BTreeMap::new(),
            dom_frontier: BTreeMap::new(),
            ipdom: BTreeMap::new(),
            loops: Vec::new(),
        };
        let ssa = build_ssa(&cfg, &dom, &module, cls, &method);
        assert!(!ssa.diagnostics.is_empty());
        assert!(!ssa.diagnostics.has_errors());
    }
}
