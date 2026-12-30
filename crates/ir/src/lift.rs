//! Lifting decoded Dalvik instructions into register-based Three-Address Code (TAC).

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::debug_info::DebugEvent;
use dexutils_dex::instruction::{DecodedInstruction, InstructionKind, RefOperand, Regs};
use dexutils_dex::model::MethodBody;
use dexutils_dex::types::{
    CallSiteIdx, FieldIdx, MethodHandleIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx,
};

use crate::diagnostics::DiagnosticSink;

/// Result type returned by TAC lifting.
pub type TacResult<T> = Result<T, dexutils_dex::DexError>;

/// Resolved branch entry in a [`TacOp::Switch`] instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TacSwitchEntry {
    /// Integer case key.
    pub key: i32,
    /// Absolute target address in 16-bit code units.
    pub target_offset: u32,
}

/// Unary arithmetic, bitwise, or primitive conversion operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnaryOp {
    /// `neg-int`
    NegInt,
    /// `not-int`
    NotInt,
    /// `neg-long`
    NegLong,
    /// `not-long`
    NotLong,
    /// `neg-float`
    NegFloat,
    /// `neg-double`
    NegDouble,
    /// `int-to-long`
    IntToLong,
    /// `int-to-float`
    IntToFloat,
    /// `int-to-double`
    IntToDouble,
    /// `long-to-int`
    LongToInt,
    /// `long-to-float`
    LongToFloat,
    /// `long-to-double`
    LongToDouble,
    /// `float-to-int`
    FloatToInt,
    /// `float-to-long`
    FloatToLong,
    /// `float-to-double`
    FloatToDouble,
    /// `double-to-int`
    DoubleToInt,
    /// `double-to-long`
    DoubleToLong,
    /// `double-to-float`
    DoubleToFloat,
    /// `int-to-byte`
    IntToByte,
    /// `int-to-char`
    IntToChar,
    /// `int-to-short`
    IntToShort,
}

/// Binary arithmetic, bitwise, shift, or comparison operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryOp {
    /// `add-int`
    AddInt,
    /// `sub-int`
    SubInt,
    /// `mul-int`
    MulInt,
    /// `div-int`
    DivInt,
    /// `rem-int`
    RemInt,
    /// `and-int`
    AndInt,
    /// `or-int`
    OrInt,
    /// `xor-int`
    XorInt,
    /// `shl-int`
    ShlInt,
    /// `shr-int`
    ShrInt,
    /// `ushr-int`
    UshrInt,
    /// `add-long`
    AddLong,
    /// `sub-long`
    SubLong,
    /// `mul-long`
    MulLong,
    /// `div-long`
    DivLong,
    /// `rem-long`
    RemLong,
    /// `and-long`
    AndLong,
    /// `or-long`
    OrLong,
    /// `xor-long`
    XorLong,
    /// `shl-long`
    ShlLong,
    /// `shr-long`
    ShrLong,
    /// `ushr-long`
    UshrLong,
    /// `add-float`
    AddFloat,
    /// `sub-float`
    SubFloat,
    /// `mul-float`
    MulFloat,
    /// `div-float`
    DivFloat,
    /// `rem-float`
    RemFloat,
    /// `add-double`
    AddDouble,
    /// `sub-double`
    SubDouble,
    /// `mul-double`
    MulDouble,
    /// `div-double`
    DivDouble,
    /// `rem-double`
    RemDouble,
    /// `cmpl-float`
    CmplFloat,
    /// `cmpg-float`
    CmpgFloat,
    /// `cmpl-double`
    CmplDouble,
    /// `cmpg-double`
    CmpgDouble,
    /// `cmp-long`
    CmpLong,
}

/// Conditional branch comparison predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondOp {
    /// Equal (`==`).
    Eq,
    /// Not equal (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Greater than (`>`).
    Gt,
    /// Less than or equal (`<=`).
    Le,
}

/// Method invocation dispatch kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvokeKind {
    /// `invoke-virtual` / `invoke-virtual/range`
    Virtual,
    /// `invoke-super` / `invoke-super/range`
    Super,
    /// `invoke-direct` / `invoke-direct/range`
    Direct,
    /// `invoke-static` / `invoke-static/range`
    Static,
    /// `invoke-interface` / `invoke-interface/range`
    Interface,
    /// `invoke-polymorphic` / `invoke-polymorphic/range`
    Polymorphic,
    /// `invoke-custom` / `invoke-custom/range`
    Custom,
}

/// Element or field storage kind for memory load/store operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemKind {
    /// 32-bit primitive (`int`/`float`).
    Word,
    /// 64-bit primitive pair (`long`/`double`).
    Wide,
    /// Object reference.
    Object,
    /// Boolean (`Z`).
    Boolean,
    /// Signed 8-bit integer (`B`).
    Byte,
    /// Unsigned 16-bit UTF-16 code unit (`C`).
    Char,
    /// Signed 16-bit integer (`S`).
    Short,
}

/// Single register-based Three-Address Code operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TacOp {
    /// No-op.
    Nop,
    /// Register-to-register copy.
    Move {
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
        /// Whether this copy moves an object reference.
        is_object: bool,
        /// Whether this copy moves a 64-bit wide register pair.
        is_wide: bool,
    },
    /// Moves the active exception object into `dst`.
    MoveException {
        /// Destination register.
        dst: u16,
    },
    /// Loads a 32-bit or 64-bit integer constant bit pattern.
    Const {
        /// Destination register.
        dst: u16,
        /// Sign-extended or pre-shifted constant bit pattern.
        bits: i64,
        /// Whether this writes a 64-bit wide register pair.
        is_wide: bool,
        /// Whether this came from `const/high16` or `const-wide/high16`.
        is_high16: bool,
    },
    /// Loads a string literal reference.
    ConstString {
        /// Destination register.
        dst: u16,
        /// String pool index.
        string_idx: StringIdx,
    },
    /// Loads a class literal reference.
    ConstClass {
        /// Destination register.
        dst: u16,
        /// Type pool index.
        type_idx: TypeIdx,
    },
    /// Loads a `MethodHandle` constant (`v039+`).
    ConstMethodHandle {
        /// Destination register.
        dst: u16,
        /// Method handle pool index.
        handle_idx: MethodHandleIdx,
    },
    /// Loads a `MethodType` constant (`v039+`).
    ConstMethodType {
        /// Destination register.
        dst: u16,
        /// Prototype pool index.
        proto_idx: ProtoIdx,
    },
    /// Runtime type check / cast.
    CheckCast {
        /// Register holding the reference to check.
        reg: u16,
        /// Target type index.
        type_idx: TypeIdx,
    },
    /// Runtime `instanceof` test.
    InstanceOf {
        /// Destination register receiving `0` or `1`.
        dst: u16,
        /// Source reference register.
        src: u16,
        /// Target type index.
        type_idx: TypeIdx,
    },
    /// Loads the length of an array reference.
    ArrayLength {
        /// Destination register.
        dst: u16,
        /// Array reference register.
        array: u16,
    },
    /// Allocates a new uninitialized object instance.
    NewInstance {
        /// Destination register.
        dst: u16,
        /// Class type index.
        type_idx: TypeIdx,
    },
    /// Allocates a new array of the given length.
    NewArray {
        /// Destination register.
        dst: u16,
        /// Length register.
        size: u16,
        /// Array type index.
        type_idx: TypeIdx,
    },
    /// Allocates and initializes an array from element registers, fused with a
    /// following `move-result-object` when safe.
    FilledNewArray {
        /// Optional destination register from a fused `move-result-object`.
        dst: Option<u16>,
        /// Array type index.
        type_idx: TypeIdx,
        /// Element registers in array index order.
        args: Vec<u16>,
    },
    /// Populates an existing array from a resolved `fill-array-data-payload`.
    FillArrayData {
        /// Target array register.
        array: u16,
        /// Element byte width from the payload header.
        element_width: u16,
        /// Raw little/module-endian element bytes.
        data: Vec<u8>,
    },
    /// Array element load.
    Aget {
        /// Destination register.
        dst: u16,
        /// Array reference register.
        array: u16,
        /// Index register.
        index: u16,
        /// Storage kind.
        elem_kind: MemKind,
    },
    /// Array element store.
    Aput {
        /// Source value register.
        src: u16,
        /// Array reference register.
        array: u16,
        /// Index register.
        index: u16,
        /// Storage kind.
        elem_kind: MemKind,
    },
    /// Instance field load.
    Iget {
        /// Destination register.
        dst: u16,
        /// Receiver object register.
        object: u16,
        /// Field pool index.
        field_idx: FieldIdx,
        /// Storage kind.
        elem_kind: MemKind,
    },
    /// Instance field store.
    Iput {
        /// Source value register.
        src: u16,
        /// Receiver object register.
        object: u16,
        /// Field pool index.
        field_idx: FieldIdx,
        /// Storage kind.
        elem_kind: MemKind,
    },
    /// Static field load.
    Sget {
        /// Destination register.
        dst: u16,
        /// Field pool index.
        field_idx: FieldIdx,
        /// Storage kind.
        elem_kind: MemKind,
    },
    /// Static field store.
    Sput {
        /// Source value register.
        src: u16,
        /// Field pool index.
        field_idx: FieldIdx,
        /// Storage kind.
        elem_kind: MemKind,
    },
    /// Method invocation, fused with a following `move-result*` when safe.
    Invoke {
        /// Dispatch kind.
        kind: InvokeKind,
        /// Target method index (absent for `invoke-custom`).
        method: Option<MethodIdx>,
        /// Call-site prototype index (present for `invoke-polymorphic`).
        proto: Option<ProtoIdx>,
        /// Call-site index (present for `invoke-custom`).
        call_site: Option<CallSiteIdx>,
        /// Argument registers (wide values occupy consecutive slots).
        args: Vec<u16>,
        /// Optional result register from a fused `move-result*`.
        dst: Option<u16>,
        /// Whether the fused result is a 64-bit wide register pair.
        dst_is_wide: bool,
        /// Whether the fused result is an object reference.
        dst_is_object: bool,
    },
    /// Unary operation.
    Unary {
        /// Operation kind.
        op: UnaryOp,
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
    },
    /// Binary register-register operation.
    Binary {
        /// Operation kind.
        op: BinaryOp,
        /// Destination register.
        dst: u16,
        /// Left-hand operand register.
        lhs: u16,
        /// Right-hand operand register.
        rhs: u16,
    },
    /// Binary register-literal operation.
    BinaryLit {
        /// Operation kind.
        op: BinaryOp,
        /// Destination register.
        dst: u16,
        /// Register operand.
        lhs: u16,
        /// Sign-extended immediate literal.
        lit: i32,
        /// When `true` (`rsub-int*`), computes `lit - lhs` instead of `lhs op lit`.
        is_rsub: bool,
    },
    /// Acquires the monitor associated with `obj`.
    MonitorEnter {
        /// Object reference register.
        obj: u16,
    },
    /// Releases the monitor associated with `obj`.
    MonitorExit {
        /// Object reference register.
        obj: u16,
    },
    /// Returns from a `void` method.
    ReturnVoid,
    /// Returns a value from a non-`void` method.
    Return {
        /// Source value register.
        src: u16,
        /// Whether the returned value is a 64-bit wide pair.
        is_wide: bool,
        /// Whether the returned value is an object reference.
        is_object: bool,
    },
    /// Throws an exception object.
    Throw {
        /// Exception reference register.
        exc: u16,
    },
    /// Unconditional jump.
    Goto {
        /// Absolute target address in 16-bit code units.
        target_offset: u32,
    },
    /// Conditional branch comparing a register against zero.
    IfZero {
        /// Comparison predicate.
        op: CondOp,
        /// Tested register.
        src: u16,
        /// Absolute target address in 16-bit code units.
        target_offset: u32,
    },
    /// Conditional branch comparing two registers.
    IfCmp {
        /// Comparison predicate.
        op: CondOp,
        /// Left-hand register.
        lhs: u16,
        /// Right-hand register.
        rhs: u16,
        /// Absolute target address in 16-bit code units.
        target_offset: u32,
    },
    /// Multi-way branch with resolved switch targets.
    Switch {
        /// Selector register.
        src: u16,
        /// Sorted/declared `(key, target_offset)` entries.
        entries: Vec<TacSwitchEntry>,
        /// Fallthrough default target offset in 16-bit code units.
        default_offset: u32,
    },
    /// Unrecognized, unused, or standalone malformed opcode byte preserved losslessly.
    RawUnknown {
        /// Raw Dalvik opcode byte.
        opcode: u8,
    },
}

/// Positioned TAC instruction carrying its original bytecode offset and line number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TacInst {
    /// Start offset in 16-bit code units.
    pub offset: u32,
    /// Active source line number from debug info, if available.
    pub line: Option<u32>,
    /// Lifted operation.
    pub op: TacOp,
}

/// Normalized try/catch descriptor in code-unit offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TacTry {
    /// Inclusive start address in 16-bit code units.
    pub start_offset: u32,
    /// Exclusive end address in 16-bit code units.
    pub end_offset: u32,
    /// Handlers in declaration order; `None` represents catch-all.
    pub handlers: Vec<(Option<TypeIdx>, u32)>,
}

/// Lifted TAC representation of a single method body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TacFunc {
    /// Total register count declared by the method body.
    pub registers_size: u16,
    /// Incoming parameter register count.
    pub ins_size: u16,
    /// Lifted instructions in program order (payload pseudo-instructions removed).
    pub insts: Vec<TacInst>,
    /// Try/catch ranges converted to half-open `[start_offset, end_offset)` intervals.
    pub tries: Vec<TacTry>,
    /// Non-fatal lifting diagnostics.
    pub diagnostics: DiagnosticSink,
}

/// Returns `true` if `op` may abruptly raise an exception at runtime.
#[must_use]
pub fn tac_op_may_throw(op: &TacOp) -> bool {
    match op {
        TacOp::ConstClass { .. }
        | TacOp::ConstMethodHandle { .. }
        | TacOp::ConstMethodType { .. }
        | TacOp::CheckCast { .. }
        | TacOp::InstanceOf { .. }
        | TacOp::ArrayLength { .. }
        | TacOp::NewInstance { .. }
        | TacOp::NewArray { .. }
        | TacOp::FilledNewArray { .. }
        | TacOp::FillArrayData { .. }
        | TacOp::Aget { .. }
        | TacOp::Aput { .. }
        | TacOp::Iget { .. }
        | TacOp::Iput { .. }
        | TacOp::Sget { .. }
        | TacOp::Sput { .. }
        | TacOp::Invoke { .. }
        | TacOp::MonitorEnter { .. }
        | TacOp::MonitorExit { .. }
        | TacOp::Throw { .. }
        | TacOp::RawUnknown { .. } => true,
        TacOp::Binary { op, .. } | TacOp::BinaryLit { op, .. } => matches!(
            op,
            BinaryOp::DivInt | BinaryOp::RemInt | BinaryOp::DivLong | BinaryOp::RemLong
        ),
        TacOp::Nop
        | TacOp::Move { .. }
        | TacOp::MoveException { .. }
        | TacOp::Const { .. }
        | TacOp::ConstString { .. }
        | TacOp::Unary { .. }
        | TacOp::ReturnVoid
        | TacOp::Return { .. }
        | TacOp::Goto { .. }
        | TacOp::IfZero { .. }
        | TacOp::IfCmp { .. }
        | TacOp::Switch { .. } => false,
    }
}

/// Lifts a decoded [`MethodBody`] into register-based Three-Address Code.
pub fn lift_method_body(body: &MethodBody) -> TacResult<TacFunc> {
    let mut diagnostics = DiagnosticSink::new();

    // Index payload pseudo-instructions by their code-unit address.
    let mut payloads: BTreeMap<u32, &InstructionKind> = BTreeMap::new();
    for insn in &body.instructions {
        if matches!(
            insn.kind,
            InstructionKind::PackedSwitchPayload { .. }
                | InstructionKind::SparseSwitchPayload { .. }
                | InstructionKind::FillArrayDataPayload { .. }
        ) {
            payloads.insert(insn.address, &insn.kind);
        }
    }

    // Collect line number mappings from debug events.
    let mut line_map: BTreeMap<u32, u32> = BTreeMap::new();
    for event in &body.debug_events {
        if let DebugEvent::LineNumber { addr, line } = *event {
            line_map.insert(addr, line);
        }
    }

    // Convert try blocks and collect all exception handler target addresses.
    let mut tries = Vec::with_capacity(body.try_blocks.len());
    let mut protected_targets: BTreeSet<u32> = BTreeSet::new();
    for tb in &body.try_blocks {
        let end_offset = match tb.start_addr.checked_add(u32::from(tb.insn_count)) {
            Some(end) => end,
            None => {
                diagnostics.warn(
                    "lift",
                    Some(tb.start_addr),
                    format!(
                        "try block end overflow (start={:#x}, count={})",
                        tb.start_addr, tb.insn_count
                    ),
                );
                tb.start_addr.saturating_add(u32::from(tb.insn_count))
            }
        };
        let mut handlers =
            Vec::with_capacity(tb.handlers.len() + usize::from(tb.catch_all_addr.is_some()));
        for h in &tb.handlers {
            handlers.push((Some(h.type_idx), h.addr));
            protected_targets.insert(h.addr);
        }
        if let Some(addr) = tb.catch_all_addr {
            handlers.push((None, addr));
            protected_targets.insert(addr);
        }
        tries.push(TacTry {
            start_offset: tb.start_addr,
            end_offset,
            handlers,
        });
    }

    // Collect all branch and switch target offsets so we never fuse a targeted move-result*.
    for insn in &body.instructions {
        if let InstructionKind::Op {
            opcode,
            branch_offset: Some(rel),
            ..
        } = insn.kind
        {
            match opcode {
                0x28..=0x2a | 0x32..=0x3d => {
                    if let Some(target) = resolve_rel_offset(insn.address, rel) {
                        protected_targets.insert(target);
                    }
                }
                0x2b => {
                    let default_off = insn.address.saturating_add(insn.code_units);
                    protected_targets.insert(default_off);
                    if let Some(payload_addr) = resolve_rel_offset(insn.address, rel)
                        && let Some(InstructionKind::PackedSwitchPayload { targets, .. }) =
                            payloads.get(&payload_addr).copied()
                    {
                        for &t in targets {
                            if let Some(target) = resolve_rel_offset(insn.address, t) {
                                protected_targets.insert(target);
                            }
                        }
                    }
                }
                0x2c => {
                    let default_off = insn.address.saturating_add(insn.code_units);
                    protected_targets.insert(default_off);
                    if let Some(payload_addr) = resolve_rel_offset(insn.address, rel)
                        && let Some(InstructionKind::SparseSwitchPayload { entries }) =
                            payloads.get(&payload_addr).copied()
                    {
                        for &(_, t) in entries {
                            if let Some(target) = resolve_rel_offset(insn.address, t) {
                                protected_targets.insert(target);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut insts = Vec::with_capacity(body.instructions.len());
    let mut i = 0usize;
    while i < body.instructions.len() {
        let insn = &body.instructions[i];
        let line = line_map.range(..=insn.address).next_back().map(|(_, &l)| l);

        match &insn.kind {
            InstructionKind::PackedSwitchPayload { .. }
            | InstructionKind::SparseSwitchPayload { .. }
            | InstructionKind::FillArrayDataPayload { .. } => {
                i += 1;
                continue;
            }
            InstructionKind::Unknown { raw_unit } => {
                let opcode = (raw_unit & 0xff) as u8;
                diagnostics.warn(
                    "lift",
                    Some(insn.address),
                    format!("unknown or unused opcode {opcode:#04x} (raw unit {raw_unit:#06x})"),
                );
                insts.push(TacInst {
                    offset: insn.address,
                    line,
                    op: TacOp::RawUnknown { opcode },
                });
                i += 1;
                continue;
            }
            InstructionKind::Op {
                opcode,
                regs,
                literal,
                branch_offset,
                reference,
                reference2,
            } => {
                let op = *opcode;
                let mut consumed_next = false;

                let tac_op = match op {
                    0x00 => TacOp::Nop,
                    0x01..=0x03 => {
                        let (dst, src) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Move {
                            dst,
                            src,
                            is_object: false,
                            is_wide: false,
                        }
                    }
                    0x04..=0x06 => {
                        let (dst, src) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Move {
                            dst,
                            src,
                            is_object: false,
                            is_wide: true,
                        }
                    }
                    0x07..=0x09 => {
                        let (dst, src) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Move {
                            dst,
                            src,
                            is_object: true,
                            is_wide: false,
                        }
                    }
                    0x0a..=0x0c => {
                        diagnostics.warn(
                            "lift",
                            Some(insn.address),
                            format!("unfused move-result opcode {op:#04x}"),
                        );
                        TacOp::RawUnknown { opcode: op }
                    }
                    0x0d => TacOp::MoveException {
                        dst: reg_one(*regs, insn.address, op, &mut diagnostics),
                    },
                    0x0e => TacOp::ReturnVoid,
                    0x0f => TacOp::Return {
                        src: reg_one(*regs, insn.address, op, &mut diagnostics),
                        is_wide: false,
                        is_object: false,
                    },
                    0x10 => TacOp::Return {
                        src: reg_one(*regs, insn.address, op, &mut diagnostics),
                        is_wide: true,
                        is_object: false,
                    },
                    0x11 => TacOp::Return {
                        src: reg_one(*regs, insn.address, op, &mut diagnostics),
                        is_wide: false,
                        is_object: true,
                    },
                    0x12..=0x14 => TacOp::Const {
                        dst: reg_one(*regs, insn.address, op, &mut diagnostics),
                        bits: literal.unwrap_or(0),
                        is_wide: false,
                        is_high16: false,
                    },
                    0x15 => TacOp::Const {
                        dst: reg_one(*regs, insn.address, op, &mut diagnostics),
                        bits: literal.unwrap_or(0),
                        is_wide: false,
                        is_high16: true,
                    },
                    0x16..=0x18 => TacOp::Const {
                        dst: reg_one(*regs, insn.address, op, &mut diagnostics),
                        bits: literal.unwrap_or(0),
                        is_wide: true,
                        is_high16: false,
                    },
                    0x19 => TacOp::Const {
                        dst: reg_one(*regs, insn.address, op, &mut diagnostics),
                        bits: literal.unwrap_or(0),
                        is_wide: true,
                        is_high16: true,
                    },
                    0x1a | 0x1b => {
                        let dst = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::String(string_idx)) => TacOp::ConstString {
                                dst,
                                string_idx: *string_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing string reference operand",
                            ),
                        }
                    }
                    0x1c => {
                        let dst = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Type(type_idx)) => TacOp::ConstClass {
                                dst,
                                type_idx: *type_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing type reference operand",
                            ),
                        }
                    }
                    0x1d => TacOp::MonitorEnter {
                        obj: reg_one(*regs, insn.address, op, &mut diagnostics),
                    },
                    0x1e => TacOp::MonitorExit {
                        obj: reg_one(*regs, insn.address, op, &mut diagnostics),
                    },
                    0x1f => {
                        let reg = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Type(type_idx)) => TacOp::CheckCast {
                                reg,
                                type_idx: *type_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing type reference operand",
                            ),
                        }
                    }
                    0x20 => {
                        let (dst, src) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Type(type_idx)) => TacOp::InstanceOf {
                                dst,
                                src,
                                type_idx: *type_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing type reference operand",
                            ),
                        }
                    }
                    0x21 => {
                        let (dst, array) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        TacOp::ArrayLength { dst, array }
                    }
                    0x22 => {
                        let dst = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Type(type_idx)) => TacOp::NewInstance {
                                dst,
                                type_idx: *type_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing type reference operand",
                            ),
                        }
                    }
                    0x23 => {
                        let (dst, size) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Type(type_idx)) => TacOp::NewArray {
                                dst,
                                size,
                                type_idx: *type_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing type reference operand",
                            ),
                        }
                    }
                    0x24 | 0x25 => {
                        let args = regs_to_vec(*regs);
                        let type_idx = match reference {
                            Some(RefOperand::Type(t)) => Some(*t),
                            _ => None,
                        };
                        if let Some(type_idx) = type_idx {
                            let dst = peek_move_result(
                                body.instructions.get(i + 1),
                                &protected_targets,
                                true,
                            )
                            .map(|(reg, _, _)| {
                                consumed_next = true;
                                reg
                            });
                            TacOp::FilledNewArray {
                                dst,
                                type_idx,
                                args,
                            }
                        } else {
                            warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing type reference operand",
                            )
                        }
                    }
                    0x26 => {
                        let array = reg_one(*regs, insn.address, op, &mut diagnostics);
                        let (element_width, data) = resolve_fill_array_data(
                            insn,
                            *branch_offset,
                            &payloads,
                            &mut diagnostics,
                        );
                        TacOp::FillArrayData {
                            array,
                            element_width,
                            data,
                        }
                    }
                    0x27 => TacOp::Throw {
                        exc: reg_one(*regs, insn.address, op, &mut diagnostics),
                    },
                    0x28..=0x2a => {
                        let target_offset =
                            resolve_branch_target(insn, *branch_offset, &mut diagnostics, "goto");
                        TacOp::Goto { target_offset }
                    }
                    0x2b => {
                        let src = reg_one(*regs, insn.address, op, &mut diagnostics);
                        let default_offset = insn.address.saturating_add(insn.code_units);
                        let entries = resolve_packed_switch(
                            insn,
                            *branch_offset,
                            &payloads,
                            &mut diagnostics,
                        );
                        TacOp::Switch {
                            src,
                            entries,
                            default_offset,
                        }
                    }
                    0x2c => {
                        let src = reg_one(*regs, insn.address, op, &mut diagnostics);
                        let default_offset = insn.address.saturating_add(insn.code_units);
                        let entries = resolve_sparse_switch(
                            insn,
                            *branch_offset,
                            &payloads,
                            &mut diagnostics,
                        );
                        TacOp::Switch {
                            src,
                            entries,
                            default_offset,
                        }
                    }
                    0x2d..=0x31 => {
                        let (dst, lhs, rhs) = reg_triple(*regs, insn.address, op, &mut diagnostics);
                        let bin_op = match op {
                            0x2d => BinaryOp::CmplFloat,
                            0x2e => BinaryOp::CmpgFloat,
                            0x2f => BinaryOp::CmplDouble,
                            0x30 => BinaryOp::CmpgDouble,
                            _ => BinaryOp::CmpLong,
                        };
                        TacOp::Binary {
                            op: bin_op,
                            dst,
                            lhs,
                            rhs,
                        }
                    }
                    0x32..=0x37 => {
                        let (lhs, rhs) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        let target_offset =
                            resolve_branch_target(insn, *branch_offset, &mut diagnostics, "if-cmp");
                        TacOp::IfCmp {
                            op: decode_cond_op(op - 0x32),
                            lhs,
                            rhs,
                            target_offset,
                        }
                    }
                    0x38..=0x3d => {
                        let src = reg_one(*regs, insn.address, op, &mut diagnostics);
                        let target_offset = resolve_branch_target(
                            insn,
                            *branch_offset,
                            &mut diagnostics,
                            "if-zero",
                        );
                        TacOp::IfZero {
                            op: decode_cond_op(op - 0x38),
                            src,
                            target_offset,
                        }
                    }
                    0x44..=0x4a => {
                        let (dst, array, index) =
                            reg_triple(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Aget {
                            dst,
                            array,
                            index,
                            elem_kind: decode_mem_kind(op - 0x44),
                        }
                    }
                    0x4b..=0x51 => {
                        let (src, array, index) =
                            reg_triple(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Aput {
                            src,
                            array,
                            index,
                            elem_kind: decode_mem_kind(op - 0x4b),
                        }
                    }
                    0x52..=0x58 => {
                        let (dst, object) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Field(field_idx)) => TacOp::Iget {
                                dst,
                                object,
                                field_idx: *field_idx,
                                elem_kind: decode_mem_kind(op - 0x52),
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing field reference operand",
                            ),
                        }
                    }
                    0x59..=0x5f => {
                        let (src, object) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Field(field_idx)) => TacOp::Iput {
                                src,
                                object,
                                field_idx: *field_idx,
                                elem_kind: decode_mem_kind(op - 0x59),
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing field reference operand",
                            ),
                        }
                    }
                    0x60..=0x66 => {
                        let dst = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Field(field_idx)) => TacOp::Sget {
                                dst,
                                field_idx: *field_idx,
                                elem_kind: decode_mem_kind(op - 0x60),
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing field reference operand",
                            ),
                        }
                    }
                    0x67..=0x6d => {
                        let src = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Field(field_idx)) => TacOp::Sput {
                                src,
                                field_idx: *field_idx,
                                elem_kind: decode_mem_kind(op - 0x67),
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing field reference operand",
                            ),
                        }
                    }
                    0x6e..=0x72 | 0x74..=0x78 => {
                        let kind = match op {
                            0x6e | 0x74 => InvokeKind::Virtual,
                            0x6f | 0x75 => InvokeKind::Super,
                            0x70 | 0x76 => InvokeKind::Direct,
                            0x71 | 0x77 => InvokeKind::Static,
                            _ => InvokeKind::Interface,
                        };
                        let method = match reference {
                            Some(RefOperand::Method(m)) => Some(*m),
                            _ => None,
                        };
                        if method.is_none() {
                            diagnostics.warn(
                                "lift",
                                Some(insn.address),
                                format!("invoke opcode {op:#04x} missing method reference"),
                            );
                        }
                        let args = regs_to_vec(*regs);
                        let (dst, dst_is_wide, dst_is_object) =
                            if let Some((reg, is_wide, is_obj)) = peek_move_result(
                                body.instructions.get(i + 1),
                                &protected_targets,
                                false,
                            ) {
                                consumed_next = true;
                                (Some(reg), is_wide, is_obj)
                            } else {
                                (None, false, false)
                            };
                        TacOp::Invoke {
                            kind,
                            method,
                            proto: None,
                            call_site: None,
                            args,
                            dst,
                            dst_is_wide,
                            dst_is_object,
                        }
                    }
                    0x7b..=0x8f => {
                        let (dst, src) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Unary {
                            op: decode_unary_op(op),
                            dst,
                            src,
                        }
                    }
                    0x90..=0xaf => {
                        let (dst, lhs, rhs) = reg_triple(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Binary {
                            op: decode_binary_op(op - 0x90),
                            dst,
                            lhs,
                            rhs,
                        }
                    }
                    0xb0..=0xcf => {
                        let (dst, rhs) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        TacOp::Binary {
                            op: decode_binary_op(op - 0xb0),
                            dst,
                            lhs: dst,
                            rhs,
                        }
                    }
                    0xd0..=0xd7 => {
                        let (dst, lhs) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        let lit = literal.unwrap_or(0) as i32;
                        let (bin_op, is_rsub) = match op {
                            0xd0 => (BinaryOp::AddInt, false),
                            0xd1 => (BinaryOp::SubInt, true),
                            0xd2 => (BinaryOp::MulInt, false),
                            0xd3 => (BinaryOp::DivInt, false),
                            0xd4 => (BinaryOp::RemInt, false),
                            0xd5 => (BinaryOp::AndInt, false),
                            0xd6 => (BinaryOp::OrInt, false),
                            _ => (BinaryOp::XorInt, false),
                        };
                        TacOp::BinaryLit {
                            op: bin_op,
                            dst,
                            lhs,
                            lit,
                            is_rsub,
                        }
                    }
                    0xd8..=0xe2 => {
                        let (dst, lhs) = reg_pair(*regs, insn.address, op, &mut diagnostics);
                        let lit = literal.unwrap_or(0) as i32;
                        let (bin_op, is_rsub) = match op {
                            0xd8 => (BinaryOp::AddInt, false),
                            0xd9 => (BinaryOp::SubInt, true),
                            0xda => (BinaryOp::MulInt, false),
                            0xdb => (BinaryOp::DivInt, false),
                            0xdc => (BinaryOp::RemInt, false),
                            0xdd => (BinaryOp::AndInt, false),
                            0xde => (BinaryOp::OrInt, false),
                            0xdf => (BinaryOp::XorInt, false),
                            0xe0 => (BinaryOp::ShlInt, false),
                            0xe1 => (BinaryOp::ShrInt, false),
                            _ => (BinaryOp::UshrInt, false),
                        };
                        TacOp::BinaryLit {
                            op: bin_op,
                            dst,
                            lhs,
                            lit,
                            is_rsub,
                        }
                    }
                    0xfa | 0xfb => {
                        let method = match reference {
                            Some(RefOperand::Method(m)) => Some(*m),
                            _ => None,
                        };
                        let proto = match reference2 {
                            Some(RefOperand::Proto(p)) => Some(*p),
                            _ => None,
                        };
                        if method.is_none() || proto.is_none() {
                            diagnostics.warn(
                                "lift",
                                Some(insn.address),
                                format!(
                                    "invoke-polymorphic opcode {op:#04x} missing method or proto reference"
                                ),
                            );
                        }
                        let args = regs_to_vec(*regs);
                        let (dst, dst_is_wide, dst_is_object) =
                            if let Some((reg, is_wide, is_obj)) = peek_move_result(
                                body.instructions.get(i + 1),
                                &protected_targets,
                                false,
                            ) {
                                consumed_next = true;
                                (Some(reg), is_wide, is_obj)
                            } else {
                                (None, false, false)
                            };
                        TacOp::Invoke {
                            kind: InvokeKind::Polymorphic,
                            method,
                            proto,
                            call_site: None,
                            args,
                            dst,
                            dst_is_wide,
                            dst_is_object,
                        }
                    }
                    0xfc | 0xfd => {
                        let call_site = match reference {
                            Some(RefOperand::CallSite(cs)) => Some(*cs),
                            _ => None,
                        };
                        if call_site.is_none() {
                            diagnostics.warn(
                                "lift",
                                Some(insn.address),
                                format!(
                                    "invoke-custom opcode {op:#04x} missing call_site reference"
                                ),
                            );
                        }
                        let args = regs_to_vec(*regs);
                        let (dst, dst_is_wide, dst_is_object) =
                            if let Some((reg, is_wide, is_obj)) = peek_move_result(
                                body.instructions.get(i + 1),
                                &protected_targets,
                                false,
                            ) {
                                consumed_next = true;
                                (Some(reg), is_wide, is_obj)
                            } else {
                                (None, false, false)
                            };
                        TacOp::Invoke {
                            kind: InvokeKind::Custom,
                            method: None,
                            proto: None,
                            call_site,
                            args,
                            dst,
                            dst_is_wide,
                            dst_is_object,
                        }
                    }
                    0xfe => {
                        let dst = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::MethodHandle(handle_idx)) => {
                                TacOp::ConstMethodHandle {
                                    dst,
                                    handle_idx: *handle_idx,
                                }
                            }
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing method handle reference operand",
                            ),
                        }
                    }
                    0xff => {
                        let dst = reg_one(*regs, insn.address, op, &mut diagnostics);
                        match reference {
                            Some(RefOperand::Proto(proto_idx)) => TacOp::ConstMethodType {
                                dst,
                                proto_idx: *proto_idx,
                            },
                            _ => warn_raw(
                                &mut diagnostics,
                                insn.address,
                                op,
                                "missing proto reference operand",
                            ),
                        }
                    }
                    0x3e..=0x43 | 0x73 | 0x79..=0x7a | 0xe3..=0xf9 => {
                        warn_raw(&mut diagnostics, insn.address, op, "unused Dalvik opcode")
                    }
                };

                insts.push(TacInst {
                    offset: insn.address,
                    line,
                    op: tac_op,
                });
                i += if consumed_next { 2 } else { 1 };
            }
        }
    }

    Ok(TacFunc {
        registers_size: body.registers_size,
        ins_size: body.ins_size,
        insts,
        tries,
        diagnostics,
    })
}

fn resolve_rel_offset(base: u32, rel: i32) -> Option<u32> {
    let target = i64::from(base).checked_add(i64::from(rel))?;
    u32::try_from(target).ok()
}

fn resolve_branch_target(
    insn: &DecodedInstruction,
    branch_offset: Option<i32>,
    diagnostics: &mut DiagnosticSink,
    kind: &str,
) -> u32 {
    match branch_offset.and_then(|rel| resolve_rel_offset(insn.address, rel)) {
        Some(target) => target,
        None => {
            diagnostics.warn(
                "lift",
                Some(insn.address),
                format!("invalid or missing relative branch offset for {kind}"),
            );
            insn.address.saturating_add(insn.code_units)
        }
    }
}

fn resolve_fill_array_data(
    insn: &DecodedInstruction,
    branch_offset: Option<i32>,
    payloads: &BTreeMap<u32, &InstructionKind>,
    diagnostics: &mut DiagnosticSink,
) -> (u16, Vec<u8>) {
    let Some(payload_addr) = branch_offset.and_then(|rel| resolve_rel_offset(insn.address, rel))
    else {
        diagnostics.warn(
            "lift",
            Some(insn.address),
            "fill-array-data has missing or out-of-range payload offset",
        );
        return (0, Vec::new());
    };
    match payloads.get(&payload_addr).copied() {
        Some(InstructionKind::FillArrayDataPayload {
            element_width,
            data,
        }) => (*element_width, data.clone()),
        _ => {
            diagnostics.warn(
                "lift",
                Some(insn.address),
                format!("fill-array-data payload not found at {payload_addr:#x}"),
            );
            (0, Vec::new())
        }
    }
}

fn resolve_packed_switch(
    insn: &DecodedInstruction,
    branch_offset: Option<i32>,
    payloads: &BTreeMap<u32, &InstructionKind>,
    diagnostics: &mut DiagnosticSink,
) -> Vec<TacSwitchEntry> {
    let Some(payload_addr) = branch_offset.and_then(|rel| resolve_rel_offset(insn.address, rel))
    else {
        diagnostics.warn(
            "lift",
            Some(insn.address),
            "packed-switch has missing or out-of-range payload offset",
        );
        return Vec::new();
    };
    match payloads.get(&payload_addr).copied() {
        Some(InstructionKind::PackedSwitchPayload { first_key, targets }) => {
            let mut entries = Vec::with_capacity(targets.len());
            for (idx, &rel_target) in targets.iter().enumerate() {
                let idx_i32 = match i32::try_from(idx) {
                    Ok(v) => v,
                    Err(_) => {
                        diagnostics.warn(
                            "lift",
                            Some(insn.address),
                            "packed-switch entry index overflows i32",
                        );
                        break;
                    }
                };
                let key = match first_key.checked_add(idx_i32) {
                    Some(k) => k,
                    None => {
                        diagnostics.warn(
                            "lift",
                            Some(insn.address),
                            format!(
                                "packed-switch key overflow from first_key={first_key} + {idx_i32}"
                            ),
                        );
                        first_key.wrapping_add(idx_i32)
                    }
                };
                if let Some(target_offset) = resolve_rel_offset(insn.address, rel_target) {
                    entries.push(TacSwitchEntry { key, target_offset });
                } else {
                    diagnostics.warn(
                        "lift",
                        Some(insn.address),
                        format!("packed-switch target offset overflow for key {key}"),
                    );
                }
            }
            entries
        }
        _ => {
            diagnostics.warn(
                "lift",
                Some(insn.address),
                format!("packed-switch payload not found at {payload_addr:#x}"),
            );
            Vec::new()
        }
    }
}

fn resolve_sparse_switch(
    insn: &DecodedInstruction,
    branch_offset: Option<i32>,
    payloads: &BTreeMap<u32, &InstructionKind>,
    diagnostics: &mut DiagnosticSink,
) -> Vec<TacSwitchEntry> {
    let Some(payload_addr) = branch_offset.and_then(|rel| resolve_rel_offset(insn.address, rel))
    else {
        diagnostics.warn(
            "lift",
            Some(insn.address),
            "sparse-switch has missing or out-of-range payload offset",
        );
        return Vec::new();
    };
    match payloads.get(&payload_addr).copied() {
        Some(InstructionKind::SparseSwitchPayload { entries: raw }) => {
            let mut entries = Vec::with_capacity(raw.len());
            for &(key, rel_target) in raw {
                if let Some(target_offset) = resolve_rel_offset(insn.address, rel_target) {
                    entries.push(TacSwitchEntry { key, target_offset });
                } else {
                    diagnostics.warn(
                        "lift",
                        Some(insn.address),
                        format!("sparse-switch target offset overflow for key {key}"),
                    );
                }
            }
            entries
        }
        _ => {
            diagnostics.warn(
                "lift",
                Some(insn.address),
                format!("sparse-switch payload not found at {payload_addr:#x}"),
            );
            Vec::new()
        }
    }
}

fn peek_move_result(
    next: Option<&DecodedInstruction>,
    protected_targets: &BTreeSet<u32>,
    object_only: bool,
) -> Option<(u16, bool, bool)> {
    let next = next?;
    if protected_targets.contains(&next.address) {
        return None;
    }
    let InstructionKind::Op { opcode, regs, .. } = next.kind else {
        return None;
    };
    let (is_wide, is_object) = match opcode {
        0x0a if !object_only => (false, false),
        0x0b if !object_only => (true, false),
        0x0c => (false, true),
        _ => return None,
    };
    let reg = match regs {
        Regs::List { count: 1.., regs } => regs[0],
        _ => return None,
    };
    Some((reg, is_wide, is_object))
}

fn warn_raw(diagnostics: &mut DiagnosticSink, offset: u32, opcode: u8, reason: &str) -> TacOp {
    diagnostics.warn(
        "lift",
        Some(offset),
        format!("opcode {opcode:#04x}: {reason}"),
    );
    TacOp::RawUnknown { opcode }
}

fn reg_one(regs: Regs, offset: u32, opcode: u8, diagnostics: &mut DiagnosticSink) -> u16 {
    match regs {
        Regs::List { count: 1.., regs } => regs[0],
        _ => {
            diagnostics.warn(
                "lift",
                Some(offset),
                format!("opcode {opcode:#04x}: expected 1 register operand"),
            );
            0
        }
    }
}

fn reg_pair(regs: Regs, offset: u32, opcode: u8, diagnostics: &mut DiagnosticSink) -> (u16, u16) {
    match regs {
        Regs::List { count: 2.., regs } => (regs[0], regs[1]),
        _ => {
            diagnostics.warn(
                "lift",
                Some(offset),
                format!("opcode {opcode:#04x}: expected 2 register operands"),
            );
            (0, 0)
        }
    }
}

fn reg_triple(
    regs: Regs,
    offset: u32,
    opcode: u8,
    diagnostics: &mut DiagnosticSink,
) -> (u16, u16, u16) {
    match regs {
        Regs::List { count: 3.., regs } => (regs[0], regs[1], regs[2]),
        _ => {
            diagnostics.warn(
                "lift",
                Some(offset),
                format!("opcode {opcode:#04x}: expected 3 register operands"),
            );
            (0, 0, 0)
        }
    }
}

fn regs_to_vec(regs: Regs) -> Vec<u16> {
    match regs {
        Regs::None => Vec::new(),
        Regs::List { count, regs } => regs[..usize::from(count).min(5)].to_vec(),
        Regs::Range { start, count } => (0..count).map(|i| start.wrapping_add(i)).collect(),
    }
}

fn decode_cond_op(offset: u8) -> CondOp {
    match offset {
        0 => CondOp::Eq,
        1 => CondOp::Ne,
        2 => CondOp::Lt,
        3 => CondOp::Ge,
        4 => CondOp::Gt,
        _ => CondOp::Le,
    }
}

fn decode_mem_kind(offset: u8) -> MemKind {
    match offset {
        0 => MemKind::Word,
        1 => MemKind::Wide,
        2 => MemKind::Object,
        3 => MemKind::Boolean,
        4 => MemKind::Byte,
        5 => MemKind::Char,
        _ => MemKind::Short,
    }
}

fn decode_unary_op(opcode: u8) -> UnaryOp {
    match opcode {
        0x7b => UnaryOp::NegInt,
        0x7c => UnaryOp::NotInt,
        0x7d => UnaryOp::NegLong,
        0x7e => UnaryOp::NotLong,
        0x7f => UnaryOp::NegFloat,
        0x80 => UnaryOp::NegDouble,
        0x81 => UnaryOp::IntToLong,
        0x82 => UnaryOp::IntToFloat,
        0x83 => UnaryOp::IntToDouble,
        0x84 => UnaryOp::LongToInt,
        0x85 => UnaryOp::LongToFloat,
        0x86 => UnaryOp::LongToDouble,
        0x87 => UnaryOp::FloatToInt,
        0x88 => UnaryOp::FloatToLong,
        0x89 => UnaryOp::FloatToDouble,
        0x8a => UnaryOp::DoubleToInt,
        0x8b => UnaryOp::DoubleToLong,
        0x8c => UnaryOp::DoubleToFloat,
        0x8d => UnaryOp::IntToByte,
        0x8e => UnaryOp::IntToChar,
        _ => UnaryOp::IntToShort,
    }
}

fn decode_binary_op(offset: u8) -> BinaryOp {
    match offset {
        0x00 => BinaryOp::AddInt,
        0x01 => BinaryOp::SubInt,
        0x02 => BinaryOp::MulInt,
        0x03 => BinaryOp::DivInt,
        0x04 => BinaryOp::RemInt,
        0x05 => BinaryOp::AndInt,
        0x06 => BinaryOp::OrInt,
        0x07 => BinaryOp::XorInt,
        0x08 => BinaryOp::ShlInt,
        0x09 => BinaryOp::ShrInt,
        0x0a => BinaryOp::UshrInt,
        0x0b => BinaryOp::AddLong,
        0x0c => BinaryOp::SubLong,
        0x0d => BinaryOp::MulLong,
        0x0e => BinaryOp::DivLong,
        0x0f => BinaryOp::RemLong,
        0x10 => BinaryOp::AndLong,
        0x11 => BinaryOp::OrLong,
        0x12 => BinaryOp::XorLong,
        0x13 => BinaryOp::ShlLong,
        0x14 => BinaryOp::ShrLong,
        0x15 => BinaryOp::UshrLong,
        0x16 => BinaryOp::AddFloat,
        0x17 => BinaryOp::SubFloat,
        0x18 => BinaryOp::MulFloat,
        0x19 => BinaryOp::DivFloat,
        0x1a => BinaryOp::RemFloat,
        0x1b => BinaryOp::AddDouble,
        0x1c => BinaryOp::SubDouble,
        0x1d => BinaryOp::MulDouble,
        0x1e => BinaryOp::DivDouble,
        _ => BinaryOp::RemDouble,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use dexutils_dex::code::{CatchHandler, TryBlock};
    use dexutils_dex::instruction::decode_instructions;
    use dexutils_dex::reader::Endian;

    fn make_body(
        insns: Vec<DecodedInstruction>,
        tries: Vec<TryBlock>,
        debug_events: Vec<DebugEvent>,
    ) -> MethodBody {
        let insns_size = insns.iter().map(|i| i.code_units).sum();
        MethodBody {
            registers_size: 8,
            ins_size: 1,
            outs_size: 4,
            insns_size,
            instructions: insns,
            try_blocks: tries,
            line_start: None,
            debug_events,
        }
    }

    #[test]
    fn fuses_invoke_and_move_result_unless_targeted() {
        let raw = [
            0x1071u16, 0x0001, 0x0000, // 0: invoke-static {v0}, m1
            0x010a, // 3: move-result v1
            0x000e, // 4: return-void
        ];
        let decoded = decode_instructions(&raw, Endian::Little).expect("decode");
        let tac = lift_method_body(&make_body(decoded, Vec::new(), Vec::new())).expect("lift");
        assert_eq!(tac.insts.len(), 2);
        assert!(matches!(
            tac.insts[0].op,
            TacOp::Invoke {
                kind: InvokeKind::Static,
                method: Some(MethodIdx(1)),
                dst: Some(1),
                dst_is_wide: false,
                dst_is_object: false,
                ..
            }
        ));
        assert!(tac.diagnostics.is_empty());

        // Now target the move-result with a goto: must NOT fuse.
        let raw_targeted = [
            0x1071u16, 0x0001, 0x0000, // 0: invoke-static {v0}, m1
            0x010a, // 3: move-result v1 (handler target)
            0x000e, // 4: return-void
        ];
        let decoded_t = decode_instructions(&raw_targeted, Endian::Little).expect("decode");
        let tries = vec![TryBlock {
            start_addr: 0,
            insn_count: 3,
            handlers: vec![CatchHandler {
                type_idx: TypeIdx(0),
                addr: 3,
            }],
            catch_all_addr: None,
        }];
        let tac_t = lift_method_body(&make_body(decoded_t, tries, Vec::new())).expect("lift");
        assert_eq!(tac_t.insts.len(), 3);
        assert!(matches!(tac_t.insts[0].op, TacOp::Invoke { dst: None, .. }));
        assert!(matches!(
            tac_t.insts[1].op,
            TacOp::RawUnknown { opcode: 0x0a }
        ));
        assert!(!tac_t.diagnostics.is_empty());
    }

    #[test]
    fn resolves_packed_and_sparse_switch_and_fill_array_data() {
        // 0: packed-switch v0, +4 (payload at 4)
        // 3: return-void
        // 4: packed-switch-payload first_key=10, size=2, targets=[+3 (addr 3), +10 (addr 10)]
        // 12: nop (unreachable filler)
        let raw = [
            0x002bu16, 0x0004, 0x0000, // 0: packed-switch v0, +4
            0x000e, // 3: return-void
            0x0100, 0x0002, 0x000a, 0x0000, // 4: header first_key=10, size=2
            0x0003, 0x0000, // target 0 -> offset 3
            0x000c, 0x0000, // target 1 -> offset 12
            0x0000, // 12: nop
        ];
        let decoded = decode_instructions(&raw, Endian::Little).expect("decode");
        let tac = lift_method_body(&make_body(decoded, Vec::new(), Vec::new())).expect("lift");
        assert!(tac.diagnostics.is_empty());
        assert_eq!(tac.insts.len(), 3);
        assert_eq!(
            tac.insts[0].op,
            TacOp::Switch {
                src: 0,
                entries: vec![
                    TacSwitchEntry {
                        key: 10,
                        target_offset: 3
                    },
                    TacSwitchEntry {
                        key: 11,
                        target_offset: 12
                    },
                ],
                default_offset: 3,
            }
        );

        // Sparse switch + fill-array-data
        let raw2 = [
            0x002cu16, 0x0004, 0x0000, // 0: sparse-switch v0, +4 (at 4)
            0x000e, // 3: return-void
            0x0200, 0x0001, 0x002a, 0x0000, 0x0003, 0x0000, // 4: key=42, rel=+3
        ];
        let decoded2 = decode_instructions(&raw2, Endian::Little).expect("decode");
        let tac2 = lift_method_body(&make_body(decoded2, Vec::new(), Vec::new())).expect("lift");
        assert_eq!(
            tac2.insts[0].op,
            TacOp::Switch {
                src: 0,
                entries: vec![TacSwitchEntry {
                    key: 42,
                    target_offset: 3
                }],
                default_offset: 3,
            }
        );

        let raw3 = [
            0x0026u16, 0x0004, 0x0000, // 0: fill-array-data v0, +4 (at 4)
            0x000e, // 3: return-void
            0x0300, 0x0002, 0x0002, 0x0000, 0x0001, 0x0002, // 4: width=2, count=2, [1, 2]
        ];
        let decoded3 = decode_instructions(&raw3, Endian::Little).expect("decode");
        let tac3 = lift_method_body(&make_body(decoded3, Vec::new(), Vec::new())).expect("lift");
        assert_eq!(
            tac3.insts[0].op,
            TacOp::FillArrayData {
                array: 0,
                element_width: 2,
                data: vec![1, 0, 2, 0],
            }
        );
    }

    #[test]
    fn maps_debug_line_numbers_and_rsub_and_high16() {
        let raw = [
            0x0015u16, 0x3f80, // 0: const/high16 v0, 0x3f800000
            0x10d1, 0x0005, // 2: rsub-int v0, v1, 5
            0x000e, // 4: return-void
        ];
        let decoded = decode_instructions(&raw, Endian::Little).expect("decode");
        let events = vec![
            DebugEvent::LineNumber { addr: 0, line: 10 },
            DebugEvent::LineNumber { addr: 4, line: 12 },
        ];
        let tac = lift_method_body(&make_body(decoded, Vec::new(), events)).expect("lift");
        assert_eq!(tac.insts[0].line, Some(10));
        assert_eq!(tac.insts[1].line, Some(10));
        assert_eq!(tac.insts[2].line, Some(12));
        assert_eq!(
            tac.insts[0].op,
            TacOp::Const {
                dst: 0,
                bits: 0x3f80_0000i32 as i64,
                is_wide: false,
                is_high16: true,
            }
        );
        assert_eq!(
            tac.insts[1].op,
            TacOp::BinaryLit {
                op: BinaryOp::SubInt,
                dst: 0,
                lhs: 1,
                lit: 5,
                is_rsub: true,
            }
        );
    }

    #[test]
    fn missing_payload_emits_warning_instead_of_panicking() {
        let raw = [
            0x002bu16, 0x0050, 0x0000, // 0: packed-switch v0, +80 (missing)
            0x000e, // 3: return-void
        ];
        let decoded = decode_instructions(&raw, Endian::Little).expect("decode");
        let tac = lift_method_body(&make_body(decoded, Vec::new(), Vec::new())).expect("lift");
        assert!(!tac.diagnostics.is_empty());
        assert_eq!(
            tac.insts[0].op,
            TacOp::Switch {
                src: 0,
                entries: Vec::new(),
                default_offset: 3,
            }
        );
    }

    #[test]
    fn throw_classification_covers_key_ops() {
        assert!(!tac_op_may_throw(&TacOp::Nop));
        assert!(!tac_op_may_throw(&TacOp::ReturnVoid));
        assert!(!tac_op_may_throw(&TacOp::Const {
            dst: 0,
            bits: 0,
            is_wide: false,
            is_high16: false,
        }));
        assert!(!tac_op_may_throw(&TacOp::Binary {
            op: BinaryOp::AddInt,
            dst: 0,
            lhs: 1,
            rhs: 2,
        }));
        assert!(tac_op_may_throw(&TacOp::Binary {
            op: BinaryOp::DivInt,
            dst: 0,
            lhs: 1,
            rhs: 2,
        }));
        assert!(tac_op_may_throw(&TacOp::BinaryLit {
            op: BinaryOp::RemLong,
            dst: 0,
            lhs: 1,
            lit: 3,
            is_rsub: false,
        }));
        assert!(tac_op_may_throw(&TacOp::Invoke {
            kind: InvokeKind::Static,
            method: Some(MethodIdx(0)),
            proto: None,
            call_site: None,
            args: Vec::new(),
            dst: None,
            dst_is_wide: false,
            dst_is_object: false,
        }));
        assert!(tac_op_may_throw(&TacOp::Throw { exc: 0 }));
        assert!(tac_op_may_throw(&TacOp::MonitorEnter { obj: 0 }));
        assert!(tac_op_may_throw(&TacOp::Aget {
            dst: 0,
            array: 1,
            index: 2,
            elem_kind: MemKind::Word,
        }));
    }
}
