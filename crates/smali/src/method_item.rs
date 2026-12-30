//! Method body item ordering, label interning, instruction formatting, and payload emission.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use dexutils_dex::debug_info::DebugEvent;
use dexutils_dex::error::{DexError, DexErrorKind, DexResult};
use dexutils_dex::instruction::{DecodedInstruction, InstructionKind, RefOperand, Regs};
use dexutils_dex::model::{DexModule, MethodBody, MethodDef};
use dexutils_dex::opcodes::{InstructionFormat, ReferenceKind, opcode_info};
use dexutils_dex::types::{StringIdx, TypeIdx};

use crate::accessor::{AccessedMember, AccessedMemberRef, SyntheticAccessorResolver};
use crate::escape::{write_quoted_string, write_type_descriptor_quoted};
use crate::format::{
    RegisterFormatter, likely_double_comment, likely_float_comment, write_call_site,
    write_field_ref, write_method_handle, write_method_ref, write_proto, write_signed_int_or_long,
};
use crate::options::SmaliOptions;

const SORT_CODE_OFFSET: f64 = -1000.0;
const SORT_PROLOGUE: f64 = -4.0;
const SORT_SOURCE_FILE: f64 = -3.0;
const SORT_LINE_NUMBER: f64 = -2.0;
const SORT_LOCAL: f64 = -1.0;
const SORT_LABEL: f64 = 0.0;
const SORT_SYNTHETIC_ACCESS_COMMENT: f64 = 99.8;
const SORT_INSTRUCTION: f64 = 100.0;
const SORT_TRY_END_LABEL: f64 = 101.0;
const SORT_CATCH: f64 = 102.0;
const SORT_BLANK: f64 = 2_147_483_647.0;

const OPCODE_NOP: u8 = 0x00;
const OPCODE_FILL_ARRAY_DATA: u8 = 0x26;
const OPCODE_PACKED_SWITCH: u8 = 0x2b;
const OPCODE_SPARSE_SWITCH: u8 = 0x2c;

const INDENT_BODY: &str = "    ";
const INDENT_PAYLOAD_ENTRY: &str = "        ";

/// Key uniquely identifying an interned label within a method body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LabelId {
    label_addr: u32,
    prefix: &'static str,
}

/// Stored metadata for an interned label.
#[derive(Debug, Clone, Copy)]
struct LabelEntry {
    /// Code address where the label item is sorted/emitted.
    code_addr: u32,
    /// Sort order (`0.0` for normal labels, `101.0` for `:try_end_`).
    sort_order: f64,
    /// Address encoded in the label suffix when `sequential_labels` is `false`.
    label_addr: u32,
    /// Label prefix (e.g. `"goto_"`, `"cond_"`, `"try_start_"`).
    prefix: &'static str,
    /// Sequential 0-based per-prefix number used when `sequential_labels` is `true`.
    seq: u32,
}

/// Method-scoped label cache.
struct LabelCache {
    labels: BTreeMap<LabelId, LabelEntry>,
}

impl LabelCache {
    fn new() -> Self {
        Self {
            labels: BTreeMap::new(),
        }
    }

    fn intern(
        &mut self,
        code_addr: u32,
        label_addr: u32,
        sort_order: f64,
        prefix: &'static str,
    ) -> LabelId {
        let id = LabelId { label_addr, prefix };
        self.labels.entry(id).or_insert(LabelEntry {
            code_addr,
            sort_order,
            label_addr,
            prefix,
            seq: 0,
        });
        id
    }

    fn assign_sequential_numbers(&mut self) {
        let mut keys: Vec<LabelId> = self.labels.keys().copied().collect();
        keys.sort_by(|a, b| {
            let ea = self.labels.get(a);
            let eb = self.labels.get(b);
            match (ea, eb) {
                (Some(la), Some(lb)) => la
                    .code_addr
                    .cmp(&lb.code_addr)
                    .then_with(|| la.sort_order.total_cmp(&lb.sort_order))
                    .then_with(|| la.prefix.cmp(lb.prefix))
                    .then_with(|| la.label_addr.cmp(&lb.label_addr)),
                _ => std::cmp::Ordering::Equal,
            }
        });

        let mut next_by_prefix: BTreeMap<&'static str, u32> = BTreeMap::new();
        for key in keys {
            if let Some(entry) = self.labels.get_mut(&key) {
                let seq = next_by_prefix.entry(entry.prefix).or_insert(0);
                entry.seq = *seq;
                *seq = seq.saturating_add(1);
            }
        }
    }

    fn write_label(&self, out: &mut String, id: LabelId, sequential: bool) {
        out.push(':');
        out.push_str(id.prefix);
        if let Some(entry) = self.labels.get(&id) {
            let value = if sequential {
                entry.seq
            } else {
                entry.label_addr
            };
            let _ = write!(out, "{value:x}");
        } else {
            let _ = write!(out, "{:x}", id.label_addr);
        }
    }
}

/// Name slot for a local variable (either a string-pool entry or synthetic `"this"`).
#[derive(Debug, Clone, Copy, Default)]
enum LocalName {
    #[default]
    None,
    Index(StringIdx),
    Literal(&'static str),
}

impl LocalName {
    fn from_opt(idx: Option<StringIdx>) -> Self {
        match idx {
            Some(i) => Self::Index(i),
            None => Self::None,
        }
    }

    fn is_some(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Tracks the last known local variable metadata for a register.
#[derive(Debug, Clone, Copy, Default)]
struct LocalInfo {
    name: LocalName,
    type_idx: Option<TypeIdx>,
    sig_idx: Option<StringIdx>,
}

impl LocalInfo {
    fn has_any(self) -> bool {
        self.name.is_some() || self.type_idx.is_some() || self.sig_idx.is_some()
    }
}

/// Sortable item emitted inside a `.method` body.
struct MethodItem {
    code_addr: u32,
    sort_order: f64,
    label_prefix: &'static str,
    kind: MethodItemKind,
}

enum MethodItemKind {
    CodeOffset,
    Prologue,
    SetSourceFile(Option<StringIdx>),
    LineNumber(u32),
    StartLocal {
        register: u32,
        info: LocalInfo,
    },
    EndLocal {
        register: u32,
        info: Option<LocalInfo>,
    },
    RestartLocal {
        register: u32,
        info: Option<LocalInfo>,
    },
    Label(LabelId),
    SyntheticAccessComment(AccessedMember),
    Instruction {
        idx: usize,
        branch_label: Option<LabelId>,
        invalid_payload: bool,
    },
    PackedSwitchPayload {
        first_key: i32,
        targets: SwitchTargets,
    },
    SparseSwitchPayload {
        targets: SparseSwitchTargets,
    },
    Catch {
        exception_type: Option<TypeIdx>,
        try_start: LabelId,
        try_end: LabelId,
        handler: LabelId,
    },
    Blank,
}

enum SwitchTargets {
    Labels(Vec<LabelId>),
    RelativeOffsets(Vec<i32>),
}

enum SparseSwitchTargets {
    Labels(Vec<(i32, LabelId)>),
    RelativeOffsets(Vec<(i32, i32)>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PayloadKind {
    PackedSwitch,
    SparseSwitch,
    FillArrayData,
}

fn matches_payload(kind: &InstructionKind, expected: PayloadKind) -> bool {
    matches!(
        (kind, expected),
        (
            InstructionKind::PackedSwitchPayload { .. },
            PayloadKind::PackedSwitch
        ) | (
            InstructionKind::SparseSwitchPayload { .. },
            PayloadKind::SparseSwitch
        ) | (
            InstructionKind::FillArrayDataPayload { .. },
            PayloadKind::FillArrayData
        )
    )
}

fn is_nop(kind: &InstructionKind) -> bool {
    matches!(
        kind,
        InstructionKind::Op {
            opcode: OPCODE_NOP,
            ..
        }
    )
}

fn find_payload_address(
    instructions: &[DecodedInstruction],
    addr_to_idx: &BTreeMap<u32, usize>,
    target_offset: i64,
    expected: PayloadKind,
) -> Option<(usize, u32)> {
    let target_u32 = u32::try_from(target_offset).ok()?;
    let idx = *addr_to_idx.get(&target_u32)?;
    let insn = instructions.get(idx)?;
    if matches_payload(&insn.kind, expected) {
        return Some((idx, insn.address));
    }
    if is_nop(&insn.kind)
        && let Some(next) = instructions.get(idx + 1)
        && matches_payload(&next.kind, expected)
    {
        return Some((idx + 1, next.address));
    }
    None
}

fn is_wide_descriptor(desc: &str) -> bool {
    desc == "J" || desc == "D"
}

fn compute_parameter_register_count(module: &DexModule, method: &MethodDef) -> DexResult<u16> {
    let mut count: u16 = if method.access_flags.is_static() {
        0
    } else {
        1
    };
    let method_ref = module.method(method.method_idx)?;
    let proto = module.proto(method_ref.proto_idx)?;
    for &param_type_idx in &proto.parameters {
        let desc = module.type_desc(param_type_idx)?;
        let width: u16 = if is_wide_descriptor(&desc.to_string_lossy()) {
            2
        } else {
            1
        };
        count = count.saturating_add(width);
    }
    Ok(count)
}

fn branch_label_prefix(format: InstructionFormat, opcode: u8) -> Option<&'static str> {
    match format {
        InstructionFormat::F10t | InstructionFormat::F20t | InstructionFormat::F30t => {
            Some("goto_")
        }
        InstructionFormat::F21t | InstructionFormat::F22t => Some("cond_"),
        InstructionFormat::F31t => match opcode {
            OPCODE_FILL_ARRAY_DATA => Some("array_"),
            OPCODE_PACKED_SWITCH => Some("pswitch_data_"),
            OPCODE_SPARSE_SWITCH => Some("sswitch_data_"),
            _ => None,
        },
        _ => None,
    }
}

fn verification_error_name(code: i64) -> Option<&'static str> {
    match code {
        1 => Some("generic-error"),
        2 => Some("no-such-class"),
        3 => Some("no-such-field"),
        4 => Some("no-such-method"),
        5 => Some("illegal-class-access"),
        6 => Some("illegal-field-access"),
        7 => Some("illegal-method-access"),
        8 => Some("class-change-error"),
        9 => Some("instantiation-error"),
        _ => None,
    }
}

/// Formats a decoded method body (`.prologue`, `.line`, `.local`, labels,
/// instructions, switch/array payloads, and `.catch`/`.catchall` directives)
/// into `out`, indented by 4 spaces.
///
/// The caller is responsible for emitting the `.method` header, `.locals` /
/// `.registers`, `.param` directives, method annotations, any leading blank
/// line before the body, and the closing `.end method`.
pub fn write_method_body(
    out: &mut String,
    module: &DexModule,
    class_type: TypeIdx,
    method: &MethodDef,
    body: &MethodBody,
    options: &SmaliOptions,
) -> DexResult<()> {
    let resolver = options
        .accessor_comments
        .then(|| SyntheticAccessorResolver::new(module));
    write_method_body_with_resolver(
        out,
        module,
        class_type,
        method,
        body,
        options,
        resolver.as_ref(),
    )
}

/// Formats a decoded method body using an optional pre-built [`SyntheticAccessorResolver`].
pub fn write_method_body_with_resolver(
    out: &mut String,
    module: &DexModule,
    class_type: TypeIdx,
    method: &MethodDef,
    body: &MethodBody,
    options: &SmaliOptions,
    accessor_resolver: Option<&SyntheticAccessorResolver<'_>>,
) -> DexResult<()> {
    let param_reg_count = compute_parameter_register_count(module, method)?;
    let reg_fmt = RegisterFormatter {
        register_count: body.registers_size,
        parameter_register_count: param_reg_count,
        use_parameter_registers: options.parameter_registers,
    };
    let implicit_class = if options.implicit_references {
        Some(class_type)
    } else {
        None
    };

    // Clone instructions so shared switch payloads can be duplicated at the end.
    let mut effective_insns: Vec<DecodedInstruction> = body.instructions.clone();
    let mut addr_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, insn) in body.instructions.iter().enumerate() {
        addr_to_idx.insert(insn.address, idx);
    }

    let mut packed_switch_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sparse_switch_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut valid_array_switches: BTreeSet<u32> = BTreeSet::new();

    let mut end_offset: u32 = body
        .instructions
        .last()
        .map_or(0, |last| last.address.saturating_add(last.code_units));

    for i in 0..body.instructions.len() {
        let (opcode, branch_offset, insn_addr) = match body.instructions[i].kind {
            InstructionKind::Op {
                opcode,
                branch_offset: Some(off),
                ..
            } => (opcode, off, body.instructions[i].address),
            _ => continue,
        };

        let target = i64::from(insn_addr) + i64::from(branch_offset);
        match opcode {
            OPCODE_PACKED_SWITCH | OPCODE_SPARSE_SWITCH => {
                let (expected, map) = if opcode == OPCODE_PACKED_SWITCH {
                    (PayloadKind::PackedSwitch, &mut packed_switch_map)
                } else {
                    (PayloadKind::SparseSwitch, &mut sparse_switch_map)
                };

                if let Some((payload_idx, mut payload_addr)) =
                    find_payload_address(&effective_insns, &addr_to_idx, target, expected)
                {
                    if map.contains_key(&payload_addr) {
                        let mut cloned = effective_insns[payload_idx].clone();
                        cloned.address = end_offset;
                        payload_addr = end_offset;
                        let new_rel = (i64::from(end_offset) - i64::from(insn_addr)) as i32;
                        if let InstructionKind::Op {
                            branch_offset: ref mut bo,
                            ..
                        } = effective_insns[i].kind
                        {
                            *bo = Some(new_rel);
                        }
                        let new_idx = effective_insns.len();
                        addr_to_idx.insert(end_offset, new_idx);
                        end_offset = end_offset.saturating_add(cloned.code_units);
                        effective_insns.push(cloned);
                    }
                    map.insert(payload_addr, insn_addr);
                }
            }
            OPCODE_FILL_ARRAY_DATA
                if find_payload_address(
                    &effective_insns,
                    &addr_to_idx,
                    target,
                    PayloadKind::FillArrayData,
                )
                .is_some() =>
            {
                valid_array_switches.insert(insn_addr);
            }
            _ => {}
        }
    }

    let mut label_cache = LabelCache::new();
    let mut items: Vec<MethodItem> = Vec::new();
    let last_effective_idx = effective_insns.len().saturating_sub(1);

    for (idx, insn) in effective_insns.iter().enumerate() {
        if options.code_offsets {
            items.push(MethodItem {
                code_addr: insn.address,
                sort_order: SORT_CODE_OFFSET,
                label_prefix: "",
                kind: MethodItemKind::CodeOffset,
            });
        }

        match &insn.kind {
            InstructionKind::Op {
                opcode,
                branch_offset,
                reference,
                ..
            } => {
                if options.accessor_comments
                    && let Some(resolver) = accessor_resolver
                    && let Some(RefOperand::Method(method_idx)) = reference
                    && let Some(accessed) = resolver.resolve(*method_idx)
                {
                    items.push(MethodItem {
                        code_addr: insn.address,
                        sort_order: SORT_SYNTHETIC_ACCESS_COMMENT,
                        label_prefix: "",
                        kind: MethodItemKind::SyntheticAccessComment(accessed),
                    });
                }
                let info = opcode_info(*opcode);
                let mut branch_label = None;
                let mut invalid_payload = false;

                if let (Some(off), Some(prefix)) =
                    (*branch_offset, branch_label_prefix(info.format, *opcode))
                {
                    let target_i64 = i64::from(insn.address) + i64::from(off);
                    if info.format == InstructionFormat::F31t {
                        invalid_payload = match *opcode {
                            OPCODE_PACKED_SWITCH => {
                                u32::try_from(target_i64).ok().is_none_or(|a| {
                                    // Accept either direct payload match or NOP-aligned match.
                                    !packed_switch_map.contains_key(&a)
                                        && find_payload_address(
                                            &effective_insns,
                                            &addr_to_idx,
                                            target_i64,
                                            PayloadKind::PackedSwitch,
                                        )
                                        .is_none_or(|(_, pa)| !packed_switch_map.contains_key(&pa))
                                })
                            }
                            OPCODE_SPARSE_SWITCH => {
                                u32::try_from(target_i64).ok().is_none_or(|a| {
                                    !sparse_switch_map.contains_key(&a)
                                        && find_payload_address(
                                            &effective_insns,
                                            &addr_to_idx,
                                            target_i64,
                                            PayloadKind::SparseSwitch,
                                        )
                                        .is_none_or(|(_, pa)| !sparse_switch_map.contains_key(&pa))
                                })
                            }
                            OPCODE_FILL_ARRAY_DATA => !valid_array_switches.contains(&insn.address),
                            _ => false,
                        };
                    }
                    if let Ok(target_addr) = u32::try_from(target_i64) {
                        if !invalid_payload {
                            let id =
                                label_cache.intern(target_addr, target_addr, SORT_LABEL, prefix);
                            branch_label = Some(id);
                        } else {
                            // Keep target label name for the commented-out instruction without emitting an unresolvable label.
                            branch_label = Some(LabelId {
                                label_addr: target_addr,
                                prefix,
                            });
                        }
                    } else {
                        invalid_payload = true;
                    }
                }

                items.push(MethodItem {
                    code_addr: insn.address,
                    sort_order: SORT_INSTRUCTION,
                    label_prefix: "",
                    kind: MethodItemKind::Instruction {
                        idx,
                        branch_label,
                        invalid_payload,
                    },
                });
            }
            InstructionKind::PackedSwitchPayload { first_key, targets } => {
                let sw_targets = if let Some(&base_addr) = packed_switch_map.get(&insn.address) {
                    let mut ids = Vec::with_capacity(targets.len());
                    for &rel in targets {
                        let target_i64 = i64::from(base_addr) + i64::from(rel);
                        let target_addr = u32::try_from(target_i64).map_err(|_| {
                            DexError::new(
                                DexErrorKind::InvalidOffset,
                                format!("packed-switch target {target_i64} out of range"),
                            )
                        })?;
                        ids.push(label_cache.intern(
                            target_addr,
                            target_addr,
                            SORT_LABEL,
                            "pswitch_",
                        ));
                    }
                    SwitchTargets::Labels(ids)
                } else {
                    SwitchTargets::RelativeOffsets(targets.clone())
                };
                items.push(MethodItem {
                    code_addr: insn.address,
                    sort_order: SORT_INSTRUCTION,
                    label_prefix: "",
                    kind: MethodItemKind::PackedSwitchPayload {
                        first_key: *first_key,
                        targets: sw_targets,
                    },
                });
            }
            InstructionKind::SparseSwitchPayload { entries } => {
                let sw_targets = if let Some(&base_addr) = sparse_switch_map.get(&insn.address) {
                    let mut pairs = Vec::with_capacity(entries.len());
                    for &(key, rel) in entries {
                        let target_i64 = i64::from(base_addr) + i64::from(rel);
                        let target_addr = u32::try_from(target_i64).map_err(|_| {
                            DexError::new(
                                DexErrorKind::InvalidOffset,
                                format!("sparse-switch target {target_i64} out of range"),
                            )
                        })?;
                        let id =
                            label_cache.intern(target_addr, target_addr, SORT_LABEL, "sswitch_");
                        pairs.push((key, id));
                    }
                    SparseSwitchTargets::Labels(pairs)
                } else {
                    SparseSwitchTargets::RelativeOffsets(entries.clone())
                };
                items.push(MethodItem {
                    code_addr: insn.address,
                    sort_order: SORT_INSTRUCTION,
                    label_prefix: "",
                    kind: MethodItemKind::SparseSwitchPayload {
                        targets: sw_targets,
                    },
                });
            }
            InstructionKind::FillArrayDataPayload { .. } | InstructionKind::Unknown { .. } => {
                items.push(MethodItem {
                    code_addr: insn.address,
                    sort_order: SORT_INSTRUCTION,
                    label_prefix: "",
                    kind: MethodItemKind::Instruction {
                        idx,
                        branch_label: None,
                        invalid_payload: false,
                    },
                });
            }
        }

        if idx != last_effective_idx {
            items.push(MethodItem {
                code_addr: insn.address,
                sort_order: SORT_BLANK,
                label_prefix: "",
                kind: MethodItemKind::Blank,
            });
        }
    }

    // Try/catch blocks.
    if !body.try_blocks.is_empty() && !body.instructions.is_empty() {
        let orig_code_size = body
            .instructions
            .last()
            .map_or(0, |last| last.address.saturating_add(last.code_units));
        let orig_addrs: Vec<u32> = body.instructions.iter().map(|i| i.address).collect();

        for tb in &body.try_blocks {
            if tb.insn_count == 0 {
                continue;
            }
            let start_addr = tb.start_addr;
            let end_addr = start_addr.saturating_add(u32::from(tb.insn_count));
            if start_addr >= orig_code_size {
                return Err(DexError::new(
                    DexErrorKind::InvalidOffset,
                    format!(
                        "try start offset {start_addr} is past the end of code block ({orig_code_size})"
                    ),
                ));
            }
            if end_addr > orig_code_size {
                return Err(DexError::new(
                    DexErrorKind::InvalidOffset,
                    format!(
                        "try end offset {end_addr} is past the end of code block ({orig_code_size})"
                    ),
                ));
            }

            let target_last = end_addr - 1;
            let pos = orig_addrs.partition_point(|&a| a <= target_last);
            let last_covered_addr = if pos > 0 { orig_addrs[pos - 1] } else { 0 };

            let try_start = label_cache.intern(start_addr, start_addr, SORT_LABEL, "try_start_");
            let try_end =
                label_cache.intern(last_covered_addr, end_addr, SORT_TRY_END_LABEL, "try_end_");

            for handler in &tb.handlers {
                if handler.addr >= orig_code_size {
                    return Err(DexError::new(
                        DexErrorKind::InvalidOffset,
                        format!(
                            "exception handler offset {} is past the end of code block ({orig_code_size})",
                            handler.addr
                        ),
                    ));
                }
                let handler_label =
                    label_cache.intern(handler.addr, handler.addr, SORT_LABEL, "catch_");
                items.push(MethodItem {
                    code_addr: last_covered_addr,
                    sort_order: SORT_CATCH,
                    label_prefix: "",
                    kind: MethodItemKind::Catch {
                        exception_type: Some(handler.type_idx),
                        try_start,
                        try_end,
                        handler: handler_label,
                    },
                });
            }

            if let Some(catch_all_addr) = tb.catch_all_addr {
                if catch_all_addr >= orig_code_size {
                    return Err(DexError::new(
                        DexErrorKind::InvalidOffset,
                        format!(
                            "catchall handler offset {catch_all_addr} is past the end of code block ({orig_code_size})"
                        ),
                    ));
                }
                let handler_label =
                    label_cache.intern(catch_all_addr, catch_all_addr, SORT_LABEL, "catchall_");
                items.push(MethodItem {
                    code_addr: last_covered_addr,
                    sort_order: SORT_CATCH,
                    label_prefix: "",
                    kind: MethodItemKind::Catch {
                        exception_type: None,
                        try_start,
                        try_end,
                        handler: handler_label,
                    },
                });
            }
        }
    }

    // Debug events.
    if options.debug_info {
        let mut active_locals: BTreeMap<u32, LocalInfo> = BTreeMap::new();
        let mut last_locals: BTreeMap<u32, LocalInfo> = BTreeMap::new();

        // Pre-seed parameter registers (including implicit `this` for instance methods)
        // so `.end local pN` / `.restart local pN` emit `# "name":type` comments
        // even without a prior `.local` directive.
        if let Ok(mref) = module.method(method.method_idx)
            && let Ok(proto) = module.proto(mref.proto_idx)
        {
            let mut param_locals: Vec<LocalInfo> = Vec::with_capacity(proto.parameters.len() + 1);
            if !method.access_flags.is_static() {
                param_locals.push(LocalInfo {
                    name: LocalName::Literal("this"),
                    type_idx: Some(class_type),
                    sig_idx: None,
                });
            }
            for (idx, &type_idx) in proto.parameters.iter().enumerate() {
                let name_idx = method.parameter_names.get(idx).copied().flatten();
                param_locals.push(LocalInfo {
                    name: LocalName::from_opt(name_idx),
                    type_idx: Some(type_idx),
                    sig_idx: None,
                });
            }

            let register_count = usize::from(body.registers_size);
            let mut local_idx = register_count;
            for info in param_locals.into_iter().rev() {
                let is_wide = info
                    .type_idx
                    .and_then(|ti| module.type_desc(ti).ok())
                    .map(|desc| {
                        desc.utf16_units() == [u16::from(b'J')]
                            || desc.utf16_units() == [u16::from(b'D')]
                    })
                    .unwrap_or(false);
                if is_wide {
                    if local_idx < 2 {
                        break;
                    }
                    local_idx -= 2;
                } else {
                    if local_idx == 0 {
                        break;
                    }
                    local_idx -= 1;
                }
                if let Ok(reg) = u32::try_from(local_idx) {
                    active_locals.insert(reg, info);
                    last_locals.insert(reg, info);
                }
            }
        }

        for event in &body.debug_events {
            match *event {
                DebugEvent::SetPrologueEnd { addr } | DebugEvent::SetEpilogueBegin { addr } => {
                    // Both prologue end and epilogue begin emit `.prologue`.
                    items.push(MethodItem {
                        code_addr: addr,
                        sort_order: SORT_PROLOGUE,
                        label_prefix: "",
                        kind: MethodItemKind::Prologue,
                    });
                }
                DebugEvent::SetSourceFile { addr, name_idx } => {
                    items.push(MethodItem {
                        code_addr: addr,
                        sort_order: SORT_SOURCE_FILE,
                        label_prefix: "",
                        kind: MethodItemKind::SetSourceFile(name_idx),
                    });
                }
                DebugEvent::LineNumber { addr, line } => {
                    items.push(MethodItem {
                        code_addr: addr,
                        sort_order: SORT_LINE_NUMBER,
                        label_prefix: "",
                        kind: MethodItemKind::LineNumber(line),
                    });
                }
                DebugEvent::StartLocal {
                    addr,
                    register,
                    name_idx,
                    type_idx,
                    sig_idx,
                } => {
                    let info = LocalInfo {
                        name: LocalName::from_opt(name_idx),
                        type_idx,
                        sig_idx,
                    };
                    active_locals.insert(register, info);
                    last_locals.insert(register, info);
                    items.push(MethodItem {
                        code_addr: addr,
                        sort_order: SORT_LOCAL,
                        label_prefix: "",
                        kind: MethodItemKind::StartLocal { register, info },
                    });
                }
                DebugEvent::EndLocal { addr, register } => {
                    let info = active_locals.remove(&register);
                    items.push(MethodItem {
                        code_addr: addr,
                        sort_order: SORT_LOCAL,
                        label_prefix: "",
                        kind: MethodItemKind::EndLocal { register, info },
                    });
                }
                DebugEvent::RestartLocal { addr, register } => {
                    let info = last_locals.get(&register).copied();
                    if let Some(local) = info {
                        active_locals.insert(register, local);
                    }
                    items.push(MethodItem {
                        code_addr: addr,
                        sort_order: SORT_LOCAL,
                        label_prefix: "",
                        kind: MethodItemKind::RestartLocal { register, info },
                    });
                }
            }
        }
    }

    if options.sequential_labels {
        label_cache.assign_sequential_numbers();
    }

    for (&id, entry) in &label_cache.labels {
        items.push(MethodItem {
            code_addr: entry.code_addr,
            sort_order: entry.sort_order,
            label_prefix: entry.prefix,
            kind: MethodItemKind::Label(id),
        });
    }

    items.sort_by(|a, b| {
        a.code_addr
            .cmp(&b.code_addr)
            .then_with(|| a.sort_order.total_cmp(&b.sort_order))
            .then_with(|| a.label_prefix.cmp(b.label_prefix))
    });

    for item in &items {
        match &item.kind {
            MethodItemKind::CodeOffset => {
                let _ = writeln!(out, "{INDENT_BODY}#@{:x}", item.code_addr);
            }
            MethodItemKind::Prologue => {
                out.push_str(INDENT_BODY);
                out.push_str(".prologue\n");
            }
            MethodItemKind::SetSourceFile(name_idx) => {
                out.push_str(INDENT_BODY);
                out.push_str(".source");
                if let Some(idx) = *name_idx {
                    out.push(' ');
                    write_quoted_string(out, module.string(idx)?);
                }
                out.push('\n');
            }
            MethodItemKind::LineNumber(line) => {
                let _ = writeln!(out, "{INDENT_BODY}.line {line}");
            }
            MethodItemKind::StartLocal { register, info } => {
                out.push_str(INDENT_BODY);
                out.push_str(".local ");
                write_reg_u32(out, &reg_fmt, *register);
                if info.has_any() {
                    out.push_str(", ");
                    write_local_info(out, module, *info)?;
                }
                out.push('\n');
            }
            MethodItemKind::EndLocal { register, info } => {
                out.push_str(INDENT_BODY);
                out.push_str(".end local ");
                write_reg_u32(out, &reg_fmt, *register);
                if let Some(local) = *info
                    && local.has_any()
                {
                    out.push_str("    # ");
                    write_local_info(out, module, local)?;
                }
                out.push('\n');
            }
            MethodItemKind::RestartLocal { register, info } => {
                out.push_str(INDENT_BODY);
                out.push_str(".restart local ");
                write_reg_u32(out, &reg_fmt, *register);
                if let Some(local) = *info
                    && local.has_any()
                {
                    out.push_str("    # ");
                    write_local_info(out, module, local)?;
                }
                out.push('\n');
            }
            MethodItemKind::Label(id) => {
                out.push_str(INDENT_BODY);
                label_cache.write_label(out, *id, options.sequential_labels);
                out.push('\n');
            }
            MethodItemKind::SyntheticAccessComment(accessed) => {
                out.push_str(INDENT_BODY);
                out.push_str("# ");
                out.push_str(accessed.kind.comment_prefix());
                match accessed.target {
                    AccessedMemberRef::Field(field_idx) => {
                        write_field_ref(out, module, field_idx, implicit_class)?;
                    }
                    AccessedMemberRef::Method(method_idx) => {
                        write_method_ref(out, module, method_idx, implicit_class)?;
                    }
                }
                out.push('\n');
            }
            MethodItemKind::Instruction {
                idx,
                branch_label,
                invalid_payload,
            } => {
                write_instruction(
                    out,
                    module,
                    &effective_insns[*idx],
                    &reg_fmt,
                    implicit_class,
                    &label_cache,
                    *branch_label,
                    *invalid_payload,
                    options.sequential_labels,
                )?;
            }
            MethodItemKind::PackedSwitchPayload {
                first_key, targets, ..
            } => {
                write_packed_switch_payload(
                    out,
                    *first_key,
                    targets,
                    &label_cache,
                    options.sequential_labels,
                );
            }
            MethodItemKind::SparseSwitchPayload { targets, .. } => {
                write_sparse_switch_payload(out, targets, &label_cache, options.sequential_labels);
            }
            MethodItemKind::Catch {
                exception_type,
                try_start,
                try_end,
                handler,
            } => {
                out.push_str(INDENT_BODY);
                match exception_type {
                    Some(type_idx) => {
                        out.push_str(".catch ");
                        out.push_str(&module.type_desc(*type_idx)?.to_string_lossy());
                    }
                    None => out.push_str(".catchall"),
                }
                out.push_str(" {");
                label_cache.write_label(out, *try_start, options.sequential_labels);
                out.push_str(" .. ");
                label_cache.write_label(out, *try_end, options.sequential_labels);
                out.push_str("} ");
                label_cache.write_label(out, *handler, options.sequential_labels);
                out.push('\n');
            }
            MethodItemKind::Blank => {
                out.push('\n');
            }
        }
    }

    Ok(())
}

fn write_reg_u32(out: &mut String, reg_fmt: &RegisterFormatter, register: u32) {
    if let Ok(reg_u16) = u16::try_from(register) {
        reg_fmt.write_register(out, reg_u16);
    } else {
        let _ = write!(out, "v{register}");
    }
}

fn write_local_info(out: &mut String, module: &DexModule, info: LocalInfo) -> DexResult<()> {
    match info.name {
        LocalName::Index(idx) => write_quoted_string(out, module.string(idx)?),
        LocalName::Literal(lit) => {
            out.push('"');
            out.push_str(lit);
            out.push('"');
        }
        LocalName::None => out.push_str("null"),
    }
    out.push(':');
    match info.type_idx {
        Some(idx) => {
            write_type_descriptor_quoted(out, module.type_desc(idx)?);
        }
        None => out.push('V'),
    }
    if let Some(sig_idx) = info.sig_idx {
        out.push_str(", ");
        write_quoted_string(out, module.string(sig_idx)?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_instruction(
    out: &mut String,
    module: &DexModule,
    insn: &DecodedInstruction,
    reg_fmt: &RegisterFormatter,
    implicit_class: Option<TypeIdx>,
    label_cache: &LabelCache,
    branch_label: Option<LabelId>,
    invalid_payload: bool,
    sequential_labels: bool,
) -> DexResult<()> {
    match &insn.kind {
        InstructionKind::Op {
            opcode,
            regs,
            literal,
            reference,
            reference2,
            ..
        } => {
            let info = opcode_info(*opcode);
            if invalid_payload {
                let _ = writeln!(out, "{INDENT_BODY}#invalid payload reference");
                out.push_str(INDENT_BODY);
                out.push('#');
            } else {
                out.push_str(INDENT_BODY);
            }

            match info.format {
                InstructionFormat::F10x => {
                    out.push_str(info.name);
                }
                InstructionFormat::F10t | InstructionFormat::F20t | InstructionFormat::F30t => {
                    out.push_str(info.name);
                    out.push(' ');
                    if let Some(id) = branch_label {
                        label_cache.write_label(out, id, sequential_labels);
                    }
                }
                InstructionFormat::F11n => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    write_signed_int_or_long(out, literal.unwrap_or(0));
                }
                InstructionFormat::F11x => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                }
                InstructionFormat::F12x | InstructionFormat::F22x | InstructionFormat::F32x => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                }
                InstructionFormat::F20bc => {
                    out.push_str(info.name);
                    out.push(' ');
                    let err_name = literal
                        .and_then(verification_error_name)
                        .unwrap_or("generic-error");
                    out.push_str(err_name);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                }
                InstructionFormat::F21c | InstructionFormat::F31c => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                }
                InstructionFormat::F21ih
                | InstructionFormat::F21lh
                | InstructionFormat::F21s
                | InstructionFormat::F31i
                | InstructionFormat::F51l => {
                    let val = literal.unwrap_or(0);
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    write_signed_int_or_long(out, val);
                    if info.sets_wide_register {
                        if let Some(comment) = likely_double_comment(val as u64) {
                            out.push_str("    # ");
                            out.push_str(&comment);
                        }
                    } else if let Some(comment) = likely_float_comment(val as u32) {
                        out.push_str("    # ");
                        out.push_str(&comment);
                    }
                }
                InstructionFormat::F21t | InstructionFormat::F31t => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(id) = branch_label {
                        label_cache.write_label(out, id, sequential_labels);
                    }
                }
                InstructionFormat::F22b | InstructionFormat::F22s => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    write_signed_int_or_long(out, literal.unwrap_or(0));
                }
                InstructionFormat::F22c => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                }
                InstructionFormat::F22cs => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(RefOperand::Raw(_, off)) = reference {
                        let _ = write!(out, "field@0x{off:x}");
                    }
                }
                InstructionFormat::F22t => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(id) = branch_label {
                        label_cache.write_label(out, id, sequential_labels);
                    }
                }
                InstructionFormat::F23x => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_bare(out, reg_fmt, regs);
                }
                InstructionFormat::F35c => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_braced(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                }
                InstructionFormat::F35mi => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_braced(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(RefOperand::Raw(_, idx)) = reference {
                        let _ = write!(out, "inline@{idx}");
                    }
                }
                InstructionFormat::F35ms => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_braced(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(RefOperand::Raw(_, idx)) = reference {
                        let _ = write!(out, "vtable@{idx}");
                    }
                }
                InstructionFormat::F3rc => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_range(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                }
                InstructionFormat::F3rmi => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_range(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(RefOperand::Raw(_, idx)) = reference {
                        let _ = write!(out, "inline@{idx}");
                    }
                }
                InstructionFormat::F3rms => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_range(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(RefOperand::Raw(_, idx)) = reference {
                        let _ = write!(out, "vtable@{idx}");
                    }
                }
                InstructionFormat::F45cc => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_list_braced(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                    out.push_str(", ");
                    if let Some(ref_op2) = reference2 {
                        write_ref_operand(out, module, *ref_op2, implicit_class)?;
                    }
                }
                InstructionFormat::F4rcc => {
                    out.push_str(info.name);
                    out.push(' ');
                    write_reg_range(out, reg_fmt, regs);
                    out.push_str(", ");
                    if let Some(ref_op) = reference {
                        write_ref_operand(out, module, *ref_op, implicit_class)?;
                    }
                    out.push_str(", ");
                    if let Some(ref_op2) = reference2 {
                        write_ref_operand(out, module, *ref_op2, implicit_class)?;
                    }
                }
                InstructionFormat::PayloadPackedSwitch
                | InstructionFormat::PayloadSparseSwitch
                | InstructionFormat::PayloadFillArrayData
                | InstructionFormat::Unused => {
                    let _ = writeln!(out, "#unknown opcode: 0x{opcode:x}");
                    out.push_str(INDENT_BODY);
                    out.push_str("nop");
                }
            }
            out.push('\n');
            if invalid_payload {
                out.push_str(INDENT_BODY);
                out.push_str("nop\n");
            }
        }
        InstructionKind::FillArrayDataPayload {
            element_width,
            data,
        } => {
            write_array_data_payload(out, *element_width, data);
        }
        InstructionKind::Unknown { raw_unit } => {
            let _ = writeln!(out, "{INDENT_BODY}#unknown opcode: 0x{:x}", raw_unit & 0xff);
            out.push_str(INDENT_BODY);
            out.push_str("nop\n");
        }
        InstructionKind::PackedSwitchPayload { .. }
        | InstructionKind::SparseSwitchPayload { .. } => {
            // Handled via dedicated MethodItemKind variants.
        }
    }
    Ok(())
}

fn write_reg_list_bare(out: &mut String, reg_fmt: &RegisterFormatter, regs: &Regs) {
    for (i, &r) in regs.as_slice().iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        reg_fmt.write_register(out, r);
    }
}

fn write_reg_list_braced(out: &mut String, reg_fmt: &RegisterFormatter, regs: &Regs) {
    out.push('{');
    write_reg_list_bare(out, reg_fmt, regs);
    out.push('}');
}

fn write_reg_range(out: &mut String, reg_fmt: &RegisterFormatter, regs: &Regs) {
    match *regs {
        Regs::Range { start, count } => {
            reg_fmt.write_register_range(out, start, count);
        }
        _ => out.push_str("{}"),
    }
}

fn write_ref_operand(
    out: &mut String,
    module: &DexModule,
    ref_op: RefOperand,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    match ref_op {
        RefOperand::String(idx) => write_quoted_string(out, module.string(idx)?),
        RefOperand::Type(idx) => write_type_descriptor_quoted(out, module.type_desc(idx)?),
        RefOperand::Field(idx) => write_field_ref(out, module, idx, implicit_class)?,
        RefOperand::Method(idx) => write_method_ref(out, module, idx, implicit_class)?,
        RefOperand::Proto(idx) => write_proto(out, module, idx)?,
        RefOperand::CallSite(idx) => write_call_site(out, module, idx)?,
        RefOperand::MethodHandle(idx) => write_method_handle(out, module, idx)?,
        RefOperand::Raw(kind, val) => match kind {
            ReferenceKind::FieldOffset => {
                let _ = write!(out, "field@0x{val:x}");
            }
            ReferenceKind::VtableOffset => {
                let _ = write!(out, "vtable@{val}");
            }
            ReferenceKind::InlineIndex => {
                let _ = write!(out, "inline@{val}");
            }
            _ => {
                let _ = write!(out, "0x{val:x}");
            }
        },
    }
    Ok(())
}

fn write_packed_switch_payload(
    out: &mut String,
    first_key: i32,
    targets: &SwitchTargets,
    label_cache: &LabelCache,
    sequential_labels: bool,
) {
    let commented = matches!(targets, SwitchTargets::RelativeOffsets(_));
    let prefix = if commented { "# " } else { "" };
    out.push_str(INDENT_BODY);
    out.push_str(prefix);
    out.push_str(".packed-switch ");
    write_signed_int_or_long(out, i64::from(first_key));
    out.push('\n');

    match targets {
        SwitchTargets::Labels(ids) => {
            for &id in ids {
                out.push_str(INDENT_PAYLOAD_ENTRY);
                label_cache.write_label(out, id, sequential_labels);
                out.push('\n');
            }
        }
        SwitchTargets::RelativeOffsets(offsets) => {
            for &off in offsets {
                out.push_str(INDENT_BODY);
                out.push_str("#     ");
                if off >= 0 {
                    out.push('+');
                }
                let _ = writeln!(out, "{off}");
            }
        }
    }

    out.push_str(INDENT_BODY);
    out.push_str(prefix);
    out.push_str(".end packed-switch\n");
}

fn write_sparse_switch_payload(
    out: &mut String,
    targets: &SparseSwitchTargets,
    label_cache: &LabelCache,
    sequential_labels: bool,
) {
    let commented = matches!(targets, SparseSwitchTargets::RelativeOffsets(_));
    let prefix = if commented { "# " } else { "" };
    out.push_str(INDENT_BODY);
    out.push_str(prefix);
    out.push_str(".sparse-switch\n");

    match targets {
        SparseSwitchTargets::Labels(pairs) => {
            for &(key, id) in pairs {
                out.push_str(INDENT_PAYLOAD_ENTRY);
                write_signed_int_or_long(out, i64::from(key));
                out.push_str(" -> ");
                label_cache.write_label(out, id, sequential_labels);
                out.push('\n');
            }
        }
        SparseSwitchTargets::RelativeOffsets(pairs) => {
            for &(key, off) in pairs {
                out.push_str(INDENT_BODY);
                out.push_str("#     ");
                write_signed_int_or_long(out, i64::from(key));
                out.push_str(" -> ");
                if off >= 0 {
                    out.push('+');
                }
                let _ = writeln!(out, "{off}");
            }
        }
    }

    out.push_str(INDENT_BODY);
    out.push_str(prefix);
    out.push_str(".end sparse-switch\n");
}

fn write_array_data_payload(out: &mut String, element_width: u16, data: &[u8]) {
    let _ = writeln!(out, "{INDENT_BODY}.array-data {element_width}");
    let width = usize::from(element_width);
    if width > 0 {
        let suffix = match element_width {
            1 => "t",
            2 => "s",
            _ => "",
        };
        for chunk in data.chunks_exact(width) {
            let val = decode_signed_le_element(chunk);
            out.push_str(INDENT_PAYLOAD_ENTRY);
            write_signed_int_or_long(out, val);
            out.push_str(suffix);
            if element_width == 8 {
                if let Some(comment) = likely_double_comment(val as u64) {
                    out.push_str("    # ");
                    out.push_str(&comment);
                }
            } else if element_width == 4
                && let Some(comment) = likely_float_comment(val as u32)
            {
                out.push_str("    # ");
                out.push_str(&comment);
            }
            out.push('\n');
        }
    }
    out.push_str(INDENT_BODY);
    out.push_str(".end array-data\n");
}

fn decode_signed_le_element(chunk: &[u8]) -> i64 {
    let mut raw: u64 = 0;
    for (i, &b) in chunk.iter().take(8).enumerate() {
        raw |= u64::from(b) << (i * 8);
    }
    let len = chunk.len();
    if len == 0 || len >= 8 {
        raw as i64
    } else {
        let shift = 64 - (len * 8);
        ((raw << shift) as i64) >> shift
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use dexutils_dex::code::{CatchHandler, TryBlock};
    use dexutils_dex::model::{DexProvenance, MethodRef, ProtoDef};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{AccessFlags, MethodIdx, ProtoIdx};
    use dexutils_dex::version::DexVersion;

    fn sample_module() -> DexModule {
        DexModule {
            provenance: DexProvenance {
                version: DexVersion::V035,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 112,
                container_size: 112,
                checksum_valid: None,
                signature_valid: None,
                map_item_count: 0,
            },
            strings: vec![
                Mutf8String::from_str_lossy("LTest;"),
                Mutf8String::from_str_lossy("foo"),
                Mutf8String::from_str_lossy("V"),
                Mutf8String::from_str_lossy("Test.java"),
                Mutf8String::from_str_lossy("x"),
                Mutf8String::from_str_lossy("I"),
                Mutf8String::from_str_lossy("Ljava/lang/Exception;"),
            ],
            types: vec![StringIdx(0), StringIdx(2), StringIdx(5), StringIdx(6)],
            protos: vec![ProtoDef {
                shorty_idx: StringIdx(2),
                return_type_idx: TypeIdx(1),
                parameters: vec![],
            }],
            fields: vec![],
            methods: vec![MethodRef {
                class_idx: TypeIdx(0),
                proto_idx: ProtoIdx(0),
                name_idx: StringIdx(1),
            }],
            call_sites: vec![],
            method_handles: vec![],
            classes: vec![],
            has_hiddenapi_section: false,
            warnings: vec![],
        }
    }

    fn empty_method() -> MethodDef {
        MethodDef {
            method_idx: MethodIdx(0),
            access_flags: AccessFlags(AccessFlags::PUBLIC | AccessFlags::STATIC),
            hiddenapi: None,
            annotations: vec![],
            parameter_annotations: vec![],
            parameter_names: vec![],
            body: None,
        }
    }

    #[test]
    fn emits_sort_order_and_prologue_quirk() {
        let module = sample_module();
        let method = empty_method();
        let body = MethodBody {
            registers_size: 2,
            ins_size: 0,
            outs_size: 0,
            insns_size: 3,
            instructions: vec![
                DecodedInstruction {
                    address: 0,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x12, // const/4
                        regs: Regs::one(0),
                        literal: Some(1),
                        branch_offset: None,
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 1,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x28, // goto
                        regs: Regs::None,
                        literal: None,
                        branch_offset: Some(1),
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 2,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x0e, // return-void
                        regs: Regs::None,
                        literal: None,
                        branch_offset: None,
                        reference: None,
                        reference2: None,
                    },
                },
            ],
            try_blocks: vec![TryBlock {
                start_addr: 0,
                insn_count: 2,
                handlers: vec![CatchHandler {
                    type_idx: TypeIdx(3),
                    addr: 2,
                }],
                catch_all_addr: Some(2),
            }],
            line_start: Some(10),
            debug_events: vec![
                DebugEvent::SetPrologueEnd { addr: 0 },
                DebugEvent::SetSourceFile {
                    addr: 0,
                    name_idx: Some(StringIdx(3)),
                },
                DebugEvent::LineNumber { addr: 0, line: 10 },
                DebugEvent::StartLocal {
                    addr: 0,
                    register: 0,
                    name_idx: Some(StringIdx(4)),
                    type_idx: Some(TypeIdx(2)),
                    sig_idx: None,
                },
                DebugEvent::EndLocal {
                    addr: 1,
                    register: 0,
                },
                DebugEvent::RestartLocal {
                    addr: 2,
                    register: 0,
                },
                DebugEvent::SetEpilogueBegin { addr: 2 },
            ],
        };

        let opts = SmaliOptions {
            code_offsets: true,
            ..SmaliOptions::default()
        };
        let mut out = String::new();
        write_method_body(&mut out, &module, TypeIdx(0), &method, &body, &opts).unwrap();

        let expected = "    #@0
    .prologue
    .source \"Test.java\"
    .line 10
    .local v0, \"x\":I
    :try_start_0
    const/4 v0, 0x1

    #@1
    .end local v0    # \"x\":I
    goto :goto_2
    :try_end_2
    .catch Ljava/lang/Exception; {:try_start_0 .. :try_end_2} :catch_2
    .catchall {:try_start_0 .. :try_end_2} :catchall_2

    #@2
    .prologue
    .restart local v0    # \"x\":I
    :catch_2
    :catchall_2
    :goto_2
    return-void
";
        assert_eq!(out, expected);
    }

    #[test]
    fn sequential_labels_and_unreferenced_payload() {
        let module = sample_module();
        let method = empty_method();
        let body = MethodBody {
            registers_size: 1,
            ins_size: 0,
            outs_size: 0,
            insns_size: 10,
            instructions: vec![
                DecodedInstruction {
                    address: 0,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x28, // goto -> 2
                        regs: Regs::None,
                        literal: None,
                        branch_offset: Some(2),
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 1,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x28, // goto -> 2
                        regs: Regs::None,
                        literal: None,
                        branch_offset: Some(1),
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 2,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x0e, // return-void
                        regs: Regs::None,
                        literal: None,
                        branch_offset: None,
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 3,
                    code_units: 6,
                    kind: InstructionKind::PackedSwitchPayload {
                        first_key: 1,
                        targets: vec![4, -2],
                    },
                },
            ],
            try_blocks: vec![],
            line_start: None,
            debug_events: vec![],
        };

        let opts = SmaliOptions {
            sequential_labels: true,
            ..SmaliOptions::default()
        };
        let mut out = String::new();
        write_method_body(&mut out, &module, TypeIdx(0), &method, &body, &opts).unwrap();
        assert!(out.contains("goto :goto_0"));
        assert!(out.contains("    :goto_0\n"));
        assert!(out.contains("    # .packed-switch 0x1\n"));
        assert!(out.contains("    #     +4\n"));
        assert!(out.contains("    #     -2\n"));
        assert!(out.contains("    # .end packed-switch\n"));
    }

    #[test]
    fn shared_packed_switch_payload_is_cloned() {
        let module = sample_module();
        let method = empty_method();
        let body = MethodBody {
            registers_size: 1,
            ins_size: 0,
            outs_size: 0,
            insns_size: 13,
            instructions: vec![
                DecodedInstruction {
                    address: 0,
                    code_units: 3,
                    kind: InstructionKind::Op {
                        opcode: OPCODE_PACKED_SWITCH,
                        regs: Regs::one(0),
                        literal: None,
                        branch_offset: Some(7), // -> 7
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 3,
                    code_units: 3,
                    kind: InstructionKind::Op {
                        opcode: OPCODE_PACKED_SWITCH,
                        regs: Regs::one(0),
                        literal: None,
                        branch_offset: Some(4), // -> 7 (shared)
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 6,
                    code_units: 1,
                    kind: InstructionKind::Op {
                        opcode: 0x0e, // return-void
                        regs: Regs::None,
                        literal: None,
                        branch_offset: None,
                        reference: None,
                        reference2: None,
                    },
                },
                DecodedInstruction {
                    address: 7,
                    code_units: 6,
                    kind: InstructionKind::PackedSwitchPayload {
                        first_key: 0,
                        targets: vec![6],
                    },
                },
            ],
            try_blocks: vec![],
            line_start: None,
            debug_events: vec![],
        };

        let mut out = String::new();
        write_method_body(
            &mut out,
            &module,
            TypeIdx(0),
            &method,
            &body,
            &SmaliOptions::default(),
        )
        .unwrap();
        assert!(out.contains(":pswitch_data_7"));
        assert!(out.contains(":pswitch_data_d"));
        assert_eq!(out.matches(".packed-switch 0x0").count(), 2);
    }

    #[test]
    fn array_data_suffixes_and_sign_extension() {
        let mut out = String::new();
        write_array_data_payload(&mut out, 1, &[0x7f, 0x80]);
        assert!(out.contains("0x7ft\n"));
        assert!(out.contains("-0x80t\n"));

        out.clear();
        write_array_data_payload(&mut out, 2, &[0xff, 0x7f, 0x00, 0x80]);
        assert!(out.contains("0x7fffs\n"));
        assert!(out.contains("-0x8000s\n"));
    }
}
