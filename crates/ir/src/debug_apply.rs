//! Debug metadata application as non-semantic variable name hints.

use std::collections::BTreeMap;

use dexutils_dex::debug_info::DebugEvent;
use dexutils_dex::model::{DexModule, MethodBody};

use crate::arena::SsaId;
use crate::type_solver::TypedSsaFunc;

#[derive(Debug, Clone, PartialEq, Eq)]
struct DebugLocalRange {
    reg: u16,
    start_addr: u32,
    end_addr: u32,
    name: String,
}

/// Attaches variable names from `body.debug_events` onto matching [`SsaVarInfo::name_hint`](crate::ssa::SsaVarInfo::name_hint) fields.
///
/// Names are applied strictly as advisory hints and never modify inferred types,
/// casts, SSA edges, or control-flow structure.
pub fn apply_debug_hints(typed: &mut TypedSsaFunc, body: &MethodBody, module: &DexModule) {
    if body.debug_events.is_empty() {
        return;
    }

    let ranges = build_debug_ranges(&body.debug_events, module);
    if ranges.is_empty() {
        return;
    }

    let mut by_reg: BTreeMap<u16, Vec<DebugLocalRange>> = BTreeMap::new();
    for range in ranges {
        by_reg.entry(range.reg).or_default().push(range);
    }

    let var_ids: Vec<SsaId> = typed.ssa.vars.ids().collect();
    for id in var_ids {
        let (orig_reg, def_offset, is_param, is_this) = {
            let Some(var) = typed.ssa.vars.get(id) else {
                continue;
            };
            let def_off = var
                .def_inst
                .and_then(|iid| typed.ssa.insts.get(iid))
                .map(|inst| inst.offset);
            (var.orig_reg, def_off, var.is_param, var.is_this)
        };

        if is_this {
            continue;
        }

        let Some(reg_ranges) = by_reg.get(&orig_reg) else {
            continue;
        };

        // Prefer a range covering the defining offset (or address 0 for parameters).
        let primary_addr = if is_param { Some(0) } else { def_offset };
        let mut matched = primary_addr.and_then(|addr| find_range_at(reg_ranges, addr));

        // Dalvik often emits StartLocal right after the defining instruction;
        // fall back to the earliest use offset of this SSA version.
        if matched.is_none()
            && let Some(use_insts) = typed.ssa.uses.get(&id)
        {
            let mut use_addrs: Vec<u32> = use_insts
                .iter()
                .filter_map(|iid| typed.ssa.insts.get(*iid).map(|inst| inst.offset))
                .collect();
            use_addrs.sort_unstable();
            for addr in use_addrs {
                if let Some(found) = find_range_at(reg_ranges, addr) {
                    matched = Some(found);
                    break;
                }
            }
        }

        if let Some(name) = matched
            && let Some(var) = typed.ssa.vars.get_mut(id)
        {
            var.name_hint = Some(name.to_string());
        }
    }
}

fn find_range_at(ranges: &[DebugLocalRange], addr: u32) -> Option<&str> {
    // Choose the latest starting range that covers `addr` (innermost active binding).
    ranges
        .iter()
        .rev()
        .find(|r| r.start_addr <= addr && addr < r.end_addr)
        .map(|r| r.name.as_str())
}

fn build_debug_ranges(events: &[DebugEvent], module: &DexModule) -> Vec<DebugLocalRange> {
    let mut completed = Vec::new();
    let mut active: BTreeMap<u16, (u32, String)> = BTreeMap::new();
    let mut last_ended: BTreeMap<u16, String> = BTreeMap::new();

    for event in events {
        match event {
            DebugEvent::StartLocal {
                addr,
                register,
                name_idx,
                ..
            } => {
                let Ok(reg) = u16::try_from(*register) else {
                    continue;
                };
                if let Some((start_addr, name)) = active.remove(&reg) {
                    completed.push(DebugLocalRange {
                        reg,
                        start_addr,
                        end_addr: (*addr).max(start_addr),
                        name: name.clone(),
                    });
                    last_ended.insert(reg, name);
                }
                let Some(idx) = name_idx else {
                    continue;
                };
                let Ok(raw_name) = module.string(*idx) else {
                    continue;
                };
                let name = raw_name.to_string_lossy();
                if is_valid_hint_name(&name) {
                    active.insert(reg, (*addr, name));
                }
            }
            DebugEvent::EndLocal { addr, register } => {
                let Ok(reg) = u16::try_from(*register) else {
                    continue;
                };
                if let Some((start_addr, name)) = active.remove(&reg) {
                    completed.push(DebugLocalRange {
                        reg,
                        start_addr,
                        end_addr: (*addr).max(start_addr),
                        name: name.clone(),
                    });
                    last_ended.insert(reg, name);
                }
            }
            DebugEvent::RestartLocal { addr, register } => {
                let Ok(reg) = u16::try_from(*register) else {
                    continue;
                };
                if active.contains_key(&reg) {
                    continue;
                }
                if let Some(name) = last_ended.get(&reg).cloned() {
                    active.insert(reg, (*addr, name));
                }
            }
            DebugEvent::SetPrologueEnd { .. }
            | DebugEvent::SetEpilogueBegin { .. }
            | DebugEvent::LineNumber { .. }
            | DebugEvent::SetSourceFile { .. } => {}
        }
    }

    for (reg, (start_addr, name)) in active {
        completed.push(DebugLocalRange {
            reg,
            start_addr,
            end_addr: u32::MAX,
            name,
        });
    }

    completed.sort_by_key(|r| (r.reg, r.start_addr, r.end_addr));
    completed
}

fn is_valid_hint_name(name: &str) -> bool {
    !name.is_empty() && !name.chars().any(char::is_control)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{Arena, ArenaIndex, BlockId, InstId, LocalId};
    use crate::diagnostics::DiagnosticSink;
    use crate::ssa::{SsaBlock, SsaFunc, SsaInst, SsaOp, SsaVarInfo};
    use crate::type_lattice::IrType;
    use dexutils_dex::model::DexProvenance;
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::StringIdx;
    use dexutils_dex::version::DexVersion;

    #[test]
    fn applies_names_without_mutating_types() {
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
            strings: vec![
                Mutf8String::from_str_lossy("count"),
                Mutf8String::from_str_lossy("label"),
            ],
            types: Vec::new(),
            protos: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        };

        let b0 = BlockId::from_raw(0);
        let mut vars = Arena::new();
        let v0 = SsaId::from_raw(0);
        let v1 = SsaId::from_raw(1);
        let mut insts = Arena::new();
        let i0 = insts.push(SsaInst {
            id: InstId::from_raw(0),
            offset: 0,
            line: None,
            op: SsaOp::Const {
                dst: v0,
                bits: 1,
                is_wide: false,
                is_high16: false,
            },
        });
        let i1 = insts.push(SsaInst {
            id: InstId::from_raw(1),
            offset: 2,
            line: None,
            op: SsaOp::Return {
                src: v0,
                is_wide: false,
                is_object: false,
            },
        });
        let i2 = insts.push(SsaInst {
            id: InstId::from_raw(2),
            offset: 4,
            line: None,
            op: SsaOp::ConstString {
                dst: v1,
                string_idx: StringIdx(1),
            },
        });

        vars.push(SsaVarInfo {
            id: v0,
            orig_reg: 0,
            local: LocalId::from_raw(0),
            def_block: b0,
            def_inst: Some(i0),
            is_param: false,
            is_this: false,
            name_hint: None,
        });
        vars.push(SsaVarInfo {
            id: v1,
            orig_reg: 0,
            local: LocalId::from_raw(1),
            def_block: b0,
            def_inst: Some(i2),
            is_param: false,
            is_this: false,
            name_hint: None,
        });

        let mut uses = BTreeMap::new();
        uses.insert(v0, vec![i1]);
        let mut blocks = BTreeMap::new();
        blocks.insert(
            b0,
            SsaBlock {
                id: b0,
                phis: Vec::new(),
                insts: vec![i0, i1, i2],
            },
        );
        let mut types = BTreeMap::new();
        types.insert(v0, IrType::Int);
        types.insert(v1, IrType::Ref("Ljava/lang/String;".to_string()));
        let expected_types = types.clone();

        let mut typed = TypedSsaFunc {
            ssa: SsaFunc {
                entry: b0,
                exit: b0,
                vars,
                insts,
                blocks,
                params: Vec::new(),
                uses,
                phi_uses: BTreeMap::new(),
                diagnostics: DiagnosticSink::new(),
            },
            types,
            use_casts: BTreeMap::new(),
            ret_casts: BTreeMap::new(),
            diagnostics: DiagnosticSink::new(),
        };

        let body = MethodBody {
            registers_size: 1,
            ins_size: 0,
            outs_size: 0,
            insns_size: 6,
            instructions: Vec::new(),
            try_blocks: Vec::new(),
            line_start: Some(1),
            debug_events: vec![
                DebugEvent::StartLocal {
                    addr: 1,
                    register: 0,
                    name_idx: Some(StringIdx(0)),
                    type_idx: None,
                    sig_idx: None,
                },
                DebugEvent::EndLocal {
                    addr: 3,
                    register: 0,
                },
                DebugEvent::StartLocal {
                    addr: 4,
                    register: 0,
                    name_idx: Some(StringIdx(1)),
                    type_idx: None,
                    sig_idx: None,
                },
            ],
        };

        apply_debug_hints(&mut typed, &body, &module);
        assert_eq!(typed.ssa.vars[v0].name_hint.as_deref(), Some("count"));
        assert_eq!(typed.ssa.vars[v1].name_hint.as_deref(), Some("label"));
        assert_eq!(typed.types, expected_types);
    }
}
