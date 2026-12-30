//! Dalvik bytecode instruction decoder covering all instruction formats and payloads.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::opcodes::{InstructionFormat, OpcodeInfo, ReferenceKind, opcode_info};
use crate::reader::Endian;
use crate::types::{
    CallSiteIdx, FieldIdx, MethodHandleIdx, MethodIdx, ProtoIdx, StringIdx, TypeIdx,
};

/// Register operand(s) carried by a decoded instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regs {
    /// Instruction takes no register operands.
    None,
    /// Explicit list of 1 to 5 registers (e.g., `F12x`, `F23x`, `F35c`, `F45cc`).
    List {
        /// Number of active registers in `regs` (`0..=5`).
        count: u8,
        /// Register numbers; entries at index `>= count` are zeroed.
        regs: [u16; 5],
    },
    /// Contiguous register range (`F3rc`, `F3rms`, `F3rmi`, `F4rcc`).
    Range {
        /// First register index (`CCCC`).
        start: u16,
        /// Number of registers in the range (`AA`).
        count: u16,
    },
}

impl Regs {
    /// Creates a 1-register operand list.
    #[must_use]
    pub const fn one(r: u16) -> Self {
        Self::List {
            count: 1,
            regs: [r, 0, 0, 0, 0],
        }
    }

    /// Creates a 2-register operand list.
    #[must_use]
    pub const fn two(a: u16, b: u16) -> Self {
        Self::List {
            count: 2,
            regs: [a, b, 0, 0, 0],
        }
    }

    /// Creates a 3-register operand list.
    #[must_use]
    pub const fn three(a: u16, b: u16, c: u16) -> Self {
        Self::List {
            count: 3,
            regs: [a, b, c, 0, 0],
        }
    }

    /// Returns the active register slice for [`Self::List`], or an empty slice otherwise.
    #[must_use]
    pub fn as_slice(&self) -> &[u16] {
        match self {
            Self::List { count, regs } => &regs[..(*count as usize).min(5)],
            Self::None | Self::Range { .. } => &[],
        }
    }
}

/// Typed pool reference operand carried by a decoded instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefOperand {
    /// Reference into `string_ids`.
    String(StringIdx),
    /// Reference into `type_ids`.
    Type(TypeIdx),
    /// Reference into `field_ids`.
    Field(FieldIdx),
    /// Reference into `method_ids`.
    Method(MethodIdx),
    /// Reference into `proto_ids`.
    Proto(ProtoIdx),
    /// Reference into `call_site_ids`.
    CallSite(CallSiteIdx),
    /// Reference into `method_handle_ids`.
    MethodHandle(MethodHandleIdx),
    /// Unresolved or ODEX-specific raw reference value paired with its kind.
    Raw(ReferenceKind, u32),
}

/// Decoded payload or instruction body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstructionKind {
    /// Standard (or ODEX-formatted) Dalvik instruction.
    Op {
        /// Opcode byte value (`0x00..=0xff`).
        opcode: u8,
        /// Register operand(s).
        regs: Regs,
        /// Sign-extended or pre-shifted immediate literal, if present.
        literal: Option<i64>,
        /// Relative branch or payload offset in 16-bit code units, if present.
        branch_offset: Option<i32>,
        /// Primary pool reference operand, if present.
        reference: Option<RefOperand>,
        /// Secondary pool reference operand (for `invoke-polymorphic*`), if present.
        reference2: Option<RefOperand>,
    },
    /// `packed-switch-payload` (`0x0100`).
    PackedSwitchPayload {
        /// First (lowest) switch key.
        first_key: i32,
        /// Relative branch target offsets (in 16-bit code units from the switch instruction).
        targets: Vec<i32>,
    },
    /// `sparse-switch-payload` (`0x0200`).
    SparseSwitchPayload {
        /// Sorted `(key, relative_target)` entries.
        entries: Vec<(i32, i32)>,
    },
    /// `fill-array-data-payload` (`0x0300`).
    FillArrayDataPayload {
        /// Width of each element in bytes.
        element_width: u16,
        /// Raw element bytes (`size * element_width`), excluding any trailing alignment pad byte.
        data: Vec<u8>,
    },
    /// Unused / unassigned opcode unit.
    Unknown {
        /// Raw 16-bit code unit value.
        raw_unit: u16,
    },
}

/// A single decoded Dalvik instruction or payload pseudo-instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInstruction {
    /// Offset from the start of the method's `insns` array, in 16-bit code units.
    pub address: u32,
    /// Total size of this instruction or payload in 16-bit code units.
    pub code_units: u32,
    /// Decoded opcode operands or payload contents.
    pub kind: InstructionKind,
}

#[inline]
fn read_u32_from_units(lo: u16, hi: u16) -> u32 {
    (u32::from(hi) << 16) | u32::from(lo)
}

#[inline]
fn read_i32_from_units(lo: u16, hi: u16) -> i32 {
    read_u32_from_units(lo, hi) as i32
}

#[inline]
fn read_i64_from_units(u0: u16, u1: u16, u2: u16, u3: u16) -> i64 {
    (u64::from(u0) | (u64::from(u1) << 16) | (u64::from(u2) << 32) | (u64::from(u3) << 48)) as i64
}

#[inline]
fn make_ref(kind: Option<ReferenceKind>, raw: u32) -> Option<RefOperand> {
    kind.map(|k| match k {
        ReferenceKind::String => RefOperand::String(StringIdx(raw)),
        ReferenceKind::Type => RefOperand::Type(TypeIdx(raw)),
        ReferenceKind::Field => RefOperand::Field(FieldIdx(raw)),
        ReferenceKind::Method => RefOperand::Method(MethodIdx(raw)),
        ReferenceKind::Proto => RefOperand::Proto(ProtoIdx(raw)),
        ReferenceKind::CallSite => RefOperand::CallSite(CallSiteIdx(raw)),
        ReferenceKind::MethodHandle => RefOperand::MethodHandle(MethodHandleIdx(raw)),
        other => RefOperand::Raw(other, raw),
    })
}

fn byte_offset(unit_index: usize) -> usize {
    unit_index.saturating_mul(2)
}

fn require_units(insns: &[u16], start: usize, needed: usize, label: &str) -> DexResult<()> {
    let available = insns.len().saturating_sub(start);
    if available < needed {
        return Err(DexError::at(
            DexErrorKind::InvalidInstruction,
            byte_offset(start),
            format!(
                "truncated {label} at code unit {start:#x}: need {needed} code units, have {available}"
            ),
        ));
    }
    Ok(())
}

fn decode_packed_switch_payload(insns: &[u16], start: usize) -> DexResult<DecodedInstruction> {
    require_units(insns, start, 4, "packed-switch-payload header")?;
    let size = usize::from(insns[start + 1]);
    let target_units = size.checked_mul(2).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "packed-switch-payload size overflow",
        )
    })?;
    let total_units = 4usize.checked_add(target_units).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "packed-switch-payload total length overflow",
        )
    })?;
    require_units(insns, start, total_units, "packed-switch-payload targets")?;
    let address = u32::try_from(start).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "instruction address exceeds u32",
        )
    })?;
    let code_units = u32::try_from(total_units).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "packed-switch-payload code_units exceeds u32",
        )
    })?;

    let first_key = read_i32_from_units(insns[start + 2], insns[start + 3]);
    let mut targets = Vec::with_capacity(size);
    for idx in 0..size {
        let base = start + 4 + idx * 2;
        targets.push(read_i32_from_units(insns[base], insns[base + 1]));
    }

    Ok(DecodedInstruction {
        address,
        code_units,
        kind: InstructionKind::PackedSwitchPayload { first_key, targets },
    })
}

fn decode_sparse_switch_payload(insns: &[u16], start: usize) -> DexResult<DecodedInstruction> {
    require_units(insns, start, 2, "sparse-switch-payload header")?;
    let size = usize::from(insns[start + 1]);
    let table_units = size.checked_mul(4).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "sparse-switch-payload size overflow",
        )
    })?;
    let total_units = 2usize.checked_add(table_units).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "sparse-switch-payload total length overflow",
        )
    })?;
    require_units(insns, start, total_units, "sparse-switch-payload entries")?;
    let address = u32::try_from(start).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "instruction address exceeds u32",
        )
    })?;
    let code_units = u32::try_from(total_units).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "sparse-switch-payload code_units exceeds u32",
        )
    })?;

    let keys_base = start + 2;
    let targets_base = keys_base + size * 2;
    let mut entries = Vec::with_capacity(size);
    for idx in 0..size {
        let key_off = keys_base + idx * 2;
        let tgt_off = targets_base + idx * 2;
        let key = read_i32_from_units(insns[key_off], insns[key_off + 1]);
        let target = read_i32_from_units(insns[tgt_off], insns[tgt_off + 1]);
        entries.push((key, target));
    }

    Ok(DecodedInstruction {
        address,
        code_units,
        kind: InstructionKind::SparseSwitchPayload { entries },
    })
}

fn decode_fill_array_data_payload(
    insns: &[u16],
    start: usize,
    endian: Endian,
) -> DexResult<DecodedInstruction> {
    require_units(insns, start, 4, "fill-array-data-payload header")?;
    let element_width = insns[start + 1];
    let size = read_u32_from_units(insns[start + 2], insns[start + 3]);

    let byte_len_u64 = u64::from(size)
        .checked_mul(u64::from(element_width))
        .ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                byte_offset(start),
                "fill-array-data-payload byte length overflow",
            )
        })?;
    let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "fill-array-data-payload byte length exceeds usize",
        )
    })?;
    let data_units = byte_len.div_ceil(2);
    let total_units = 4usize.checked_add(data_units).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "fill-array-data-payload total length overflow",
        )
    })?;
    require_units(insns, start, total_units, "fill-array-data-payload data")?;
    let address = u32::try_from(start).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "instruction address exceeds u32",
        )
    })?;
    let code_units = u32::try_from(total_units).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "fill-array-data-payload code_units exceeds u32",
        )
    })?;

    let mut data = Vec::with_capacity(data_units.saturating_mul(2));
    for &unit in &insns[start + 4..start + total_units] {
        let bytes = match endian {
            Endian::Little => unit.to_le_bytes(),
            Endian::Big => unit.to_be_bytes(),
        };
        data.extend_from_slice(&bytes);
    }
    data.truncate(byte_len);

    Ok(DecodedInstruction {
        address,
        code_units,
        kind: InstructionKind::FillArrayDataPayload {
            element_width,
            data,
        },
    })
}

fn decode_reg_list_35c(u0: u16, u2: u16, start: usize, format_name: &str) -> DexResult<Regs> {
    let count = ((u0 >> 12) & 0xf) as u8;
    if count > 5 {
        return Err(DexError::at(
            DexErrorKind::InvalidInstruction,
            byte_offset(start),
            format!("invalid register count {count} for {format_name} (max 5)"),
        ));
    }
    let g = (u0 >> 8) & 0xf;
    let c = u2 & 0xf;
    let d = (u2 >> 4) & 0xf;
    let e = (u2 >> 8) & 0xf;
    let f = (u2 >> 12) & 0xf;
    let all = [c, d, e, f, g];
    let mut regs = [0u16; 5];
    let active = usize::from(count);
    regs[..active].copy_from_slice(&all[..active]);
    Ok(Regs::List { count, regs })
}

fn decode_with_format(
    info: &OpcodeInfo,
    insns: &[u16],
    start: usize,
    endian: Endian,
) -> DexResult<DecodedInstruction> {
    let address = u32::try_from(start).map_err(|_| {
        DexError::at(
            DexErrorKind::Overflow,
            byte_offset(start),
            "instruction address exceeds u32",
        )
    })?;
    let u0 = insns[start];
    let opcode = (u0 & 0xff) as u8;

    if let Some(fixed_units) = info.format.code_units() {
        require_units(insns, start, fixed_units as usize, info.name)?;
    }

    let (code_units, kind) = match info.format {
        InstructionFormat::F10x => (
            1,
            InstructionKind::Op {
                opcode,
                regs: Regs::None,
                literal: None,
                branch_offset: None,
                reference: None,
                reference2: None,
            },
        ),
        InstructionFormat::F12x => {
            let a = (u0 >> 8) & 0xf;
            let b = (u0 >> 12) & 0xf;
            (
                1,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(a, b),
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F11n => {
            let a = (u0 >> 8) & 0xf;
            let lit4 = (((u0 >> 12) as i8) << 4) >> 4;
            (
                1,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(a),
                    literal: Some(i64::from(lit4)),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F11x => {
            let aa = (u0 >> 8) & 0xff;
            (
                1,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F10t => {
            let off = ((u0 >> 8) as i8) as i32;
            (
                1,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::None,
                    literal: None,
                    branch_offset: Some(off),
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F20t => {
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::None,
                    literal: None,
                    branch_offset: Some(i32::from(u1 as i16)),
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F20bc => {
            let u1 = insns[start + 1];
            let err_kind = (u0 >> 8) & 0xff;
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::None,
                    literal: Some(i64::from(err_kind)),
                    branch_offset: None,
                    reference: Some(RefOperand::Raw(
                        ReferenceKind::VerificationError,
                        u32::from(u1),
                    )),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F22x => {
            let aa = (u0 >> 8) & 0xff;
            let bbbb = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(aa, bbbb),
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F21t => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: None,
                    branch_offset: Some(i32::from(u1 as i16)),
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F21s => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: Some(i64::from(u1 as i16)),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F21ih => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let shifted = ((u1 as i16) as i32) << 16;
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: Some(i64::from(shifted)),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F21lh => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let shifted = ((u1 as i16) as i64) << 48;
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: Some(shifted),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F21c => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, u32::from(u1)),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F23x => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let bb = u1 & 0xff;
            let cc = u1 >> 8;
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::three(aa, bb, cc),
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F22b => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let bb = u1 & 0xff;
            let lit8 = (u1 >> 8) as i8;
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(aa, bb),
                    literal: Some(i64::from(lit8)),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F22t => {
            let a = (u0 >> 8) & 0xf;
            let b = (u0 >> 12) & 0xf;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(a, b),
                    literal: None,
                    branch_offset: Some(i32::from(u1 as i16)),
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F22s => {
            let a = (u0 >> 8) & 0xf;
            let b = (u0 >> 12) & 0xf;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(a, b),
                    literal: Some(i64::from(u1 as i16)),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F22c => {
            let a = (u0 >> 8) & 0xf;
            let b = (u0 >> 12) & 0xf;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(a, b),
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, u32::from(u1)),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F22cs => {
            let a = (u0 >> 8) & 0xf;
            let b = (u0 >> 12) & 0xf;
            let u1 = insns[start + 1];
            (
                2,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(a, b),
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Raw(ReferenceKind::FieldOffset, u32::from(u1))),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F30t => {
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::None,
                    literal: None,
                    branch_offset: Some(read_i32_from_units(u1, u2)),
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F32x => {
            let aaaa = insns[start + 1];
            let bbbb = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::two(aaaa, bbbb),
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F31i => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: Some(i64::from(read_i32_from_units(u1, u2))),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F31t => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: None,
                    branch_offset: Some(read_i32_from_units(u1, u2)),
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::F31c => {
            let aa = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, read_u32_from_units(u1, u2)),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F35c => {
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            let regs = decode_reg_list_35c(u0, u2, start, info.name)?;
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs,
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, u32::from(u1)),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F35ms => {
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            let regs = decode_reg_list_35c(u0, u2, start, info.name)?;
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs,
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Raw(ReferenceKind::VtableOffset, u32::from(u1))),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F35mi => {
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            let regs = decode_reg_list_35c(u0, u2, start, info.name)?;
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs,
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Raw(ReferenceKind::InlineIndex, u32::from(u1))),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F3rc => {
            let count = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let start_reg = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::Range {
                        start: start_reg,
                        count,
                    },
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, u32::from(u1)),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F3rms => {
            let count = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let start_reg = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::Range {
                        start: start_reg,
                        count,
                    },
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Raw(ReferenceKind::VtableOffset, u32::from(u1))),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F3rmi => {
            let count = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let start_reg = insns[start + 2];
            (
                3,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::Range {
                        start: start_reg,
                        count,
                    },
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Raw(ReferenceKind::InlineIndex, u32::from(u1))),
                    reference2: None,
                },
            )
        }
        InstructionFormat::F45cc => {
            let u1 = insns[start + 1];
            let u2 = insns[start + 2];
            let u3 = insns[start + 3];
            let regs = decode_reg_list_35c(u0, u2, start, info.name)?;
            (
                4,
                InstructionKind::Op {
                    opcode,
                    regs,
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, u32::from(u1)),
                    reference2: make_ref(info.ref2_kind, u32::from(u3)),
                },
            )
        }
        InstructionFormat::F4rcc => {
            let count = (u0 >> 8) & 0xff;
            let u1 = insns[start + 1];
            let start_reg = insns[start + 2];
            let u3 = insns[start + 3];
            (
                4,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::Range {
                        start: start_reg,
                        count,
                    },
                    literal: None,
                    branch_offset: None,
                    reference: make_ref(info.ref_kind, u32::from(u1)),
                    reference2: make_ref(info.ref2_kind, u32::from(u3)),
                },
            )
        }
        InstructionFormat::F51l => {
            let aa = (u0 >> 8) & 0xff;
            let val = read_i64_from_units(
                insns[start + 1],
                insns[start + 2],
                insns[start + 3],
                insns[start + 4],
            );
            (
                5,
                InstructionKind::Op {
                    opcode,
                    regs: Regs::one(aa),
                    literal: Some(val),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            )
        }
        InstructionFormat::PayloadPackedSwitch => {
            return decode_packed_switch_payload(insns, start);
        }
        InstructionFormat::PayloadSparseSwitch => {
            return decode_sparse_switch_payload(insns, start);
        }
        InstructionFormat::PayloadFillArrayData => {
            return decode_fill_array_data_payload(insns, start, endian);
        }
        InstructionFormat::Unused => (1, InstructionKind::Unknown { raw_unit: u0 }),
    };

    Ok(DecodedInstruction {
        address,
        code_units,
        kind,
    })
}

/// Decodes a Dalvik instruction stream (`code_item.insns`) into structured instructions.
///
/// Payload pseudo-instructions (`0x0100`, `0x0200`, `0x0300`) are recognized before
/// opcode-table lookup. `endian` controls how `fill-array-data-payload` 16-bit units
/// are converted back into raw element bytes.
pub fn decode_instructions(insns: &[u16], endian: Endian) -> DexResult<Vec<DecodedInstruction>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < insns.len() {
        let unit = insns[i];
        let decoded = match unit {
            0x0100 => decode_packed_switch_payload(insns, i)?,
            0x0200 => decode_sparse_switch_payload(insns, i)?,
            0x0300 => decode_fill_array_data_payload(insns, i, endian)?,
            _ => {
                let op = (unit & 0xff) as u8;
                decode_with_format(opcode_info(op), insns, i, endian)?
            }
        };
        let step = decoded.code_units as usize;
        out.push(decoded);
        i = i.checked_add(step).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                byte_offset(i),
                "instruction stream cursor overflow",
            )
        })?;
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn decode_one(insns: &[u16]) -> DecodedInstruction {
        let items = decode_instructions(insns, Endian::Little).unwrap();
        assert_eq!(items.len(), 1, "expected 1 instruction, got {items:?}");
        items.into_iter().next().unwrap()
    }

    fn odex_info(opcode: u8, name: &'static str, format: InstructionFormat) -> OpcodeInfo {
        OpcodeInfo {
            opcode,
            name,
            format,
            ref_kind: None,
            ref2_kind: None,
            sets_wide_register: false,
            is_branch: false,
            is_payload: false,
            is_odex: true,
            min_dex_version: 35,
        }
    }

    #[test]
    fn regs_helpers() {
        assert_eq!(Regs::None.as_slice(), &[]);
        assert_eq!(Regs::one(3).as_slice(), &[3]);
        assert_eq!(Regs::two(1, 2).as_slice(), &[1, 2]);
        assert_eq!(Regs::three(4, 5, 6).as_slice(), &[4, 5, 6]);
        assert_eq!(Regs::Range { start: 2, count: 4 }.as_slice(), &[]);
    }

    #[test]
    fn decode_1unit_formats() {
        // F10x: nop (0x00)
        assert_eq!(
            decode_one(&[0x0000]),
            DecodedInstruction {
                address: 0,
                code_units: 1,
                kind: InstructionKind::Op {
                    opcode: 0x00,
                    regs: Regs::None,
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            }
        );

        // F12x: move v3, v12
        assert_eq!(
            decode_one(&[0xc301]),
            DecodedInstruction {
                address: 0,
                code_units: 1,
                kind: InstructionKind::Op {
                    opcode: 0x01,
                    regs: Regs::two(3, 12),
                    literal: None,
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            }
        );

        // F11n: const/4 v2, -8 (0x8) and const/4 v1, +7 (0x7)
        assert_eq!(
            decode_one(&[0x8212]).kind,
            InstructionKind::Op {
                opcode: 0x12,
                regs: Regs::one(2),
                literal: Some(-8),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );
        assert_eq!(
            decode_one(&[0x7112]).kind,
            InstructionKind::Op {
                opcode: 0x12,
                regs: Regs::one(1),
                literal: Some(7),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F11x: return v15
        assert_eq!(
            decode_one(&[0x0f0f]).kind,
            InstructionKind::Op {
                opcode: 0x0f,
                regs: Regs::one(15),
                literal: None,
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F10t: goto -5 (0xfb)
        assert_eq!(
            decode_one(&[0xfb28]).kind,
            InstructionKind::Op {
                opcode: 0x28,
                regs: Regs::None,
                literal: None,
                branch_offset: Some(-5),
                reference: None,
                reference2: None,
            }
        );
    }

    #[test]
    fn decode_2unit_standard_formats() {
        // F20t: goto/16 -0x1234
        assert_eq!(
            decode_one(&[0x0029, (-0x1234i16) as u16]),
            DecodedInstruction {
                address: 0,
                code_units: 2,
                kind: InstructionKind::Op {
                    opcode: 0x29,
                    regs: Regs::None,
                    literal: None,
                    branch_offset: Some(-0x1234),
                    reference: None,
                    reference2: None,
                },
            }
        );

        // F22x: move/from16 v5, v300
        assert_eq!(
            decode_one(&[0x0502, 300]).kind,
            InstructionKind::Op {
                opcode: 0x02,
                regs: Regs::two(5, 300),
                literal: None,
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F21t: if-eqz v4, +12
        assert_eq!(
            decode_one(&[0x0438, 12]).kind,
            InstructionKind::Op {
                opcode: 0x38,
                regs: Regs::one(4),
                literal: None,
                branch_offset: Some(12),
                reference: None,
                reference2: None,
            }
        );

        // F21s: const/16 v1, -32768
        assert_eq!(
            decode_one(&[0x0113, 0x8000]).kind,
            InstructionKind::Op {
                opcode: 0x13,
                regs: Regs::one(1),
                literal: Some(-32768),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F21ih: const/high16 v0, 0x3f80 -> 0x3f800000
        assert_eq!(
            decode_one(&[0x0015, 0x3f80]).kind,
            InstructionKind::Op {
                opcode: 0x15,
                regs: Regs::one(0),
                literal: Some(0x3f80_0000),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );
        // F21ih: const/high16 v2, 0x8000 -> -0x80000000
        assert_eq!(
            decode_one(&[0x0215, 0x8000]).kind,
            InstructionKind::Op {
                opcode: 0x15,
                regs: Regs::one(2),
                literal: Some(i64::from(i32::MIN)),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F21lh: const-wide/high16 v0, 0x3ff0 -> 0x3ff0000000000000
        assert_eq!(
            decode_one(&[0x0019, 0x3ff0]).kind,
            InstructionKind::Op {
                opcode: 0x19,
                regs: Regs::one(0),
                literal: Some(0x3ff0_0000_0000_0000),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );
        // F21lh: const-wide/high16 v0, 0x8000 -> i64::MIN
        assert_eq!(
            decode_one(&[0x0019, 0x8000]).kind,
            InstructionKind::Op {
                opcode: 0x19,
                regs: Regs::one(0),
                literal: Some(i64::MIN),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F21c: const-string v1, string@0x42
        assert_eq!(
            decode_one(&[0x011a, 0x0042]).kind,
            InstructionKind::Op {
                opcode: 0x1a,
                regs: Regs::one(1),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::String(StringIdx(0x42))),
                reference2: None,
            }
        );

        // F23x: add-int v1, v2, v3
        assert_eq!(
            decode_one(&[0x0190, 0x0302]).kind,
            InstructionKind::Op {
                opcode: 0x90,
                regs: Regs::three(1, 2, 3),
                literal: None,
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F22b: add-int/lit8 v1, v2, -7 (0xf9)
        assert_eq!(
            decode_one(&[0x01d8, 0xf902]).kind,
            InstructionKind::Op {
                opcode: 0xd8,
                regs: Regs::two(1, 2),
                literal: Some(-7),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F22t: if-ne v2, v9, +0x20
        assert_eq!(
            decode_one(&[0x9233, 0x0020]).kind,
            InstructionKind::Op {
                opcode: 0x33,
                regs: Regs::two(2, 9),
                literal: None,
                branch_offset: Some(0x20),
                reference: None,
                reference2: None,
            }
        );

        // F22s: rsub-int v3, v4, -100
        assert_eq!(
            decode_one(&[0x43d1, (-100i16) as u16]).kind,
            InstructionKind::Op {
                opcode: 0xd1,
                regs: Regs::two(3, 4),
                literal: Some(-100),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F22c: iget v1, v2, field@0x0102
        assert_eq!(
            decode_one(&[0x2152, 0x0102]).kind,
            InstructionKind::Op {
                opcode: 0x52,
                regs: Regs::two(1, 2),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Field(FieldIdx(0x0102))),
                reference2: None,
            }
        );
    }

    #[test]
    fn decode_3unit_4unit_5unit_standard_formats() {
        // F30t: goto/32 -0x0002_0003
        let off = -0x0002_0003i32 as u32;
        assert_eq!(
            decode_one(&[0x002a, off as u16, (off >> 16) as u16]),
            DecodedInstruction {
                address: 0,
                code_units: 3,
                kind: InstructionKind::Op {
                    opcode: 0x2a,
                    regs: Regs::None,
                    literal: None,
                    branch_offset: Some(-0x0002_0003),
                    reference: None,
                    reference2: None,
                },
            }
        );

        // F32x: move/16 v1000, v2000
        assert_eq!(
            decode_one(&[0x0003, 1000, 2000]).kind,
            InstructionKind::Op {
                opcode: 0x03,
                regs: Regs::two(1000, 2000),
                literal: None,
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F31i: const v7, 0x12345678
        assert_eq!(
            decode_one(&[0x0714, 0x5678, 0x1234]).kind,
            InstructionKind::Op {
                opcode: 0x14,
                regs: Regs::one(7),
                literal: Some(0x1234_5678),
                branch_offset: None,
                reference: None,
                reference2: None,
            }
        );

        // F31t: packed-switch v3, +0x0001_0004
        assert_eq!(
            decode_one(&[0x032b, 0x0004, 0x0001]).kind,
            InstructionKind::Op {
                opcode: 0x2b,
                regs: Regs::one(3),
                literal: None,
                branch_offset: Some(0x0001_0004),
                reference: None,
                reference2: None,
            }
        );

        // F31c: const-string/jumbo v2, string@0x0003_0005
        assert_eq!(
            decode_one(&[0x021b, 0x0005, 0x0003]).kind,
            InstructionKind::Op {
                opcode: 0x1b,
                regs: Regs::one(2),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::String(StringIdx(0x0003_0005))),
                reference2: None,
            }
        );

        // F35c: invoke-virtual {v1, v2, v3, v4, v5}, method@0x1111
        // A=5, G=5, op=0x6e -> 0x556e; F=4, E=3, D=2, C=1 -> 0x4321
        assert_eq!(
            decode_one(&[0x556e, 0x1111, 0x4321]).kind,
            InstructionKind::Op {
                opcode: 0x6e,
                regs: Regs::List {
                    count: 5,
                    regs: [1, 2, 3, 4, 5],
                },
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Method(MethodIdx(0x1111))),
                reference2: None,
            }
        );

        // F35c with count=2 zeros unused slots: A=2, G=9, C=1, D=2
        assert_eq!(
            decode_one(&[0x296e, 0x0022, 0xfe21]).kind,
            InstructionKind::Op {
                opcode: 0x6e,
                regs: Regs::List {
                    count: 2,
                    regs: [1, 2, 0, 0, 0],
                },
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Method(MethodIdx(0x0022))),
                reference2: None,
            }
        );

        // F35c: invoke-custom (v038, CallSiteIdx)
        assert_eq!(
            decode_one(&[0x00fc, 0x0007, 0x0000]).kind,
            InstructionKind::Op {
                opcode: 0xfc,
                regs: Regs::List {
                    count: 0,
                    regs: [0; 5],
                },
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::CallSite(CallSiteIdx(7))),
                reference2: None,
            }
        );

        // F3rc: invoke-custom/range (v038, CallSiteIdx)
        assert_eq!(
            decode_one(&[0x04fd, 0x0009, 0x0010]).kind,
            InstructionKind::Op {
                opcode: 0xfd,
                regs: Regs::Range {
                    start: 0x10,
                    count: 4,
                },
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::CallSite(CallSiteIdx(9))),
                reference2: None,
            }
        );

        // F45cc: invoke-polymorphic (v038, MethodIdx + ProtoIdx)
        assert_eq!(
            decode_one(&[0x30fa, 0x0012, 0x0543, 0x0034]),
            DecodedInstruction {
                address: 0,
                code_units: 4,
                kind: InstructionKind::Op {
                    opcode: 0xfa,
                    regs: Regs::List {
                        count: 3,
                        regs: [3, 4, 5, 0, 0],
                    },
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Method(MethodIdx(0x12))),
                    reference2: Some(RefOperand::Proto(ProtoIdx(0x34))),
                },
            }
        );

        // F4rcc: invoke-polymorphic/range (v038, MethodIdx + ProtoIdx)
        assert_eq!(
            decode_one(&[0x06fb, 0x0021, 0x0008, 0x0043]),
            DecodedInstruction {
                address: 0,
                code_units: 4,
                kind: InstructionKind::Op {
                    opcode: 0xfb,
                    regs: Regs::Range { start: 8, count: 6 },
                    literal: None,
                    branch_offset: None,
                    reference: Some(RefOperand::Method(MethodIdx(0x21))),
                    reference2: Some(RefOperand::Proto(ProtoIdx(0x43))),
                },
            }
        );

        // F21c: const-method-handle & const-method-type (v039)
        assert_eq!(
            decode_one(&[0x02fe, 0x0005]).kind,
            InstructionKind::Op {
                opcode: 0xfe,
                regs: Regs::one(2),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::MethodHandle(MethodHandleIdx(5))),
                reference2: None,
            }
        );
        assert_eq!(
            decode_one(&[0x03ff, 0x0006]).kind,
            InstructionKind::Op {
                opcode: 0xff,
                regs: Regs::one(3),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Proto(ProtoIdx(6))),
                reference2: None,
            }
        );

        // F51l: const-wide v0, 0x0123_4567_89ab_cdef
        assert_eq!(
            decode_one(&[0x0018, 0xcdef, 0x89ab, 0x4567, 0x0123]),
            DecodedInstruction {
                address: 0,
                code_units: 5,
                kind: InstructionKind::Op {
                    opcode: 0x18,
                    regs: Regs::one(0),
                    literal: Some(0x0123_4567_89ab_cdef),
                    branch_offset: None,
                    reference: None,
                    reference2: None,
                },
            }
        );
    }

    #[test]
    fn decode_odex_formats_via_helper() {
        // F20bc
        let d = decode_with_format(
            &odex_info(0xed, "throw-verification-error", InstructionFormat::F20bc),
            &[0x03ed, 0x0044],
            0,
            Endian::Little,
        )
        .unwrap();
        assert_eq!(
            d.kind,
            InstructionKind::Op {
                opcode: 0xed,
                regs: Regs::None,
                literal: Some(3),
                branch_offset: None,
                reference: Some(RefOperand::Raw(ReferenceKind::VerificationError, 0x44)),
                reference2: None,
            }
        );

        // F22cs
        let d = decode_with_format(
            &odex_info(0xe3, "iget-quick", InstructionFormat::F22cs),
            &[0x21e3, 0x0018],
            0,
            Endian::Little,
        )
        .unwrap();
        assert_eq!(
            d.kind,
            InstructionKind::Op {
                opcode: 0xe3,
                regs: Regs::two(1, 2),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Raw(ReferenceKind::FieldOffset, 0x18)),
                reference2: None,
            }
        );

        // F35ms
        let d = decode_with_format(
            &odex_info(0xe9, "invoke-virtual-quick", InstructionFormat::F35ms),
            &[0x20e9, 0x000c, 0x0043],
            0,
            Endian::Little,
        )
        .unwrap();
        assert_eq!(
            d.kind,
            InstructionKind::Op {
                opcode: 0xe9,
                regs: Regs::two(3, 4),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Raw(ReferenceKind::VtableOffset, 0x0c)),
                reference2: None,
            }
        );

        // F35mi
        let d = decode_with_format(
            &odex_info(0xee, "execute-inline", InstructionFormat::F35mi),
            &[0x10ee, 0x0005, 0x0002],
            0,
            Endian::Little,
        )
        .unwrap();
        assert_eq!(
            d.kind,
            InstructionKind::Op {
                opcode: 0xee,
                regs: Regs::one(2),
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Raw(ReferenceKind::InlineIndex, 0x05)),
                reference2: None,
            }
        );

        // F3rms
        let d = decode_with_format(
            &odex_info(0xea, "invoke-virtual-quick/range", InstructionFormat::F3rms),
            &[0x03ea, 0x000e, 0x0005],
            0,
            Endian::Little,
        )
        .unwrap();
        assert_eq!(
            d.kind,
            InstructionKind::Op {
                opcode: 0xea,
                regs: Regs::Range { start: 5, count: 3 },
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Raw(ReferenceKind::VtableOffset, 0x0e)),
                reference2: None,
            }
        );

        // F3rmi
        let d = decode_with_format(
            &odex_info(0xef, "execute-inline/range", InstructionFormat::F3rmi),
            &[0x02ef, 0x0007, 0x000a],
            0,
            Endian::Little,
        )
        .unwrap();
        assert_eq!(
            d.kind,
            InstructionKind::Op {
                opcode: 0xef,
                regs: Regs::Range {
                    start: 0x0a,
                    count: 2
                },
                literal: None,
                branch_offset: None,
                reference: Some(RefOperand::Raw(ReferenceKind::InlineIndex, 0x07)),
                reference2: None,
            }
        );
    }

    #[test]
    fn decode_payloads_and_endianness() {
        // packed-switch-payload with 2 targets
        let packed = [
            0x0100, 2, 0x000a, 0x0000, // first_key = 10
            0x0005, 0x0000, // target 0 = 5
            0xfffc, 0xffff, // target 1 = -4
        ];
        assert_eq!(
            decode_one(&packed),
            DecodedInstruction {
                address: 0,
                code_units: 8,
                kind: InstructionKind::PackedSwitchPayload {
                    first_key: 10,
                    targets: vec![5, -4],
                },
            }
        );

        // sparse-switch-payload with 2 entries
        let sparse = [
            0x0200, 2, 0xffff, 0xffff, // key 0 = -1
            0x0064, 0x0000, // key 1 = 100
            0x0003, 0x0000, // target 0 = 3
            0x0009, 0x0000, // target 1 = 9
        ];
        assert_eq!(
            decode_one(&sparse),
            DecodedInstruction {
                address: 0,
                code_units: 10,
                kind: InstructionKind::SparseSwitchPayload {
                    entries: vec![(-1, 3), (100, 9)],
                },
            }
        );

        // fill-array-data-payload with odd byte length (width=1, size=3)
        let array = [0x0300, 1, 3, 0, 0x0201, 0x0003];
        let le = decode_instructions(&array, Endian::Little).unwrap();
        assert_eq!(
            le,
            vec![DecodedInstruction {
                address: 0,
                code_units: 6,
                kind: InstructionKind::FillArrayDataPayload {
                    element_width: 1,
                    data: vec![0x01, 0x02, 0x03],
                },
            }]
        );
        let be = decode_instructions(&array, Endian::Big).unwrap();
        assert_eq!(
            be,
            vec![DecodedInstruction {
                address: 0,
                code_units: 6,
                kind: InstructionKind::FillArrayDataPayload {
                    element_width: 1,
                    data: vec![0x02, 0x01, 0x00],
                },
            }]
        );
    }

    #[test]
    fn decode_unknown_and_stream_addresses() {
        let stream = [
            0x0000, // nop @ 0
            0x003e, // unused @ 1
            0x000e, // return-void @ 2
        ];
        let decoded = decode_instructions(&stream, Endian::Little).unwrap();
        assert_eq!(decoded.len(), 3);
        assert_eq!(decoded[0].address, 0);
        assert_eq!(decoded[1].address, 1);
        assert_eq!(
            decoded[1].kind,
            InstructionKind::Unknown { raw_unit: 0x003e }
        );
        assert_eq!(decoded[2].address, 2);
    }

    #[test]
    fn payload_check_precedes_opcode_lookup() {
        // 0x0100 has low byte 0x00 (nop), must decode as packed-switch-payload.
        let empty_packed = [0x0100, 0, 0, 0];
        assert_eq!(
            decode_one(&empty_packed).kind,
            InstructionKind::PackedSwitchPayload {
                first_key: 0,
                targets: vec![],
            }
        );
        // 0x0200 empty sparse-switch-payload.
        let empty_sparse = [0x0200, 0];
        assert_eq!(
            decode_one(&empty_sparse).kind,
            InstructionKind::SparseSwitchPayload { entries: vec![] }
        );
        // 0x0300 empty fill-array-data-payload.
        let empty_array = [0x0300, 4, 0, 0];
        assert_eq!(
            decode_one(&empty_array).kind,
            InstructionKind::FillArrayDataPayload {
                element_width: 4,
                data: vec![],
            }
        );
    }

    #[test]
    fn rejects_truncated_instructions_and_payloads() {
        let cases: &[&[u16]] = &[
            &[0x0029],                         // F20t missing u1
            &[0x0014, 0x0001],                 // F31i missing u2
            &[0x00fa, 0x0001, 0x0002],         // F45cc missing u3
            &[0x0018, 0x0001, 0x0002, 0x0003], // F51l missing u4
            &[0x0100, 0],                      // packed-switch header truncated
            &[0x0100, 1, 0, 0, 0],             // packed-switch target truncated
            &[0x0200],                         // sparse-switch header truncated
            &[0x0200, 1, 0, 0, 0],             // sparse-switch entries truncated
            &[0x0300, 4, 1],                   // fill-array-data header truncated
            &[0x0300, 4, 1, 0, 0x1111],        // fill-array-data data truncated
            &[0x606e, 0x0001, 0x0000],         // F35c count=6 > 5
        ];
        for (idx, case) in cases.iter().enumerate() {
            let err = decode_instructions(case, Endian::Little).unwrap_err();
            assert_eq!(
                err.kind,
                DexErrorKind::InvalidInstruction,
                "case {idx} produced unexpected error: {err}"
            );
        }
    }
}
