//! DEX `code_item` and try/catch handler parser.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::leb128::{read_sleb128, read_uleb128};
use crate::reader::{ByteReader, Endian};
use crate::types::TypeIdx;

/// A typed exception catch handler within a [`TryBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatchHandler {
    /// Exception type index into `type_ids`.
    pub type_idx: TypeIdx,
    /// Handler bytecode address in 16-bit code units.
    pub addr: u32,
}

/// A `try_item` paired with its decoded `encoded_catch_handler`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TryBlock {
    /// Start address of the protected range in 16-bit code units.
    pub start_addr: u32,
    /// Length of the protected range in 16-bit code units.
    pub insn_count: u16,
    /// Typed exception handlers in declaration order.
    pub handlers: Vec<CatchHandler>,
    /// Optional catch-all handler address in 16-bit code units.
    pub catch_all_addr: Option<u32>,
}

/// Decoded DEX `code_item`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawCodeItem {
    /// Number of registers used by this code item.
    pub registers_size: u16,
    /// Number of incoming argument words.
    pub ins_size: u16,
    /// Number of outgoing argument words.
    pub outs_size: u16,
    /// Number of `try_item` entries.
    pub tries_size: u16,
    /// File offset to the `debug_info_item`, or `0` if none.
    pub debug_info_off: u32,
    /// Raw 16-bit bytecode code units.
    pub insns: Vec<u16>,
    /// Decoded try/catch blocks.
    pub tries: Vec<TryBlock>,
}

/// Reads a `code_item` at `offset`.
pub fn read_code_item(bytes: &[u8], endian: Endian, offset: u32) -> DexResult<RawCodeItem> {
    let off = offset as usize;
    let mut r = ByteReader::with_pos(bytes, off, endian)?;
    let registers_size = r.read_u16()?;
    let ins_size = r.read_u16()?;
    let outs_size = r.read_u16()?;
    let tries_size = r.read_u16()?;
    let debug_info_off = r.read_u32()?;
    let insns_size = r.read_u32()?;

    let insns_bytes = (insns_size as usize).checked_mul(2).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            r.pos(),
            "code_item insns byte size overflow",
        )
    })?;
    if insns_bytes > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "code_item insns of {insns_size} units ({insns_bytes} bytes) exceeds remaining {} bytes",
                r.remaining()
            ),
        ));
    }

    let mut insns = Vec::with_capacity(insns_size as usize);
    for _ in 0..insns_size {
        insns.push(r.read_u16()?);
    }

    let mut tries = Vec::new();
    if tries_size > 0 {
        if (insns_size % 2) == 1 {
            let pad_pos = r.pos().checked_add(2).ok_or_else(|| {
                DexError::at(
                    DexErrorKind::Overflow,
                    r.pos(),
                    "code_item padding offset overflow",
                )
            })?;
            r.set_pos(pad_pos)?;
        }

        let tries_bytes = (tries_size as usize).checked_mul(8).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                r.pos(),
                "code_item tries byte size overflow",
            )
        })?;
        if tries_bytes > r.remaining() {
            return Err(DexError::at(
                DexErrorKind::UnexpectedEof,
                r.pos(),
                format!(
                    "code_item tries of {tries_size} entries ({tries_bytes} bytes) exceeds remaining {} bytes",
                    r.remaining()
                ),
            ));
        }

        let mut raw_tries = Vec::with_capacity(tries_size as usize);
        for _ in 0..tries_size {
            let start_addr = r.read_u32()?;
            let insn_count = r.read_u16()?;
            let handler_off = r.read_u16()?;
            raw_tries.push((start_addr, insn_count, handler_off));
        }

        let handlers_base = r.pos();
        tries.reserve(raw_tries.len());
        for (start_addr, insn_count, handler_off) in raw_tries {
            let handler_pos = handlers_base
                .checked_add(handler_off as usize)
                .ok_or_else(|| {
                    DexError::at(
                        DexErrorKind::Overflow,
                        handlers_base,
                        "try_item handler offset overflow",
                    )
                })?;
            let mut hr = ByteReader::with_pos(bytes, handler_pos, endian)?;
            let size = read_sleb128(&mut hr)?;
            let count = size.unsigned_abs() as usize;
            let min_bytes = count.checked_mul(2).ok_or_else(|| {
                DexError::at(
                    DexErrorKind::Overflow,
                    handler_pos,
                    "encoded_catch_handler count overflow",
                )
            })?;
            if min_bytes > hr.remaining() {
                return Err(DexError::at(
                    DexErrorKind::UnexpectedEof,
                    hr.pos(),
                    format!(
                        "encoded_catch_handler of {count} handlers requires at least {min_bytes} bytes, {} remaining",
                        hr.remaining()
                    ),
                ));
            }
            let mut handlers = Vec::with_capacity(count);
            for _ in 0..count {
                let type_idx = TypeIdx(read_uleb128(&mut hr)?);
                let addr = read_uleb128(&mut hr)?;
                handlers.push(CatchHandler { type_idx, addr });
            }
            let catch_all_addr = if size <= 0 {
                Some(read_uleb128(&mut hr)?)
            } else {
                None
            };
            tries.push(TryBlock {
                start_addr,
                insn_count,
                handlers,
                catch_all_addr,
            });
        }
    }

    Ok(RawCodeItem {
        registers_size,
        ins_size,
        outs_size,
        tries_size,
        debug_info_off,
        insns,
        tries,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn read_code_item_with_padding_and_handlers() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u16.to_le_bytes()); // registers_size
        buf.extend_from_slice(&2u16.to_le_bytes()); // ins_size
        buf.extend_from_slice(&1u16.to_le_bytes()); // outs_size
        buf.extend_from_slice(&2u16.to_le_bytes()); // tries_size
        buf.extend_from_slice(&0x90u32.to_le_bytes()); // debug_info_off
        buf.extend_from_slice(&3u32.to_le_bytes()); // insns_size (odd -> 2-byte pad)
        buf.extend_from_slice(&0x000Eu16.to_le_bytes());
        buf.extend_from_slice(&0x1234u16.to_le_bytes());
        buf.extend_from_slice(&0x5678u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // padding

        // try_item 0: handler_off = 1 (after list size byte)
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        // try_item 1: handler_off = 4
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());

        // encoded_catch_handler_list at handlers_base
        buf.push(2); // list size = 2 (offset 0)
        // handler 0 (offset 1): size = 1 typed handler (type 7, addr 2)
        buf.push(1);
        buf.push(7);
        buf.push(2);
        // handler 1 (offset 4): size = -1 (0x7f) -> 1 typed (type 8, addr 3) + catch_all 9
        buf.push(0x7f);
        buf.push(8);
        buf.push(3);
        buf.push(9);

        let ci = read_code_item(&buf, Endian::Little, 0).unwrap();
        assert_eq!(ci.registers_size, 4);
        assert_eq!(ci.ins_size, 2);
        assert_eq!(ci.outs_size, 1);
        assert_eq!(ci.tries_size, 2);
        assert_eq!(ci.debug_info_off, 0x90);
        assert_eq!(ci.insns, vec![0x000E, 0x1234, 0x5678]);
        assert_eq!(ci.tries.len(), 2);
        assert_eq!(
            ci.tries[0],
            TryBlock {
                start_addr: 0,
                insn_count: 2,
                handlers: vec![CatchHandler {
                    type_idx: TypeIdx(7),
                    addr: 2,
                }],
                catch_all_addr: None,
            }
        );
        assert_eq!(
            ci.tries[1],
            TryBlock {
                start_addr: 1,
                insn_count: 1,
                handlers: vec![CatchHandler {
                    type_idx: TypeIdx(8),
                    addr: 3,
                }],
                catch_all_addr: Some(9),
            }
        );
    }

    #[test]
    fn read_code_item_catch_all_only() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u16.to_le_bytes()); // registers
        buf.extend_from_slice(&0u16.to_le_bytes()); // ins
        buf.extend_from_slice(&0u16.to_le_bytes()); // outs
        buf.extend_from_slice(&1u16.to_le_bytes()); // tries
        buf.extend_from_slice(&0u32.to_le_bytes()); // debug_info_off
        buf.extend_from_slice(&2u32.to_le_bytes()); // insns_size (even -> no pad)
        buf.extend_from_slice(&0x0000u16.to_le_bytes());
        buf.extend_from_slice(&0x000Eu16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.push(1); // list size
        buf.push(0); // size 0 -> catch-all only
        buf.push(5); // catch_all_addr

        let ci = read_code_item(&buf, Endian::Little, 0).unwrap();
        assert_eq!(ci.tries[0].handlers, vec![]);
        assert_eq!(ci.tries[0].catch_all_addr, Some(5));
    }
}
