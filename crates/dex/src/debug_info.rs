//! DEX `debug_info_item` state-machine decoder.

use crate::error::{DexError, DexErrorKind, DexResult};
use crate::leb128::{read_sleb128, read_uleb128, read_uleb128p1};
use crate::reader::{ByteReader, Endian};
use crate::types::{StringIdx, TypeIdx};

const DBG_END_SEQUENCE: u8 = 0x00;
const DBG_ADVANCE_PC: u8 = 0x01;
const DBG_ADVANCE_LINE: u8 = 0x02;
const DBG_START_LOCAL: u8 = 0x03;
const DBG_START_LOCAL_EXTENDED: u8 = 0x04;
const DBG_END_LOCAL: u8 = 0x05;
const DBG_RESTART_LOCAL: u8 = 0x06;
const DBG_SET_PROLOGUE_END: u8 = 0x07;
const DBG_SET_EPILOGUE_BEGIN: u8 = 0x08;
const DBG_SET_FILE: u8 = 0x09;

const DBG_FIRST_SPECIAL: u8 = 0x0A;
const DBG_LINE_BASE: i64 = -4;
const DBG_LINE_RANGE: i64 = 15;

/// Decoded event emitted by the `debug_info_item` state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugEvent {
    /// Marks the end of the method prologue.
    SetPrologueEnd {
        /// Bytecode address in 16-bit code units.
        addr: u32,
    },
    /// Marks the start of the method epilogue.
    SetEpilogueBegin {
        /// Bytecode address in 16-bit code units.
        addr: u32,
    },
    /// Associates a source line number with a bytecode address.
    LineNumber {
        /// Bytecode address in 16-bit code units.
        addr: u32,
        /// Source line number.
        line: u32,
    },
    /// Changes the active source file name.
    SetSourceFile {
        /// Bytecode address in 16-bit code units.
        addr: u32,
        /// Source file index into `string_ids`, or `None` if unspecified.
        name_idx: Option<StringIdx>,
    },
    /// Starts a local variable binding.
    StartLocal {
        /// Bytecode address in 16-bit code units.
        addr: u32,
        /// Register holding the local variable.
        register: u32,
        /// Variable name index into `string_ids`, if present.
        name_idx: Option<StringIdx>,
        /// Variable type index into `type_ids`, if present.
        type_idx: Option<TypeIdx>,
        /// Generic signature index into `string_ids`, if present.
        sig_idx: Option<StringIdx>,
    },
    /// Ends a local variable binding.
    EndLocal {
        /// Bytecode address in 16-bit code units.
        addr: u32,
        /// Register holding the local variable.
        register: u32,
    },
    /// Restarts a previously ended local variable binding.
    RestartLocal {
        /// Bytecode address in 16-bit code units.
        addr: u32,
        /// Register holding the local variable.
        register: u32,
    },
}

/// Decoded DEX `debug_info_item`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DebugInfo {
    /// Initial value of the state machine's line register.
    pub line_start: u32,
    /// Parameter names (excluding `this`), indexed by parameter order.
    pub parameter_names: Vec<Option<StringIdx>>,
    /// Decoded debug events in stream order.
    pub events: Vec<DebugEvent>,
}

/// Reads and decodes a `debug_info_item` at `offset`, returning [`DebugInfo::default`]
/// if `offset == 0`.
pub fn read_debug_info(bytes: &[u8], endian: Endian, offset: u32) -> DexResult<DebugInfo> {
    if offset == 0 {
        return Ok(DebugInfo::default());
    }
    let mut r = ByteReader::with_pos(bytes, offset as usize, endian)?;
    let line_start = read_uleb128(&mut r)?;
    let params_size = read_uleb128(&mut r)? as usize;
    if params_size > r.remaining() {
        return Err(DexError::at(
            DexErrorKind::UnexpectedEof,
            r.pos(),
            format!(
                "debug_info_item declares {params_size} parameters, {} bytes remaining",
                r.remaining()
            ),
        ));
    }
    let mut parameter_names = Vec::with_capacity(params_size);
    for _ in 0..params_size {
        parameter_names.push(read_uleb128p1(&mut r)?.map(StringIdx));
    }

    let mut addr = 0u32;
    let mut line = i64::from(line_start);
    let mut events = Vec::new();

    loop {
        let opcode = r.read_u8()?;
        match opcode {
            DBG_END_SEQUENCE => break,
            DBG_ADVANCE_PC => {
                let diff = read_uleb128(&mut r)?;
                addr = addr.wrapping_add(diff);
            }
            DBG_ADVANCE_LINE => {
                let diff = read_sleb128(&mut r)?;
                line = line.wrapping_add(i64::from(diff));
            }
            DBG_START_LOCAL => {
                let register = read_uleb128(&mut r)?;
                let name_idx = read_uleb128p1(&mut r)?.map(StringIdx);
                let type_idx = read_uleb128p1(&mut r)?.map(TypeIdx);
                events.push(DebugEvent::StartLocal {
                    addr,
                    register,
                    name_idx,
                    type_idx,
                    sig_idx: None,
                });
            }
            DBG_START_LOCAL_EXTENDED => {
                let register = read_uleb128(&mut r)?;
                let name_idx = read_uleb128p1(&mut r)?.map(StringIdx);
                let type_idx = read_uleb128p1(&mut r)?.map(TypeIdx);
                let sig_idx = read_uleb128p1(&mut r)?.map(StringIdx);
                events.push(DebugEvent::StartLocal {
                    addr,
                    register,
                    name_idx,
                    type_idx,
                    sig_idx,
                });
            }
            DBG_END_LOCAL => {
                let register = read_uleb128(&mut r)?;
                events.push(DebugEvent::EndLocal { addr, register });
            }
            DBG_RESTART_LOCAL => {
                let register = read_uleb128(&mut r)?;
                events.push(DebugEvent::RestartLocal { addr, register });
            }
            DBG_SET_PROLOGUE_END => {
                events.push(DebugEvent::SetPrologueEnd { addr });
            }
            DBG_SET_EPILOGUE_BEGIN => {
                events.push(DebugEvent::SetEpilogueBegin { addr });
            }
            DBG_SET_FILE => {
                let name_idx = read_uleb128p1(&mut r)?.map(StringIdx);
                events.push(DebugEvent::SetSourceFile { addr, name_idx });
            }
            special => {
                let adjusted = i64::from(special - DBG_FIRST_SPECIAL);
                line = line.wrapping_add(DBG_LINE_BASE + (adjusted % DBG_LINE_RANGE));
                addr = addr.wrapping_add((adjusted / DBG_LINE_RANGE) as u32);
                events.push(DebugEvent::LineNumber {
                    addr,
                    line: line as u32,
                });
            }
        }
    }

    Ok(DebugInfo {
        line_start,
        parameter_names,
        events,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn decode_all_debug_opcodes() {
        assert_eq!(
            read_debug_info(&[], Endian::Little, 0).unwrap(),
            DebugInfo::default()
        );
        let buf = [
            0u8, // reserved offset 0
            10,  // line_start = 10
            2,   // 2 params
            0,   // param 0 = None
            6,   // param 1 = StringIdx(5)
            DBG_SET_FILE,
            4, // StringIdx(3)
            DBG_SET_PROLOGUE_END,
            // special opcode: adjusted = 19 -> line_diff = -4 + 4 = 0, addr_diff = 1
            DBG_FIRST_SPECIAL + 19,
            DBG_ADVANCE_PC,
            2, // addr = 3
            DBG_ADVANCE_LINE,
            0x7D, // sleb128 -3 -> line = 7
            DBG_START_LOCAL,
            1, // reg 1
            2, // StringIdx(1)
            3, // TypeIdx(2)
            DBG_START_LOCAL_EXTENDED,
            2, // reg 2
            0, // None
            4, // TypeIdx(3)
            5, // StringIdx(4)
            DBG_END_LOCAL,
            1,
            DBG_RESTART_LOCAL,
            1,
            DBG_SET_EPILOGUE_BEGIN,
            DBG_FIRST_SPECIAL + 4, // line_diff = 0 -> line 7, addr_diff = 0 -> addr 3
            DBG_END_SEQUENCE,
        ];
        let info = read_debug_info(&buf, Endian::Little, 1).unwrap();
        assert_eq!(info.line_start, 10);
        assert_eq!(info.parameter_names, vec![None, Some(StringIdx(5))]);
        assert_eq!(
            info.events,
            vec![
                DebugEvent::SetSourceFile {
                    addr: 0,
                    name_idx: Some(StringIdx(3)),
                },
                DebugEvent::SetPrologueEnd { addr: 0 },
                DebugEvent::LineNumber { addr: 1, line: 10 },
                DebugEvent::StartLocal {
                    addr: 3,
                    register: 1,
                    name_idx: Some(StringIdx(1)),
                    type_idx: Some(TypeIdx(2)),
                    sig_idx: None,
                },
                DebugEvent::StartLocal {
                    addr: 3,
                    register: 2,
                    name_idx: None,
                    type_idx: Some(TypeIdx(3)),
                    sig_idx: Some(StringIdx(4)),
                },
                DebugEvent::EndLocal {
                    addr: 3,
                    register: 1,
                },
                DebugEvent::RestartLocal {
                    addr: 3,
                    register: 1,
                },
                DebugEvent::SetEpilogueBegin { addr: 3 },
                DebugEvent::LineNumber { addr: 3, line: 7 },
            ]
        );
    }
}
