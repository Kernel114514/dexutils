//! Complete 256-entry standard Dalvik opcode table and instruction formats.

/// Dalvik bytecode instruction format.
///
/// The `21h` format is split into [`Self::F21ih`] (`const/high16`) and
/// [`Self::F21lh`] (`const-wide/high16`) because they shift the 16-bit literal
/// by 16 and 48 bits respectively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstructionFormat {
    /// `ØØ|op` (1 code unit, no operands).
    F10x,
    /// `B|A|op` (1 code unit, two 4-bit registers).
    F12x,
    /// `B|A|op` (1 code unit, 4-bit register and sign-extended 4-bit literal).
    F11n,
    /// `AA|op` (1 code unit, one 8-bit register).
    F11x,
    /// `AA|op` (1 code unit, 8-bit signed branch offset).
    F10t,
    /// `ØØ|op AAAA` (2 code units, 16-bit signed branch offset).
    F20t,
    /// `AA|op BBBB` (2 code units, odex verification error and index).
    F20bc,
    /// `AA|op BBBB` (2 code units, 8-bit register and 16-bit register).
    F22x,
    /// `AA|op BBBB` (2 code units, 8-bit register and 16-bit branch offset).
    F21t,
    /// `AA|op BBBB` (2 code units, 8-bit register and sign-extended 16-bit literal).
    F21s,
    /// `AA|op BBBB` (2 code units, `const/high16`: `BBBB << 16`).
    F21ih,
    /// `AA|op BBBB` (2 code units, `const-wide/high16`: `BBBB << 48`).
    F21lh,
    /// `AA|op BBBB` (2 code units, 8-bit register and 16-bit pool reference).
    F21c,
    /// `AA|op CC|BB` (2 code units, three 8-bit registers).
    F23x,
    /// `AA|op CC|BB` (2 code units, two 8-bit registers and sign-extended 8-bit literal).
    F22b,
    /// `B|A|op CCCC` (2 code units, two 4-bit registers and 16-bit branch offset).
    F22t,
    /// `B|A|op CCCC` (2 code units, two 4-bit registers and sign-extended 16-bit literal).
    F22s,
    /// `B|A|op CCCC` (2 code units, two 4-bit registers and 16-bit pool reference).
    F22c,
    /// `B|A|op CCCC` (2 code units, odex two 4-bit registers and field offset).
    F22cs,
    /// `ØØ|op AAAAlo AAAAhi` (3 code units, 32-bit signed branch offset).
    F30t,
    /// `ØØ|op AAAA BBBB` (3 code units, two 16-bit registers).
    F32x,
    /// `AA|op BBBBlo BBBBhi` (3 code units, 8-bit register and 32-bit literal).
    F31i,
    /// `AA|op BBBBlo BBBBhi` (3 code units, 8-bit register and 32-bit payload offset).
    F31t,
    /// `AA|op BBBBlo BBBBhi` (3 code units, 8-bit register and 32-bit pool reference).
    F31c,
    /// `A|G|op BBBB F|E|D|C` (3 code units, 0..=5 4-bit registers and 16-bit reference).
    F35c,
    /// `A|G|op BBBB F|E|D|C` (3 code units, odex vtable offset call).
    F35ms,
    /// `A|G|op BBBB F|E|D|C` (3 code units, odex inline call).
    F35mi,
    /// `AA|op BBBB CCCC` (3 code units, register range and 16-bit reference).
    F3rc,
    /// `AA|op BBBB CCCC` (3 code units, odex vtable offset range call).
    F3rms,
    /// `AA|op BBBB CCCC` (3 code units, odex inline range call).
    F3rmi,
    /// `A|G|op BBBB F|E|D|C HHHH` (4 code units, 0..=5 4-bit registers and two 16-bit references).
    F45cc,
    /// `AA|op BBBB CCCC HHHH` (4 code units, register range and two 16-bit references).
    F4rcc,
    /// `AA|op BBBBlo BBBB BBBB BBBBhi` (5 code units, 8-bit register and 64-bit literal).
    F51l,
    /// Variable-length `packed-switch-payload` (`0x0100`).
    PayloadPackedSwitch,
    /// Variable-length `sparse-switch-payload` (`0x0200`).
    PayloadSparseSwitch,
    /// Variable-length `fill-array-data-payload` (`0x0300`).
    PayloadFillArrayData,
    /// Unused / unassigned opcode slot.
    Unused,
}

impl InstructionFormat {
    /// Returns the fixed size in 16-bit code units for non-payload formats.
    #[must_use]
    pub const fn code_units(self) -> Option<u32> {
        match self {
            Self::F10x | Self::F12x | Self::F11n | Self::F11x | Self::F10t => Some(1),
            Self::F20t
            | Self::F20bc
            | Self::F22x
            | Self::F21t
            | Self::F21s
            | Self::F21ih
            | Self::F21lh
            | Self::F21c
            | Self::F23x
            | Self::F22b
            | Self::F22t
            | Self::F22s
            | Self::F22c
            | Self::F22cs => Some(2),
            Self::F30t
            | Self::F32x
            | Self::F31i
            | Self::F31t
            | Self::F31c
            | Self::F35c
            | Self::F35ms
            | Self::F35mi
            | Self::F3rc
            | Self::F3rms
            | Self::F3rmi => Some(3),
            Self::F45cc | Self::F4rcc => Some(4),
            Self::F51l => Some(5),
            Self::PayloadPackedSwitch
            | Self::PayloadSparseSwitch
            | Self::PayloadFillArrayData
            | Self::Unused => None,
        }
    }
}

/// Kind of indexed reference carried by an instruction operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReferenceKind {
    /// Index into `string_ids`.
    String,
    /// Index into `type_ids`.
    Type,
    /// Index into `field_ids`.
    Field,
    /// Index into `method_ids`.
    Method,
    /// Index into `proto_ids`.
    Proto,
    /// Index into `call_site_ids`.
    CallSite,
    /// Index into `method_handle_ids`.
    MethodHandle,
    /// ODEX vtable offset.
    VtableOffset,
    /// ODEX instance field byte offset.
    FieldOffset,
    /// ODEX inline method table index.
    InlineIndex,
    /// ODEX verification error kind.
    VerificationError,
}

/// Static metadata for a single Dalvik opcode byte (`0x00..=0xff`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpcodeInfo {
    /// Opcode byte value (`0x00..=0xff`).
    pub opcode: u8,
    /// Canonical Dalvik mnemonic (or `"unused"` for unassigned slots).
    pub name: &'static str,
    /// Encoding format.
    pub format: InstructionFormat,
    /// Primary indexed reference kind, if any.
    pub ref_kind: Option<ReferenceKind>,
    /// Secondary indexed reference kind (used by `invoke-polymorphic*`), if any.
    pub ref2_kind: Option<ReferenceKind>,
    /// Whether this instruction writes a 64-bit wide register pair.
    pub sets_wide_register: bool,
    /// Whether this instruction has a relative code-unit offset operand
    /// (`goto*`, `if-*`, `packed-switch`, `sparse-switch`, `fill-array-data`).
    pub is_branch: bool,
    /// Whether this entry represents a variable-length payload pseudo-instruction.
    pub is_payload: bool,
    /// Whether this opcode is ODEX-only (always `false` for standard DEX opcodes).
    pub is_odex: bool,
    /// Minimum DEX format version that introduced this opcode (`0` for unused slots).
    pub min_dex_version: u32,
}

const fn op(opcode: u8, name: &'static str, format: InstructionFormat) -> OpcodeInfo {
    OpcodeInfo {
        opcode,
        name,
        format,
        ref_kind: None,
        ref2_kind: None,
        sets_wide_register: false,
        is_branch: false,
        is_payload: false,
        is_odex: false,
        min_dex_version: 35,
    }
}

const fn op_wide(opcode: u8, name: &'static str, format: InstructionFormat) -> OpcodeInfo {
    OpcodeInfo {
        sets_wide_register: true,
        ..op(opcode, name, format)
    }
}

const fn op_branch(opcode: u8, name: &'static str, format: InstructionFormat) -> OpcodeInfo {
    OpcodeInfo {
        is_branch: true,
        ..op(opcode, name, format)
    }
}

const fn op_ref(
    opcode: u8,
    name: &'static str,
    format: InstructionFormat,
    ref_kind: ReferenceKind,
) -> OpcodeInfo {
    OpcodeInfo {
        ref_kind: Some(ref_kind),
        ..op(opcode, name, format)
    }
}

const fn op_ref_wide(
    opcode: u8,
    name: &'static str,
    format: InstructionFormat,
    ref_kind: ReferenceKind,
) -> OpcodeInfo {
    OpcodeInfo {
        ref_kind: Some(ref_kind),
        sets_wide_register: true,
        ..op(opcode, name, format)
    }
}

const fn op_ver(
    opcode: u8,
    name: &'static str,
    format: InstructionFormat,
    ref_kind: ReferenceKind,
    ref2_kind: Option<ReferenceKind>,
    min_dex_version: u32,
) -> OpcodeInfo {
    OpcodeInfo {
        opcode,
        name,
        format,
        ref_kind: Some(ref_kind),
        ref2_kind,
        sets_wide_register: false,
        is_branch: false,
        is_payload: false,
        is_odex: false,
        min_dex_version,
    }
}

const fn unused(opcode: u8) -> OpcodeInfo {
    OpcodeInfo {
        opcode,
        name: "unused",
        format: InstructionFormat::Unused,
        ref_kind: None,
        ref2_kind: None,
        sets_wide_register: false,
        is_branch: false,
        is_payload: false,
        is_odex: false,
        min_dex_version: 0,
    }
}

/// Complete 256-entry standard Dalvik opcode table indexed by opcode byte.
pub const OPCODE_TABLE: [OpcodeInfo; 256] = {
    use InstructionFormat::*;
    use ReferenceKind::*;
    [
        // 0x00..=0x0f
        op(0x00, "nop", F10x),
        op(0x01, "move", F12x),
        op(0x02, "move/from16", F22x),
        op(0x03, "move/16", F32x),
        op_wide(0x04, "move-wide", F12x),
        op_wide(0x05, "move-wide/from16", F22x),
        op_wide(0x06, "move-wide/16", F32x),
        op(0x07, "move-object", F12x),
        op(0x08, "move-object/from16", F22x),
        op(0x09, "move-object/16", F32x),
        op(0x0a, "move-result", F11x),
        op_wide(0x0b, "move-result-wide", F11x),
        op(0x0c, "move-result-object", F11x),
        op(0x0d, "move-exception", F11x),
        op(0x0e, "return-void", F10x),
        op(0x0f, "return", F11x),
        // 0x10..=0x1f
        op(0x10, "return-wide", F11x),
        op(0x11, "return-object", F11x),
        op(0x12, "const/4", F11n),
        op(0x13, "const/16", F21s),
        op(0x14, "const", F31i),
        op(0x15, "const/high16", F21ih),
        op_wide(0x16, "const-wide/16", F21s),
        op_wide(0x17, "const-wide/32", F31i),
        op_wide(0x18, "const-wide", F51l),
        op_wide(0x19, "const-wide/high16", F21lh),
        op_ref(0x1a, "const-string", F21c, String),
        op_ref(0x1b, "const-string/jumbo", F31c, String),
        op_ref(0x1c, "const-class", F21c, Type),
        op(0x1d, "monitor-enter", F11x),
        op(0x1e, "monitor-exit", F11x),
        op_ref(0x1f, "check-cast", F21c, Type),
        // 0x20..=0x2f
        op_ref(0x20, "instance-of", F22c, Type),
        op(0x21, "array-length", F12x),
        op_ref(0x22, "new-instance", F21c, Type),
        op_ref(0x23, "new-array", F22c, Type),
        op_ref(0x24, "filled-new-array", F35c, Type),
        op_ref(0x25, "filled-new-array/range", F3rc, Type),
        op_branch(0x26, "fill-array-data", F31t),
        op(0x27, "throw", F11x),
        op_branch(0x28, "goto", F10t),
        op_branch(0x29, "goto/16", F20t),
        op_branch(0x2a, "goto/32", F30t),
        op_branch(0x2b, "packed-switch", F31t),
        op_branch(0x2c, "sparse-switch", F31t),
        op(0x2d, "cmpl-float", F23x),
        op(0x2e, "cmpg-float", F23x),
        op(0x2f, "cmpl-double", F23x),
        // 0x30..=0x3f
        op(0x30, "cmpg-double", F23x),
        op(0x31, "cmp-long", F23x),
        op_branch(0x32, "if-eq", F22t),
        op_branch(0x33, "if-ne", F22t),
        op_branch(0x34, "if-lt", F22t),
        op_branch(0x35, "if-ge", F22t),
        op_branch(0x36, "if-gt", F22t),
        op_branch(0x37, "if-le", F22t),
        op_branch(0x38, "if-eqz", F21t),
        op_branch(0x39, "if-nez", F21t),
        op_branch(0x3a, "if-ltz", F21t),
        op_branch(0x3b, "if-gez", F21t),
        op_branch(0x3c, "if-gtz", F21t),
        op_branch(0x3d, "if-lez", F21t),
        unused(0x3e),
        unused(0x3f),
        // 0x40..=0x4f
        unused(0x40),
        unused(0x41),
        unused(0x42),
        unused(0x43),
        op(0x44, "aget", F23x),
        op_wide(0x45, "aget-wide", F23x),
        op(0x46, "aget-object", F23x),
        op(0x47, "aget-boolean", F23x),
        op(0x48, "aget-byte", F23x),
        op(0x49, "aget-char", F23x),
        op(0x4a, "aget-short", F23x),
        op(0x4b, "aput", F23x),
        op(0x4c, "aput-wide", F23x),
        op(0x4d, "aput-object", F23x),
        op(0x4e, "aput-boolean", F23x),
        op(0x4f, "aput-byte", F23x),
        // 0x50..=0x5f
        op(0x50, "aput-char", F23x),
        op(0x51, "aput-short", F23x),
        op_ref(0x52, "iget", F22c, Field),
        op_ref_wide(0x53, "iget-wide", F22c, Field),
        op_ref(0x54, "iget-object", F22c, Field),
        op_ref(0x55, "iget-boolean", F22c, Field),
        op_ref(0x56, "iget-byte", F22c, Field),
        op_ref(0x57, "iget-char", F22c, Field),
        op_ref(0x58, "iget-short", F22c, Field),
        op_ref(0x59, "iput", F22c, Field),
        op_ref(0x5a, "iput-wide", F22c, Field),
        op_ref(0x5b, "iput-object", F22c, Field),
        op_ref(0x5c, "iput-boolean", F22c, Field),
        op_ref(0x5d, "iput-byte", F22c, Field),
        op_ref(0x5e, "iput-char", F22c, Field),
        op_ref(0x5f, "iput-short", F22c, Field),
        // 0x60..=0x6f
        op_ref(0x60, "sget", F21c, Field),
        op_ref_wide(0x61, "sget-wide", F21c, Field),
        op_ref(0x62, "sget-object", F21c, Field),
        op_ref(0x63, "sget-boolean", F21c, Field),
        op_ref(0x64, "sget-byte", F21c, Field),
        op_ref(0x65, "sget-char", F21c, Field),
        op_ref(0x66, "sget-short", F21c, Field),
        op_ref(0x67, "sput", F21c, Field),
        op_ref(0x68, "sput-wide", F21c, Field),
        op_ref(0x69, "sput-object", F21c, Field),
        op_ref(0x6a, "sput-boolean", F21c, Field),
        op_ref(0x6b, "sput-byte", F21c, Field),
        op_ref(0x6c, "sput-char", F21c, Field),
        op_ref(0x6d, "sput-short", F21c, Field),
        op_ref(0x6e, "invoke-virtual", F35c, Method),
        op_ref(0x6f, "invoke-super", F35c, Method),
        // 0x70..=0x7f
        op_ref(0x70, "invoke-direct", F35c, Method),
        op_ref(0x71, "invoke-static", F35c, Method),
        op_ref(0x72, "invoke-interface", F35c, Method),
        unused(0x73),
        op_ref(0x74, "invoke-virtual/range", F3rc, Method),
        op_ref(0x75, "invoke-super/range", F3rc, Method),
        op_ref(0x76, "invoke-direct/range", F3rc, Method),
        op_ref(0x77, "invoke-static/range", F3rc, Method),
        op_ref(0x78, "invoke-interface/range", F3rc, Method),
        unused(0x79),
        unused(0x7a),
        op(0x7b, "neg-int", F12x),
        op(0x7c, "not-int", F12x),
        op_wide(0x7d, "neg-long", F12x),
        op_wide(0x7e, "not-long", F12x),
        op(0x7f, "neg-float", F12x),
        // 0x80..=0x8f
        op_wide(0x80, "neg-double", F12x),
        op_wide(0x81, "int-to-long", F12x),
        op(0x82, "int-to-float", F12x),
        op_wide(0x83, "int-to-double", F12x),
        op(0x84, "long-to-int", F12x),
        op(0x85, "long-to-float", F12x),
        op_wide(0x86, "long-to-double", F12x),
        op(0x87, "float-to-int", F12x),
        op_wide(0x88, "float-to-long", F12x),
        op_wide(0x89, "float-to-double", F12x),
        op(0x8a, "double-to-int", F12x),
        op_wide(0x8b, "double-to-long", F12x),
        op(0x8c, "double-to-float", F12x),
        op(0x8d, "int-to-byte", F12x),
        op(0x8e, "int-to-char", F12x),
        op(0x8f, "int-to-short", F12x),
        // 0x90..=0x9f
        op(0x90, "add-int", F23x),
        op(0x91, "sub-int", F23x),
        op(0x92, "mul-int", F23x),
        op(0x93, "div-int", F23x),
        op(0x94, "rem-int", F23x),
        op(0x95, "and-int", F23x),
        op(0x96, "or-int", F23x),
        op(0x97, "xor-int", F23x),
        op(0x98, "shl-int", F23x),
        op(0x99, "shr-int", F23x),
        op(0x9a, "ushr-int", F23x),
        op_wide(0x9b, "add-long", F23x),
        op_wide(0x9c, "sub-long", F23x),
        op_wide(0x9d, "mul-long", F23x),
        op_wide(0x9e, "div-long", F23x),
        op_wide(0x9f, "rem-long", F23x),
        // 0xa0..=0xaf
        op_wide(0xa0, "and-long", F23x),
        op_wide(0xa1, "or-long", F23x),
        op_wide(0xa2, "xor-long", F23x),
        op_wide(0xa3, "shl-long", F23x),
        op_wide(0xa4, "shr-long", F23x),
        op_wide(0xa5, "ushr-long", F23x),
        op(0xa6, "add-float", F23x),
        op(0xa7, "sub-float", F23x),
        op(0xa8, "mul-float", F23x),
        op(0xa9, "div-float", F23x),
        op(0xaa, "rem-float", F23x),
        op_wide(0xab, "add-double", F23x),
        op_wide(0xac, "sub-double", F23x),
        op_wide(0xad, "mul-double", F23x),
        op_wide(0xae, "div-double", F23x),
        op_wide(0xaf, "rem-double", F23x),
        // 0xb0..=0xbf
        op(0xb0, "add-int/2addr", F12x),
        op(0xb1, "sub-int/2addr", F12x),
        op(0xb2, "mul-int/2addr", F12x),
        op(0xb3, "div-int/2addr", F12x),
        op(0xb4, "rem-int/2addr", F12x),
        op(0xb5, "and-int/2addr", F12x),
        op(0xb6, "or-int/2addr", F12x),
        op(0xb7, "xor-int/2addr", F12x),
        op(0xb8, "shl-int/2addr", F12x),
        op(0xb9, "shr-int/2addr", F12x),
        op(0xba, "ushr-int/2addr", F12x),
        op_wide(0xbb, "add-long/2addr", F12x),
        op_wide(0xbc, "sub-long/2addr", F12x),
        op_wide(0xbd, "mul-long/2addr", F12x),
        op_wide(0xbe, "div-long/2addr", F12x),
        op_wide(0xbf, "rem-long/2addr", F12x),
        // 0xc0..=0xcf
        op_wide(0xc0, "and-long/2addr", F12x),
        op_wide(0xc1, "or-long/2addr", F12x),
        op_wide(0xc2, "xor-long/2addr", F12x),
        op_wide(0xc3, "shl-long/2addr", F12x),
        op_wide(0xc4, "shr-long/2addr", F12x),
        op_wide(0xc5, "ushr-long/2addr", F12x),
        op(0xc6, "add-float/2addr", F12x),
        op(0xc7, "sub-float/2addr", F12x),
        op(0xc8, "mul-float/2addr", F12x),
        op(0xc9, "div-float/2addr", F12x),
        op(0xca, "rem-float/2addr", F12x),
        op_wide(0xcb, "add-double/2addr", F12x),
        op_wide(0xcc, "sub-double/2addr", F12x),
        op_wide(0xcd, "mul-double/2addr", F12x),
        op_wide(0xce, "div-double/2addr", F12x),
        op_wide(0xcf, "rem-double/2addr", F12x),
        // 0xd0..=0xdf
        op(0xd0, "add-int/lit16", F22s),
        op(0xd1, "rsub-int", F22s),
        op(0xd2, "mul-int/lit16", F22s),
        op(0xd3, "div-int/lit16", F22s),
        op(0xd4, "rem-int/lit16", F22s),
        op(0xd5, "and-int/lit16", F22s),
        op(0xd6, "or-int/lit16", F22s),
        op(0xd7, "xor-int/lit16", F22s),
        op(0xd8, "add-int/lit8", F22b),
        op(0xd9, "rsub-int/lit8", F22b),
        op(0xda, "mul-int/lit8", F22b),
        op(0xdb, "div-int/lit8", F22b),
        op(0xdc, "rem-int/lit8", F22b),
        op(0xdd, "and-int/lit8", F22b),
        op(0xde, "or-int/lit8", F22b),
        op(0xdf, "xor-int/lit8", F22b),
        // 0xe0..=0xef
        op(0xe0, "shl-int/lit8", F22b),
        op(0xe1, "shr-int/lit8", F22b),
        op(0xe2, "ushr-int/lit8", F22b),
        unused(0xe3),
        unused(0xe4),
        unused(0xe5),
        unused(0xe6),
        unused(0xe7),
        unused(0xe8),
        unused(0xe9),
        unused(0xea),
        unused(0xeb),
        unused(0xec),
        unused(0xed),
        unused(0xee),
        unused(0xef),
        // 0xf0..=0xff
        unused(0xf0),
        unused(0xf1),
        unused(0xf2),
        unused(0xf3),
        unused(0xf4),
        unused(0xf5),
        unused(0xf6),
        unused(0xf7),
        unused(0xf8),
        unused(0xf9),
        op_ver(0xfa, "invoke-polymorphic", F45cc, Method, Some(Proto), 38),
        op_ver(
            0xfb,
            "invoke-polymorphic/range",
            F4rcc,
            Method,
            Some(Proto),
            38,
        ),
        op_ver(0xfc, "invoke-custom", F35c, CallSite, None, 38),
        op_ver(0xfd, "invoke-custom/range", F3rc, CallSite, None, 38),
        op_ver(0xfe, "const-method-handle", F21c, MethodHandle, None, 39),
        op_ver(0xff, "const-method-type", F21c, Proto, None, 39),
    ]
};

/// Returns the static [`OpcodeInfo`] entry for `op`.
#[must_use]
pub fn opcode_info(op: u8) -> &'static OpcodeInfo {
    &OPCODE_TABLE[op as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_index_matches_opcode_field() {
        for (idx, info) in OPCODE_TABLE.iter().enumerate() {
            assert_eq!(usize::from(info.opcode), idx, "mismatch at index {idx:#x}");
            assert_eq!(opcode_info(info.opcode), info);
            assert!(!info.is_payload);
            assert!(!info.is_odex);
        }
    }

    #[test]
    fn unused_slots_match_standard_dalvik_spec() {
        for b in 0u8..=0xff {
            let expected_unused = matches!(b, 0x3e..=0x43 | 0x73 | 0x79..=0x7a | 0xe3..=0xf9);
            let info = opcode_info(b);
            assert_eq!(
                info.format == InstructionFormat::Unused,
                expected_unused,
                "opcode {b:#04x} ({})",
                info.name
            );
            if expected_unused {
                assert_eq!(info.name, "unused");
                assert_eq!(info.min_dex_version, 0);
                assert!(info.ref_kind.is_none());
                assert!(info.ref2_kind.is_none());
            } else {
                assert!(info.min_dex_version >= 35);
            }
        }
    }

    #[test]
    fn dex_v038_v039_opcodes() {
        let poly = opcode_info(0xfa);
        assert_eq!(poly.name, "invoke-polymorphic");
        assert_eq!(poly.format, InstructionFormat::F45cc);
        assert_eq!(poly.ref_kind, Some(ReferenceKind::Method));
        assert_eq!(poly.ref2_kind, Some(ReferenceKind::Proto));
        assert_eq!(poly.min_dex_version, 38);

        let poly_r = opcode_info(0xfb);
        assert_eq!(poly_r.name, "invoke-polymorphic/range");
        assert_eq!(poly_r.format, InstructionFormat::F4rcc);
        assert_eq!(poly_r.ref_kind, Some(ReferenceKind::Method));
        assert_eq!(poly_r.ref2_kind, Some(ReferenceKind::Proto));
        assert_eq!(poly_r.min_dex_version, 38);

        let custom = opcode_info(0xfc);
        assert_eq!(custom.name, "invoke-custom");
        assert_eq!(custom.format, InstructionFormat::F35c);
        assert_eq!(custom.ref_kind, Some(ReferenceKind::CallSite));
        assert_eq!(custom.min_dex_version, 38);

        let custom_r = opcode_info(0xfd);
        assert_eq!(custom_r.name, "invoke-custom/range");
        assert_eq!(custom_r.format, InstructionFormat::F3rc);
        assert_eq!(custom_r.ref_kind, Some(ReferenceKind::CallSite));
        assert_eq!(custom_r.min_dex_version, 38);

        let cmh = opcode_info(0xfe);
        assert_eq!(cmh.name, "const-method-handle");
        assert_eq!(cmh.format, InstructionFormat::F21c);
        assert_eq!(cmh.ref_kind, Some(ReferenceKind::MethodHandle));
        assert_eq!(cmh.min_dex_version, 39);

        let cmt = opcode_info(0xff);
        assert_eq!(cmt.name, "const-method-type");
        assert_eq!(cmt.format, InstructionFormat::F21c);
        assert_eq!(cmt.ref_kind, Some(ReferenceKind::Proto));
        assert_eq!(cmt.min_dex_version, 39);
    }

    #[test]
    fn wide_const_and_lit_names() {
        for b in [0x16u8, 0x17, 0x18, 0x19] {
            assert!(
                opcode_info(b).sets_wide_register,
                "expected sets_wide_register for {b:#04x}"
            );
        }
        assert_eq!(opcode_info(0x15).format, InstructionFormat::F21ih);
        assert_eq!(opcode_info(0x19).format, InstructionFormat::F21lh);
        assert_eq!(opcode_info(0xd0).name, "add-int/lit16");
        assert_eq!(opcode_info(0xd1).name, "rsub-int");
        assert_eq!(opcode_info(0xd8).name, "add-int/lit8");
        assert_eq!(opcode_info(0xd9).name, "rsub-int/lit8");
        assert_eq!(opcode_info(0xe2).name, "ushr-int/lit8");
        assert_eq!(opcode_info(0x81).name, "int-to-long");
        assert_eq!(opcode_info(0x8c).name, "double-to-float");
    }

    #[test]
    fn branch_flags() {
        for b in 0u8..=0xff {
            let expected = matches!(b, 0x26 | 0x28..=0x2c | 0x32..=0x3d);
            assert_eq!(
                opcode_info(b).is_branch,
                expected,
                "is_branch mismatch for {b:#04x}"
            );
        }
    }

    #[test]
    fn all_non_unused_fixed_formats_have_code_units() {
        for info in OPCODE_TABLE.iter() {
            if info.format != InstructionFormat::Unused {
                assert!(
                    info.format.code_units().is_some(),
                    "missing code_units for {} ({:?})",
                    info.name,
                    info.format
                );
            } else {
                assert!(info.format.code_units().is_none());
            }
        }
    }
}
