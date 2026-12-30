//! Synthetic accessor (`access$*`) resolution and comment formatting.
//!
//! Matches synthetic methods whose name starts with `"access$"` and whose
//! `ACC_SYNTHETIC` flag is set, recognizing getter, setter, method invocation,
//! increment/decrement, and compound-assignment bytecode patterns.
//!
//! Comments are emitted at sort order `99.8` (immediately before the
//! instruction at `100.0`) for instructions carrying a method reference operand,
//! and respect `implicit_references`.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use dexutils_dex::instruction::{DecodedInstruction, InstructionKind, RefOperand};
use dexutils_dex::model::DexModule;
use dexutils_dex::mutf8::Mutf8String;
use dexutils_dex::types::{AccessFlags, FieldIdx, MethodIdx};

const ACCESS_PREFIX: &str = "access$";
const ACCESS_PREFIX_UTF16: [u16; 7] = [
    b'a' as u16,
    b'c' as u16,
    b'c' as u16,
    b'e' as u16,
    b's' as u16,
    b's' as u16,
    b'$' as u16,
];

const OP_RETURN_VOID: u8 = 0x0e;

/// Kind of synthetic accessor method matched by `SyntheticAccessorFSM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessedMemberType {
    /// Wrapper invoking a method.
    Method,
    /// Field getter wrapper.
    Getter,
    /// Field setter wrapper.
    Setter,
    /// Prefix increment (`++field`) wrapper.
    PrefixIncrement,
    /// Postfix increment (`field++`) wrapper.
    PostfixIncrement,
    /// Prefix decrement (`--field`) wrapper.
    PrefixDecrement,
    /// Postfix decrement (`field--`) wrapper.
    PostfixDecrement,
    /// Compound addition assignment (`+=`) wrapper.
    AddAssignment,
    /// Compound subtraction assignment (`-=`) wrapper.
    SubAssignment,
    /// Compound multiplication assignment (`*=`) wrapper.
    MulAssignment,
    /// Compound division assignment (`/=`) wrapper.
    DivAssignment,
    /// Compound remainder assignment (`%=`) wrapper.
    RemAssignment,
    /// Compound bitwise AND assignment (`&=`) wrapper.
    AndAssignment,
    /// Compound bitwise OR assignment (`|=`) wrapper.
    OrAssignment,
    /// Compound bitwise XOR assignment (`^=`) wrapper.
    XorAssignment,
    /// Compound left-shift assignment (`<<=`) wrapper.
    ShlAssignment,
    /// Compound signed right-shift assignment (`>>=`) wrapper.
    ShrAssignment,
    /// Compound unsigned right-shift assignment (`>>>=`) wrapper.
    UshrAssignment,
}

impl AccessedMemberType {
    /// Returns the comment prefix for this accessor kind.
    #[must_use]
    pub fn comment_prefix(self) -> &'static str {
        match self {
            Self::Method => "invokes: ",
            Self::Getter => "getter for: ",
            Self::Setter => "setter for: ",
            Self::PrefixIncrement => "++operator for: ",
            Self::PostfixIncrement => "operator++ for: ",
            Self::PrefixDecrement => "--operator for: ",
            Self::PostfixDecrement => "operator-- for: ",
            Self::AddAssignment => "+= operator for: ",
            Self::SubAssignment => "-= operator for: ",
            Self::MulAssignment => "*= operator for: ",
            Self::DivAssignment => "/= operator for: ",
            Self::RemAssignment => "%= operator for: ",
            Self::AndAssignment => "&= operator for: ",
            Self::OrAssignment => "|= operator for: ",
            Self::XorAssignment => "^= operator for: ",
            Self::ShlAssignment => "<<= operator for: ",
            Self::ShrAssignment => ">>= operator for: ",
            Self::UshrAssignment => ">>>= operator for: ",
        }
    }
}

/// Target member accessed by a synthetic `access$*` method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessedMemberRef {
    /// Target field accessed by the synthetic wrapper.
    Field(FieldIdx),
    /// Target method invoked by the synthetic wrapper.
    Method(MethodIdx),
}

/// Resolved target of a synthetic accessor method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AccessedMember {
    /// Matched accessor pattern kind.
    pub kind: AccessedMemberType,
    /// Target field or method referenced by the first instruction of the accessor body.
    pub target: AccessedMemberRef,
}

/// Returns `true` if `method_name` matches `SyntheticAccessorResolver.looksLikeSyntheticAccessor`.
#[must_use]
pub fn looks_like_synthetic_accessor(method_name: &str) -> bool {
    method_name.starts_with(ACCESS_PREFIX)
}

fn looks_like_synthetic_accessor_mutf8(method_name: &Mutf8String) -> bool {
    method_name.utf16_units().starts_with(&ACCESS_PREFIX_UTF16)
}

/// Resolves synthetic `access$*` methods within a [`DexModule`].
pub struct SyntheticAccessorResolver<'a> {
    resolved: HashMap<MethodIdx, AccessedMember>,
    _module: PhantomData<&'a DexModule>,
}

impl<'a> SyntheticAccessorResolver<'a> {
    /// Builds a resolver index for all classes/methods in `module`.
    #[must_use]
    pub fn new(module: &'a DexModule) -> Self {
        let mut resolved = HashMap::new();
        let mut seen = HashSet::new();

        for class in &module.classes {
            for method in class.direct_methods.iter().chain(&class.virtual_methods) {
                let Some(body) = &method.body else {
                    continue;
                };

                let is_candidate_name = module
                    .method(method.method_idx)
                    .ok()
                    .and_then(|m| module.string(m.name_idx).ok())
                    .is_some_and(looks_like_synthetic_accessor_mutf8);
                if !is_candidate_name {
                    continue;
                }

                // Match SyntheticAccessorResolver.java: take the first definition with
                // a non-null implementation; if it is not marked synthetic, stop.
                if !seen.insert(method.method_idx) {
                    continue;
                }
                if !method.access_flags.contains(AccessFlags::SYNTHETIC) {
                    continue;
                }

                if let Some(member) = match_fsm(&body.instructions) {
                    resolved.insert(method.method_idx, member);
                }
            }
        }

        Self {
            resolved,
            _module: PhantomData,
        }
    }

    /// Returns the resolved accessed member for `method_idx`, if it is a recognized
    /// synthetic accessor method (matching `looksLikeSyntheticAccessor`, `ACC_SYNTHETIC`,
    /// and the exact `SyntheticAccessorFSM` bytecode rules).
    #[must_use]
    pub fn resolve(&self, method_idx: MethodIdx) -> Option<AccessedMember> {
        self.resolved.get(&method_idx).copied()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathType {
    Int,
    Long,
    Float,
    Double,
}

fn match_fsm(instructions: &[DecodedInstruction]) -> Option<AccessedMember> {
    let first = instructions.first()?;
    let (first_op, first_ref) = match &first.kind {
        InstructionKind::Op {
            opcode, reference, ..
        } => (*opcode, (*reference)?),
        _ => return None,
    };

    if is_get(first_op) {
        let RefOperand::Field(field_idx) = first_ref else {
            return None;
        };
        let kind = match_get_sequence(&instructions[1..])?;
        return Some(AccessedMember {
            kind,
            target: AccessedMemberRef::Field(field_idx),
        });
    }

    if is_put(first_op) {
        let RefOperand::Field(field_idx) = first_ref else {
            return None;
        };
        let second_op = as_opcode(instructions.get(1)?)?;
        if is_return_value(second_op) {
            return Some(AccessedMember {
                kind: AccessedMemberType::Setter,
                target: AccessedMemberRef::Field(field_idx),
            });
        }
        return None;
    }

    if is_invoke(first_op) {
        let RefOperand::Method(method_idx) = first_ref else {
            return None;
        };
        let second_op = as_opcode(instructions.get(1)?)?;
        if second_op == OP_RETURN_VOID {
            return Some(AccessedMember {
                kind: AccessedMemberType::Method,
                target: AccessedMemberRef::Method(method_idx),
            });
        }
        if is_move_result(second_op) {
            let third_op = as_opcode(instructions.get(2)?)?;
            if is_return_value(third_op) {
                return Some(AccessedMember {
                    kind: AccessedMemberType::Method,
                    target: AccessedMemberRef::Method(method_idx),
                });
            }
        }
        return None;
    }

    None
}

fn match_get_sequence(rest: &[DecodedInstruction]) -> Option<AccessedMemberType> {
    let second = rest.first()?;
    let second_op = as_opcode(second)?;

    // get_accessor = get return_something
    if is_return_value(second_op) {
        return Some(AccessedMemberType::Getter);
    }

    // increment_accessor = get add_const type_conversion? put return_something
    if is_add_const(second_op) {
        let constant = op_literal(second)?;
        let mut idx = 1;
        if rest
            .get(idx)
            .and_then(as_opcode)
            .is_some_and(is_type_conversion)
        {
            idx += 1;
        }
        let (put_reg, return_reg) = match_put_and_return(&rest[idx..])?;
        return get_increment_type(
            AccessedMemberType::AddAssignment,
            MathType::Int,
            constant,
            put_reg,
            return_reg,
        );
    }

    // alt_increment_accessor = get const_literal (arbitrary_add | arbitrary_sub) put return_something
    if is_const_literal(second_op) {
        let constant = op_literal(second)?;
        let third_op = rest.get(1).and_then(as_opcode)?;
        let (math_op, math_type) = match arbitrary_math_op(third_op)? {
            (
                op @ (AccessedMemberType::AddAssignment | AccessedMemberType::SubAssignment),
                Some(ty),
            ) => (op, ty),
            _ => return None,
        };
        let (put_reg, return_reg) = match_put_and_return(&rest[2..])?;
        return get_increment_type(math_op, math_type, constant, put_reg, return_reg);
    }

    // math_assignment_accessor = get type_conversion? arbitrary_op type_conversion{0,2} put return_something
    let mut idx = 0;
    if is_type_conversion(second_op) {
        idx += 1;
    }
    let math_opcode = rest.get(idx).and_then(as_opcode)?;
    let (math_op, _) = arbitrary_math_op(math_opcode)?;
    idx += 1;
    for _ in 0..2 {
        if rest
            .get(idx)
            .and_then(as_opcode)
            .is_some_and(is_type_conversion)
        {
            idx += 1;
        } else {
            break;
        }
    }
    let _ = match_put_and_return(&rest[idx..])?;
    Some(math_op)
}

fn match_put_and_return(rest: &[DecodedInstruction]) -> Option<(u16, u16)> {
    let put = rest.first()?;
    let (put_op, put_reg_a) = as_op_reg_a(put)?;
    if !is_put(put_op) {
        return None;
    }
    let ret = rest.get(1)?;
    let (ret_op, ret_reg_a) = as_op_reg_a(ret)?;
    if !is_return_value(ret_op) {
        return None;
    }
    Some((put_reg_a, ret_reg_a))
}

fn get_increment_type(
    math_op: AccessedMemberType,
    math_type: MathType,
    constant_value: i64,
    put_reg: u16,
    return_reg: u16,
) -> Option<AccessedMemberType> {
    let negative_constant = match math_type {
        MathType::Int | MathType::Long => match constant_value {
            1 => false,
            -1 => true,
            _ => return None,
        },
        MathType::Float => {
            let val = f32::from_bits(constant_value as u32);
            if val == 1.0 {
                false
            } else if val == -1.0 {
                true
            } else {
                return None;
            }
        }
        MathType::Double => {
            let val = f64::from_bits(constant_value as u64);
            if val == 1.0 {
                false
            } else if val == -1.0 {
                true
            } else {
                return None;
            }
        }
    };

    let is_prefix = put_reg == return_reg;
    let is_add = (math_op == AccessedMemberType::AddAssignment && !negative_constant)
        || (math_op == AccessedMemberType::SubAssignment && negative_constant);

    Some(match (is_prefix, is_add) {
        (true, true) => AccessedMemberType::PrefixIncrement,
        (true, false) => AccessedMemberType::PrefixDecrement,
        (false, true) => AccessedMemberType::PostfixIncrement,
        (false, false) => AccessedMemberType::PostfixDecrement,
    })
}

#[inline]
fn as_opcode(insn: &DecodedInstruction) -> Option<u8> {
    match insn.kind {
        InstructionKind::Op { opcode, .. } => Some(opcode),
        _ => None,
    }
}

#[inline]
fn as_op_reg_a(insn: &DecodedInstruction) -> Option<(u8, u16)> {
    match &insn.kind {
        InstructionKind::Op { opcode, regs, .. } => {
            let reg_a = *regs.as_slice().first()?;
            Some((*opcode, reg_a))
        }
        _ => None,
    }
}

#[inline]
fn op_literal(insn: &DecodedInstruction) -> Option<i64> {
    match insn.kind {
        InstructionKind::Op { literal, .. } => literal,
        _ => None,
    }
}

#[inline]
fn is_get(op: u8) -> bool {
    matches!(op, 0x52..=0x58 | 0x60..=0x66)
}

#[inline]
fn is_put(op: u8) -> bool {
    matches!(op, 0x59..=0x5f | 0x67..=0x6d)
}

#[inline]
fn is_invoke(op: u8) -> bool {
    matches!(op, 0x6e..=0x72 | 0x74..=0x78)
}

#[inline]
fn is_const_literal(op: u8) -> bool {
    matches!(op, 0x12..=0x19)
}

#[inline]
fn is_add_const(op: u8) -> bool {
    // add-int/lit16 (0xd0) | add-int/lit8 (0xd8)
    matches!(op, 0xd0 | 0xd8)
}

#[inline]
fn is_type_conversion(op: u8) -> bool {
    matches!(op, 0x81..=0x8f)
}

#[inline]
fn is_return_value(op: u8) -> bool {
    // return (0x0f), return-wide (0x10), return-object (0x11)
    matches!(op, 0x0f..=0x11)
}

#[inline]
fn is_move_result(op: u8) -> bool {
    // move-result (0x0a), move-result-wide (0x0b), move-result-object (0x0c)
    matches!(op, 0x0a..=0x0c)
}

#[inline]
fn arbitrary_math_op(op: u8) -> Option<(AccessedMemberType, Option<MathType>)> {
    match op {
        // add
        0x90 | 0xb0 => Some((AccessedMemberType::AddAssignment, Some(MathType::Int))),
        0x9b | 0xbb => Some((AccessedMemberType::AddAssignment, Some(MathType::Long))),
        0xa6 | 0xc6 => Some((AccessedMemberType::AddAssignment, Some(MathType::Float))),
        0xab | 0xcb => Some((AccessedMemberType::AddAssignment, Some(MathType::Double))),
        // sub
        0x91 | 0xb1 => Some((AccessedMemberType::SubAssignment, Some(MathType::Int))),
        0x9c | 0xbc => Some((AccessedMemberType::SubAssignment, Some(MathType::Long))),
        0xa7 | 0xc7 => Some((AccessedMemberType::SubAssignment, Some(MathType::Float))),
        0xac | 0xcc => Some((AccessedMemberType::SubAssignment, Some(MathType::Double))),
        // mul
        0x92 | 0xb2 | 0x9d | 0xbd | 0xa8 | 0xc8 | 0xad | 0xcd => {
            Some((AccessedMemberType::MulAssignment, None))
        }
        // div
        0x93 | 0xb3 | 0x9e | 0xbe | 0xa9 | 0xc9 | 0xae | 0xce => {
            Some((AccessedMemberType::DivAssignment, None))
        }
        // rem
        0x94 | 0xb4 | 0x9f | 0xbf | 0xaa | 0xca | 0xaf | 0xcf => {
            Some((AccessedMemberType::RemAssignment, None))
        }
        // and
        0x95 | 0xb5 | 0xa0 | 0xc0 => Some((AccessedMemberType::AndAssignment, None)),
        // or
        0x96 | 0xb6 | 0xa1 | 0xc1 => Some((AccessedMemberType::OrAssignment, None)),
        // xor
        0x97 | 0xb7 | 0xa2 | 0xc2 => Some((AccessedMemberType::XorAssignment, None)),
        // shl
        0x98 | 0xb8 | 0xa3 | 0xc3 => Some((AccessedMemberType::ShlAssignment, None)),
        // shr
        0x99 | 0xb9 | 0xa4 | 0xc4 => Some((AccessedMemberType::ShrAssignment, None)),
        // ushr
        0x9a | 0xba | 0xa5 | 0xc5 => Some((AccessedMemberType::UshrAssignment, None)),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use dexutils_dex::DexVersion;
    use dexutils_dex::instruction::Regs;
    use dexutils_dex::model::{
        ClassDef, DexProvenance, FieldRef, MethodBody, MethodDef, MethodRef, ProtoDef,
    };
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{ClassIdx, ProtoIdx, StringIdx, TypeIdx};

    fn op_insn(
        address: u32,
        opcode: u8,
        regs: Regs,
        literal: Option<i64>,
        reference: Option<RefOperand>,
    ) -> DecodedInstruction {
        DecodedInstruction {
            address,
            code_units: 1,
            kind: InstructionKind::Op {
                opcode,
                regs,
                literal,
                branch_offset: None,
                reference,
                reference2: None,
            },
        }
    }

    fn make_module(
        methods: Vec<(&str, AccessFlags, Vec<DecodedInstruction>)>,
    ) -> (DexModule, Vec<MethodIdx>) {
        let mut strings = vec![
            Mutf8String::from_str_lossy("LTest;"),
            Mutf8String::from_str_lossy("V"),
            Mutf8String::from_str_lossy("I"),
            Mutf8String::from_str_lossy("targetField"),
            Mutf8String::from_str_lossy("targetMethod"),
        ];
        let types = vec![StringIdx(0), StringIdx(1), StringIdx(2)];
        let protos = vec![ProtoDef {
            shorty_idx: StringIdx(1),
            return_type_idx: TypeIdx(1),
            parameters: Vec::new(),
        }];
        let fields = vec![FieldRef {
            class_idx: TypeIdx(0),
            type_idx: TypeIdx(2),
            name_idx: StringIdx(3),
        }];
        let mut method_refs = vec![MethodRef {
            class_idx: TypeIdx(0),
            proto_idx: ProtoIdx(0),
            name_idx: StringIdx(4),
        }];

        let mut direct_methods = Vec::new();
        let mut indices = Vec::new();
        for (name, flags, instructions) in methods {
            let name_idx = StringIdx(strings.len() as u32);
            strings.push(Mutf8String::from_str_lossy(name));
            let method_idx = MethodIdx(method_refs.len() as u32);
            method_refs.push(MethodRef {
                class_idx: TypeIdx(0),
                proto_idx: ProtoIdx(0),
                name_idx,
            });
            indices.push(method_idx);
            direct_methods.push(MethodDef {
                method_idx,
                access_flags: flags,
                hiddenapi: None,
                annotations: Vec::new(),
                parameter_annotations: Vec::new(),
                parameter_names: Vec::new(),
                body: Some(MethodBody {
                    registers_size: 4,
                    ins_size: 2,
                    outs_size: 2,
                    insns_size: instructions.len() as u32,
                    instructions,
                    try_blocks: Vec::new(),
                    line_start: None,
                    debug_events: Vec::new(),
                }),
            });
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
            protos,
            fields,
            methods: method_refs,
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: vec![ClassDef {
                class_def_idx: ClassIdx(0),
                type_idx: TypeIdx(0),
                access_flags: AccessFlags(AccessFlags::PUBLIC),
                superclass_idx: None,
                interfaces: Vec::new(),
                source_file_idx: None,
                annotations: Vec::new(),
                static_fields: Vec::new(),
                instance_fields: Vec::new(),
                direct_methods,
                virtual_methods: Vec::new(),
            }],
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        };

        (module, indices)
    }

    #[test]
    fn comment_prefixes() {
        assert_eq!(AccessedMemberType::Method.comment_prefix(), "invokes: ");
        assert_eq!(AccessedMemberType::Getter.comment_prefix(), "getter for: ");
        assert_eq!(AccessedMemberType::Setter.comment_prefix(), "setter for: ");
        assert_eq!(
            AccessedMemberType::PrefixIncrement.comment_prefix(),
            "++operator for: "
        );
        assert_eq!(
            AccessedMemberType::PostfixIncrement.comment_prefix(),
            "operator++ for: "
        );
        assert_eq!(
            AccessedMemberType::PrefixDecrement.comment_prefix(),
            "--operator for: "
        );
        assert_eq!(
            AccessedMemberType::PostfixDecrement.comment_prefix(),
            "operator-- for: "
        );
        assert_eq!(
            AccessedMemberType::AddAssignment.comment_prefix(),
            "+= operator for: "
        );
        assert_eq!(
            AccessedMemberType::SubAssignment.comment_prefix(),
            "-= operator for: "
        );
        assert_eq!(
            AccessedMemberType::MulAssignment.comment_prefix(),
            "*= operator for: "
        );
        assert_eq!(
            AccessedMemberType::DivAssignment.comment_prefix(),
            "/= operator for: "
        );
        assert_eq!(
            AccessedMemberType::RemAssignment.comment_prefix(),
            "%= operator for: "
        );
        assert_eq!(
            AccessedMemberType::AndAssignment.comment_prefix(),
            "&= operator for: "
        );
        assert_eq!(
            AccessedMemberType::OrAssignment.comment_prefix(),
            "|= operator for: "
        );
        assert_eq!(
            AccessedMemberType::XorAssignment.comment_prefix(),
            "^= operator for: "
        );
        assert_eq!(
            AccessedMemberType::ShlAssignment.comment_prefix(),
            "<<= operator for: "
        );
        assert_eq!(
            AccessedMemberType::ShrAssignment.comment_prefix(),
            ">>= operator for: "
        );
        assert_eq!(
            AccessedMemberType::UshrAssignment.comment_prefix(),
            ">>>= operator for: "
        );
    }

    #[test]
    fn looks_like_synthetic_accessor_prefix() {
        assert!(looks_like_synthetic_accessor("access$000"));
        assert!(looks_like_synthetic_accessor("access$"));
        assert!(!looks_like_synthetic_accessor("notAccess$000"));
        assert!(!looks_like_synthetic_accessor("access"));
    }

    #[test]
    fn resolves_getter_setter_and_method() {
        let synth = AccessFlags(AccessFlags::STATIC | AccessFlags::SYNTHETIC);
        let field_ref = Some(RefOperand::Field(FieldIdx(0)));
        let method_ref = Some(RefOperand::Method(MethodIdx(0)));

        let (module, idxs) = make_module(vec![
            // Getter: iget; return
            (
                "access$000",
                synth,
                vec![
                    op_insn(0, 0x52, Regs::two(0, 1), None, field_ref),
                    op_insn(1, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Setter: iput; return
            (
                "access$002",
                synth,
                vec![
                    op_insn(0, 0x59, Regs::two(1, 0), None, field_ref),
                    op_insn(1, 0x0f, Regs::one(1), None, None),
                ],
            ),
            // Void method: invoke-direct; return-void
            (
                "access$100",
                synth,
                vec![
                    op_insn(0, 0x70, Regs::one(0), None, method_ref),
                    op_insn(1, 0x0e, Regs::None, None, None),
                ],
            ),
            // Returning method: invoke-static; move-result; return
            (
                "access$200",
                synth,
                vec![
                    op_insn(0, 0x71, Regs::one(0), None, method_ref),
                    op_insn(1, 0x0a, Regs::one(0), None, None),
                    op_insn(2, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Rejected: name does not start with access$
            (
                "helper",
                synth,
                vec![
                    op_insn(0, 0x52, Regs::two(0, 1), None, field_ref),
                    op_insn(1, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Rejected: missing ACC_SYNTHETIC
            (
                "access$300",
                AccessFlags(AccessFlags::STATIC),
                vec![
                    op_insn(0, 0x52, Regs::two(0, 1), None, field_ref),
                    op_insn(1, 0x0f, Regs::one(0), None, None),
                ],
            ),
        ]);

        let resolver = SyntheticAccessorResolver::new(&module);
        assert_eq!(
            resolver.resolve(idxs[0]),
            Some(AccessedMember {
                kind: AccessedMemberType::Getter,
                target: AccessedMemberRef::Field(FieldIdx(0)),
            })
        );
        assert_eq!(
            resolver.resolve(idxs[1]),
            Some(AccessedMember {
                kind: AccessedMemberType::Setter,
                target: AccessedMemberRef::Field(FieldIdx(0)),
            })
        );
        assert_eq!(
            resolver.resolve(idxs[2]),
            Some(AccessedMember {
                kind: AccessedMemberType::Method,
                target: AccessedMemberRef::Method(MethodIdx(0)),
            })
        );
        assert_eq!(
            resolver.resolve(idxs[3]),
            Some(AccessedMember {
                kind: AccessedMemberType::Method,
                target: AccessedMemberRef::Method(MethodIdx(0)),
            })
        );
        assert_eq!(resolver.resolve(idxs[4]), None);
        assert_eq!(resolver.resolve(idxs[5]), None);
    }

    #[test]
    fn resolves_inc_dec_and_compound_assignments() {
        let synth = AccessFlags(AccessFlags::STATIC | AccessFlags::SYNTHETIC);
        let field_ref = Some(RefOperand::Field(FieldIdx(0)));

        let (module, idxs) = make_module(vec![
            // Prefix increment: sget v0; add-int/lit8 v0, v0, 1; sput v0; return v0
            (
                "access$008",
                synth,
                vec![
                    op_insn(0, 0x60, Regs::one(0), None, field_ref),
                    op_insn(1, 0xd8, Regs::two(0, 0), Some(1), None),
                    op_insn(2, 0x67, Regs::one(0), None, field_ref),
                    op_insn(3, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Postfix decrement via add-int/lit8 -1: sget v0; add-int/lit8 v1, v0, -1; sput v1; return v0
            (
                "access$010",
                synth,
                vec![
                    op_insn(0, 0x60, Regs::one(0), None, field_ref),
                    op_insn(1, 0xd8, Regs::two(1, 0), Some(-1), None),
                    op_insn(2, 0x67, Regs::one(1), None, field_ref),
                    op_insn(3, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Alt prefix increment with float 1.0f: sget v0; const/high16 v1, 1.0f; add-float v0, v0, v1; sput v0; return v0
            (
                "access$012",
                synth,
                vec![
                    op_insn(0, 0x60, Regs::one(0), None, field_ref),
                    op_insn(
                        1,
                        0x15,
                        Regs::one(1),
                        Some(i64::from(1.0f32.to_bits() as i32)),
                        None,
                    ),
                    op_insn(2, 0xa6, Regs::three(0, 0, 1), None, None),
                    op_insn(3, 0x67, Regs::one(0), None, field_ref),
                    op_insn(4, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Alt increment with non-unit constant (2) -> rejected
            (
                "access$014",
                synth,
                vec![
                    op_insn(0, 0x60, Regs::one(0), None, field_ref),
                    op_insn(1, 0x12, Regs::one(1), Some(2), None),
                    op_insn(2, 0x90, Regs::three(0, 0, 1), None, None),
                    op_insn(3, 0x67, Regs::one(0), None, field_ref),
                    op_insn(4, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Compound assignment with conversions: sget; int-to-long; add-long/2addr; long-to-int; int-to-short; sput; return
            (
                "access$016",
                synth,
                vec![
                    op_insn(0, 0x60, Regs::one(0), None, field_ref),
                    op_insn(1, 0x81, Regs::two(0, 0), None, None),
                    op_insn(2, 0xbb, Regs::two(0, 2), None, None),
                    op_insn(3, 0x84, Regs::two(0, 0), None, None),
                    op_insn(4, 0x8f, Regs::two(0, 0), None, None),
                    op_insn(5, 0x67, Regs::one(0), None, field_ref),
                    op_insn(6, 0x0f, Regs::one(0), None, None),
                ],
            ),
            // Compound shift assignment: iget; ushr-int/2addr; iput; return
            (
                "access$018",
                synth,
                vec![
                    op_insn(0, 0x52, Regs::two(0, 2), None, field_ref),
                    op_insn(1, 0xba, Regs::two(0, 3), None, None),
                    op_insn(2, 0x59, Regs::two(0, 2), None, field_ref),
                    op_insn(3, 0x0f, Regs::one(0), None, None),
                ],
            ),
        ]);

        let resolver = SyntheticAccessorResolver::new(&module);
        assert_eq!(
            resolver.resolve(idxs[0]).map(|m| m.kind),
            Some(AccessedMemberType::PrefixIncrement)
        );
        assert_eq!(
            resolver.resolve(idxs[1]).map(|m| m.kind),
            Some(AccessedMemberType::PostfixDecrement)
        );
        assert_eq!(
            resolver.resolve(idxs[2]).map(|m| m.kind),
            Some(AccessedMemberType::PrefixIncrement)
        );
        assert_eq!(resolver.resolve(idxs[3]), None);
        assert_eq!(
            resolver.resolve(idxs[4]).map(|m| m.kind),
            Some(AccessedMemberType::AddAssignment)
        );
        assert_eq!(
            resolver.resolve(idxs[5]).map(|m| m.kind),
            Some(AccessedMemberType::UshrAssignment)
        );
    }
}
