//! Smali literal, register, reference, encoded value, annotation, and flag formatters.

use std::fmt::Write as _;

use dexutils_dex::annotations::AnnotationItem;
use dexutils_dex::encoded_value::{EncodedAnnotation, EncodedValue};
use dexutils_dex::error::{DexError, DexErrorKind, DexResult};
use dexutils_dex::ids::MethodHandleKind;
use dexutils_dex::model::{DexModule, MethodHandleMember};
use dexutils_dex::mutf8::Mutf8String;
use dexutils_dex::types::{
    AccessFlags, CallSiteIdx, FieldIdx, HiddenApiFlags, MethodHandleIdx, MethodIdx, ProtoIdx,
    TypeIdx,
};

use crate::escape::{
    write_char_literal, write_quoted_string, write_simple_name, write_type_descriptor_quoted,
};

const CANONICAL_FLOAT_NAN: u32 = f32::NAN.to_bits();
const MAX_FLOAT_BITS: u32 = f32::MAX.to_bits();
const PI_FLOAT_BITS: u32 = (std::f64::consts::PI as f32).to_bits();
const E_FLOAT_BITS: u32 = (std::f64::consts::E as f32).to_bits();

const CANONICAL_DOUBLE_NAN: u64 = f64::NAN.to_bits();
const MAX_DOUBLE_BITS: u64 = f64::MAX.to_bits();
const PI_DOUBLE_BITS: u64 = std::f64::consts::PI.to_bits();
const E_DOUBLE_BITS: u64 = std::f64::consts::E.to_bits();

/// Target item kind for access-flag emission order and filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagTarget {
    /// Class definition flags (`.class`).
    Class,
    /// Field definition flags (`.field`).
    Field,
    /// Method definition flags (`.method`).
    Method,
}

/// Formats a signed integer or long as lowercase hex (with `L` suffix outside `i32`).
///
/// Appends `'L'` only when `val` falls outside the signed 32-bit `i32` range.
pub fn write_signed_int_or_long(out: &mut String, val: i64) {
    if val < 0 {
        let _ = write!(out, "-0x{:x}", val.unsigned_abs());
        if val < i64::from(i32::MIN) {
            out.push('L');
        }
    } else {
        let _ = write!(out, "0x{:x}", val as u64);
        if val > i64::from(i32::MAX) {
            out.push('L');
        }
    }
}

/// Formats a signed integral value as lowercase hex and always appends `suffix`
/// (e.g., `"t"`, `"s"`, `""`, `"L"`).
pub fn write_integral_with_suffix(out: &mut String, val: i64, suffix: &str) {
    if val < 0 {
        let _ = write!(out, "-0x{:x}{suffix}", val.unsigned_abs());
    } else {
        let _ = write!(out, "0x{:x}{suffix}", val as u64);
    }
}

/// Formats IEEE 754 binary32 bits matching Java's `Float.toString(v) + "f"`.
pub fn format_float_literal(bits: u32) -> String {
    let mut s = crate::java_float::format_java_float(bits);
    s.push('f');
    s
}

/// Formats IEEE 754 binary64 bits matching Java's `Double.toString(v)`.
pub fn format_double_literal(bits: u64) -> String {
    crate::java_float::format_java_double(bits)
}

/// Formats a number in the style of Java's `new DecimalFormat("0.####################E0")`
/// for `NumberUtils.isLikelyFloat` / `NumberUtils.isLikelyDouble` length comparisons.
fn decimal_format_e0_i64(val: i64) -> String {
    if val == 0 {
        return "0E0".to_string();
    }
    let neg = val < 0;
    let digits = val.unsigned_abs().to_string();
    let exp = digits.len().saturating_sub(1);
    let trimmed = digits[1..].trim_end_matches('0');
    let mut out = String::with_capacity(digits.len() + 6);
    if neg {
        out.push('-');
    }
    out.push_str(&digits[..1]);
    if !trimmed.is_empty() {
        out.push('.');
        out.push_str(trimmed);
    }
    let _ = write!(out, "E{exp}");
    out
}

fn decimal_format_e0_f64(val: f64) -> String {
    if val.is_infinite() {
        // Java's DecimalFormat outputs the 1-char infinity symbol `∞` (or `-∞`).
        return if val.is_sign_negative() {
            "-∞".to_string()
        } else {
            "∞".to_string()
        };
    }
    if val == 0.0 {
        return "0E0".to_string();
    }

    let neg = val.is_sign_negative();
    let s = format!("{:E}", val.abs());
    let Some(e_pos) = s.find('E') else {
        return s;
    };
    let mantissa = &s[..e_pos];
    let exp = &s[e_pos + 1..];

    let mut digits = String::with_capacity(mantissa.len());
    for b in mantissa.bytes() {
        if b.is_ascii_digit() {
            digits.push(b as char);
        }
    }

    // Clamp to at most 20 fractional digits (21 significant digits) like the Java pattern.
    let frac = if digits.len() > 1 {
        let end = digits.len().min(21);
        digits[1..end].trim_end_matches('0')
    } else {
        ""
    };

    let mut out = String::with_capacity(digits.len() + exp.len() + 4);
    if neg {
        out.push('-');
    }
    if let Some(first) = digits.chars().next() {
        out.push(first);
    }
    if !frac.is_empty() {
        out.push('.');
        out.push_str(frac);
    }
    out.push('E');
    out.push_str(exp);
    out
}

fn strip_mantissa_imprecision(mut s: String) -> String {
    if let (Some(dot), Some(exp)) = (s.find('.'), s.find('E')) {
        if let Some(rel_zeros) = s.find("000")
            && rel_zeros > dot
            && rel_zeros < exp
        {
            s.replace_range(rel_zeros..exp, "");
            return s;
        }
        if let Some(rel_nines) = s.find("999")
            && rel_nines > dot
            && rel_nines < exp
        {
            s.replace_range(rel_nines..exp, "");
        }
    }
    s
}

/// Returns the float comment string if `bits` is likely a `float` constant.
pub fn likely_float_comment(bits: u32) -> Option<String> {
    let val_i32 = bits as i32;
    let fval = f32::from_bits(bits);

    let is_named_float = bits == CANONICAL_FLOAT_NAN
        || bits == MAX_FLOAT_BITS
        || bits == PI_FLOAT_BITS
        || bits == E_FLOAT_BITS;

    if !is_named_float {
        if val_i32 == i32::MAX || val_i32 == i32::MIN {
            return None;
        }
        // Check for likely Android resource ID.
        let package_id = val_i32 >> 24;
        let resource_type = (val_i32 >> 16) & 0xff;
        let resource_id = val_i32 & 0xffff;
        if (package_id == 0x7f || package_id == 1) && resource_type < 0x1f && resource_id < 0xfff {
            return None;
        }
        // A non-canonical NaN is more likely an integer.
        if fval.is_nan() {
            return None;
        }

        let as_int = decimal_format_e0_i64(i64::from(val_i32));
        let as_float = strip_mantissa_imprecision(decimal_format_e0_f64(f64::from(fval)));
        if as_float.chars().count() >= as_int.chars().count() {
            return None;
        }
    }

    let text = if fval == f32::INFINITY {
        "Float.POSITIVE_INFINITY".to_string()
    } else if fval == f32::NEG_INFINITY {
        "Float.NEGATIVE_INFINITY".to_string()
    } else if fval.is_nan() {
        "Float.NaN".to_string()
    } else if fval == f32::MAX {
        "Float.MAX_VALUE".to_string()
    } else if fval == std::f64::consts::PI as f32 {
        "(float)Math.PI".to_string()
    } else if fval == std::f64::consts::E as f32 {
        "(float)Math.E".to_string()
    } else {
        format_float_literal(bits)
    };
    Some(text)
}

/// Returns the double comment string if `bits` is likely a `double` constant.
pub fn likely_double_comment(bits: u64) -> Option<String> {
    let val_i64 = bits as i64;
    let dval = f64::from_bits(bits);

    let is_named_double = bits == CANONICAL_DOUBLE_NAN
        || bits == MAX_DOUBLE_BITS
        || bits == PI_DOUBLE_BITS
        || bits == E_DOUBLE_BITS;

    if !is_named_double {
        if val_i64 == i64::MAX || val_i64 == i64::MIN {
            return None;
        }
        // A non-canonical NaN is more likely a long.
        if dval.is_nan() {
            return None;
        }

        let as_long = decimal_format_e0_i64(val_i64);
        let as_double = strip_mantissa_imprecision(decimal_format_e0_f64(dval));
        if as_double.chars().count() >= as_long.chars().count() {
            return None;
        }
    }

    let text = if dval == f64::INFINITY {
        "Double.POSITIVE_INFINITY".to_string()
    } else if dval == f64::NEG_INFINITY {
        "Double.NEGATIVE_INFINITY".to_string()
    } else if dval.is_nan() {
        "Double.NaN".to_string()
    } else if dval == f64::MAX {
        "Double.MAX_VALUE".to_string()
    } else if dval == std::f64::consts::PI {
        "Math.PI".to_string()
    } else if dval == std::f64::consts::E {
        "Math.E".to_string()
    } else {
        format_double_literal(bits)
    };
    Some(text)
}

/// Formats Dalvik register names (`vN` / `pN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisterFormatter {
    /// Total register count declared by the method (`registers_size`).
    pub register_count: u16,
    /// Incoming parameter register count (`ins_size`).
    pub parameter_register_count: u16,
    /// Whether parameter registers should use `pN` syntax.
    pub use_parameter_registers: bool,
}

impl RegisterFormatter {
    /// Writes a single register name (`pN` or `vN`) to `out`.
    pub fn write_register(&self, out: &mut String, reg: u16) {
        if self.use_parameter_registers {
            let first_param = self
                .register_count
                .saturating_sub(self.parameter_register_count);
            if reg >= first_param {
                let _ = write!(out, "p{}", reg - first_param);
                return;
            }
        }
        let _ = write!(out, "v{reg}");
    }

    /// Writes a register range (`{}` if `count == 0`, `{pA .. pB}` only when `start`
    /// is a parameter register, otherwise `{vA .. vB}`).
    pub fn write_register_range(&self, out: &mut String, start: u16, count: u16) {
        if count == 0 {
            out.push_str("{}");
            return;
        }
        let last = start.saturating_add(count - 1);
        if self.use_parameter_registers {
            let first_param = self
                .register_count
                .saturating_sub(self.parameter_register_count);
            if start >= first_param {
                let _ = write!(
                    out,
                    "{{p{} .. p{}}}",
                    start - first_param,
                    last - first_param
                );
                return;
            }
        }
        let _ = write!(out, "{{v{start} .. v{last}}}");
    }
}

/// Writes a method prototype descriptor `(<params>)<ret>` with segment quoting.
pub fn write_proto(out: &mut String, module: &DexModule, proto_idx: ProtoIdx) -> DexResult<()> {
    let proto = module.proto(proto_idx)?;
    out.push('(');
    for &param_idx in &proto.parameters {
        write_type_descriptor_quoted(out, module.type_desc(param_idx)?);
    }
    out.push(')');
    write_type_descriptor_quoted(out, module.type_desc(proto.return_type_idx)?);
    Ok(())
}

/// Writes a field reference `<class>-><name>:<type>`, eliding `<class>->` when
/// `implicit_class` matches the field's defining class.
pub fn write_field_ref(
    out: &mut String,
    module: &DexModule,
    field_idx: FieldIdx,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    let field = module.field(field_idx)?;
    if implicit_class != Some(field.class_idx) {
        write_type_descriptor_quoted(out, module.type_desc(field.class_idx)?);
        out.push_str("->");
    }
    write_simple_name(out, module.string(field.name_idx)?);
    out.push(':');
    write_type_descriptor_quoted(out, module.type_desc(field.type_idx)?);
    Ok(())
}

/// Writes a method reference `<class>-><name>(<params>)<ret>`, eliding `<class>->`
/// when `implicit_class` matches the method's defining class.
pub fn write_method_ref(
    out: &mut String,
    module: &DexModule,
    method_idx: MethodIdx,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    let method = module.method(method_idx)?;
    if implicit_class != Some(method.class_idx) {
        write_type_descriptor_quoted(out, module.type_desc(method.class_idx)?);
        out.push_str("->");
    }
    write_simple_name(out, module.string(method.name_idx)?);
    write_proto(out, module, method.proto_idx)
}

/// Writes a method handle literal `<kind>@<field_or_method_ref>`.
pub fn write_method_handle(
    out: &mut String,
    module: &DexModule,
    mh_idx: MethodHandleIdx,
) -> DexResult<()> {
    let mh = module.method_handle(mh_idx)?;
    out.push_str(mh.kind.smali_name());
    out.push('@');
    match mh.member {
        MethodHandleMember::Field(field_idx) => write_field_ref(out, module, field_idx, None),
        MethodHandleMember::Method(method_idx) => write_method_ref(out, module, method_idx, None),
    }
}

/// Writes a call site literal `<name>("<methodName>", <proto>[, <args>...])@<linker>`.
pub fn write_call_site(out: &mut String, module: &DexModule, cs_idx: CallSiteIdx) -> DexResult<()> {
    let cs = module.call_site(cs_idx)?;
    let mh = module.method_handle(cs.bootstrap_method)?;
    if mh.kind != MethodHandleKind::InvokeStatic {
        return Err(DexError::new(
            DexErrorKind::InvalidData,
            "the linker method handle for a call site must be of type invoke-static",
        ));
    }
    let linker_method_idx = match mh.member {
        MethodHandleMember::Method(m) => m,
        MethodHandleMember::Field(_) => {
            return Err(DexError::new(
                DexErrorKind::InvalidData,
                "invoke-static call site linker handle does not reference a method",
            ));
        }
    };

    write_simple_name(out, &Mutf8String::from_str_lossy(&cs.name));
    out.push('(');
    write_quoted_string(out, module.string(cs.method_name_idx)?);
    out.push_str(", ");
    write_proto(out, module, cs.method_proto_idx)?;
    for arg in &cs.extra_args {
        out.push_str(", ");
        write_encoded_value(out, module, arg, 0, None)?;
    }
    out.push_str(")@");
    write_method_ref(out, module, linker_method_idx, None)
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push(' ');
    }
}

fn write_annotation_elements(
    out: &mut String,
    module: &DexModule,
    annotation: &EncodedAnnotation,
    indent: usize,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    let elem_indent = indent + 4;
    for elem in &annotation.elements {
        push_indent(out, elem_indent);
        write_simple_name(out, module.string(elem.name_idx)?);
        out.push_str(" = ");
        write_encoded_value(out, module, &elem.value, elem_indent, implicit_class)?;
        out.push('\n');
    }
    Ok(())
}

/// Writes an [`EncodedValue`] in smali syntax.
///
/// The opening line is written at the caller's current cursor position; continuation
/// lines inside arrays and subannotations are indented by `indent + 4` spaces and
/// closing delimiters by `indent` spaces.
pub fn write_encoded_value(
    out: &mut String,
    module: &DexModule,
    val: &EncodedValue,
    indent: usize,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    match val {
        EncodedValue::Boolean(b) => out.push_str(if *b { "true" } else { "false" }),
        EncodedValue::Byte(v) => write_integral_with_suffix(out, i64::from(*v), "t"),
        EncodedValue::Char(ch) => write_char_literal(out, *ch),
        EncodedValue::Short(v) => write_integral_with_suffix(out, i64::from(*v), "s"),
        EncodedValue::Int(v) => write_integral_with_suffix(out, i64::from(*v), ""),
        EncodedValue::Long(v) => write_integral_with_suffix(out, *v, "L"),
        EncodedValue::FloatBits(bits) => out.push_str(&format_float_literal(*bits)),
        EncodedValue::DoubleBits(bits) => out.push_str(&format_double_literal(*bits)),
        EncodedValue::String(s_idx) => write_quoted_string(out, module.string(*s_idx)?),
        EncodedValue::Type(t_idx) => write_type_descriptor_quoted(out, module.type_desc(*t_idx)?),
        EncodedValue::Field(f_idx) => write_field_ref(out, module, *f_idx, implicit_class)?,
        EncodedValue::Enum(f_idx) => {
            out.push_str(".enum ");
            write_field_ref(out, module, *f_idx, implicit_class)?;
        }
        EncodedValue::Method(m_idx) => write_method_ref(out, module, *m_idx, implicit_class)?,
        EncodedValue::MethodType(p_idx) => write_proto(out, module, *p_idx)?,
        EncodedValue::MethodHandle(mh_idx) => write_method_handle(out, module, *mh_idx)?,
        EncodedValue::Null => out.push_str("null"),
        EncodedValue::Array(items) => {
            out.push('{');
            if items.is_empty() {
                out.push('}');
                return Ok(());
            }
            out.push('\n');
            let item_indent = indent + 4;
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(",\n");
                }
                push_indent(out, item_indent);
                write_encoded_value(out, module, item, item_indent, implicit_class)?;
            }
            out.push('\n');
            push_indent(out, indent);
            out.push('}');
        }
        EncodedValue::Annotation(ann) => {
            out.push_str(".subannotation ");
            write_type_descriptor_quoted(out, module.type_desc(ann.type_idx)?);
            out.push('\n');
            write_annotation_elements(out, module, ann, indent, implicit_class)?;
            push_indent(out, indent);
            out.push_str(".end subannotation");
        }
    }
    Ok(())
}

/// Writes an [`AnnotationItem`] block (`.annotation ... .end annotation\n`)
/// matching `AnnotationFormatter.writeTo`.
pub fn write_annotation_item(
    out: &mut String,
    module: &DexModule,
    ann: &AnnotationItem,
    indent: usize,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    push_indent(out, indent);
    out.push_str(".annotation ");
    out.push_str(ann.visibility.smali_name());
    out.push(' ');
    // `AnnotationFormatter.writeTo` writes the annotation type directly without backtick quoting.
    out.push_str(&module.type_desc(ann.annotation.type_idx)?.to_string_lossy());
    out.push('\n');
    write_annotation_elements(out, module, &ann.annotation, indent, implicit_class)?;
    push_indent(out, indent);
    out.push_str(".end annotation\n");
    Ok(())
}

/// Writes access flags in canonical order followed by hidden API
/// restriction flags, with each flag followed by a single space.
pub fn write_access_and_hiddenapi_flags(
    out: &mut String,
    flags: AccessFlags,
    hiddenapi: Option<HiddenApiFlags>,
    kind: FlagTarget,
) {
    let names = match kind {
        FlagTarget::Class => flags.class_flag_names(),
        FlagTarget::Field => flags.field_flag_names(),
        FlagTarget::Method => flags.method_flag_names(),
    };
    for name in names {
        out.push_str(name);
        out.push(' ');
    }
    if let Some(ha) = hiddenapi {
        for name in ha.smali_v3_names() {
            out.push_str(name);
            out.push(' ');
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use dexutils_dex::annotations::AnnotationVisibility;
    use dexutils_dex::encoded_value::AnnotationElement;
    use dexutils_dex::model::{
        CallSiteDef, DexProvenance, FieldRef, MethodHandleDef, MethodRef, ProtoDef,
    };
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::StringIdx;
    use dexutils_dex::version::DexVersion;

    fn sample_module() -> DexModule {
        let strings = [
            "Lcom/example/Foo;",
            "Ljava/lang/Object;",
            "I",
            "V",
            "bar",
            "baz",
            "Ljava/lang/String;",
            "my field",
            "Lpkg with space/Ann;",
            "val",
            "bsm",
        ]
        .into_iter()
        .map(Mutf8String::from_str_lossy)
        .collect();

        DexModule {
            provenance: DexProvenance {
                version: DexVersion::V038,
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
            types: vec![
                StringIdx(0), // 0: Foo
                StringIdx(1), // 1: Object
                StringIdx(2), // 2: I
                StringIdx(3), // 3: V
                StringIdx(6), // 4: String
                StringIdx(8), // 5: Lpkg with space/Ann;
            ],
            protos: vec![
                ProtoDef {
                    shorty_idx: StringIdx(3),
                    return_type_idx: TypeIdx(3),
                    parameters: vec![],
                },
                ProtoDef {
                    shorty_idx: StringIdx(3),
                    return_type_idx: TypeIdx(2),
                    parameters: vec![TypeIdx(4), TypeIdx(2)],
                },
            ],
            fields: vec![
                FieldRef {
                    class_idx: TypeIdx(0),
                    type_idx: TypeIdx(2),
                    name_idx: StringIdx(4),
                },
                FieldRef {
                    class_idx: TypeIdx(0),
                    type_idx: TypeIdx(4),
                    name_idx: StringIdx(7),
                },
            ],
            methods: vec![
                MethodRef {
                    class_idx: TypeIdx(0),
                    proto_idx: ProtoIdx(1),
                    name_idx: StringIdx(5),
                },
                MethodRef {
                    class_idx: TypeIdx(1),
                    proto_idx: ProtoIdx(0),
                    name_idx: StringIdx(10),
                },
            ],
            call_sites: vec![CallSiteDef {
                name: "call_site_0".to_string(),
                bootstrap_method: MethodHandleIdx(1),
                method_name_idx: StringIdx(4),
                method_proto_idx: ProtoIdx(0),
                extra_args: vec![EncodedValue::Int(0x10)],
            }],
            method_handles: vec![
                MethodHandleDef {
                    kind: MethodHandleKind::StaticGet,
                    member: MethodHandleMember::Field(FieldIdx(0)),
                },
                MethodHandleDef {
                    kind: MethodHandleKind::InvokeStatic,
                    member: MethodHandleMember::Method(MethodIdx(1)),
                },
            ],
            classes: vec![],
            has_hiddenapi_section: false,
            warnings: vec![],
        }
    }

    #[test]
    fn signed_int_or_long_formatting() {
        let cases = [
            (0i64, "0x0"),
            (1, "0x1"),
            (-1, "-0x1"),
            (i64::from(i32::MAX), "0x7fffffff"),
            (i64::from(i32::MIN), "-0x80000000"),
            (i64::from(i32::MAX) + 1, "0x80000000L"),
            (i64::from(i32::MIN) - 1, "-0x80000001L"),
            (i64::MAX, "0x7fffffffffffffffL"),
            (i64::MIN, "-0x8000000000000000L"),
        ];
        for (val, expected) in cases {
            let mut out = String::new();
            write_signed_int_or_long(&mut out, val);
            assert_eq!(out, expected, "val={val}");
        }
    }

    #[test]
    fn integral_with_suffix_formatting() {
        let cases = [
            (0x7fi64, "t", "0x7ft"),
            (-0x80, "t", "-0x80t"),
            (0x7fff, "s", "0x7fffs"),
            (-0x8000, "s", "-0x8000s"),
            (-1, "", "-0x1"),
            (0, "L", "0x0L"),
            (i64::MIN, "L", "-0x8000000000000000L"),
        ];
        for (val, suffix, expected) in cases {
            let mut out = String::new();
            write_integral_with_suffix(&mut out, val, suffix);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn float_and_double_literals() {
        assert_eq!(format_float_literal(f32::NAN.to_bits()), "NaNf");
        assert_eq!(format_float_literal(0x7fc0_1234), "NaNf");
        assert_eq!(format_float_literal(f32::INFINITY.to_bits()), "Infinityf");
        assert_eq!(
            format_float_literal(f32::NEG_INFINITY.to_bits()),
            "-Infinityf"
        );
        assert_eq!(format_float_literal(0.0f32.to_bits()), "0.0f");
        assert_eq!(format_float_literal((-0.0f32).to_bits()), "-0.0f");
        assert_eq!(format_float_literal(1.0f32.to_bits()), "1.0f");
        assert_eq!(format_float_literal(0.001f32.to_bits()), "0.001f");
        assert_eq!(format_float_literal(1e-4_f32.to_bits()), "1.0E-4f");
        assert_eq!(format_float_literal(1e7_f32.to_bits()), "1.0E7f");
        assert_eq!(format_float_literal(f32::MAX.to_bits()), "3.4028235E38f");

        assert_eq!(format_double_literal(f64::NAN.to_bits()), "NaN");
        assert_eq!(format_double_literal(f64::INFINITY.to_bits()), "Infinity");
        assert_eq!(
            format_double_literal(f64::NEG_INFINITY.to_bits()),
            "-Infinity"
        );
        assert_eq!(format_double_literal(0.0f64.to_bits()), "0.0");
        assert_eq!(format_double_literal((-0.0f64).to_bits()), "-0.0");
        assert_eq!(format_double_literal(1.0f64.to_bits()), "1.0");
        assert_eq!(format_double_literal(1e-4_f64.to_bits()), "1.0E-4");
        assert_eq!(format_double_literal(1e7_f64.to_bits()), "1.0E7");
        assert_eq!(
            format_double_literal(f64::MAX.to_bits()),
            "1.7976931348623157E308"
        );
    }

    #[test]
    fn likely_float_and_double_comments() {
        assert_eq!(
            likely_float_comment(f32::NAN.to_bits()).as_deref(),
            Some("Float.NaN")
        );
        // Non-canonical NaN rejected
        assert_eq!(likely_float_comment(0x7fc0_0001), None);
        assert_eq!(
            likely_float_comment(f32::INFINITY.to_bits()).as_deref(),
            Some("Float.POSITIVE_INFINITY")
        );
        assert_eq!(
            likely_float_comment(f32::NEG_INFINITY.to_bits()).as_deref(),
            Some("Float.NEGATIVE_INFINITY")
        );
        assert_eq!(
            likely_float_comment(f32::MAX.to_bits()).as_deref(),
            Some("Float.MAX_VALUE")
        );
        assert_eq!(
            likely_float_comment((std::f64::consts::PI as f32).to_bits()).as_deref(),
            Some("(float)Math.PI")
        );
        assert_eq!(
            likely_float_comment((std::f64::consts::E as f32).to_bits()).as_deref(),
            Some("(float)Math.E")
        );
        assert_eq!(
            likely_float_comment(1.0f32.to_bits()).as_deref(),
            Some("1.0f")
        );
        assert_eq!(likely_float_comment(0), None);
        assert_eq!(likely_float_comment(42), None);
        assert_eq!(likely_float_comment(0x7f01_0001), None); // likely resource ID
        assert_eq!(likely_float_comment(i32::MAX as u32), None);
        assert_eq!(likely_float_comment(i32::MIN as u32), None);

        assert_eq!(
            likely_double_comment(f64::NAN.to_bits()).as_deref(),
            Some("Double.NaN")
        );
        assert_eq!(likely_double_comment(0x7ff8_0000_0000_0001), None);
        assert_eq!(
            likely_double_comment(f64::INFINITY.to_bits()).as_deref(),
            Some("Double.POSITIVE_INFINITY")
        );
        assert_eq!(
            likely_double_comment(f64::NEG_INFINITY.to_bits()).as_deref(),
            Some("Double.NEGATIVE_INFINITY")
        );
        assert_eq!(
            likely_double_comment(f64::MAX.to_bits()).as_deref(),
            Some("Double.MAX_VALUE")
        );
        assert_eq!(
            likely_double_comment(std::f64::consts::PI.to_bits()).as_deref(),
            Some("Math.PI")
        );
        assert_eq!(
            likely_double_comment(std::f64::consts::E.to_bits()).as_deref(),
            Some("Math.E")
        );
        assert_eq!(
            likely_double_comment(1.0f64.to_bits()).as_deref(),
            Some("1.0")
        );
        assert_eq!(likely_double_comment(0), None);
        assert_eq!(likely_double_comment(i64::MAX as u64), None);
        assert_eq!(likely_double_comment(i64::MIN as u64), None);
    }

    #[test]
    fn register_formatter_rules() {
        let rf = RegisterFormatter {
            register_count: 5,
            parameter_register_count: 2,
            use_parameter_registers: true,
        };
        let mut out = String::new();
        rf.write_register(&mut out, 0);
        assert_eq!(out, "v0");
        out.clear();
        rf.write_register(&mut out, 2);
        assert_eq!(out, "v2");
        out.clear();
        rf.write_register(&mut out, 3);
        assert_eq!(out, "p0");
        out.clear();
        rf.write_register(&mut out, 4);
        assert_eq!(out, "p1");

        out.clear();
        rf.write_register_range(&mut out, 0, 0);
        assert_eq!(out, "{}");
        out.clear();
        rf.write_register_range(&mut out, 2, 3); // starts in v, ends in p -> stays v!
        assert_eq!(out, "{v2 .. v4}");
        out.clear();
        rf.write_register_range(&mut out, 3, 2);
        assert_eq!(out, "{p0 .. p1}");

        let rf_no_param = RegisterFormatter {
            use_parameter_registers: false,
            ..rf
        };
        out.clear();
        rf_no_param.write_register(&mut out, 3);
        assert_eq!(out, "v3");
        out.clear();
        rf_no_param.write_register_range(&mut out, 3, 2);
        assert_eq!(out, "{v3 .. v4}");
    }

    #[test]
    fn references_call_site_and_annotations() {
        let module = sample_module();
        let mut out = String::new();

        write_proto(&mut out, &module, ProtoIdx(1)).unwrap();
        assert_eq!(out, "(Ljava/lang/String;I)I");

        out.clear();
        write_field_ref(&mut out, &module, FieldIdx(0), None).unwrap();
        assert_eq!(out, "Lcom/example/Foo;->bar:I");

        out.clear();
        write_field_ref(&mut out, &module, FieldIdx(0), Some(TypeIdx(0))).unwrap();
        assert_eq!(out, "bar:I");

        out.clear();
        write_field_ref(&mut out, &module, FieldIdx(1), None).unwrap();
        assert_eq!(out, "Lcom/example/Foo;->`my field`:Ljava/lang/String;");

        out.clear();
        write_method_ref(&mut out, &module, MethodIdx(0), Some(TypeIdx(0))).unwrap();
        assert_eq!(out, "baz(Ljava/lang/String;I)I");

        out.clear();
        write_method_handle(&mut out, &module, MethodHandleIdx(0)).unwrap();
        assert_eq!(out, "static-get@Lcom/example/Foo;->bar:I");

        out.clear();
        write_call_site(&mut out, &module, CallSiteIdx(0)).unwrap();
        assert_eq!(
            out,
            "call_site_0(\"bar\", ()V, 0x10)@Ljava/lang/Object;->bsm()V"
        );

        let val = EncodedValue::Array(vec![
            EncodedValue::Boolean(true),
            EncodedValue::Enum(FieldIdx(0)),
            EncodedValue::Annotation(EncodedAnnotation {
                type_idx: TypeIdx(5),
                elements: vec![AnnotationElement {
                    name_idx: StringIdx(9),
                    value: EncodedValue::Null,
                }],
            }),
        ]);
        out.clear();
        write_encoded_value(&mut out, &module, &val, 4, None).unwrap();
        assert_eq!(
            out,
            "{\n        true,\n        .enum Lcom/example/Foo;->bar:I,\n        .subannotation L`pkg with space`/Ann;\n            val = null\n        .end subannotation\n    }"
        );

        let ann = AnnotationItem {
            visibility: AnnotationVisibility::Runtime,
            annotation: EncodedAnnotation {
                type_idx: TypeIdx(5),
                elements: vec![AnnotationElement {
                    name_idx: StringIdx(9),
                    value: EncodedValue::Array(vec![]),
                }],
            },
        };
        out.clear();
        write_annotation_item(&mut out, &module, &ann, 0, None).unwrap();
        assert_eq!(
            out,
            ".annotation runtime Lpkg with space/Ann;\n    val = {}\n.end annotation\n"
        );
    }

    #[test]
    fn access_and_hiddenapi_flags_order() {
        let mut out = String::new();
        write_access_and_hiddenapi_flags(
            &mut out,
            AccessFlags(AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CONSTRUCTOR),
            Some(HiddenApiFlags(3 | 0x8 | 0x10)),
            FlagTarget::Method,
        );
        assert_eq!(
            out,
            "public static constructor greylist-max-o core-platform-api test-api "
        );

        out.clear();
        write_access_and_hiddenapi_flags(
            &mut out,
            AccessFlags(AccessFlags::PUBLIC | AccessFlags::FINAL | AccessFlags::INTERFACE),
            None,
            FlagTarget::Class,
        );
        assert_eq!(out, "public final interface ");

        out.clear();
        write_access_and_hiddenapi_flags(
            &mut out,
            AccessFlags(AccessFlags::PRIVATE | AccessFlags::VOLATILE | AccessFlags::TRANSIENT),
            Some(HiddenApiFlags(HiddenApiFlags::SMALI_V3_NO_RESTRICTIONS)),
            FlagTarget::Field,
        );
        assert_eq!(out, "private volatile transient ");
    }
}
