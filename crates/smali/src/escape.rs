//! String, character, simple-name, and type-descriptor escaping rules for smali.

use std::fmt::Write as _;

use dexutils_dex::mutf8::Mutf8String;

/// Returns `true` if `unit` is a Unicode `Zs` (`SPACE_SEPARATOR`) BMP code unit.
#[inline]
pub fn is_space_separator(unit: u16) -> bool {
    matches!(
        unit,
        0x0020 | 0x00A0 | 0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000
    )
}

/// Appends a single UTF-16 code unit escaped for smali literals.
///
/// - `'`, `"`, and `\` are backslash-escaped in both string and char literals.
/// - `\n`, `\r`, and `\t` are emitted as `\n`, `\r`, and `\t`.
/// - Other printable ASCII (`0x20..0x7F`) is emitted literally.
/// - Everything else (including `\b`, `\f`, `0x7F`, non-ASCII, and surrogates)
///   is emitted as lowercase `\uXXXX`.
pub fn write_escaped_char(out: &mut String, ch: u16) {
    match ch {
        0x0027 => out.push_str("\\'"),
        0x0022 => out.push_str("\\\""),
        0x005C => out.push_str("\\\\"),
        0x000A => out.push_str("\\n"),
        0x000D => out.push_str("\\r"),
        0x0009 => out.push_str("\\t"),
        0x0020..0x007F => out.push(ch as u8 as char),
        _ => {
            let _ = write!(out, "\\u{ch:04x}");
        }
    }
}

/// Appends the escaped contents of a [`Mutf8String`] without surrounding quotes.
pub fn write_escaped_mutf8(out: &mut String, s: &Mutf8String) {
    for &unit in s.utf16_units() {
        write_escaped_char(out, unit);
    }
}

/// Appends a double-quoted, escaped smali string literal (`"..."`).
pub fn write_quoted_string(out: &mut String, s: &Mutf8String) {
    out.push('"');
    write_escaped_mutf8(out, s);
    out.push('"');
}

/// Appends a single-quoted, escaped smali character literal (`'...'`).
pub fn write_char_literal(out: &mut String, ch: u16) {
    out.push('\'');
    write_escaped_char(out, ch);
    out.push('\'');
}

fn push_utf16_units(out: &mut String, units: &[u16]) {
    for decoded in char::decode_utf16(units.iter().copied()) {
        out.push(decoded.unwrap_or(char::REPLACEMENT_CHARACTER));
    }
}

fn write_simple_name_units(out: &mut String, units: &[u16], quoted: bool) {
    if quoted {
        out.push('`');
    }
    push_utf16_units(out, units);
    if quoted {
        out.push('`');
    }
}

/// Appends a simple name, wrapping it in backticks if any UTF-16 code unit
/// satisfies [`is_space_separator`].
pub fn write_simple_name(out: &mut String, s: &Mutf8String) {
    let units = s.utf16_units();
    let has_space = units.iter().any(|&u| is_space_separator(u));
    write_simple_name_units(out, units, has_space);
}

/// Appends a type descriptor, quoting each `/`-separated class segment that
/// contains a Unicode space separator (`Zs`).
///
/// Array prefixes (`[`) and primitive descriptors are emitted verbatim.
/// Malformed descriptors are emitted without panicking.
pub fn write_type_descriptor_quoted(out: &mut String, s: &Mutf8String) {
    let units = s.utf16_units();
    let mut pos = 0;
    while pos < units.len() && units[pos] == u16::from(b'[') {
        out.push('[');
        pos += 1;
    }

    if pos >= units.len() {
        return;
    }

    if units[pos] != u16::from(b'L') {
        push_utf16_units(out, &units[pos..]);
        return;
    }

    // Validate basic `L...;` structure before segment-by-segment quoting so
    // malformed descriptors fall back cleanly instead of panicking.
    let body_start = pos + 1;
    let body_end = units.len() - 1;
    if body_end <= body_start || units[body_end] != u16::from(b';') {
        push_utf16_units(out, &units[pos..]);
        return;
    }

    let body = &units[body_start..body_end];
    if body
        .split(|&u| u == u16::from(b'/'))
        .any(|seg| seg.is_empty())
    {
        push_utf16_units(out, &units[pos..]);
        return;
    }

    out.push('L');
    for (idx, seg) in body.split(|&u| u == u16::from(b'/')).enumerate() {
        if idx > 0 {
            out.push('/');
        }
        let has_space = seg.iter().any(|&u| is_space_separator(u));
        write_simple_name_units(out, seg, has_space);
    }
    out.push(';');
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn space_separator_detection() {
        for cp in [
            0x0020u16, 0x00A0, 0x1680, 0x2000, 0x2005, 0x200A, 0x202F, 0x205F, 0x3000,
        ] {
            assert!(is_space_separator(cp), "expected {cp:#06x} to be Zs");
        }
        for cp in [
            0x0009u16, 0x000A, 0x000D, 0x001F, 0x0021, 0x00A1, 0x200B, 0xFEFF,
        ] {
            assert!(!is_space_separator(cp), "expected {cp:#06x} not to be Zs");
        }
    }

    #[test]
    fn escaped_chars_match_smali_v3() {
        let cases: &[(u16, &str)] = &[
            (u16::from(b'\''), "\\'"),
            (u16::from(b'"'), "\\\""),
            (u16::from(b'\\'), "\\\\"),
            (u16::from(b'\n'), "\\n"),
            (u16::from(b'\r'), "\\r"),
            (u16::from(b'\t'), "\\t"),
            (0x0008, "\\u0008"), // \b NOT special-cased
            (0x000C, "\\u000c"), // \f NOT special-cased
            (0x0000, "\\u0000"),
            (0x001F, "\\u001f"),
            (0x0020, " "),
            (0x007E, "~"),
            (0x007F, "\\u007f"),
            (0x0080, "\\u0080"),
            (0x00E9, "\\u00e9"),
            (0x4E2D, "\\u4e2d"),
            (0xD800, "\\ud800"), // lone high surrogate
            (0xDC00, "\\udc00"), // lone low surrogate
        ];

        for &(unit, expected) in cases {
            let mut out = String::new();
            write_escaped_char(&mut out, unit);
            assert_eq!(out, expected, "unit {unit:#06x}");

            let mut lit = String::new();
            write_char_literal(&mut lit, unit);
            assert_eq!(lit, format!("'{expected}'"), "char literal {unit:#06x}");
        }
    }

    #[test]
    fn quoted_string_with_surrogates_and_controls() {
        let s = Mutf8String::from_utf16(vec![
            u16::from(b'a'),
            0x0008,
            0x000C,
            u16::from(b'\''),
            u16::from(b'"'),
            u16::from(b'\\'),
            u16::from(b'\n'),
            0xD83D,
            0xDE00,
        ]);
        let mut out = String::new();
        write_quoted_string(&mut out, &s);
        assert_eq!(out, "\"a\\u0008\\u000c\\'\\\"\\\\\\n\\ud83d\\ude00\"");
    }

    #[test]
    fn simple_name_quoting() {
        let mut out = String::new();
        write_simple_name(&mut out, &Mutf8String::from_str_lossy("normal_name"));
        assert_eq!(out, "normal_name");

        out.clear();
        write_simple_name(&mut out, &Mutf8String::from_str_lossy("has space"));
        assert_eq!(out, "`has space`");

        out.clear();
        write_simple_name(
            &mut out,
            &Mutf8String::from_utf16(vec![b'a' as u16, 0x3000, b'b' as u16]),
        );
        assert_eq!(out, "`a\u{3000}b`");

        // Tab is NOT a Zs space separator
        out.clear();
        write_simple_name(&mut out, &Mutf8String::from_str_lossy("tab\there"));
        assert_eq!(out, "tab\there");
    }

    #[test]
    fn type_descriptor_quoting() {
        let cases = [
            ("V", "V"),
            ("[I", "[I"),
            ("[[Ljava/lang/String;", "[[Ljava/lang/String;"),
            ("Lmy pkg/Inner Class;", "L`my pkg`/`Inner Class`;"),
            ("[La/b c/D;", "[La/`b c`/D;"),
            ("Lno/spaces/Here;", "Lno/spaces/Here;"),
            ("Lpkg\u{00A0}name/Cls;", "L`pkg\u{00A0}name`/Cls;"),
        ];
        for (input, expected) in cases {
            let mut out = String::new();
            write_type_descriptor_quoted(&mut out, &Mutf8String::from_str_lossy(input));
            assert_eq!(out, expected, "input {input}");
        }

        // Malformed descriptors do not panic
        for bad in ["", "[", "L;", "L/a;", "La//b;", "La/;", "Lno_semi"] {
            let mut out = String::new();
            write_type_descriptor_quoted(&mut out, &Mutf8String::from_str_lossy(bad));
            assert_eq!(out, bad);
        }
    }
}
