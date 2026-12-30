//! Compiler marker extraction and provenance metadata from DEX string pools.

use dexutils_dex::model::DexModule;
use dexutils_dex::version::DexVersion;

/// Recognized Android DEX compiler tools encoded in `~~<tool>{...}` marker strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompilerTool {
    /// D8 dexer.
    D8,
    /// R8 shrinker/optimizer.
    R8,
    /// L8 library desugarer.
    L8,
    /// R8 assistant tool.
    R8Assistant,
}

/// Compilation mode reported by a compiler marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompilationMode {
    /// Debug compilation mode.
    Debug,
    /// Release compilation mode.
    Release,
}

/// R8 optimization mode reported by a compiler marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum R8Mode {
    /// Full R8 optimization mode.
    Full,
    /// ProGuard-compatibility mode.
    Compatibility,
}

/// Parsed compiler marker extracted from a DEX string pool entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilerMarker {
    /// Tool that emitted this marker.
    pub tool: CompilerTool,
    /// Tool version string, if present.
    pub version: Option<String>,
    /// Minimum target Android API level, if present.
    pub min_api: Option<u32>,
    /// Minor component of the minimum target API level, if present.
    pub min_api_minor: Option<u32>,
    /// Compilation mode (`debug` or `release`), if present.
    pub compilation_mode: Option<CompilationMode>,
    /// Compiler backend identifier (e.g., `"dex"`, `"cf"`), if present.
    pub backend: Option<String>,
    /// R8 mode (`full` or `compatibility`), if present.
    pub r8_mode: Option<R8Mode>,
    /// ProGuard/R8 mapping ID, if present.
    pub pg_map_id: Option<String>,
    /// Whether per-class checksums were embedded, if present.
    pub has_checksums: Option<bool>,
    /// Identifiers of desugared library configurations, if present.
    pub desugared_library_identifiers: Vec<String>,
    /// Raw marker string as stored in the DEX string pool.
    pub raw: String,
}

/// Aggregated compiler provenance for a single [`DexModule`].
///
/// Merged DEX files may contain multiple markers from different tools or builds;
/// all recognized markers are retained in string-pool order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompilerProvenance {
    /// All parsed compiler markers present in the module.
    pub markers: Vec<CompilerMarker>,
    /// DEX format version of the module, when built from a [`DexModule`].
    pub dex_version: Option<DexVersion>,
}

impl CompilerProvenance {
    /// Scans `module.strings` for compiler marker entries and extracts provenance metadata.
    pub fn from_module(module: &DexModule) -> Self {
        let mut markers = Vec::new();
        for s in &module.strings {
            let text = s.to_string_lossy();
            if let Some(marker) = parse_marker(&text) {
                markers.push(marker);
            }
        }
        Self {
            markers,
            dex_version: Some(module.provenance.version),
        }
    }

    /// Returns `true` if at least one D8 marker is present.
    #[inline]
    pub fn has_d8(&self) -> bool {
        self.markers.iter().any(|m| m.tool == CompilerTool::D8)
    }

    /// Returns `true` if at least one R8 marker is present.
    #[inline]
    pub fn has_r8(&self) -> bool {
        self.markers.iter().any(|m| m.tool == CompilerTool::R8)
    }

    /// Returns `true` if at least one L8 marker is present.
    #[inline]
    pub fn has_l8(&self) -> bool {
        self.markers.iter().any(|m| m.tool == CompilerTool::L8)
    }

    /// Returns `true` if any R8 marker reports [`R8Mode::Full`].
    #[inline]
    pub fn is_r8_full_mode(&self) -> bool {
        self.markers
            .iter()
            .any(|m| m.tool == CompilerTool::R8 && m.r8_mode == Some(R8Mode::Full))
    }

    /// Returns the lowest `min_api` across all markers that specify one.
    #[inline]
    pub fn min_api(&self) -> Option<u32> {
        self.markers.iter().filter_map(|m| m.min_api).min()
    }

    /// Returns `true` if any marker declares desugared library identifiers.
    #[inline]
    pub fn has_desugared_library(&self) -> bool {
        self.markers
            .iter()
            .any(|m| !m.desugared_library_identifiers.is_empty())
    }
}

fn match_tool_prefix(raw: &str) -> Option<(CompilerTool, &str)> {
    // Check longer prefixes first so `~~R8Assistant{` is not confused with `~~R8{`.
    const PREFIXES: &[(&str, CompilerTool)] = &[
        ("~~R8Assistant{", CompilerTool::R8Assistant),
        ("~~D8{", CompilerTool::D8),
        ("~~R8{", CompilerTool::R8),
        ("~~L8{", CompilerTool::L8),
    ];
    for &(prefix, tool) in PREFIXES {
        if raw.starts_with(prefix) {
            let json_start = prefix.len() - 1;
            return Some((tool, &raw[json_start..]));
        }
    }
    None
}

fn parse_marker(raw: &str) -> Option<CompilerMarker> {
    let (tool, json_src) = match_tool_prefix(raw)?;
    let mut marker = CompilerMarker {
        tool,
        version: None,
        min_api: None,
        min_api_minor: None,
        compilation_mode: None,
        backend: None,
        r8_mode: None,
        pg_map_id: None,
        has_checksums: None,
        desugared_library_identifiers: Vec::new(),
        raw: raw.to_string(),
    };

    let mut parser = JsonParser::new(json_src);
    if parser.parse_marker_object(&mut marker).is_err() {
        return None;
    }
    Some(marker)
}

const MAX_JSON_DEPTH: usize = 64;

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), ()> {
        self.skip_ws();
        if self.next() == Some(expected) {
            Ok(())
        } else {
            Err(())
        }
    }

    fn parse_marker_object(&mut self, marker: &mut CompilerMarker) -> Result<(), ()> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            return if self.pos == self.bytes.len() {
                Ok(())
            } else {
                Err(())
            };
        }

        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            self.skip_ws();

            match key.as_str() {
                "version" => {
                    if self.peek() == Some(b'"') {
                        marker.version = Some(self.parse_string()?);
                    } else {
                        self.skip_value(0)?;
                    }
                }
                "min-api" => {
                    if let Some(v) = self.try_parse_u32_or_skip()? {
                        marker.min_api = Some(v);
                    }
                }
                "min-api-minor" => {
                    if let Some(v) = self.try_parse_u32_or_skip()? {
                        marker.min_api_minor = Some(v);
                    }
                }
                "compilation-mode" => {
                    if self.peek() == Some(b'"') {
                        let mode = self.parse_string()?;
                        marker.compilation_mode = match mode.as_str() {
                            "debug" => Some(CompilationMode::Debug),
                            "release" => Some(CompilationMode::Release),
                            _ => None,
                        };
                    } else {
                        self.skip_value(0)?;
                    }
                }
                "backend" => {
                    if self.peek() == Some(b'"') {
                        marker.backend = Some(self.parse_string()?);
                    } else {
                        self.skip_value(0)?;
                    }
                }
                "r8-mode" => {
                    if self.peek() == Some(b'"') {
                        let mode = self.parse_string()?;
                        marker.r8_mode = match mode.as_str() {
                            "full" => Some(R8Mode::Full),
                            "compatibility" => Some(R8Mode::Compatibility),
                            _ => None,
                        };
                    } else {
                        self.skip_value(0)?;
                    }
                }
                "pg-map-id" => {
                    if self.peek() == Some(b'"') {
                        marker.pg_map_id = Some(self.parse_string()?);
                    } else {
                        self.skip_value(0)?;
                    }
                }
                "has-checksums" => {
                    if self.peek() == Some(b't') || self.peek() == Some(b'f') {
                        marker.has_checksums = Some(self.parse_bool()?);
                    } else {
                        self.skip_value(0)?;
                    }
                }
                "desugared-library-identifiers" if self.peek() == Some(b'[') => {
                    marker.desugared_library_identifiers = self.parse_string_array(0)?;
                }
                _ => {
                    self.skip_value(0)?;
                }
            }

            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(()),
            }
        }

        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(())
        }
    }

    fn parse_string(&mut self) -> Result<String, ()> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next().ok_or(())?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate: expect a paired low surrogate `\uXXXX`.
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err(());
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else {
                                out.push(char::from_u32(u32::from(code)).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                }
                0x00..=0x1F => return Err(()),
                0x20..=0x7F => out.push(b as char),
                _ => {
                    // Multi-byte UTF-8 sequence copied verbatim.
                    let start = self.pos - 1;
                    while let Some(nb) = self.peek() {
                        if (nb & 0xC0) == 0x80 {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    let slice = self.bytes.get(start..self.pos).ok_or(())?;
                    let ch_str = std::str::from_utf8(slice).map_err(|_| ())?;
                    out.push_str(ch_str);
                }
            }
        }
        Err(())
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.next().ok_or(())?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(()),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_bool(&mut self) -> Result<bool, ()> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(())
        }
    }

    fn parse_null(&mut self) -> Result<(), ()> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(())
        } else {
            Err(())
        }
    }

    fn try_parse_u32_or_skip(&mut self) -> Result<Option<u32>, ()> {
        self.skip_ws();
        match self.peek() {
            Some(b'0'..=b'9') => {
                let start = self.pos;
                self.skip_number()?;
                let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ())?;
                Ok(raw.parse::<u32>().ok())
            }
            Some(b'-') => {
                self.skip_number()?;
                Ok(None)
            }
            _ => {
                self.skip_value(0)?;
                Ok(None)
            }
        }
    }

    fn parse_string_array(&mut self, depth: usize) -> Result<Vec<String>, ()> {
        if depth >= MAX_JSON_DEPTH {
            return Err(());
        }
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            if self.peek() == Some(b'"') {
                out.push(self.parse_string()?);
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(out),
                _ => return Err(()),
            }
        }
    }

    fn skip_number(&mut self) -> Result<(), ()> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.next() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.next(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.next(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ()> {
        if depth >= MAX_JSON_DEPTH {
            return Err(());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b'}') => return Ok(()),
                        _ => return Err(()),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b']') => return Ok(()),
                        _ => return Err(()),
                    }
                }
            }
            Some(b't' | b'f') => {
                let _ = self.parse_bool()?;
                Ok(())
            }
            Some(b'n') => self.parse_null(),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            _ => Err(()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use dexutils_dex::model::DexProvenance;
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;

    use super::*;

    fn empty_module(strings: Vec<&str>, version: DexVersion) -> DexModule {
        DexModule {
            provenance: DexProvenance {
                version,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 112,
                container_size: 112,
                checksum_valid: None,
                signature_valid: None,
                map_item_count: 0,
            },
            strings: strings
                .into_iter()
                .map(Mutf8String::from_str_lossy)
                .collect(),
            types: Vec::new(),
            protos: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn parse_d8_and_r8_markers_from_merged_module() {
        let m = empty_module(
            vec![
                "normal string",
                r#"~~D8{"backend":"dex","compilation-mode":"debug","has-checksums":true,"min-api":26,"version":"8.2.47"}"#,
                r#"~~R8{"backend":"dex","compilation-mode":"release","has-checksums":false,"min-api":24,"min-api-minor":1,"pg-map-id":"abc123","r8-mode":"full","version":"8.3.10","unknown":{"nested":[1,2,3],"flag":null}}"#,
                r#"~~L8{"desugared-library-identifiers":["com.tools.android:desugar_jdk_libs:2.0.4"],"min-api":21,"version":"8.2.47"}"#,
                r#"~~R8Assistant{"version":"1.0.0"}"#,
            ],
            DexVersion::V038,
        );

        let prov = CompilerProvenance::from_module(&m);
        assert_eq!(prov.dex_version, Some(DexVersion::V038));
        assert_eq!(prov.markers.len(), 4);
        assert!(prov.has_d8());
        assert!(prov.has_r8());
        assert!(prov.has_l8());
        assert!(prov.is_r8_full_mode());
        assert_eq!(prov.min_api(), Some(21));
        assert!(prov.has_desugared_library());

        let r8 = &prov.markers[1];
        assert_eq!(r8.tool, CompilerTool::R8);
        assert_eq!(r8.version.as_deref(), Some("8.3.10"));
        assert_eq!(r8.min_api, Some(24));
        assert_eq!(r8.min_api_minor, Some(1));
        assert_eq!(r8.compilation_mode, Some(CompilationMode::Release));
        assert_eq!(r8.backend.as_deref(), Some("dex"));
        assert_eq!(r8.r8_mode, Some(R8Mode::Full));
        assert_eq!(r8.pg_map_id.as_deref(), Some("abc123"));
        assert_eq!(r8.has_checksums, Some(false));

        let l8 = &prov.markers[2];
        assert_eq!(
            l8.desugared_library_identifiers,
            vec!["com.tools.android:desugar_jdk_libs:2.0.4"]
        );

        let assist = &prov.markers[3];
        assert_eq!(assist.tool, CompilerTool::R8Assistant);
        assert_eq!(assist.version.as_deref(), Some("1.0.0"));
    }

    #[test]
    fn parse_compatibility_mode_and_escapes() {
        let raw =
            r#"~~R8{"r8-mode":"compatibility","version":"4.0.0\u002ddev","pg-map-id":"a\"b\\c"}"#;
        let marker = parse_marker(raw).unwrap();
        assert_eq!(marker.r8_mode, Some(R8Mode::Compatibility));
        assert_eq!(marker.version.as_deref(), Some("4.0.0-dev"));
        assert_eq!(marker.pg_map_id.as_deref(), Some("a\"b\\c"));
    }

    #[test]
    fn reject_malformed_json_markers() {
        assert!(parse_marker("~~D8{unterminated").is_none());
        assert!(parse_marker("~~R8{\"min-api\":26,}").is_none());
        assert!(parse_marker("~~D8{}trailing").is_none());
        assert!(parse_marker("~~X9{}").is_none());
        assert!(parse_marker("plain text").is_none());
    }

    #[test]
    fn empty_marker_and_no_markers() {
        let m = empty_module(vec!["~~D8{}"], DexVersion::V035);
        let prov = CompilerProvenance::from_module(&m);
        assert!(prov.has_d8());
        assert!(!prov.has_r8());
        assert!(!prov.has_l8());
        assert!(!prov.is_r8_full_mode());
        assert_eq!(prov.min_api(), None);
        assert!(!prov.has_desugared_library());
    }

    #[test]
    fn unicode_surrogate_pair_escape() {
        let raw = r#"~~D8{"version":"v\uD83D\uDE00"}"#;
        let marker = parse_marker(raw).unwrap();
        assert_eq!(marker.version.as_deref(), Some("v😀"));
    }
}
