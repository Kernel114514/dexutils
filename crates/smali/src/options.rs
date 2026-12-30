//! Configuration options controlling smali emission.

/// Options controlling how DEX items are formatted as smali text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmaliOptions {
    /// Target Android API level override, or `None` to derive from the DEX version.
    pub api_level: Option<u32>,
    /// Format parameter registers as `pN` instead of `vN`.
    pub parameter_registers: bool,
    /// Emit `.locals <count>` instead of `.registers <count>`.
    pub use_locals_directive: bool,
    /// Number labels sequentially per prefix instead of by code-unit offset.
    pub sequential_labels: bool,
    /// Emit debug directives (`.source`, `.line`, `.local`, `.end local`, `.restart local`, `.prologue`).
    pub debug_info: bool,
    /// Emit `#@<hex>` code-unit offset comments before instructions.
    pub code_offsets: bool,
    /// Emit helper comments (`# getter for:`, `# setter for:`, `# invokes:`, etc.)
    /// before calls to synthetic `access$*` methods.
    pub accessor_comments: bool,
    /// Elide the defining class prefix on field and method references within the current class.
    pub implicit_references: bool,
    /// Treat output directory paths as case-insensitive when resolving filename collisions.
    pub case_insensitive_paths: bool,
    /// Disambiguate Windows reserved device filenames (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`).
    pub modify_windows_reserved: bool,
    /// Optional allow-list of class descriptors (e.g., `Ljava/lang/Object;`) to emit.
    pub class_filter: Option<Vec<String>>,
    /// Worker thread count for emitting classes (`0` or `1` runs single-threaded).
    pub jobs: usize,
}

impl Default for SmaliOptions {
    fn default() -> Self {
        Self {
            api_level: None,
            parameter_registers: true,
            use_locals_directive: false,
            sequential_labels: false,
            debug_info: true,
            code_offsets: false,
            accessor_comments: true,
            implicit_references: false,
            case_insensitive_paths: false,
            modify_windows_reserved: cfg!(windows),
            class_filter: None,
            jobs: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options() {
        let opts = SmaliOptions::default();
        assert_eq!(opts.api_level, None);
        assert!(opts.parameter_registers);
        assert!(!opts.use_locals_directive);
        assert!(!opts.sequential_labels);
        assert!(opts.debug_info);
        assert!(!opts.code_offsets);
        assert!(opts.accessor_comments);
        assert!(!opts.implicit_references);
        assert!(!opts.case_insensitive_paths);
        assert_eq!(opts.modify_windows_reserved, cfg!(windows));
        assert_eq!(opts.class_filter, None);
        assert_eq!(opts.jobs, 1);
    }

    #[test]
    fn clone_and_eq() {
        let a = SmaliOptions {
            api_level: Some(33),
            class_filter: Some(vec!["Lcom/example/A;".to_string()]),
            ..Default::default()
        };
        let b = a.clone();
        assert_eq!(a, b);
    }
}
