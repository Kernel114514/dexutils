//! Configuration options for Java AST reconstruction and emission.

/// Options controlling Java decompilation, path mapping, and emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaOptions {
    /// Whether to emit synthetic members (`ACC_SYNTHETIC`).
    pub show_synthetic: bool,
    /// Maximum nesting depth allowed during control-flow region structuring.
    pub max_region_depth: usize,
    /// Treat output filesystem paths as case-insensitive when resolving collisions.
    pub case_insensitive_paths: bool,
    /// Escape Windows-reserved device names (e.g., `CON`, `NUL`, `COM1`, `LPT1`).
    pub modify_windows_reserved: bool,
    /// Optional allowlist of class descriptors or dotted names to emit.
    pub class_filter: Option<Vec<String>>,
    /// Number of worker threads for parallel class emission (`1` = single-threaded).
    pub jobs: usize,
    /// Whether to emit pipeline diagnostics as Java comments in generated units.
    pub emit_diagnostics_comments: bool,
}

impl Default for JavaOptions {
    fn default() -> Self {
        Self {
            show_synthetic: false,
            max_region_depth: 512,
            case_insensitive_paths: false,
            modify_windows_reserved: cfg!(windows),
            class_filter: None,
            jobs: 1,
            emit_diagnostics_comments: true,
        }
    }
}
