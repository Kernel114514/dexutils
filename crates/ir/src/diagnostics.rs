//! Structured diagnostics collected across IR pipeline stages.

use std::fmt;

/// Severity level of an IR pipeline diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticSeverity {
    /// Informational message.
    Info,
    /// Non-fatal anomaly or recovered inconsistency.
    Warning,
    /// Fatal or unrecoverable issue encountered during a stage.
    Error,
}

impl fmt::Display for DiagnosticSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Info => f.write_str("info"),
            Self::Warning => f.write_str("warning"),
            Self::Error => f.write_str("error"),
        }
    }
}

/// Single diagnostic emitted by an IR construction, analysis, or lowering stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// Pipeline stage identifier (e.g., `"lift"`, `"cfg"`, `"ssa"`, `"type_solver"`).
    pub stage: &'static str,
    /// Diagnostic severity level.
    pub severity: DiagnosticSeverity,
    /// Optional code-unit offset associated with the diagnostic.
    pub offset: Option<u32>,
    /// Human-readable message describing the finding.
    pub message: String,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.offset {
            Some(off) => write!(
                f,
                "[{}] {} @{off:#x}: {}",
                self.stage, self.severity, self.message
            ),
            None => write!(f, "[{}] {}: {}", self.stage, self.severity, self.message),
        }
    }
}

/// Accumulator for [`Diagnostic`] entries produced across pipeline stages.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiagnosticSink {
    items: Vec<Diagnostic>,
}

impl DiagnosticSink {
    /// Creates an empty diagnostic sink.
    #[inline]
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Appends a preconstructed diagnostic.
    #[inline]
    pub fn push(&mut self, diagnostic: Diagnostic) {
        self.items.push(diagnostic);
    }

    /// Records an informational diagnostic.
    #[inline]
    pub fn info(&mut self, stage: &'static str, offset: Option<u32>, message: impl Into<String>) {
        self.push(Diagnostic {
            stage,
            severity: DiagnosticSeverity::Info,
            offset,
            message: message.into(),
        });
    }

    /// Records a warning diagnostic.
    #[inline]
    pub fn warn(&mut self, stage: &'static str, offset: Option<u32>, message: impl Into<String>) {
        self.push(Diagnostic {
            stage,
            severity: DiagnosticSeverity::Warning,
            offset,
            message: message.into(),
        });
    }

    /// Records an error diagnostic.
    #[inline]
    pub fn error(&mut self, stage: &'static str, offset: Option<u32>, message: impl Into<String>) {
        self.push(Diagnostic {
            stage,
            severity: DiagnosticSeverity::Error,
            offset,
            message: message.into(),
        });
    }

    /// Appends all diagnostics from `other` in order.
    #[inline]
    pub fn extend(&mut self, other: DiagnosticSink) {
        self.items.extend(other.items);
    }

    /// Returns all collected diagnostics in emission order.
    #[inline]
    pub fn items(&self) -> &[Diagnostic] {
        &self.items
    }

    /// Returns `true` if any collected diagnostic has [`DiagnosticSeverity::Error`].
    #[inline]
    pub fn has_errors(&self) -> bool {
        self.items
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error)
    }

    /// Returns `true` if no diagnostics have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns the number of collected diagnostics.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn sink_collects_and_reports_errors() {
        let mut sink = DiagnosticSink::new();
        assert!(sink.is_empty());
        assert_eq!(sink.len(), 0);
        assert!(!sink.has_errors());

        sink.info("cfg", None, "entry synthesized");
        sink.warn("lift", Some(0x14), "unreachable payload");
        assert_eq!(sink.len(), 2);
        assert!(!sink.has_errors());

        sink.error("ssa", Some(0x20), "invalid register");
        assert!(sink.has_errors());
        assert_eq!(sink.len(), 3);
        assert_eq!(sink.items()[1].offset, Some(0x14));
        assert_eq!(sink.items()[2].severity, DiagnosticSeverity::Error);
    }

    #[test]
    fn sink_extend_preserves_order() {
        let mut a = DiagnosticSink::default();
        a.info("stage1", Some(0), "first");
        let mut b = DiagnosticSink::default();
        b.warn("stage2", None, "second");
        a.extend(b);

        assert_eq!(a.len(), 2);
        assert_eq!(a.items()[0].stage, "stage1");
        assert_eq!(a.items()[1].stage, "stage2");
    }

    #[test]
    fn severity_ordering_and_display() {
        assert!(DiagnosticSeverity::Info < DiagnosticSeverity::Warning);
        assert!(DiagnosticSeverity::Warning < DiagnosticSeverity::Error);

        let d = Diagnostic {
            stage: "lift",
            severity: DiagnosticSeverity::Warning,
            offset: Some(0x10),
            message: "test".to_string(),
        };
        assert_eq!(d.to_string(), "[lift] warning @0x10: test");
    }
}
