//! Error types returned by the DEX parser.

use std::fmt;

/// Categorizes errors encountered while parsing or validating a DEX file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DexErrorKind {
    /// Reached end of input before reading the expected number of bytes.
    UnexpectedEof,
    /// DEX magic bytes were unrecognized or malformed.
    InvalidMagic,
    /// DEX version is unsupported (e.g., `036` or unknown).
    UnsupportedVersion,
    /// Endian tag did not match little-endian or big-endian constants.
    InvalidEndian,
    /// Header field failed structural or range validation.
    InvalidHeader,
    /// Adler-32 checksum verification failed.
    InvalidChecksum,
    /// SHA-1 signature verification failed.
    InvalidSignature,
    /// `map_list` section is invalid or malformed.
    InvalidMap,
    /// LEB128 integer encoding is truncated or overflows 32 bits.
    InvalidLeb128,
    /// Modified UTF-8 string encoding is invalid.
    InvalidMutf8,
    /// Table index is out of bounds.
    InvalidIndex,
    /// File or section offset is out of bounds or invalid.
    InvalidOffset,
    /// Offset or size does not satisfy required alignment.
    InvalidAlignment,
    /// Generic malformed or inconsistent DEX data.
    InvalidData,
    /// Dalvik bytecode instruction is invalid or truncated.
    InvalidInstruction,
    /// Integer arithmetic overflow occurred.
    Overflow,
}

/// Error produced during DEX parsing or validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexError {
    /// High-level error category.
    pub kind: DexErrorKind,
    /// Byte offset where the error occurred, if applicable.
    pub offset: Option<usize>,
    /// Human-readable description of the error.
    pub message: String,
}

impl DexError {
    /// Creates a new error without an associated byte offset.
    pub fn new(kind: DexErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            offset: None,
            message: message.into(),
        }
    }

    /// Creates a new error associated with a byte offset.
    pub fn at(kind: DexErrorKind, offset: usize, message: impl Into<String>) -> Self {
        Self {
            kind,
            offset: Some(offset),
            message: message.into(),
        }
    }
}

impl fmt::Display for DexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.offset {
            Some(off) => write!(f, "{:?} at offset {off:#x}: {}", self.kind, self.message),
            None => write!(f, "{:?}: {}", self.kind, self.message),
        }
    }
}

impl std::error::Error for DexError {}

/// Result alias for DEX parsing operations.
pub type DexResult<T> = Result<T, DexError>;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn display_without_offset() {
        let err = DexError::new(DexErrorKind::InvalidMagic, "bad magic");
        assert_eq!(err.offset, None);
        assert_eq!(err.to_string(), "InvalidMagic: bad magic");
    }

    #[test]
    fn display_with_offset() {
        let err = DexError::at(DexErrorKind::UnexpectedEof, 0x20, "short read");
        assert_eq!(err.offset, Some(0x20));
        assert_eq!(err.to_string(), "UnexpectedEof at offset 0x20: short read");
    }
}
