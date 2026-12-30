//! Multi-DEX `v041` container header enumeration and integrity verification.

use crate::checksum::{verify_dex_checksum, verify_dex_signature};
use crate::error::{DexError, DexErrorKind, DexResult};
use crate::header::DexHeader;

/// Configuration options controlling header and container parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseOptions {
    /// When `true`, verifies each logical DEX entry's Adler-32 checksum.
    pub verify_checksum: bool,
    /// When `true`, verifies each logical DEX entry's SHA-1 signature.
    pub verify_signature: bool,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            verify_checksum: true,
            verify_signature: true,
        }
    }
}

/// Header and verification metadata for a single logical DEX entry within a file or container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderEntry {
    /// Zero-based index of this logical DEX entry within the container.
    pub entry_index: usize,
    /// Parsed header for this entry.
    pub header: DexHeader,
    /// Checksum verification outcome, or `None` if skipped.
    pub checksum_valid: Option<bool>,
    /// Signature verification outcome, or `None` if skipped.
    pub signature_valid: Option<bool>,
}

/// Parses all logical DEX headers in `bytes` (single DEX for `v035`–`v040`,
/// or concatenated entries for `v041` containers).
///
/// Advances strictly by `header.file_size` with no extra alignment rounding and
/// verifies Adler-32/SHA-1 according to `options`.
pub fn parse_container_headers(
    bytes: &[u8],
    options: &ParseOptions,
) -> DexResult<Vec<HeaderEntry>> {
    let mut entries = Vec::new();
    let mut offset: usize = 0;
    let mut expected_container_size: Option<u32> = None;

    loop {
        let header = DexHeader::parse(bytes, offset)?;
        if header.file_size == 0 {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                offset + 0x20,
                "DEX file_size must be non-zero",
            ));
        }

        if let Some(cs) = expected_container_size {
            if !header.version.is_container() {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset,
                    format!(
                        "container entry {} has non-container version {}",
                        entries.len(),
                        header.version
                    ),
                ));
            }
            if header.container_size != cs {
                return Err(DexError::at(
                    DexErrorKind::InvalidHeader,
                    offset + 0x70,
                    format!(
                        "container entry {} container_size {:#x} does not match first entry {cs:#x}",
                        entries.len(),
                        header.container_size
                    ),
                ));
            }
        } else {
            expected_container_size = Some(header.container_size);
        }

        let checksum_valid = if options.verify_checksum {
            let valid = verify_dex_checksum(
                bytes,
                header.header_offset as usize,
                header.file_size as usize,
                header.checksum,
            )?;
            if !valid {
                return Err(DexError::at(
                    DexErrorKind::InvalidChecksum,
                    offset + 0x08,
                    format!("Adler-32 checksum mismatch for DEX entry {}", entries.len()),
                ));
            }
            Some(true)
        } else {
            None
        };

        let signature_valid = if options.verify_signature {
            let valid = verify_dex_signature(
                bytes,
                header.header_offset as usize,
                header.file_size as usize,
                &header.signature,
            )?;
            if !valid {
                return Err(DexError::at(
                    DexErrorKind::InvalidSignature,
                    offset + 0x0C,
                    format!("SHA-1 signature mismatch for DEX entry {}", entries.len()),
                ));
            }
            Some(true)
        } else {
            None
        };

        let is_last = header.is_last_entry();
        let file_size = header.file_size as usize;
        let container_size = header.container_size as usize;

        entries.push(HeaderEntry {
            entry_index: entries.len(),
            header,
            checksum_valid,
            signature_valid,
        });

        if is_last {
            break;
        }

        let next = offset.checked_add(file_size).ok_or_else(|| {
            DexError::at(
                DexErrorKind::Overflow,
                offset,
                "container entry offset overflow",
            )
        })?;
        if next >= container_size || next >= bytes.len() {
            return Err(DexError::at(
                DexErrorKind::InvalidHeader,
                offset,
                format!(
                    "container entry ends at {next:#x}, expected container_size {container_size:#x}"
                ),
            ));
        }
        offset = next;
    }

    Ok(entries)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::checksum::{adler32, sha1};
    use crate::header::ENDIAN_CONSTANT;
    use crate::version::DexVersion;

    fn seal_dex(container: &mut [u8], header_off: usize, file_size: usize) {
        let sig = sha1(&container[header_off + 0x20..header_off + file_size]);
        container[header_off + 0x0C..header_off + 0x20].copy_from_slice(&sig);
        let csum = adler32(&container[header_off + 0x0C..header_off + file_size]);
        container[header_off + 0x08..header_off + 0x0C].copy_from_slice(&csum.to_le_bytes());
    }

    fn write_entry(
        container: &mut [u8],
        header_off: usize,
        version: DexVersion,
        file_size: u32,
        container_size: u32,
        map_off: u32,
    ) {
        container[header_off..header_off + 8].copy_from_slice(&version.to_magic());
        container[header_off + 0x20..header_off + 0x24].copy_from_slice(&file_size.to_le_bytes());
        container[header_off + 0x24..header_off + 0x28]
            .copy_from_slice(&version.expected_header_size().to_le_bytes());
        container[header_off + 0x28..header_off + 0x2C]
            .copy_from_slice(&ENDIAN_CONSTANT.to_le_bytes());
        container[header_off + 0x34..header_off + 0x38].copy_from_slice(&map_off.to_le_bytes());
        if version.is_container() {
            container[header_off + 0x70..header_off + 0x74]
                .copy_from_slice(&container_size.to_le_bytes());
            container[header_off + 0x74..header_off + 0x78]
                .copy_from_slice(&(header_off as u32).to_le_bytes());
        }
        seal_dex(container, header_off, file_size as usize);
    }

    #[test]
    fn parse_single_v035() {
        let mut buf = vec![0u8; 0x80];
        write_entry(&mut buf, 0, DexVersion::V035, 0x80, 0x80, 0x70);
        let entries = parse_container_headers(&buf, &ParseOptions::default()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].entry_index, 0);
        assert_eq!(entries[0].checksum_valid, Some(true));
        assert_eq!(entries[0].signature_valid, Some(true));
    }

    #[test]
    fn parse_two_dex_v041_container() {
        // Note: first entry size 0x82 is intentionally NOT 4-byte aligned to verify no rounding.
        let size0 = 0x82usize;
        let size1 = 0x80usize;
        let total = size0 + size1;
        let mut buf = vec![0u8; total];
        write_entry(
            &mut buf,
            0,
            DexVersion::V041,
            size0 as u32,
            total as u32,
            0x78,
        );
        write_entry(
            &mut buf,
            size0,
            DexVersion::V041,
            size1 as u32,
            total as u32,
            0x78,
        );

        let entries = parse_container_headers(&buf, &ParseOptions::default()).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].entry_index, 0);
        assert_eq!(entries[0].header.header_offset, 0);
        assert!(entries[0].header.is_first_entry());
        assert!(!entries[0].header.is_last_entry());

        assert_eq!(entries[1].entry_index, 1);
        assert_eq!(entries[1].header.header_offset, size0 as u32);
        assert!(!entries[1].header.is_first_entry());
        assert!(entries[1].header.is_last_entry());
    }

    #[test]
    fn checksum_and_signature_failure_handling() {
        let mut buf = vec![0u8; 0x80];
        write_entry(&mut buf, 0, DexVersion::V035, 0x80, 0x80, 0x70);
        buf[0x7F] ^= 0xFF;

        assert_eq!(
            parse_container_headers(&buf, &ParseOptions::default())
                .unwrap_err()
                .kind,
            DexErrorKind::InvalidChecksum
        );
        assert_eq!(
            parse_container_headers(
                &buf,
                &ParseOptions {
                    verify_checksum: false,
                    verify_signature: true,
                }
            )
            .unwrap_err()
            .kind,
            DexErrorKind::InvalidSignature
        );
        let skipped = parse_container_headers(
            &buf,
            &ParseOptions {
                verify_checksum: false,
                verify_signature: false,
            },
        )
        .unwrap();
        assert_eq!(skipped[0].checksum_valid, None);
        assert_eq!(skipped[0].signature_valid, None);
    }
}
