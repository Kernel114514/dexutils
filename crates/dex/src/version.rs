//! Supported Android DEX format versions (`035`–`041`).

use std::fmt;

use crate::error::{DexError, DexErrorKind, DexResult};

/// Recognized Android DEX format versions.
///
/// Version `036` was skipped by Android and is rejected as unsupported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DexVersion {
    /// DEX `035` (`dex\n035\0`).
    V035,
    /// DEX `037` (`dex\n037\0`): interface default/static methods, enforced class-def order.
    V037,
    /// DEX `038` (`dex\n038\0`): call sites, method handles, `invoke-polymorphic`/`invoke-custom`.
    V038,
    /// DEX `039` (`dex\n039\0`): `const-method-handle`, `const-method-type`, hiddenapi extension.
    V039,
    /// DEX `040` (`dex\n040\0`): Unicode `Zs` space characters in `SimpleName` identifiers.
    V040,
    /// DEX `041` (`dex\n041\0`): container DEX format with `0x78`-byte header.
    V041,
}

impl DexVersion {
    /// Parses a DEX version from an 8-byte header magic value.
    pub fn from_magic(magic: [u8; 8]) -> DexResult<Self> {
        if &magic[0..4] != b"dex\n" || magic[7] != 0 {
            return Err(DexError::at(
                DexErrorKind::InvalidMagic,
                0,
                format!("invalid DEX magic bytes: {magic:02x?}"),
            ));
        }
        match &magic[4..7] {
            b"035" => Ok(Self::V035),
            b"037" => Ok(Self::V037),
            b"038" => Ok(Self::V038),
            b"039" => Ok(Self::V039),
            b"040" => Ok(Self::V040),
            b"041" => Ok(Self::V041),
            other => Err(DexError::at(
                DexErrorKind::UnsupportedVersion,
                4,
                format!(
                    "unsupported DEX version {:?}",
                    String::from_utf8_lossy(other)
                ),
            )),
        }
    }

    /// Returns the numeric version (e.g., `35`, `37`, ..., `41`).
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::V035 => 35,
            Self::V037 => 37,
            Self::V038 => 38,
            Self::V039 => 39,
            Self::V040 => 40,
            Self::V041 => 41,
        }
    }

    /// Returns the default Android API level associated with this DEX version.
    pub const fn default_api_level(self) -> u32 {
        match self {
            Self::V035 => 23,
            Self::V037 => 24,
            Self::V038 => 26,
            Self::V039 => 28,
            Self::V040 => 30,
            Self::V041 => 35,
        }
    }

    /// Returns the required header size in bytes (`0x70` for `< 041`, `0x78` for `041`).
    pub const fn expected_header_size(self) -> u32 {
        match self {
            Self::V041 => 0x78,
            _ => 0x70,
        }
    }

    /// Returns `true` if this version uses the multi-DEX container format (`041`).
    pub const fn is_container(self) -> bool {
        matches!(self, Self::V041)
    }

    /// Returns `true` if class-def topological order is enforced (`>= 037`).
    pub const fn enforces_class_def_order(self) -> bool {
        self.as_u32() >= 37
    }

    /// Returns `true` if interface default and static methods are supported (`>= 037`).
    pub const fn supports_default_methods(self) -> bool {
        self.as_u32() >= 37
    }

    /// Returns the 8-byte magic header corresponding to this version.
    pub const fn to_magic(self) -> [u8; 8] {
        match self {
            Self::V035 => *b"dex\n035\0",
            Self::V037 => *b"dex\n037\0",
            Self::V038 => *b"dex\n038\0",
            Self::V039 => *b"dex\n039\0",
            Self::V040 => *b"dex\n040\0",
            Self::V041 => *b"dex\n041\0",
        }
    }
}

impl fmt::Display for DexVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::V035 => f.write_str("035"),
            Self::V037 => f.write_str("037"),
            Self::V038 => f.write_str("038"),
            Self::V039 => f.write_str("039"),
            Self::V040 => f.write_str("040"),
            Self::V041 => f.write_str("041"),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_versions() {
        let versions = [
            (DexVersion::V035, 35, 23, 0x70, false, false),
            (DexVersion::V037, 37, 24, 0x70, false, true),
            (DexVersion::V038, 38, 26, 0x70, false, true),
            (DexVersion::V039, 39, 28, 0x70, false, true),
            (DexVersion::V040, 40, 30, 0x70, false, true),
            (DexVersion::V041, 41, 35, 0x78, true, true),
        ];
        for (v, num, api, hdr, container, post_37) in versions {
            let magic = v.to_magic();
            assert_eq!(DexVersion::from_magic(magic).unwrap(), v);
            assert_eq!(v.as_u32(), num);
            assert_eq!(v.default_api_level(), api);
            assert_eq!(v.expected_header_size(), hdr);
            assert_eq!(v.is_container(), container);
            assert_eq!(v.enforces_class_def_order(), post_37);
            assert_eq!(v.supports_default_methods(), post_37);
            assert_eq!(v.to_string(), format!("{num:03}"));
        }
    }

    #[test]
    fn reject_invalid_and_v036() {
        assert_eq!(
            DexVersion::from_magic(*b"dex\n036\0").unwrap_err().kind,
            DexErrorKind::UnsupportedVersion
        );
        assert_eq!(
            DexVersion::from_magic(*b"dex\n042\0").unwrap_err().kind,
            DexErrorKind::UnsupportedVersion
        );
        assert_eq!(
            DexVersion::from_magic(*b"dey\n035\0").unwrap_err().kind,
            DexErrorKind::InvalidMagic
        );
        assert_eq!(
            DexVersion::from_magic(*b"dex\n035\n").unwrap_err().kind,
            DexErrorKind::InvalidMagic
        );
    }
}
