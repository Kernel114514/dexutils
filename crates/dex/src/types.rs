//! Strongly typed DEX index newtypes, access flags, and hidden API flags.

/// Index into the DEX `string_ids` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StringIdx(pub u32);

impl StringIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `type_ids` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeIdx(pub u32);

impl TypeIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `proto_ids` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProtoIdx(pub u32);

impl ProtoIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `field_ids` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldIdx(pub u32);

impl FieldIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `method_ids` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MethodIdx(pub u32);

impl MethodIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `class_defs` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClassIdx(pub u32);

impl ClassIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `call_site_ids` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallSiteIdx(pub u32);

impl CallSiteIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into the DEX `method_handles` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MethodHandleIdx(pub u32);

impl MethodHandleIdx {
    /// Returns the index as a `usize`.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Raw DEX access flags bitmask for classes, fields, and methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AccessFlags(pub u32);

impl AccessFlags {
    /// `public` (classes, fields, methods).
    pub const PUBLIC: u32 = 0x1;
    /// `private` (classes, fields, methods).
    pub const PRIVATE: u32 = 0x2;
    /// `protected` (classes, fields, methods).
    pub const PROTECTED: u32 = 0x4;
    /// `static` (classes, fields, methods).
    pub const STATIC: u32 = 0x8;
    /// `final` (classes, fields, methods).
    pub const FINAL: u32 = 0x10;
    /// `synchronized` (methods).
    pub const SYNCHRONIZED: u32 = 0x20;
    /// `volatile` (fields; shares bit value with [`Self::BRIDGE`]).
    pub const VOLATILE: u32 = 0x40;
    /// `bridge` (methods; shares bit value with [`Self::VOLATILE`]).
    pub const BRIDGE: u32 = 0x40;
    /// `transient` (fields; shares bit value with [`Self::VARARGS`]).
    pub const TRANSIENT: u32 = 0x80;
    /// `varargs` (methods; shares bit value with [`Self::TRANSIENT`]).
    pub const VARARGS: u32 = 0x80;
    /// `native` (methods).
    pub const NATIVE: u32 = 0x100;
    /// `interface` (classes).
    pub const INTERFACE: u32 = 0x200;
    /// `abstract` (classes, methods).
    pub const ABSTRACT: u32 = 0x400;
    /// `strictfp` (methods).
    pub const STRICTFP: u32 = 0x800;
    /// `synthetic` (classes, fields, methods).
    pub const SYNTHETIC: u32 = 0x1000;
    /// `annotation` (classes).
    pub const ANNOTATION: u32 = 0x2000;
    /// `enum` (classes, fields).
    pub const ENUM: u32 = 0x4000;
    /// `constructor` (methods).
    pub const CONSTRUCTOR: u32 = 0x10000;
    /// `declared-synchronized` (methods).
    pub const DECLARED_SYNCHRONIZED: u32 = 0x20000;

    /// Returns `true` if all bits in `flag` are set.
    #[inline]
    pub fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }

    /// Returns `true` if [`Self::STATIC`] is set.
    #[inline]
    pub fn is_static(self) -> bool {
        self.contains(Self::STATIC)
    }

    /// Returns `true` if [`Self::FINAL`] is set.
    #[inline]
    pub fn is_final(self) -> bool {
        self.contains(Self::FINAL)
    }

    /// Returns `true` if [`Self::CONSTRUCTOR`] is set.
    #[inline]
    pub fn is_constructor(self) -> bool {
        self.contains(Self::CONSTRUCTOR)
    }

    /// Returns `true` if [`Self::NATIVE`] is set.
    #[inline]
    pub fn is_native(self) -> bool {
        self.contains(Self::NATIVE)
    }

    /// Returns `true` if [`Self::ABSTRACT`] is set.
    #[inline]
    pub fn is_abstract(self) -> bool {
        self.contains(Self::ABSTRACT)
    }

    /// Returns `true` if [`Self::INTERFACE`] is set.
    #[inline]
    pub fn is_interface(self) -> bool {
        self.contains(Self::INTERFACE)
    }

    /// Returns class access flag names in canonical smali order.
    pub fn class_flag_names(self) -> Vec<&'static str> {
        const CLASS_FLAGS: &[(u32, &str)] = &[
            (AccessFlags::PUBLIC, "public"),
            (AccessFlags::PRIVATE, "private"),
            (AccessFlags::PROTECTED, "protected"),
            (AccessFlags::STATIC, "static"),
            (AccessFlags::FINAL, "final"),
            (AccessFlags::INTERFACE, "interface"),
            (AccessFlags::ABSTRACT, "abstract"),
            (AccessFlags::SYNTHETIC, "synthetic"),
            (AccessFlags::ANNOTATION, "annotation"),
            (AccessFlags::ENUM, "enum"),
        ];
        collect_flag_names(self.0, CLASS_FLAGS)
    }

    /// Returns field access flag names in canonical smali order.
    pub fn field_flag_names(self) -> Vec<&'static str> {
        const FIELD_FLAGS: &[(u32, &str)] = &[
            (AccessFlags::PUBLIC, "public"),
            (AccessFlags::PRIVATE, "private"),
            (AccessFlags::PROTECTED, "protected"),
            (AccessFlags::STATIC, "static"),
            (AccessFlags::FINAL, "final"),
            (AccessFlags::VOLATILE, "volatile"),
            (AccessFlags::TRANSIENT, "transient"),
            (AccessFlags::SYNTHETIC, "synthetic"),
            (AccessFlags::ENUM, "enum"),
        ];
        collect_flag_names(self.0, FIELD_FLAGS)
    }

    /// Returns method access flag names in canonical smali order.
    pub fn method_flag_names(self) -> Vec<&'static str> {
        const METHOD_FLAGS: &[(u32, &str)] = &[
            (AccessFlags::PUBLIC, "public"),
            (AccessFlags::PRIVATE, "private"),
            (AccessFlags::PROTECTED, "protected"),
            (AccessFlags::STATIC, "static"),
            (AccessFlags::FINAL, "final"),
            (AccessFlags::SYNCHRONIZED, "synchronized"),
            (AccessFlags::BRIDGE, "bridge"),
            (AccessFlags::VARARGS, "varargs"),
            (AccessFlags::NATIVE, "native"),
            (AccessFlags::ABSTRACT, "abstract"),
            (AccessFlags::STRICTFP, "strictfp"),
            (AccessFlags::SYNTHETIC, "synthetic"),
            (AccessFlags::CONSTRUCTOR, "constructor"),
            (AccessFlags::DECLARED_SYNCHRONIZED, "declared-synchronized"),
        ];
        collect_flag_names(self.0, METHOD_FLAGS)
    }
}

fn collect_flag_names(raw: u32, table: &[(u32, &'static str)]) -> Vec<&'static str> {
    let mut out = Vec::new();
    for &(mask, name) in table {
        if (raw & mask) != 0 {
            out.push(name);
        }
    }
    out
}

/// Lossless wrapper around raw `hiddenapi_class_data_item` ULEB128 flags.
///
/// Storing the raw `u32` preserves all bits across Android 10/11 and newer
/// AOSP hidden API flag encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HiddenApiFlags(pub u32);

impl HiddenApiFlags {
    /// Sentinel value indicating no hidden API restrictions (legacy smali v3 encoding).
    pub const SMALI_V3_NO_RESTRICTIONS: u32 = 7;
    /// Low 3-bit base restriction mask (legacy smali v3 encoding).
    pub const SMALI_V3_BASE_MASK: u32 = 0x7;
    /// `core-platform-api` domain flag bit (legacy smali v3 encoding).
    pub const SMALI_V3_CORE_PLATFORM_API: u32 = 0x8;
    /// `test-api` domain flag bit (legacy smali v3 encoding).
    pub const SMALI_V3_TEST_API: u32 = 0x10;

    /// Low 4-bit base restriction value mask (AOSP encoding).
    pub const AOSP_VALUE_MASK: u32 = 0x0F;
    /// `core-platform-api` domain flag bit (AOSP encoding).
    pub const AOSP_CORE_PLATFORM_API: u32 = 0x10;
    /// `test-api` domain flag bit (AOSP encoding).
    pub const AOSP_TEST_API: u32 = 0x20;

    /// Returns the raw hidden API flag value.
    #[inline]
    pub fn raw(self) -> u32 {
        self.0
    }

    /// Returns restriction flag names in canonical order.
    ///
    /// Returns an empty vector when the raw value equals
    /// [`Self::SMALI_V3_NO_RESTRICTIONS`] (`7`).
    pub fn smali_v3_names(self) -> Vec<&'static str> {
        if self.0 == Self::SMALI_V3_NO_RESTRICTIONS {
            return Vec::new();
        }
        let mut out = Vec::new();
        match self.0 & Self::SMALI_V3_BASE_MASK {
            0 => out.push("whitelist"),
            1 => out.push("greylist"),
            2 => out.push("blacklist"),
            3 => out.push("greylist-max-o"),
            4 => out.push("greylist-max-p"),
            5 => out.push("greylist-max-q"),
            6 => out.push("greylist-max-r"),
            _ => {}
        }
        if (self.0 & Self::SMALI_V3_CORE_PLATFORM_API) != 0 {
            out.push("core-platform-api");
        }
        if (self.0 & Self::SMALI_V3_TEST_API) != 0 {
            out.push("test-api");
        }
        out
    }

    /// Returns the AOSP `refs/heads/main` base restriction value (`raw & 0x0F`).
    #[inline]
    pub fn aosp_value(self) -> u8 {
        (self.0 & Self::AOSP_VALUE_MASK) as u8
    }

    /// Returns the AOSP `refs/heads/main` domain flag bits (`raw & 0x30`).
    #[inline]
    pub fn aosp_domain_flags(self) -> u8 {
        (self.0 & 0x30) as u8
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn idx_newtypes_return_usize() {
        assert_eq!(StringIdx(42).index(), 42);
        assert_eq!(TypeIdx(1).index(), 1);
        assert_eq!(ProtoIdx(2).index(), 2);
        assert_eq!(FieldIdx(3).index(), 3);
        assert_eq!(MethodIdx(4).index(), 4);
        assert_eq!(ClassIdx(5).index(), 5);
        assert_eq!(CallSiteIdx(6).index(), 6);
        assert_eq!(MethodHandleIdx(7).index(), 7);
    }

    #[test]
    fn access_flag_helpers_and_order() {
        let all = AccessFlags(0xFFFF_FFFF);
        assert!(all.is_static());
        assert!(all.is_final());
        assert!(all.is_constructor());
        assert!(all.is_native());
        assert!(all.is_abstract());
        assert!(all.is_interface());
        assert!(all.contains(AccessFlags::PUBLIC | AccessFlags::STATIC));
        assert!(
            !AccessFlags(AccessFlags::PUBLIC).contains(AccessFlags::PUBLIC | AccessFlags::STATIC)
        );

        assert_eq!(
            all.class_flag_names(),
            vec![
                "public",
                "private",
                "protected",
                "static",
                "final",
                "interface",
                "abstract",
                "synthetic",
                "annotation",
                "enum",
            ]
        );
        assert_eq!(
            all.field_flag_names(),
            vec![
                "public",
                "private",
                "protected",
                "static",
                "final",
                "volatile",
                "transient",
                "synthetic",
                "enum",
            ]
        );
        assert_eq!(
            all.method_flag_names(),
            vec![
                "public",
                "private",
                "protected",
                "static",
                "final",
                "synchronized",
                "bridge",
                "varargs",
                "native",
                "abstract",
                "strictfp",
                "synthetic",
                "constructor",
                "declared-synchronized",
            ]
        );
        assert!(AccessFlags::default().class_flag_names().is_empty());
    }

    #[test]
    fn hiddenapi_flags_smali_and_aosp() {
        assert!(HiddenApiFlags(7).smali_v3_names().is_empty());
        assert_eq!(HiddenApiFlags(0).smali_v3_names(), vec!["whitelist"]);
        assert_eq!(HiddenApiFlags(1).smali_v3_names(), vec!["greylist"]);
        assert_eq!(HiddenApiFlags(2).smali_v3_names(), vec!["blacklist"]);
        assert_eq!(HiddenApiFlags(3).smali_v3_names(), vec!["greylist-max-o"]);
        assert_eq!(HiddenApiFlags(4).smali_v3_names(), vec!["greylist-max-p"]);
        assert_eq!(HiddenApiFlags(5).smali_v3_names(), vec!["greylist-max-q"]);
        assert_eq!(HiddenApiFlags(6).smali_v3_names(), vec!["greylist-max-r"]);
        assert_eq!(
            HiddenApiFlags(3 | 0x8 | 0x10).smali_v3_names(),
            vec!["greylist-max-o", "core-platform-api", "test-api"]
        );
        assert_eq!(
            HiddenApiFlags(7 | 0x8).smali_v3_names(),
            vec!["core-platform-api"]
        );
        let raw = 0x35;
        let f = HiddenApiFlags(raw);
        assert_eq!(f.raw(), raw);
        assert_eq!(f.aosp_value(), 0x05);
        assert_eq!(f.aosp_domain_flags(), 0x30);
    }
}
