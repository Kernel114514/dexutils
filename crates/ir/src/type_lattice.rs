//! Type lattice for register-based IR type inference.

use crate::hierarchy::TypeHierarchy;
use crate::signature::GenericType;

/// Bitmask tracking candidate Dalvik/JVM types for an unresolved value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnknownKind(pub u16);

impl UnknownKind {
    /// `boolean` (`Z`).
    pub const BOOLEAN: u16 = 1 << 0;
    /// `byte` (`B`).
    pub const BYTE: u16 = 1 << 1;
    /// `short` (`S`).
    pub const SHORT: u16 = 1 << 2;
    /// `char` (`C`).
    pub const CHAR: u16 = 1 << 3;
    /// `int` (`I`).
    pub const INT: u16 = 1 << 4;
    /// `float` (`F`).
    pub const FLOAT: u16 = 1 << 5;
    /// `long` (`J`).
    pub const LONG: u16 = 1 << 6;
    /// `double` (`D`).
    pub const DOUBLE: u16 = 1 << 7;
    /// Object reference (`L...;`).
    pub const OBJECT: u16 = 1 << 8;
    /// Array reference (`[...]`).
    pub const ARRAY: u16 = 1 << 9;
    /// `null` literal.
    pub const NULL: u16 = 1 << 10;

    /// Any 32-bit integral type (`boolean`, `byte`, `short`, `char`, `int`).
    pub const ANY_NARROW_INTEGRAL: Self =
        Self(Self::BOOLEAN | Self::BYTE | Self::SHORT | Self::CHAR | Self::INT);
    /// Any 32-bit primitive type (integral or `float`).
    pub const ANY_NARROW: Self = Self(Self::ANY_NARROW_INTEGRAL.0 | Self::FLOAT);
    /// Either `int` or `boolean`.
    pub const INT_BOOLEAN: Self = Self(Self::INT | Self::BOOLEAN);
    /// Either `byte` or `boolean`.
    pub const BYTE_BOOLEAN: Self = Self(Self::BYTE | Self::BOOLEAN);
    /// Either `int` or `float`.
    pub const INT_FLOAT: Self = Self(Self::INT | Self::FLOAT);
    /// Any 64-bit primitive type (`long` or `double`).
    pub const ANY_WIDE: Self = Self(Self::LONG | Self::DOUBLE);
    /// Any reference type (`object`, `array`, or `null`).
    pub const ANY_REF: Self = Self(Self::OBJECT | Self::ARRAY | Self::NULL);
    /// Any known Dalvik/JVM type category.
    pub const UNKNOWN: Self = Self(Self::ANY_NARROW.0 | Self::ANY_WIDE.0 | Self::ANY_REF.0);

    /// Returns `true` if no candidate bits are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `mask` are set.
    #[inline]
    pub const fn contains(self, mask: u16) -> bool {
        (self.0 & mask) == mask
    }

    /// Returns `true` if any bit in `mask` is set.
    #[inline]
    pub const fn intersects(self, mask: u16) -> bool {
        (self.0 & mask) != 0
    }

    /// Returns the union of two candidate masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two candidate masks.
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

/// Abstract type element in the IR type inference lattice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrType {
    /// Bottom element (no type information observed yet).
    Bottom,
    /// `Z`
    Boolean,
    /// `B`
    Byte,
    /// `S`
    Short,
    /// `C`
    Char,
    /// `I`
    Int,
    /// `J`
    Long,
    /// `F`
    Float,
    /// `D`
    Double,
    /// The `null` literal type.
    Null,
    /// Class/interface reference descriptor (e.g., `"Ljava/lang/String;"`).
    Ref(String),
    /// Array type with element [`IrType`].
    Array(Box<IrType>),
    /// Generic type parsed from a signature annotation.
    Generic(GenericType),
    /// Unresolved type constrained by a candidate bitmask.
    Unknown(UnknownKind),
    /// Top element (irreconcilable type conflict).
    Top,
}

impl IrType {
    /// Parses a DEX/JVM type descriptor (e.g., `"I"`, `"Ljava/lang/Object;"`, `"[B"`) into an [`IrType`].
    pub fn from_descriptor(desc: &str) -> Self {
        match desc {
            "Z" => Self::Boolean,
            "B" => Self::Byte,
            "S" => Self::Short,
            "C" => Self::Char,
            "I" => Self::Int,
            "J" => Self::Long,
            "F" => Self::Float,
            "D" => Self::Double,
            "V" => Self::Bottom,
            s if s.starts_with('[') => Self::Array(Box::new(Self::from_descriptor(&s[1..]))),
            s if s.starts_with('L') && s.ends_with(';') => Self::Ref(s.to_string()),
            _ => Self::Unknown(UnknownKind::UNKNOWN),
        }
    }

    /// Formats this type as a DEX/JVM descriptor string.
    pub fn to_descriptor(&self) -> String {
        match self {
            Self::Boolean => "Z".to_string(),
            Self::Byte => "B".to_string(),
            Self::Short => "S".to_string(),
            Self::Char => "C".to_string(),
            Self::Int => "I".to_string(),
            Self::Long => "J".to_string(),
            Self::Float => "F".to_string(),
            Self::Double => "D".to_string(),
            Self::Null | Self::Bottom | Self::Top | Self::Unknown(_) => {
                self.finalize_unknown().to_descriptor_concrete()
            }
            Self::Ref(desc) => desc.clone(),
            Self::Array(elem) => format!("[{}", elem.to_descriptor()),
            Self::Generic(g) => g.to_descriptor(),
        }
    }

    fn to_descriptor_concrete(&self) -> String {
        match self {
            Self::Boolean => "Z".to_string(),
            Self::Byte => "B".to_string(),
            Self::Short => "S".to_string(),
            Self::Char => "C".to_string(),
            Self::Int => "I".to_string(),
            Self::Long => "J".to_string(),
            Self::Float => "F".to_string(),
            Self::Double => "D".to_string(),
            Self::Ref(desc) => desc.clone(),
            Self::Array(elem) => format!("[{}", elem.to_descriptor()),
            Self::Generic(g) => g.to_descriptor(),
            Self::Null | Self::Bottom | Self::Top | Self::Unknown(_) => {
                "Ljava/lang/Object;".to_string()
            }
        }
    }

    /// Returns `true` if this type occupies two 32-bit register slots (`long` or `double`).
    pub fn is_wide(&self) -> bool {
        match self {
            Self::Long | Self::Double => true,
            Self::Unknown(k) => {
                k.intersects(UnknownKind::ANY_WIDE.0)
                    && !k.intersects(UnknownKind::ANY_NARROW.0 | UnknownKind::ANY_REF.0)
            }
            Self::Generic(g) => matches!(g, GenericType::Primitive('J' | 'D')),
            _ => false,
        }
    }

    /// Returns `true` if this type is a reference type (`Null`, `Ref`, `Array`, or reference `Generic`).
    pub fn is_reference(&self) -> bool {
        match self {
            Self::Null | Self::Ref(_) | Self::Array(_) => true,
            Self::Generic(g) => !matches!(g, GenericType::Primitive(_) | GenericType::Void),
            Self::Unknown(k) => {
                k.intersects(UnknownKind::ANY_REF.0)
                    && !k.intersects(UnknownKind::ANY_NARROW.0 | UnknownKind::ANY_WIDE.0)
            }
            _ => false,
        }
    }

    /// Returns `true` if this type is fully resolved (neither `Bottom`, `Unknown`, nor `Top`).
    pub fn is_concrete(&self) -> bool {
        match self {
            Self::Bottom | Self::Unknown(_) | Self::Top => false,
            Self::Array(elem) => elem.is_concrete(),
            _ => true,
        }
    }

    /// Returns `true` if this type is a 32-bit or 64-bit integral primitive (`boolean`, `byte`, `short`, `char`, `int`, `long`).
    pub fn is_integral(&self) -> bool {
        match self {
            Self::Boolean | Self::Byte | Self::Short | Self::Char | Self::Int | Self::Long => true,
            Self::Generic(g) => {
                matches!(g, GenericType::Primitive('Z' | 'B' | 'S' | 'C' | 'I' | 'J'))
            }
            _ => false,
        }
    }

    /// Returns the single-category [`UnknownKind`] mask corresponding to this type.
    pub fn kind_mask(&self) -> UnknownKind {
        match self {
            Self::Bottom => UnknownKind(0),
            Self::Boolean => UnknownKind(UnknownKind::BOOLEAN),
            Self::Byte => UnknownKind(UnknownKind::BYTE),
            Self::Short => UnknownKind(UnknownKind::SHORT),
            Self::Char => UnknownKind(UnknownKind::CHAR),
            Self::Int => UnknownKind(UnknownKind::INT),
            Self::Float => UnknownKind(UnknownKind::FLOAT),
            Self::Long => UnknownKind(UnknownKind::LONG),
            Self::Double => UnknownKind(UnknownKind::DOUBLE),
            Self::Null => UnknownKind(UnknownKind::NULL),
            Self::Ref(_) => UnknownKind(UnknownKind::OBJECT),
            Self::Array(_) => UnknownKind(UnknownKind::ARRAY),
            Self::Generic(g) => Self::from_descriptor(&g.to_descriptor()).kind_mask(),
            Self::Unknown(k) => *k,
            Self::Top => UnknownKind::UNKNOWN,
        }
    }

    /// Computes the least upper bound (join) of `self` and `other` using `hierarchy`.
    pub fn join(&self, other: &IrType, hierarchy: &TypeHierarchy) -> IrType {
        use IrType::*;

        if self == other {
            return self.clone();
        }

        match (self, other) {
            (Bottom, x) | (x, Bottom) => x.clone(),
            (Top, _) | (_, Top) => Top,

            // Unknown joins
            (Unknown(a), Unknown(b)) => Unknown(a.union(*b)),
            (Unknown(k), t) | (t, Unknown(k)) => join_unknown_with_concrete(*k, t),

            // Null joins
            (Null, r @ Ref(_)) | (r @ Ref(_), Null) => r.clone(),
            (Null, a @ Array(_)) | (a @ Array(_), Null) => a.clone(),
            (Null, g @ Generic(_)) | (g @ Generic(_), Null) if g.is_reference() => g.clone(),

            // Narrow integral widening
            (Boolean, Byte | Short | Char | Int) | (Byte | Short | Char | Int, Boolean) => Int,
            (Byte, Short) | (Short, Byte) => Short,
            (Byte, Char) | (Char, Byte) => Int,
            (Short, Char) | (Char, Short) => Int,
            (Byte | Short | Char, Int) | (Int, Byte | Short | Char) => Int,

            // Class/interface references via hierarchy LUB
            (Ref(a), Ref(b)) => Ref(hierarchy.lub(a, b)),

            // Arrays
            (Array(a), Array(b)) => {
                if a.is_reference() && b.is_reference() {
                    Array(Box::new(a.join(b, hierarchy)))
                } else if a == b {
                    Array(a.clone())
                } else {
                    Ref("Ljava/lang/Object;".to_string())
                }
            }
            (Array(_), Ref(r)) | (Ref(r), Array(_)) => {
                if r == "Ljava/lang/Object;"
                    || r == "Ljava/lang/Cloneable;"
                    || r == "Ljava/io/Serializable;"
                {
                    Ref(r.clone())
                } else {
                    Ref("Ljava/lang/Object;".to_string())
                }
            }

            // Generics
            (Generic(g), other) | (other, Generic(g)) => {
                let erased = Self::from_descriptor(&g.to_descriptor());
                if erased == *other {
                    Generic(g.clone())
                } else {
                    erased.join(other, hierarchy)
                }
            }

            // Incompatible concrete types (e.g., Int vs Long, Int vs Float, Int vs Ref)
            _ => Top,
        }
    }

    /// Computes the greatest lower bound (meet) of `self` and `other` using `hierarchy`.
    pub fn meet(&self, other: &IrType, hierarchy: &TypeHierarchy) -> IrType {
        use IrType::*;

        if self == other {
            return self.clone();
        }

        match (self, other) {
            (Top, x) | (x, Top) => x.clone(),
            (Bottom, _) | (_, Bottom) => Bottom,

            // Unknown meets
            (Unknown(a), Unknown(b)) => {
                let inter = a.intersect(*b);
                if inter.is_empty() {
                    Bottom
                } else {
                    Unknown(inter)
                }
            }
            (Unknown(k), t) | (t, Unknown(k)) => meet_unknown_with_concrete(*k, t),

            // Null meets
            (Null, Ref(_)) | (Ref(_), Null) => Null,
            (Null, Array(_)) | (Array(_), Null) => Null,
            (Null, g @ Generic(_)) | (g @ Generic(_), Null) if g.is_reference() => Null,

            // Narrow integral narrowing
            (Int, b @ (Boolean | Byte | Short | Char))
            | (b @ (Boolean | Byte | Short | Char), Int) => b.clone(),
            (Short, Byte) | (Byte, Short) => Byte,
            (Char, Byte) | (Byte, Char) => Bottom,
            (Char, Short) | (Short, Char) => Bottom,

            // Reference subtype meets
            (Ref(a), Ref(b)) => {
                if hierarchy.is_subtype(a, b) {
                    Ref(a.clone())
                } else if hierarchy.is_subtype(b, a) {
                    Ref(b.clone())
                } else {
                    Bottom
                }
            }
            (Array(a), Array(b)) => {
                if a.is_reference() && b.is_reference() {
                    let elem = a.meet(b, hierarchy);
                    if elem == Bottom {
                        Bottom
                    } else {
                        Array(Box::new(elem))
                    }
                } else if a == b {
                    Array(a.clone())
                } else {
                    Bottom
                }
            }
            (a @ Array(_), Ref(r)) | (Ref(r), a @ Array(_)) => {
                if r == "Ljava/lang/Object;"
                    || r == "Ljava/lang/Cloneable;"
                    || r == "Ljava/io/Serializable;"
                {
                    a.clone()
                } else {
                    Bottom
                }
            }

            // Generics
            (Generic(g), other) | (other, Generic(g)) => {
                let erased = Self::from_descriptor(&g.to_descriptor());
                if erased == *other {
                    Generic(g.clone())
                } else {
                    erased.meet(other, hierarchy)
                }
            }

            _ => Bottom,
        }
    }

    /// Deterministically resolves any remaining [`IrType::Unknown`] wrapper to a concrete type.
    pub fn finalize_unknown(&self) -> IrType {
        match self {
            Self::Unknown(k) => {
                if k.0 == UnknownKind::BOOLEAN {
                    Self::Boolean
                } else if k.0 == UnknownKind::BYTE {
                    Self::Byte
                } else if k.0 == UnknownKind::SHORT {
                    Self::Short
                } else if k.0 == UnknownKind::CHAR {
                    Self::Char
                } else if k.0 == UnknownKind::FLOAT {
                    Self::Float
                } else if k.0 == UnknownKind::DOUBLE {
                    Self::Double
                } else if k.intersects(UnknownKind::ANY_NARROW_INTEGRAL.0)
                    || k.intersects(UnknownKind::INT_FLOAT.0)
                {
                    Self::Int
                } else if k.intersects(UnknownKind::ANY_WIDE.0) {
                    Self::Long
                } else if k.intersects(UnknownKind::ANY_REF.0) {
                    Self::Ref("Ljava/lang/Object;".to_string())
                } else {
                    Self::Int
                }
            }
            Self::Array(elem) => Self::Array(Box::new(elem.finalize_unknown())),
            other => other.clone(),
        }
    }
}

fn join_unknown_with_concrete(mask: UnknownKind, concrete: &IrType) -> IrType {
    if mask.0 == UnknownKind::NULL && concrete.is_reference() {
        return concrete.clone();
    }
    let tm = concrete.kind_mask();
    if mask == tm {
        return concrete.clone();
    }
    IrType::Unknown(mask.union(tm))
}

fn meet_unknown_with_concrete(mask: UnknownKind, concrete: &IrType) -> IrType {
    if concrete == &IrType::Null {
        return if mask.intersects(UnknownKind::ANY_REF.0) {
            IrType::Null
        } else {
            IrType::Bottom
        };
    }
    let tm = concrete.kind_mask();
    if mask.contains(tm.0)
        || (concrete.is_reference() && mask.intersects(UnknownKind::OBJECT | UnknownKind::ARRAY))
    {
        concrete.clone()
    } else if mask.intersects(tm.0) {
        let inter = mask.intersect(tm);
        if inter.is_empty() {
            IrType::Bottom
        } else {
            IrType::Unknown(inter)
        }
    } else {
        IrType::Bottom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hierarchy() -> TypeHierarchy {
        // Use core JDK hierarchy plus local custom classes via a minimal mock?
        // core_jdk_hierarchy already includes Object, String, Integer, Number, Throwable, Exception, etc.
        crate::hierarchy::core_jdk_hierarchy()
    }

    #[test]
    fn descriptor_roundtrip() {
        assert_eq!(IrType::from_descriptor("Z"), IrType::Boolean);
        assert_eq!(IrType::from_descriptor("I"), IrType::Int);
        assert_eq!(IrType::from_descriptor("J"), IrType::Long);
        assert_eq!(
            IrType::from_descriptor("[Ljava/lang/String;"),
            IrType::Array(Box::new(IrType::Ref("Ljava/lang/String;".to_string())))
        );
        assert_eq!(IrType::Array(Box::new(IrType::Byte)).to_descriptor(), "[B");
        assert!(IrType::Long.is_wide());
        assert!(IrType::Double.is_wide());
        assert!(!IrType::Int.is_wide());
        assert!(IrType::Null.is_reference());
        assert!(IrType::Int.is_integral());
        assert!(!IrType::Float.is_integral());
    }

    #[test]
    fn join_commutativity_and_idempotence() {
        let h = test_hierarchy();
        let samples = vec![
            IrType::Bottom,
            IrType::Boolean,
            IrType::Byte,
            IrType::Short,
            IrType::Char,
            IrType::Int,
            IrType::Long,
            IrType::Float,
            IrType::Double,
            IrType::Null,
            IrType::Ref("Ljava/lang/String;".to_string()),
            IrType::Ref("Ljava/lang/StringBuilder;".to_string()),
            IrType::Ref("Ljava/lang/Integer;".to_string()),
            IrType::Array(Box::new(IrType::Ref("Ljava/lang/String;".to_string()))),
            IrType::Unknown(UnknownKind::INT_BOOLEAN),
            IrType::Unknown(UnknownKind::ANY_NARROW),
            IrType::Top,
        ];
        for a in &samples {
            assert_eq!(a.join(a, &h), *a, "idempotence failed for {a:?}");
            assert_eq!(a.meet(a, &h), *a, "meet idempotence failed for {a:?}");
            for b in &samples {
                assert_eq!(
                    a.join(b, &h),
                    b.join(a, &h),
                    "join commutativity failed for {a:?} and {b:?}"
                );
                assert_eq!(
                    a.meet(b, &h),
                    b.meet(a, &h),
                    "meet commutativity failed for {a:?} and {b:?}"
                );
            }
        }
    }

    #[test]
    fn hierarchy_lub_and_null_join() {
        let h = test_hierarchy();
        let io_exc = IrType::Ref("Ljava/io/IOException;".to_string());
        let rt_exc = IrType::Ref("Ljava/lang/RuntimeException;".to_string());
        assert_eq!(
            io_exc.join(&rt_exc, &h),
            IrType::Ref("Ljava/lang/Exception;".to_string())
        );
        assert_eq!(IrType::Null.join(&io_exc, &h), io_exc);
        assert_eq!(
            IrType::Array(Box::new(io_exc.clone())).join(&IrType::Array(Box::new(rt_exc)), &h),
            IrType::Array(Box::new(IrType::Ref("Ljava/lang/Exception;".to_string())))
        );
        assert_eq!(
            IrType::Array(Box::new(IrType::Int)).join(&IrType::Array(Box::new(IrType::Long)), &h),
            IrType::Ref("Ljava/lang/Object;".to_string())
        );
    }

    #[test]
    fn finalize_unknown_fallbacks() {
        assert_eq!(
            IrType::Unknown(UnknownKind(UnknownKind::BOOLEAN)).finalize_unknown(),
            IrType::Boolean
        );
        assert_eq!(
            IrType::Unknown(UnknownKind::INT_BOOLEAN).finalize_unknown(),
            IrType::Int
        );
        assert_eq!(
            IrType::Unknown(UnknownKind::ANY_NARROW).finalize_unknown(),
            IrType::Int
        );
        assert_eq!(
            IrType::Unknown(UnknownKind::INT_FLOAT).finalize_unknown(),
            IrType::Int
        );
        assert_eq!(
            IrType::Unknown(UnknownKind::ANY_WIDE).finalize_unknown(),
            IrType::Long
        );
        assert_eq!(
            IrType::Unknown(UnknownKind::ANY_REF).finalize_unknown(),
            IrType::Ref("Ljava/lang/Object;".to_string())
        );
        assert_eq!(
            IrType::Unknown(UnknownKind(UnknownKind::NULL)).finalize_unknown(),
            IrType::Ref("Ljava/lang/Object;".to_string())
        );
    }
}
