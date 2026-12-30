//! Typed opaque arena indices and contiguous arena storage.

use std::fmt;
use std::hash::Hash;
use std::marker::PhantomData;
use std::ops::{Index, IndexMut};

/// Trait implemented by opaque typed indices into an [`Arena`].
pub trait ArenaIndex: Copy + Eq + Ord + Hash + fmt::Debug {
    /// Constructs an index from a zero-based raw slot offset.
    ///
    /// # Panics
    ///
    /// Panics if `idx` cannot be represented by the underlying index integer type.
    fn from_raw(idx: usize) -> Self;

    /// Returns the zero-based raw slot offset.
    fn raw(self) -> usize;
}

macro_rules! define_arena_id {
    (
        $(#[$doc:meta])*
        $name:ident, $prefix:literal
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u32);

        impl ArenaIndex for $name {
            #[inline]
            fn from_raw(idx: usize) -> Self {
                assert!(
                    idx <= u32::MAX as usize,
                    concat!(stringify!($name), " index overflow: {}"),
                    idx
                );
                Self(idx as u32)
            }

            #[inline]
            fn raw(self) -> usize {
                self.0 as usize
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

define_arena_id!(
    /// Opaque identifier for a basic block in a control-flow graph.
    BlockId,
    "bb"
);
define_arena_id!(
    /// Opaque identifier for an instruction inside a function arena.
    InstId,
    "i"
);
define_arena_id!(
    /// Opaque identifier for an SSA value definition.
    SsaId,
    "v"
);
define_arena_id!(
    /// Opaque identifier for a virtual register or local slot.
    LocalId,
    "l"
);
define_arena_id!(
    /// Opaque identifier for an exception try/catch region.
    ExcRegionId,
    "ex"
);

/// Contiguous vector-backed storage indexed by a typed [`ArenaIndex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arena<I: ArenaIndex, T> {
    items: Vec<T>,
    _marker: PhantomData<I>,
}

impl<I: ArenaIndex, T> Default for Arena<I, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I: ArenaIndex, T> Arena<I, T> {
    /// Creates an empty arena.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Creates an empty arena with at least the specified capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::with_capacity(capacity),
            _marker: PhantomData,
        }
    }

    /// Appends `value` to the arena and returns its newly assigned index.
    #[inline]
    pub fn push(&mut self, value: T) -> I {
        let id = I::from_raw(self.items.len());
        self.items.push(value);
        id
    }

    /// Returns a shared reference to the element at `id`, if it exists.
    #[inline]
    pub fn get(&self, id: I) -> Option<&T> {
        self.items.get(id.raw())
    }

    /// Returns a mutable reference to the element at `id`, if it exists.
    #[inline]
    pub fn get_mut(&mut self, id: I) -> Option<&mut T> {
        self.items.get_mut(id.raw())
    }

    /// Returns the number of elements stored in the arena.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if the arena contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Iterates over `(id, &value)` pairs in insertion order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (I, &T)> {
        self.items
            .iter()
            .enumerate()
            .map(|(i, v)| (I::from_raw(i), v))
    }

    /// Iterates over `(id, &mut value)` pairs in insertion order.
    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (I, &mut T)> {
        self.items
            .iter_mut()
            .enumerate()
            .map(|(i, v)| (I::from_raw(i), v))
    }

    /// Iterates over shared references to all stored values in insertion order.
    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.items.iter()
    }

    /// Iterates over all assigned indices in insertion order.
    #[inline]
    pub fn ids(&self) -> impl Iterator<Item = I> {
        (0..self.items.len()).map(I::from_raw)
    }
}

impl<I: ArenaIndex, T> Index<I> for Arena<I, T> {
    type Output = T;

    #[inline]
    fn index(&self, id: I) -> &Self::Output {
        &self.items[id.raw()]
    }
}

impl<I: ArenaIndex, T> IndexMut<I> for Arena<I, T> {
    #[inline]
    fn index_mut(&mut self, id: I) -> &mut Self::Output {
        &mut self.items[id.raw()]
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn push_get_index_and_mutate() {
        let mut arena: Arena<BlockId, &str> = Arena::with_capacity(4);
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);

        let b0 = arena.push("entry");
        let b1 = arena.push("body");
        let b2 = arena.push("exit");

        assert!(!arena.is_empty());
        assert_eq!(arena.len(), 3);
        assert_eq!(b0.raw(), 0);
        assert_eq!(b1.raw(), 1);
        assert_eq!(b2.raw(), 2);

        assert_eq!(arena.get(b0), Some(&"entry"));
        assert_eq!(arena[b1], "body");
        assert_eq!(arena.get(BlockId::from_raw(99)), None);

        *arena.get_mut(b1).unwrap() = "loop";
        assert_eq!(arena[b1], "loop");
        arena[b2] = "ret";
        assert_eq!(arena[b2], "ret");
    }

    #[test]
    fn iterators_preserve_order() {
        let mut arena: Arena<SsaId, i32> = Arena::default();
        arena.push(10);
        arena.push(20);
        arena.push(30);

        let ids: Vec<SsaId> = arena.ids().collect();
        assert_eq!(
            ids,
            vec![SsaId::from_raw(0), SsaId::from_raw(1), SsaId::from_raw(2)]
        );

        let pairs: Vec<(SsaId, i32)> = arena.iter().map(|(id, &v)| (id, v)).collect();
        assert_eq!(pairs, vec![(ids[0], 10), (ids[1], 20), (ids[2], 30)]);

        for (_, v) in arena.iter_mut() {
            *v += 1;
        }
        let values: Vec<i32> = arena.values().copied().collect();
        assert_eq!(values, vec![11, 21, 31]);
    }

    #[test]
    fn display_prefixes() {
        assert_eq!(BlockId::from_raw(0).to_string(), "bb0");
        assert_eq!(InstId::from_raw(3).to_string(), "i3");
        assert_eq!(SsaId::from_raw(12).to_string(), "v12");
        assert_eq!(LocalId::from_raw(5).to_string(), "l5");
        assert_eq!(ExcRegionId::from_raw(1).to_string(), "ex1");
    }

    #[test]
    fn ordering_and_equality() {
        let a = LocalId::from_raw(1);
        let b = LocalId::from_raw(2);
        assert!(a < b);
        assert_eq!(a, LocalId::from_raw(1));
    }
}
