//! Deterministic class hierarchy queries with a built-in core library table.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use dexutils_dex::model::DexModule;
use dexutils_dex::types::AccessFlags;

const OBJECT_DESC: &str = "Ljava/lang/Object;";
const SERIALIZABLE_DESC: &str = "Ljava/io/Serializable;";
const CLONEABLE_DESC: &str = "Ljava/lang/Cloneable;";

/// Metadata for a single class or interface inside a [`TypeHierarchy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassHierarchyEntry {
    /// DEX type descriptor (e.g., `"Ljava/lang/String;"`).
    pub descriptor: String,
    /// Direct superclass descriptor (`None` for `java.lang.Object` or interface roots).
    pub superclass: Option<String>,
    /// Directly implemented or extended interface descriptors.
    pub interfaces: Vec<String>,
    /// Whether this type is an interface.
    pub is_interface: bool,
    /// Whether this type is an enum class.
    pub is_enum: bool,
    /// Whether this type is declared `final`.
    pub is_final: bool,
}

/// Deterministic class/interface inheritance graph used by type inference and analysis.
#[derive(Debug, Clone, Default)]
pub struct TypeHierarchy {
    entries: BTreeMap<String, ClassHierarchyEntry>,
}

impl TypeHierarchy {
    /// Creates a hierarchy seeded with core runtime types and overlaid with `module`.
    pub fn from_module(module: &DexModule) -> Self {
        let mut hierarchy = core_jdk_hierarchy();
        hierarchy.add_module(module);
        hierarchy
    }

    /// Inserts or overrides hierarchy entries for every class defined in `module`.
    pub fn add_module(&mut self, module: &DexModule) {
        for class in &module.classes {
            let Ok(desc_mutf8) = module.type_desc(class.type_idx) else {
                continue;
            };
            let descriptor = desc_mutf8.to_string_lossy();
            let superclass = class
                .superclass_idx
                .and_then(|idx| module.type_desc(idx).ok().map(|s| s.to_string_lossy()));
            let mut interfaces = Vec::with_capacity(class.interfaces.len());
            for &iface_idx in &class.interfaces {
                if let Ok(iface_desc) = module.type_desc(iface_idx) {
                    interfaces.push(iface_desc.to_string_lossy());
                }
            }
            let flags = class.access_flags;
            let entry = ClassHierarchyEntry {
                descriptor: descriptor.clone(),
                superclass,
                interfaces,
                is_interface: flags.is_interface(),
                is_enum: flags.contains(AccessFlags::ENUM),
                is_final: flags.is_final(),
            };
            self.entries.insert(descriptor, entry);
        }
    }

    /// Returns the stored hierarchy entry for `desc`, if known.
    #[inline]
    pub fn entry(&self, desc: &str) -> Option<&ClassHierarchyEntry> {
        self.entries.get(desc)
    }

    /// Returns the direct superclass descriptor of `desc`, if known.
    #[inline]
    pub fn superclass(&self, desc: &str) -> Option<&str> {
        self.entries.get(desc).and_then(|e| e.superclass.as_deref())
    }

    /// Returns `true` if `desc` is known to be an interface.
    #[inline]
    pub fn is_interface(&self, desc: &str) -> bool {
        self.entries.get(desc).is_some_and(|e| e.is_interface)
    }

    /// Returns `true` if `desc` is known to be an enum class.
    #[inline]
    pub fn is_enum(&self, desc: &str) -> bool {
        self.entries.get(desc).is_some_and(|e| e.is_enum)
    }

    /// Returns `true` if `sub` is a subtype of `sup` according to known inheritance rules.
    ///
    /// Handles reflexivity, `Ljava/lang/Object;` as the root of all reference and array types,
    /// array covariance (`[T <: [U` when `T <: U` for reference element types),
    /// `[T <: Ljava/io/Serializable;` / `Ljava/lang/Cloneable;`, and cycle-safe graph traversal.
    pub fn is_subtype(&self, sub: &str, sup: &str) -> bool {
        if sub == sup {
            return true;
        }
        if sup == OBJECT_DESC {
            return sub.starts_with('L') || sub.starts_with('[');
        }
        if let Some(sub_elem) = sub.strip_prefix('[') {
            if sup == SERIALIZABLE_DESC || sup == CLONEABLE_DESC {
                return true;
            }
            if let Some(sup_elem) = sup.strip_prefix('[') {
                if is_reference_desc(sub_elem) && is_reference_desc(sup_elem) {
                    return self.is_subtype(sub_elem, sup_elem);
                }
                return sub_elem == sup_elem;
            }
            return false;
        }

        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut queue: VecDeque<&str> = VecDeque::new();
        visited.insert(sub);
        queue.push_back(sub);

        while let Some(cur) = queue.pop_front() {
            let Some(entry) = self.entries.get(cur) else {
                continue;
            };
            if let Some(parent) = entry.superclass.as_deref() {
                if parent == sup {
                    return true;
                }
                if visited.insert(parent) {
                    queue.push_back(parent);
                }
            }
            for iface in &entry.interfaces {
                let iface_str = iface.as_str();
                if iface_str == sup {
                    return true;
                }
                if visited.insert(iface_str) {
                    queue.push_back(iface_str);
                }
            }
        }
        false
    }

    /// Computes a cycle-safe least upper bound (join) for two reference type descriptors.
    ///
    /// Returns the exact common superclass for class hierarchies, an interface when one
    /// descriptor is an interface implemented by the other, covariant array joins for
    /// reference arrays, or `Ljava/lang/Object;` when unrelated.
    pub fn lub(&self, a: &str, b: &str) -> String {
        if a == b {
            return a.to_string();
        }
        if self.is_subtype(a, b) {
            return b.to_string();
        }
        if self.is_subtype(b, a) {
            return a.to_string();
        }

        if let (Some(ea), Some(eb)) = (a.strip_prefix('['), b.strip_prefix('[')) {
            if is_reference_desc(ea) && is_reference_desc(eb) {
                return format!("[{}", self.lub(ea, eb));
            }
            return OBJECT_DESC.to_string();
        }
        if a.starts_with('[') || b.starts_with('[') {
            return OBJECT_DESC.to_string();
        }

        // Collect A's superclass chain (cycle-safe), then walk B's chain for the first match.
        let mut a_supers: BTreeSet<&str> = BTreeSet::new();
        let mut cur = Some(a);
        while let Some(desc) = cur {
            if !a_supers.insert(desc) {
                break;
            }
            cur = self.superclass(desc);
        }

        let mut seen_b: BTreeSet<&str> = BTreeSet::new();
        let mut cur_b = Some(b);
        while let Some(desc) = cur_b {
            if !seen_b.insert(desc) {
                break;
            }
            if a_supers.contains(desc) {
                return desc.to_string();
            }
            cur_b = self.superclass(desc);
        }

        OBJECT_DESC.to_string()
    }
}

#[inline]
fn is_reference_desc(desc: &str) -> bool {
    desc.starts_with('L') || desc.starts_with('[')
}

struct SeedEntry {
    desc: &'static str,
    superclass: Option<&'static str>,
    interfaces: &'static [&'static str],
    is_interface: bool,
    is_enum: bool,
    is_final: bool,
}

const fn cls(
    desc: &'static str,
    superclass: &'static str,
    interfaces: &'static [&'static str],
    is_final: bool,
) -> SeedEntry {
    SeedEntry {
        desc,
        superclass: Some(superclass),
        interfaces,
        is_interface: false,
        is_enum: false,
        is_final,
    }
}

const fn enm(desc: &'static str, interfaces: &'static [&'static str]) -> SeedEntry {
    SeedEntry {
        desc,
        superclass: Some("Ljava/lang/Enum;"),
        interfaces,
        is_interface: false,
        is_enum: true,
        is_final: true,
    }
}

const fn iface(desc: &'static str, interfaces: &'static [&'static str]) -> SeedEntry {
    SeedEntry {
        desc,
        superclass: None,
        interfaces,
        is_interface: true,
        is_enum: false,
        is_final: false,
    }
}

const CORE_JDK_ENTRIES: &[SeedEntry] = &[
    // java.lang.*
    SeedEntry {
        desc: "Ljava/lang/Object;",
        superclass: None,
        interfaces: &[],
        is_interface: false,
        is_enum: false,
        is_final: false,
    },
    iface("Ljava/lang/CharSequence;", &[]),
    iface("Ljava/lang/Comparable;", &[]),
    iface("Ljava/lang/Appendable;", &[]),
    iface("Ljava/lang/AutoCloseable;", &[]),
    iface("Ljava/lang/Iterable;", &[]),
    iface("Ljava/lang/Runnable;", &[]),
    iface("Ljava/lang/Cloneable;", &[]),
    cls(
        "Ljava/lang/String;",
        "Ljava/lang/Object;",
        &[
            "Ljava/io/Serializable;",
            "Ljava/lang/Comparable;",
            "Ljava/lang/CharSequence;",
        ],
        true,
    ),
    cls(
        "Ljava/lang/Number;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls(
        "Ljava/lang/Integer;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Long;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Short;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Byte;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Float;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Double;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Boolean;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;", "Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Character;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;", "Ljava/lang/Comparable;"],
        true,
    ),
    cls(
        "Ljava/lang/Enum;",
        "Ljava/lang/Object;",
        &["Ljava/lang/Comparable;", "Ljava/io/Serializable;"],
        false,
    ),
    cls("Ljava/lang/Record;", "Ljava/lang/Object;", &[], false),
    cls(
        "Ljava/lang/Throwable;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls("Ljava/lang/Error;", "Ljava/lang/Throwable;", &[], false),
    cls(
        "Ljava/lang/AssertionError;",
        "Ljava/lang/Error;",
        &[],
        false,
    ),
    cls("Ljava/lang/Exception;", "Ljava/lang/Throwable;", &[], false),
    cls(
        "Ljava/lang/RuntimeException;",
        "Ljava/lang/Exception;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/IllegalArgumentException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/IllegalStateException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/NullPointerException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/IndexOutOfBoundsException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/UnsupportedOperationException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/ArithmeticException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/ClassCastException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/Class;",
        "Ljava/lang/Object;",
        &[
            "Ljava/io/Serializable;",
            "Ljava/lang/reflect/AnnotatedElement;",
            "Ljava/lang/reflect/GenericDeclaration;",
            "Ljava/lang/reflect/Type;",
        ],
        true,
    ),
    cls("Ljava/lang/ClassLoader;", "Ljava/lang/Object;", &[], false),
    cls(
        "Ljava/lang/StringBuilder;",
        "Ljava/lang/Object;",
        &[
            "Ljava/io/Serializable;",
            "Ljava/lang/Comparable;",
            "Ljava/lang/CharSequence;",
            "Ljava/lang/Appendable;",
        ],
        true,
    ),
    cls(
        "Ljava/lang/StringBuffer;",
        "Ljava/lang/Object;",
        &[
            "Ljava/io/Serializable;",
            "Ljava/lang/Comparable;",
            "Ljava/lang/CharSequence;",
            "Ljava/lang/Appendable;",
        ],
        true,
    ),
    cls(
        "Ljava/lang/Thread;",
        "Ljava/lang/Object;",
        &["Ljava/lang/Runnable;"],
        false,
    ),
    cls("Ljava/lang/Math;", "Ljava/lang/Object;", &[], true),
    cls("Ljava/lang/Objects;", "Ljava/lang/Object;", &[], true),
    cls("Ljava/lang/System;", "Ljava/lang/Object;", &[], true),
    cls("Ljava/lang/Void;", "Ljava/lang/Object;", &[], true),
    // java.lang.reflect.*
    iface("Ljava/lang/reflect/AnnotatedElement;", &[]),
    iface(
        "Ljava/lang/reflect/GenericDeclaration;",
        &["Ljava/lang/reflect/AnnotatedElement;"],
    ),
    iface("Ljava/lang/reflect/Type;", &[]),
    iface("Ljava/lang/reflect/Member;", &[]),
    iface("Ljava/lang/reflect/InvocationHandler;", &[]),
    cls(
        "Ljava/lang/reflect/AccessibleObject;",
        "Ljava/lang/Object;",
        &["Ljava/lang/reflect/AnnotatedElement;"],
        false,
    ),
    cls(
        "Ljava/lang/reflect/Executable;",
        "Ljava/lang/reflect/AccessibleObject;",
        &[
            "Ljava/lang/reflect/Member;",
            "Ljava/lang/reflect/GenericDeclaration;",
        ],
        false,
    ),
    cls(
        "Ljava/lang/reflect/Method;",
        "Ljava/lang/reflect/Executable;",
        &[],
        true,
    ),
    cls(
        "Ljava/lang/reflect/Constructor;",
        "Ljava/lang/reflect/Executable;",
        &[],
        true,
    ),
    cls(
        "Ljava/lang/reflect/Field;",
        "Ljava/lang/reflect/AccessibleObject;",
        &["Ljava/lang/reflect/Member;"],
        true,
    ),
    cls("Ljava/lang/reflect/Array;", "Ljava/lang/Object;", &[], true),
    cls(
        "Ljava/lang/reflect/Proxy;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls(
        "Ljava/lang/reflect/Modifier;",
        "Ljava/lang/Object;",
        &[],
        false,
    ),
    // java.lang.invoke.*
    cls(
        "Ljava/lang/invoke/MethodHandle;",
        "Ljava/lang/Object;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/invoke/MethodHandles;",
        "Ljava/lang/Object;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/invoke/MethodHandles$Lookup;",
        "Ljava/lang/Object;",
        &[],
        true,
    ),
    cls(
        "Ljava/lang/invoke/MethodType;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        true,
    ),
    cls(
        "Ljava/lang/invoke/CallSite;",
        "Ljava/lang/Object;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/invoke/ConstantCallSite;",
        "Ljava/lang/invoke/CallSite;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/invoke/MutableCallSite;",
        "Ljava/lang/invoke/CallSite;",
        &[],
        false,
    ),
    cls(
        "Ljava/lang/invoke/LambdaMetafactory;",
        "Ljava/lang/Object;",
        &[],
        true,
    ),
    cls(
        "Ljava/lang/invoke/StringConcatFactory;",
        "Ljava/lang/Object;",
        &[],
        true,
    ),
    cls(
        "Ljava/lang/invoke/VarHandle;",
        "Ljava/lang/Object;",
        &[],
        false,
    ),
    // java.util.*
    iface("Ljava/util/Collection;", &["Ljava/lang/Iterable;"]),
    iface("Ljava/util/List;", &["Ljava/util/Collection;"]),
    iface("Ljava/util/Set;", &["Ljava/util/Collection;"]),
    iface("Ljava/util/SortedSet;", &["Ljava/util/Set;"]),
    iface("Ljava/util/NavigableSet;", &["Ljava/util/SortedSet;"]),
    iface("Ljava/util/Queue;", &["Ljava/util/Collection;"]),
    iface("Ljava/util/Deque;", &["Ljava/util/Queue;"]),
    iface("Ljava/util/Map;", &[]),
    iface("Ljava/util/Map$Entry;", &[]),
    iface("Ljava/util/SortedMap;", &["Ljava/util/Map;"]),
    iface("Ljava/util/NavigableMap;", &["Ljava/util/SortedMap;"]),
    iface("Ljava/util/RandomAccess;", &[]),
    iface("Ljava/util/Iterator;", &[]),
    iface("Ljava/util/ListIterator;", &["Ljava/util/Iterator;"]),
    iface("Ljava/util/Comparator;", &[]),
    cls(
        "Ljava/util/AbstractCollection;",
        "Ljava/lang/Object;",
        &["Ljava/util/Collection;"],
        false,
    ),
    cls(
        "Ljava/util/AbstractList;",
        "Ljava/util/AbstractCollection;",
        &["Ljava/util/List;"],
        false,
    ),
    cls(
        "Ljava/util/AbstractSequentialList;",
        "Ljava/util/AbstractList;",
        &[],
        false,
    ),
    cls(
        "Ljava/util/AbstractSet;",
        "Ljava/util/AbstractCollection;",
        &["Ljava/util/Set;"],
        false,
    ),
    cls(
        "Ljava/util/AbstractQueue;",
        "Ljava/util/AbstractCollection;",
        &["Ljava/util/Queue;"],
        false,
    ),
    cls(
        "Ljava/util/AbstractMap;",
        "Ljava/lang/Object;",
        &["Ljava/util/Map;"],
        false,
    ),
    cls(
        "Ljava/util/ArrayList;",
        "Ljava/util/AbstractList;",
        &[
            "Ljava/util/List;",
            "Ljava/util/RandomAccess;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/LinkedList;",
        "Ljava/util/AbstractSequentialList;",
        &[
            "Ljava/util/List;",
            "Ljava/util/Deque;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/HashSet;",
        "Ljava/util/AbstractSet;",
        &[
            "Ljava/util/Set;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/LinkedHashSet;",
        "Ljava/util/HashSet;",
        &[
            "Ljava/util/Set;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/TreeSet;",
        "Ljava/util/AbstractSet;",
        &[
            "Ljava/util/NavigableSet;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/HashMap;",
        "Ljava/util/AbstractMap;",
        &[
            "Ljava/util/Map;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/LinkedHashMap;",
        "Ljava/util/HashMap;",
        &["Ljava/util/Map;"],
        false,
    ),
    cls(
        "Ljava/util/TreeMap;",
        "Ljava/util/AbstractMap;",
        &[
            "Ljava/util/NavigableMap;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/ArrayDeque;",
        "Ljava/util/AbstractCollection;",
        &[
            "Ljava/util/Deque;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls("Ljava/util/Optional;", "Ljava/lang/Object;", &[], true),
    cls("Ljava/util/Arrays;", "Ljava/lang/Object;", &[], false),
    cls("Ljava/util/Collections;", "Ljava/lang/Object;", &[], false),
    // java.util.concurrent.*
    iface("Ljava/util/concurrent/Executor;", &[]),
    iface(
        "Ljava/util/concurrent/ExecutorService;",
        &["Ljava/util/concurrent/Executor;"],
    ),
    iface(
        "Ljava/util/concurrent/ScheduledExecutorService;",
        &["Ljava/util/concurrent/ExecutorService;"],
    ),
    cls(
        "Ljava/util/concurrent/AbstractExecutorService;",
        "Ljava/lang/Object;",
        &["Ljava/util/concurrent/ExecutorService;"],
        false,
    ),
    cls(
        "Ljava/util/concurrent/ThreadPoolExecutor;",
        "Ljava/util/concurrent/AbstractExecutorService;",
        &[],
        false,
    ),
    iface("Ljava/util/concurrent/Future;", &[]),
    iface(
        "Ljava/util/concurrent/RunnableFuture;",
        &["Ljava/lang/Runnable;", "Ljava/util/concurrent/Future;"],
    ),
    cls(
        "Ljava/util/concurrent/FutureTask;",
        "Ljava/lang/Object;",
        &["Ljava/util/concurrent/RunnableFuture;"],
        false,
    ),
    cls(
        "Ljava/util/concurrent/CompletableFuture;",
        "Ljava/lang/Object;",
        &["Ljava/util/concurrent/Future;"],
        false,
    ),
    iface("Ljava/util/concurrent/Callable;", &[]),
    iface("Ljava/util/concurrent/ConcurrentMap;", &["Ljava/util/Map;"]),
    cls(
        "Ljava/util/concurrent/ConcurrentHashMap;",
        "Ljava/util/AbstractMap;",
        &[
            "Ljava/util/concurrent/ConcurrentMap;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    cls(
        "Ljava/util/concurrent/CopyOnWriteArrayList;",
        "Ljava/lang/Object;",
        &[
            "Ljava/util/List;",
            "Ljava/util/RandomAccess;",
            "Ljava/lang/Cloneable;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    enm("Ljava/util/concurrent/TimeUnit;", &[]),
    cls(
        "Ljava/util/concurrent/atomic/AtomicInteger;",
        "Ljava/lang/Number;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls(
        "Ljava/util/concurrent/atomic/AtomicLong;",
        "Ljava/lang/Number;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls(
        "Ljava/util/concurrent/atomic/AtomicBoolean;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls(
        "Ljava/util/concurrent/atomic/AtomicReference;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    iface("Ljava/util/concurrent/locks/Lock;", &[]),
    cls(
        "Ljava/util/concurrent/locks/ReentrantLock;",
        "Ljava/lang/Object;",
        &[
            "Ljava/util/concurrent/locks/Lock;",
            "Ljava/io/Serializable;",
        ],
        false,
    ),
    // java.util.function.*
    iface("Ljava/util/function/Function;", &[]),
    iface("Ljava/util/function/BiFunction;", &[]),
    iface("Ljava/util/function/Consumer;", &[]),
    iface("Ljava/util/function/BiConsumer;", &[]),
    iface("Ljava/util/function/Supplier;", &[]),
    iface("Ljava/util/function/Predicate;", &[]),
    iface("Ljava/util/function/BiPredicate;", &[]),
    iface(
        "Ljava/util/function/UnaryOperator;",
        &["Ljava/util/function/Function;"],
    ),
    iface(
        "Ljava/util/function/BinaryOperator;",
        &["Ljava/util/function/BiFunction;"],
    ),
    iface("Ljava/util/function/IntFunction;", &[]),
    iface("Ljava/util/function/IntConsumer;", &[]),
    iface("Ljava/util/function/IntSupplier;", &[]),
    iface("Ljava/util/function/IntPredicate;", &[]),
    iface("Ljava/util/function/LongFunction;", &[]),
    iface("Ljava/util/function/DoubleFunction;", &[]),
    // java.io.*
    iface("Ljava/io/Closeable;", &["Ljava/lang/AutoCloseable;"]),
    iface("Ljava/io/Flushable;", &[]),
    iface("Ljava/io/Serializable;", &[]),
    iface("Ljava/io/DataInput;", &[]),
    iface("Ljava/io/DataOutput;", &[]),
    cls(
        "Ljava/io/InputStream;",
        "Ljava/lang/Object;",
        &["Ljava/io/Closeable;"],
        false,
    ),
    cls(
        "Ljava/io/OutputStream;",
        "Ljava/lang/Object;",
        &["Ljava/io/Closeable;", "Ljava/io/Flushable;"],
        false,
    ),
    cls(
        "Ljava/io/FilterInputStream;",
        "Ljava/io/InputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/FilterOutputStream;",
        "Ljava/io/OutputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/ByteArrayInputStream;",
        "Ljava/io/InputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/ByteArrayOutputStream;",
        "Ljava/io/OutputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/FileInputStream;",
        "Ljava/io/InputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/FileOutputStream;",
        "Ljava/io/OutputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/BufferedInputStream;",
        "Ljava/io/FilterInputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/BufferedOutputStream;",
        "Ljava/io/FilterOutputStream;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/DataInputStream;",
        "Ljava/io/FilterInputStream;",
        &["Ljava/io/DataInput;"],
        false,
    ),
    cls(
        "Ljava/io/DataOutputStream;",
        "Ljava/io/FilterOutputStream;",
        &["Ljava/io/DataOutput;"],
        false,
    ),
    cls(
        "Ljava/io/PrintStream;",
        "Ljava/io/FilterOutputStream;",
        &["Ljava/lang/Appendable;", "Ljava/io/Closeable;"],
        false,
    ),
    cls(
        "Ljava/io/Reader;",
        "Ljava/lang/Object;",
        &["Ljava/io/Closeable;"],
        false,
    ),
    cls(
        "Ljava/io/Writer;",
        "Ljava/lang/Object;",
        &[
            "Ljava/lang/Appendable;",
            "Ljava/io/Closeable;",
            "Ljava/io/Flushable;",
        ],
        false,
    ),
    cls("Ljava/io/BufferedReader;", "Ljava/io/Reader;", &[], false),
    cls("Ljava/io/BufferedWriter;", "Ljava/io/Writer;", &[], false),
    cls(
        "Ljava/io/InputStreamReader;",
        "Ljava/io/Reader;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/OutputStreamWriter;",
        "Ljava/io/Writer;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/FileReader;",
        "Ljava/io/InputStreamReader;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/FileWriter;",
        "Ljava/io/OutputStreamWriter;",
        &[],
        false,
    ),
    cls("Ljava/io/StringReader;", "Ljava/io/Reader;", &[], false),
    cls("Ljava/io/StringWriter;", "Ljava/io/Writer;", &[], false),
    cls("Ljava/io/PrintWriter;", "Ljava/io/Writer;", &[], false),
    cls(
        "Ljava/io/File;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;", "Ljava/lang/Comparable;"],
        false,
    ),
    cls("Ljava/io/IOException;", "Ljava/lang/Exception;", &[], false),
    cls(
        "Ljava/io/FileNotFoundException;",
        "Ljava/io/IOException;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/EOFException;",
        "Ljava/io/IOException;",
        &[],
        false,
    ),
    cls(
        "Ljava/io/UncheckedIOException;",
        "Ljava/lang/RuntimeException;",
        &[],
        false,
    ),
    // java.nio.*
    cls("Ljava/nio/Buffer;", "Ljava/lang/Object;", &[], false),
    cls(
        "Ljava/nio/ByteBuffer;",
        "Ljava/nio/Buffer;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/nio/CharBuffer;",
        "Ljava/nio/Buffer;",
        &[
            "Ljava/lang/Comparable;",
            "Ljava/lang/Appendable;",
            "Ljava/lang/CharSequence;",
        ],
        false,
    ),
    cls(
        "Ljava/nio/IntBuffer;",
        "Ljava/nio/Buffer;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/nio/LongBuffer;",
        "Ljava/nio/Buffer;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/nio/FloatBuffer;",
        "Ljava/nio/Buffer;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/nio/DoubleBuffer;",
        "Ljava/nio/Buffer;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/nio/ShortBuffer;",
        "Ljava/nio/Buffer;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/nio/charset/Charset;",
        "Ljava/lang/Object;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    iface(
        "Ljava/nio/file/Path;",
        &["Ljava/lang/Comparable;", "Ljava/lang/Iterable;"],
    ),
    // java.net.*
    cls(
        "Ljava/net/URI;",
        "Ljava/lang/Object;",
        &["Ljava/lang/Comparable;", "Ljava/io/Serializable;"],
        true,
    ),
    cls(
        "Ljava/net/URL;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        true,
    ),
    cls("Ljava/net/URLConnection;", "Ljava/lang/Object;", &[], false),
    cls(
        "Ljava/net/HttpURLConnection;",
        "Ljava/net/URLConnection;",
        &[],
        false,
    ),
    cls(
        "Ljava/net/Socket;",
        "Ljava/lang/Object;",
        &["Ljava/io/Closeable;"],
        false,
    ),
    cls(
        "Ljava/net/ServerSocket;",
        "Ljava/lang/Object;",
        &["Ljava/io/Closeable;"],
        false,
    ),
    cls(
        "Ljava/net/InetAddress;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        false,
    ),
    cls(
        "Ljava/net/URISyntaxException;",
        "Ljava/lang/Exception;",
        &[],
        false,
    ),
    cls(
        "Ljava/net/MalformedURLException;",
        "Ljava/io/IOException;",
        &[],
        false,
    ),
    // java.math.*
    cls(
        "Ljava/math/BigInteger;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    cls(
        "Ljava/math/BigDecimal;",
        "Ljava/lang/Number;",
        &["Ljava/lang/Comparable;"],
        false,
    ),
    enm("Ljava/math/RoundingMode;", &[]),
    cls(
        "Ljava/math/MathContext;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;"],
        true,
    ),
    // java.text.*
    cls(
        "Ljava/text/Format;",
        "Ljava/lang/Object;",
        &["Ljava/io/Serializable;", "Ljava/lang/Cloneable;"],
        false,
    ),
    cls("Ljava/text/NumberFormat;", "Ljava/text/Format;", &[], false),
    cls(
        "Ljava/text/DecimalFormat;",
        "Ljava/text/NumberFormat;",
        &[],
        false,
    ),
    cls("Ljava/text/DateFormat;", "Ljava/text/Format;", &[], false),
    cls(
        "Ljava/text/SimpleDateFormat;",
        "Ljava/text/DateFormat;",
        &[],
        false,
    ),
    cls(
        "Ljava/text/ParseException;",
        "Ljava/lang/Exception;",
        &[],
        false,
    ),
];

/// Returns a [`TypeHierarchy`] populated with core runtime classes and interfaces.
pub fn core_jdk_hierarchy() -> TypeHierarchy {
    let mut entries = BTreeMap::new();
    for seed in CORE_JDK_ENTRIES {
        entries.insert(
            seed.desc.to_string(),
            ClassHierarchyEntry {
                descriptor: seed.desc.to_string(),
                superclass: seed.superclass.map(str::to_string),
                interfaces: seed.interfaces.iter().map(|s| (*s).to_string()).collect(),
                is_interface: seed.is_interface,
                is_enum: seed.is_enum,
                is_final: seed.is_final,
            },
        );
    }
    TypeHierarchy { entries }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use dexutils_dex::model::{ClassDef, DexProvenance};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{ClassIdx, StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;

    use super::*;

    #[test]
    fn core_subtyping_and_arrays() {
        let h = core_jdk_hierarchy();
        assert!(h.is_subtype("Ljava/util/ArrayList;", "Ljava/util/AbstractList;"));
        assert!(h.is_subtype("Ljava/util/ArrayList;", "Ljava/util/List;"));
        assert!(h.is_subtype("Ljava/util/ArrayList;", "Ljava/lang/Iterable;"));
        assert!(h.is_subtype("Ljava/util/ArrayList;", "Ljava/lang/Object;"));
        assert!(h.is_subtype("Ljava/lang/String;", "Ljava/lang/CharSequence;"));
        assert!(h.is_subtype("Ljava/io/FileNotFoundException;", "Ljava/lang/Throwable;"));
        assert!(h.is_enum("Ljava/util/concurrent/TimeUnit;"));
        assert!(h.is_enum("Ljava/math/RoundingMode;"));
        assert!(h.is_interface("Ljava/util/Map;"));
        assert!(!h.is_subtype("Ljava/lang/String;", "Ljava/lang/Number;"));

        // Array rules.
        assert!(h.is_subtype("[Ljava/lang/String;", "[Ljava/lang/CharSequence;"));
        assert!(h.is_subtype("[Ljava/lang/String;", "[Ljava/lang/Object;"));
        assert!(h.is_subtype("[Ljava/lang/String;", "Ljava/lang/Object;"));
        assert!(h.is_subtype("[I", "Ljava/io/Serializable;"));
        assert!(h.is_subtype("[I", "Ljava/lang/Cloneable;"));
        assert!(h.is_subtype("[I", "Ljava/lang/Object;"));
        assert!(!h.is_subtype("[I", "[J"));
    }

    #[test]
    fn lub_queries() {
        let h = core_jdk_hierarchy();
        assert_eq!(
            h.lub("Ljava/lang/Integer;", "Ljava/lang/Double;"),
            "Ljava/lang/Number;"
        );
        assert_eq!(
            h.lub("Ljava/util/ArrayList;", "Ljava/util/List;"),
            "Ljava/util/List;"
        );
        assert_eq!(
            h.lub("Ljava/util/List;", "Ljava/util/ArrayList;"),
            "Ljava/util/List;"
        );
        assert_eq!(
            h.lub("Ljava/util/ArrayList;", "Ljava/util/LinkedList;"),
            "Ljava/util/AbstractList;"
        );
        assert_eq!(
            h.lub("Ljava/util/LinkedHashMap;", "Ljava/util/HashMap;"),
            "Ljava/util/HashMap;"
        );
        assert_eq!(
            h.lub("[Ljava/lang/Integer;", "[Ljava/lang/Double;"),
            "[Ljava/lang/Number;"
        );
        assert_eq!(h.lub("[I", "[J"), "Ljava/lang/Object;");
        assert_eq!(
            h.lub("Ljava/lang/String;", "Ljava/io/File;"),
            "Ljava/lang/Object;"
        );
    }

    #[test]
    fn module_overlay_and_cycle_safety() {
        let mut h = core_jdk_hierarchy();
        h.entries.insert(
            "La/CycleA;".to_string(),
            ClassHierarchyEntry {
                descriptor: "La/CycleA;".to_string(),
                superclass: Some("La/CycleB;".to_string()),
                interfaces: Vec::new(),
                is_interface: false,
                is_enum: false,
                is_final: false,
            },
        );
        h.entries.insert(
            "La/CycleB;".to_string(),
            ClassHierarchyEntry {
                descriptor: "La/CycleB;".to_string(),
                superclass: Some("La/CycleA;".to_string()),
                interfaces: Vec::new(),
                is_interface: false,
                is_enum: false,
                is_final: false,
            },
        );
        assert!(!h.is_subtype("La/CycleA;", "Ljava/lang/String;"));
        assert!(h.is_subtype("La/CycleA;", "La/CycleB;"));
        assert_eq!(
            h.lub("La/CycleA;", "Ljava/lang/String;"),
            "Ljava/lang/Object;"
        );

        let module = DexModule {
            provenance: DexProvenance {
                version: DexVersion::V037,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 112,
                container_size: 112,
                checksum_valid: None,
                signature_valid: None,
                map_item_count: 0,
            },
            strings: vec![
                Mutf8String::from_str_lossy("Lcom/example/MyList;"),
                Mutf8String::from_str_lossy("Ljava/util/ArrayList;"),
                Mutf8String::from_str_lossy("Ljava/io/Closeable;"),
            ],
            types: vec![StringIdx(0), StringIdx(1), StringIdx(2)],
            protos: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: vec![ClassDef {
                class_def_idx: ClassIdx(0),
                type_idx: TypeIdx(0),
                access_flags: AccessFlags(AccessFlags::PUBLIC),
                superclass_idx: Some(TypeIdx(1)),
                interfaces: vec![TypeIdx(2)],
                source_file_idx: None,
                annotations: Vec::new(),
                static_fields: Vec::new(),
                instance_fields: Vec::new(),
                direct_methods: Vec::new(),
                virtual_methods: Vec::new(),
            }],
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        };

        let merged = TypeHierarchy::from_module(&module);
        assert!(merged.is_subtype("Lcom/example/MyList;", "Ljava/util/List;"));
        assert!(merged.is_subtype("Lcom/example/MyList;", "Ljava/lang/AutoCloseable;"));
        assert_eq!(
            merged.lub("Lcom/example/MyList;", "Ljava/util/LinkedList;"),
            "Ljava/util/AbstractList;"
        );
    }
}
