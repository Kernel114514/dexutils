//! Immutable, typed Java abstract syntax tree (AST).

use std::collections::{BTreeMap, BTreeSet};

use dexutils_dex::mutf8::Mutf8String;
use dexutils_ir::diagnostics::DiagnosticSink;
use dexutils_ir::signature::{GenericType, TypeArg};
use dexutils_ir::type_lattice::IrType;

/// Java type representation preserving descriptor identity and generic arguments.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum JavaType {
    /// `void` (`V`).
    Void,
    /// `boolean` (`Z`).
    Boolean,
    /// `byte` (`B`).
    Byte,
    /// `short` (`S`).
    Short,
    /// `char` (`C`).
    Char,
    /// `int` (`I`).
    Int,
    /// `long` (`J`).
    Long,
    /// `float` (`F`).
    Float,
    /// `double` (`D`).
    Double,
    /// Class or interface reference type backed by its Dalvik descriptor (`Lpkg/Cls;`).
    Class {
        /// Dalvik class descriptor (e.g., `"Ljava/util/List;"`).
        descriptor: String,
        /// Optional generic type arguments.
        type_args: Vec<JavaTypeArg>,
    },
    /// Array type with element type.
    Array(Box<JavaType>),
    /// Generic type variable reference (e.g., `"T"`).
    TypeVar(String),
}

impl JavaType {
    /// Parses a Dalvik/JVM type descriptor into a [`JavaType`].
    pub fn from_descriptor(desc: &str) -> Self {
        match desc {
            "V" => Self::Void,
            "Z" => Self::Boolean,
            "B" => Self::Byte,
            "S" => Self::Short,
            "C" => Self::Char,
            "I" => Self::Int,
            "J" => Self::Long,
            "F" => Self::Float,
            "D" => Self::Double,
            s if s.starts_with('[') && s.len() > 1 => {
                Self::Array(Box::new(Self::from_descriptor(&s[1..])))
            }
            s if s.starts_with('L') && s.ends_with(';') && s.len() >= 3 => Self::Class {
                descriptor: s.to_string(),
                type_args: Vec::new(),
            },
            _ => Self::Class {
                descriptor: "Ljava/lang/Object;".to_string(),
                type_args: Vec::new(),
            },
        }
    }

    /// Converts an inferred IR type into a [`JavaType`].
    pub fn from_ir_type(ty: &IrType) -> Self {
        match ty {
            IrType::Boolean => Self::Boolean,
            IrType::Byte => Self::Byte,
            IrType::Short => Self::Short,
            IrType::Char => Self::Char,
            IrType::Int => Self::Int,
            IrType::Long => Self::Long,
            IrType::Float => Self::Float,
            IrType::Double => Self::Double,
            IrType::Ref(desc) => Self::from_descriptor(desc),
            IrType::Array(elem) => Self::Array(Box::new(Self::from_ir_type(elem))),
            IrType::Generic(g) => Self::from_generic_type(g),
            IrType::Bottom | IrType::Null | IrType::Unknown(_) | IrType::Top => {
                Self::from_descriptor(&ty.to_descriptor())
            }
        }
    }

    /// Converts a parsed generic signature type into a [`JavaType`].
    pub fn from_generic_type(ty: &GenericType) -> Self {
        match ty {
            GenericType::Primitive('Z') => Self::Boolean,
            GenericType::Primitive('B') => Self::Byte,
            GenericType::Primitive('S') => Self::Short,
            GenericType::Primitive('C') => Self::Char,
            GenericType::Primitive('I') => Self::Int,
            GenericType::Primitive('J') => Self::Long,
            GenericType::Primitive('F') => Self::Float,
            GenericType::Primitive('D') => Self::Double,
            GenericType::Primitive(_) => Self::Class {
                descriptor: "Ljava/lang/Object;".to_string(),
                type_args: Vec::new(),
            },
            GenericType::Void => Self::Void,
            GenericType::TypeVar(name) => Self::TypeVar(name.clone()),
            GenericType::Array(inner) => Self::Array(Box::new(Self::from_generic_type(inner))),
            GenericType::Class { segments } => {
                let descriptor = ty.to_descriptor();
                let type_args = segments
                    .last()
                    .map(|(_, args)| args.iter().map(JavaTypeArg::from_ir_type_arg).collect())
                    .unwrap_or_default();
                Self::Class {
                    descriptor,
                    type_args,
                }
            }
        }
    }

    /// Returns the dotted Java package name for class types, or `None` for the default package
    /// and non-class types.
    pub fn package_name(&self) -> Option<String> {
        let inner = self.class_inner()?;
        let slash = inner.rfind('/')?;
        if slash == 0 {
            return None;
        }
        Some(inner[..slash].replace('/', "."))
    }

    /// Returns the dotted fully qualified Java name for class types, if valid.
    pub fn fqcn(&self) -> Option<String> {
        let inner = self.class_inner()?;
        Some(inner.replace('/', "."))
    }

    /// Returns the unqualified type name (primitive keyword, type variable, or class segment).
    ///
    /// For arrays, returns the element type's simple name.
    pub fn simple_name(&self) -> &str {
        match self {
            Self::Void => "void",
            Self::Boolean => "boolean",
            Self::Byte => "byte",
            Self::Short => "short",
            Self::Char => "char",
            Self::Int => "int",
            Self::Long => "long",
            Self::Float => "float",
            Self::Double => "double",
            Self::TypeVar(name) => name.as_str(),
            Self::Array(elem) => elem.simple_name(),
            Self::Class { descriptor, .. } => match class_inner_from_desc(descriptor) {
                Some(inner) => match inner.rfind('/') {
                    Some(slash) => &inner[slash + 1..],
                    None => inner,
                },
                None => descriptor.as_str(),
            },
        }
    }

    /// Returns `true` if this type occupies two 32-bit register slots (`long` or `double`).
    #[inline]
    pub fn is_wide(&self) -> bool {
        matches!(self, Self::Long | Self::Double)
    }

    /// Returns `true` if this type is a reference type (`Class`, `Array`, or `TypeVar`).
    #[inline]
    pub fn is_reference(&self) -> bool {
        matches!(self, Self::Class { .. } | Self::Array(_) | Self::TypeVar(_))
    }

    /// Returns the raw inner name (between `L` and `;`) for a valid class descriptor.
    fn class_inner(&self) -> Option<&str> {
        match self {
            Self::Class { descriptor, .. } => class_inner_from_desc(descriptor),
            _ => None,
        }
    }
}

fn class_inner_from_desc(descriptor: &str) -> Option<&str> {
    descriptor
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .filter(|s| !s.is_empty())
}

/// Generic type argument for a parameterized [`JavaType::Class`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum JavaTypeArg {
    /// Unbounded wildcard (`?`).
    Any,
    /// Exact type argument (`T`).
    Exact(JavaType),
    /// Covariant wildcard (`? extends T`).
    Extends(JavaType),
    /// Contravariant wildcard (`? super T`).
    Super(JavaType),
}

impl JavaTypeArg {
    /// Converts a signature parser [`TypeArg`] into a [`JavaTypeArg`].
    pub fn from_ir_type_arg(arg: &TypeArg) -> Self {
        match arg {
            TypeArg::Any => Self::Any,
            TypeArg::Exact(ty) => Self::Exact(JavaType::from_generic_type(ty)),
            TypeArg::Extends(ty) => Self::Extends(JavaType::from_generic_type(ty)),
            TypeArg::Super(ty) => Self::Super(JavaType::from_generic_type(ty)),
        }
    }
}

/// Java annotation attached to a type, field, method, or parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaAnnotation {
    /// Dalvik descriptor of the annotation type (e.g., `"Ljava/lang/Deprecated;"`).
    pub type_desc: String,
    /// Named annotation elements in emission order.
    pub elements: Vec<(String, JavaExpr)>,
}

/// Structured Java declaration modifiers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct JavaModifiers {
    /// Optional visibility modifier (`"public"`, `"protected"`, or `"private"`).
    pub visibility: Option<&'static str>,
    /// `static` modifier.
    pub is_static: bool,
    /// `final` modifier.
    pub is_final: bool,
    /// `abstract` modifier.
    pub is_abstract: bool,
    /// `synchronized` modifier.
    pub is_synchronized: bool,
    /// `native` modifier.
    pub is_native: bool,
    /// `strictfp` modifier.
    pub is_strictfp: bool,
    /// `default` modifier (interface default methods).
    pub is_default: bool,
    /// `volatile` modifier (fields).
    pub is_volatile: bool,
    /// `transient` modifier (fields).
    pub is_transient: bool,
}

/// Unary operator in a Java expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Bitwise complement (`~x`).
    BitNot,
    /// Logical negation (`!x`).
    LogNot,
    /// Prefix increment (`++x`).
    PreInc,
    /// Prefix decrement (`--x`).
    PreDec,
    /// Postfix increment (`x++`).
    PostInc,
    /// Postfix decrement (`x--`).
    PostDec,
}

/// Binary operator in a Java expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// Addition or string concatenation (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder (`%`).
    Rem,
    /// Bitwise/logical AND (`&`).
    BitAnd,
    /// Bitwise/logical OR (`|`).
    BitOr,
    /// Bitwise/logical XOR (`^`).
    BitXor,
    /// Shift left (`<<`).
    Shl,
    /// Arithmetic shift right (`>>`).
    Shr,
    /// Logical (unsigned) shift right (`>>>`).
    Ushr,
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Short-circuit logical AND (`&&`).
    LogAnd,
    /// Short-circuit logical OR (`||`).
    LogOr,
}

impl BinaryOp {
    /// Returns the Java operator precedence (higher binds more tightly).
    #[inline]
    pub const fn precedence(&self) -> u8 {
        match self {
            Self::LogOr => 3,
            Self::LogAnd => 4,
            Self::BitOr => 5,
            Self::BitXor => 6,
            Self::BitAnd => 7,
            Self::Eq | Self::Ne => 8,
            Self::Lt | Self::Le | Self::Gt | Self::Ge => 9,
            Self::Shl | Self::Shr | Self::Ushr => 10,
            Self::Add | Self::Sub => 11,
            Self::Mul | Self::Div | Self::Rem => 12,
        }
    }

    /// Returns the Java token for this operator.
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::Shl => "<<",
            Self::Shr => ">>",
            Self::Ushr => ">>>",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::LogAnd => "&&",
            Self::LogOr => "||",
        }
    }
}

/// Typed literal value preserving exact IEEE 754 bits and UTF-16 code units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Literal {
    /// `null` literal.
    Null,
    /// `boolean` literal.
    Boolean(bool),
    /// `byte` literal.
    Byte(i8),
    /// `short` literal.
    Short(i16),
    /// `char` literal stored as a UTF-16 code unit.
    Char(u16),
    /// `int` literal.
    Int(i32),
    /// `long` literal.
    Long(i64),
    /// `float` literal stored as raw IEEE 754 binary32 bits.
    FloatBits(u32),
    /// `double` literal stored as raw IEEE 754 binary64 bits.
    DoubleBits(u64),
    /// String literal preserving raw MUTF-8/UTF-16 code units.
    String(Mutf8String),
    /// Class literal (`T.class`).
    Class(JavaType),
}

/// Java expression node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JavaExpr {
    /// Constant literal.
    Lit(Literal),
    /// Local variable or parameter reference.
    Local(String),
    /// `this` reference.
    This,
    /// `super` reference.
    Super,
    /// Instance or static field access.
    Field {
        /// Receiver expression (`None` for static field access).
        receiver: Option<Box<JavaExpr>>,
        /// Declaring/target class type.
        owner: JavaType,
        /// Field identifier.
        name: String,
    },
    /// Array element access (`array[index]`).
    ArrayAccess {
        /// Array expression.
        array: Box<JavaExpr>,
        /// Index expression.
        index: Box<JavaExpr>,
    },
    /// Array length access (`array.length`).
    ArrayLength(Box<JavaExpr>),
    /// Object instantiation (`new T(args...)`).
    New {
        /// Instantiated class type.
        ty: JavaType,
        /// Constructor arguments.
        args: Vec<JavaExpr>,
    },
    /// Array allocation (`new T[size]`).
    NewArray {
        /// Element type (may itself be an array for multi-dimensional arrays).
        elem_type: JavaType,
        /// Array length expression.
        size: Box<JavaExpr>,
    },
    /// Array initializer (`{e1, e2, ...}` or `new T[]{e1, e2, ...}`).
    ArrayInit {
        /// Element type.
        elem_type: JavaType,
        /// Element expressions.
        elements: Vec<JavaExpr>,
    },
    /// Method invocation.
    Invoke {
        /// Receiver expression (`None` for static or unqualified calls).
        receiver: Option<Box<JavaExpr>>,
        /// Optional declaring/target class type (used for static calls).
        owner: Option<JavaType>,
        /// Method identifier.
        name: String,
        /// Argument expressions.
        args: Vec<JavaExpr>,
        /// Whether this call targets `super.name(...)`.
        is_super: bool,
    },
    /// Explicit type cast (`(T) expr`).
    Cast {
        /// Target type.
        ty: JavaType,
        /// Operand expression.
        expr: Box<JavaExpr>,
    },
    /// Type test (`expr instanceof T`).
    InstanceOf {
        /// Tested expression.
        expr: Box<JavaExpr>,
        /// Tested type.
        ty: JavaType,
    },
    /// Unary operation.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<JavaExpr>,
    },
    /// Binary operation.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left-hand operand.
        lhs: Box<JavaExpr>,
        /// Right-hand operand.
        rhs: Box<JavaExpr>,
    },
    /// Conditional operator (`cond ? then_expr : else_expr`).
    Ternary {
        /// Condition expression.
        cond: Box<JavaExpr>,
        /// Value when condition is `true`.
        then_expr: Box<JavaExpr>,
        /// Value when condition is `false`.
        else_expr: Box<JavaExpr>,
    },
    /// Simple or compound assignment (`target = value` / `target op= value`).
    Assign {
        /// Assignment target.
        target: Box<JavaExpr>,
        /// Optional compound operator.
        op: Option<BinaryOp>,
        /// Right-hand value.
        value: Box<JavaExpr>,
    },
    /// Lambda expression (`(params) -> body`).
    Lambda {
        /// Parameter identifiers.
        params: Vec<String>,
        /// Lambda expression or block body.
        body: LambdaBody,
    },
    /// Method reference (`Owner::name` or `receiver::name`).
    MethodRef {
        /// Static/type owner (when `receiver` is `None`).
        owner: Option<JavaType>,
        /// Bound receiver expression (when non-static).
        receiver: Option<Box<JavaExpr>>,
        /// Referenced method name (or `"new"` for constructor references).
        name: String,
    },
    /// Inline diagnostic comment placeholder expression.
    RawComment(String),
}

/// Body of a [`JavaExpr::Lambda`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LambdaBody {
    /// Expression lambda body.
    Expr(Box<JavaExpr>),
    /// Block lambda body.
    Block(Vec<JavaStmt>),
}

/// Single `case` / `default` arm in a [`JavaStmt::Switch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchCase {
    /// Case label expressions.
    pub labels: Vec<JavaExpr>,
    /// Whether this arm includes `default:`.
    pub is_default: bool,
    /// Statements executed inside this arm.
    pub body: Vec<JavaStmt>,
}

/// `catch` clause in a [`JavaStmt::Try`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatchClause {
    /// Caught exception types (multiple entries emit a multi-catch `A | B`).
    pub exc_types: Vec<JavaType>,
    /// Exception variable identifier.
    pub var_name: String,
    /// Handler body statements.
    pub body: Vec<JavaStmt>,
}

/// Resource declaration inside a try-with-resources header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TryResource {
    /// Resource type.
    pub ty: JavaType,
    /// Resource variable identifier.
    pub name: String,
    /// Initializer expression.
    pub init: JavaExpr,
}

/// Java statement node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JavaStmt {
    /// Empty statement (`;`).
    Empty,
    /// Line comment (`// ...`).
    Comment(String),
    /// Expression statement (`expr;`).
    Expr(JavaExpr),
    /// Local variable declaration.
    VarDecl {
        /// Declared variable type.
        ty: JavaType,
        /// Variable identifier.
        name: String,
        /// Whether declared `final`.
        is_final: bool,
        /// Optional initializer expression.
        init: Option<JavaExpr>,
    },
    /// Block statement with optional label.
    Block {
        /// Optional statement label.
        label: Option<String>,
        /// Inner statements.
        stmts: Vec<JavaStmt>,
    },
    /// Conditional statement (`if` / `else`).
    If {
        /// Branch condition.
        cond: JavaExpr,
        /// True branch statements.
        then_body: Vec<JavaStmt>,
        /// False branch statements (empty when omitted).
        else_body: Vec<JavaStmt>,
    },
    /// Pre-test loop (`while`).
    While {
        /// Optional loop label.
        label: Option<String>,
        /// Loop condition.
        cond: JavaExpr,
        /// Loop body statements.
        body: Vec<JavaStmt>,
    },
    /// Post-test loop (`do { ... } while (cond);`).
    DoWhile {
        /// Optional loop label.
        label: Option<String>,
        /// Loop body statements.
        body: Vec<JavaStmt>,
        /// Loop condition.
        cond: JavaExpr,
    },
    /// Classic `for (init; cond; step)` loop.
    For {
        /// Optional loop label.
        label: Option<String>,
        /// Initializer statements.
        init: Vec<JavaStmt>,
        /// Optional loop condition.
        cond: Option<JavaExpr>,
        /// Step update expressions.
        step: Vec<JavaExpr>,
        /// Loop body statements.
        body: Vec<JavaStmt>,
    },
    /// Enhanced `for (T name : iterable)` loop.
    ForEach {
        /// Optional loop label.
        label: Option<String>,
        /// Element variable type.
        ty: JavaType,
        /// Element variable identifier.
        name: String,
        /// Iterable or array expression.
        iterable: JavaExpr,
        /// Loop body statements.
        body: Vec<JavaStmt>,
    },
    /// `switch` statement.
    Switch {
        /// Optional switch label.
        label: Option<String>,
        /// Switched selector expression.
        expr: JavaExpr,
        /// Switch arms in order.
        cases: Vec<SwitchCase>,
    },
    /// `try` statement with optional resources, `catch` clauses, and `finally`.
    Try {
        /// Try-with-resources declarations.
        resources: Vec<TryResource>,
        /// Protected body statements.
        body: Vec<JavaStmt>,
        /// Exception handler clauses.
        catches: Vec<CatchClause>,
        /// Optional `finally` body statements.
        finally: Vec<JavaStmt>,
    },
    /// `synchronized (lock) { ... }` block.
    Synchronized {
        /// Monitor object expression.
        lock: JavaExpr,
        /// Synchronized body statements.
        body: Vec<JavaStmt>,
    },
    /// `return` statement.
    Return(Option<JavaExpr>),
    /// `throw` statement.
    Throw(JavaExpr),
    /// `break` statement with optional label.
    Break(Option<String>),
    /// `continue` statement with optional label.
    Continue(Option<String>),
    /// `assert` statement.
    Assert {
        /// Asserted condition.
        cond: JavaExpr,
        /// Optional failure message expression.
        message: Option<JavaExpr>,
    },
}

/// Kind of Java method declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MethodKind {
    /// Ordinary instance or static method.
    Regular,
    /// Constructor (`<init>`).
    Constructor,
    /// Static class initializer (`<clinit>`).
    StaticInit,
}

/// Formal parameter declaration on a [`JavaMethod`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaParam {
    /// Parameter type.
    pub ty: JavaType,
    /// Parameter identifier.
    pub name: String,
    /// Whether declared `final`.
    pub is_final: bool,
    /// Whether declared as varargs (`T...`).
    pub is_varargs: bool,
    /// Parameter annotations.
    pub annotations: Vec<JavaAnnotation>,
}

/// Field declaration on a [`JavaClass`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaField {
    /// Field modifiers.
    pub modifiers: JavaModifiers,
    /// Field annotations.
    pub annotations: Vec<JavaAnnotation>,
    /// Field type.
    pub ty: JavaType,
    /// Field identifier.
    pub name: String,
    /// Optional initializer expression.
    pub init: Option<JavaExpr>,
}

/// Method, constructor, or static initializer declaration on a [`JavaClass`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaMethod {
    /// Declaration kind.
    pub kind: MethodKind,
    /// Method modifiers.
    pub modifiers: JavaModifiers,
    /// Method annotations.
    pub annotations: Vec<JavaAnnotation>,
    /// Formal generic type parameter declarations (e.g., `["T", "U extends Foo"]`).
    pub type_params: Vec<String>,
    /// Return type (`Void` for constructors and static initializers).
    pub return_type: JavaType,
    /// Method identifier.
    pub name: String,
    /// Formal parameters.
    pub params: Vec<JavaParam>,
    /// Declared `throws` exception types.
    pub throws: Vec<JavaType>,
    /// Method body (`None` for abstract/native/interface methods without bodies).
    pub body: Option<Vec<JavaStmt>>,
    /// Header comments emitted directly above this method.
    pub comments: Vec<String>,
    /// Whether to emit `@Override` above this method.
    pub is_override: bool,
}

/// Kind of Java type declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeKind {
    /// `class` declaration.
    Class,
    /// `interface` declaration.
    Interface,
    /// `enum` declaration.
    Enum,
    /// `@interface` annotation declaration.
    Annotation,
    /// `record` declaration.
    Record,
}

/// Class, interface, enum, annotation, or record declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaClass {
    /// Kind of type declaration.
    pub kind: TypeKind,
    /// Declaration modifiers.
    pub modifiers: JavaModifiers,
    /// Type annotations.
    pub annotations: Vec<JavaAnnotation>,
    /// Unqualified Java declaration name.
    pub name: String,
    /// Original Dalvik class descriptor.
    pub descriptor: String,
    /// Formal generic type parameter declarations.
    pub type_params: Vec<String>,
    /// Optional superclass type.
    pub superclass: Option<JavaType>,
    /// Implemented (or extended, for interfaces) superinterface types.
    pub interfaces: Vec<JavaType>,
    /// Enum constant declarations `(name, constructor_args)`.
    pub enum_constants: Vec<(String, Vec<JavaExpr>)>,
    /// Optional constant-specific anonymous subclass methods keyed by enum constant name.
    pub enum_constant_bodies: BTreeMap<String, Vec<JavaMethod>>,
    /// Record component declarations `(type, name)`.
    pub record_components: Vec<(JavaType, String)>,
    /// Field declarations.
    pub fields: Vec<JavaField>,
    /// Method, constructor, and static initializer declarations.
    pub methods: Vec<JavaMethod>,
    /// Nested type declarations.
    pub inner_classes: Vec<JavaClass>,
    /// Header comments emitted directly above this type.
    pub comments: Vec<String>,
}

/// Resolved imports and simple-name collision records for a [`JavaUnit`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportSet {
    /// Sorted fully qualified type names to emit as `import` declarations.
    pub imports: BTreeSet<String>,
    /// Simple names that collide across multiple distinct types and must stay qualified.
    pub ambiguous_simple_names: BTreeSet<String>,
    /// Map from Dalvik nested-class descriptor to valid dotted Java reference name.
    pub nested_names: BTreeMap<String, String>,
    /// Top-level class descriptors declared in the module whose names contain literal `$`.
    pub literal_dollar_descs: BTreeSet<String>,
    /// Synthetic package assigned to unnamed-package classes so named packages can reference them.
    pub default_package: Option<String>,
}

/// Complete Java compilation unit representing one top-level declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaUnit {
    /// Optional dotted package name (`None` for the default package).
    pub package: Option<String>,
    /// Resolved imports and collision information.
    pub imports: ImportSet,
    /// Top-level type declaration.
    pub top_level: JavaClass,
    /// Diagnostics collected during reconstruction.
    pub diagnostics: DiagnosticSink,
}
