//! Parser for JVM/DEX generic type signatures (`dalvik/annotation/Signature`).

use dexutils_dex::annotations::AnnotationItem;
use dexutils_dex::encoded_value::EncodedValue;
use dexutils_dex::model::DexModule;

const SIGNATURE_ANNOTATION_DESC: &str = "Ldalvik/annotation/Signature;";
const MAX_SIG_DEPTH: usize = 128;

/// Generic type argument inside a parameterized class segment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeArg {
    /// Unbounded wildcard (`*` / `?`).
    Any,
    /// Exact type argument (`T`).
    Exact(GenericType),
    /// Covariant upper-bounded wildcard (`+T` / `? extends T`).
    Extends(GenericType),
    /// Contravariant lower-bounded wildcard (`-T` / `? super T`).
    Super(GenericType),
}

impl TypeArg {
    /// Formats this type argument using Java source syntax.
    pub fn display_java(&self) -> String {
        match self {
            Self::Any => "?".to_string(),
            Self::Exact(ty) => ty.display_java(),
            Self::Extends(ty) => format!("? extends {}", ty.display_java()),
            Self::Super(ty) => format!("? super {}", ty.display_java()),
        }
    }
}

/// Structured generic type decoded from a signature string.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GenericType {
    /// Primitive base type descriptor (`Z`, `B`, `S`, `C`, `I`, `J`, `F`, `D`).
    Primitive(char),
    /// Method return type `V` (`void`).
    Void,
    /// Type variable reference (`TName;`).
    TypeVar(String),
    /// Array type (`[Elem`).
    Array(Box<GenericType>),
    /// Class or interface type split into nested segments `(internal_name, type_args)`.
    ///
    /// For example, `Ljava/util/Map<Ljava/lang/String;Ljava/lang/Integer;>.Entry<TK;TV;>;`
    /// has two segments: `java/util/Map` and `Entry`.
    Class {
        /// Ordered outer-to-inner class segments and their type arguments.
        segments: Vec<(String, Vec<TypeArg>)>,
    },
}

impl GenericType {
    /// Returns the erased DEX type descriptor for this generic type.
    ///
    /// Without enclosing type-parameter bounds, type variables erase to `Ljava/lang/Object;`.
    pub fn to_descriptor(&self) -> String {
        match self {
            Self::Primitive(c) => c.to_string(),
            Self::Void => "V".to_string(),
            Self::TypeVar(_) => "Ljava/lang/Object;".to_string(),
            Self::Array(inner) => format!("[{}", inner.to_descriptor()),
            Self::Class { segments } => {
                let mut out = String::from("L");
                for (i, (name, _)) in segments.iter().enumerate() {
                    if i > 0 {
                        out.push('$');
                    }
                    out.push_str(name);
                }
                out.push(';');
                out
            }
        }
    }

    /// Formats this type using Java source syntax.
    pub fn display_java(&self) -> String {
        match self {
            Self::Primitive('Z') => "boolean".to_string(),
            Self::Primitive('B') => "byte".to_string(),
            Self::Primitive('S') => "short".to_string(),
            Self::Primitive('C') => "char".to_string(),
            Self::Primitive('I') => "int".to_string(),
            Self::Primitive('J') => "long".to_string(),
            Self::Primitive('F') => "float".to_string(),
            Self::Primitive('D') => "double".to_string(),
            Self::Primitive(c) => c.to_string(),
            Self::Void => "void".to_string(),
            Self::TypeVar(name) => name.clone(),
            Self::Array(inner) => format!("{}[]", inner.display_java()),
            Self::Class { segments } => {
                let mut out = String::new();
                for (i, (name, args)) in segments.iter().enumerate() {
                    if i > 0 {
                        out.push('.');
                    }
                    for ch in name.chars() {
                        out.push(if ch == '/' { '.' } else { ch });
                    }
                    if !args.is_empty() {
                        out.push('<');
                        for (j, arg) in args.iter().enumerate() {
                            if j > 0 {
                                out.push_str(", ");
                            }
                            out.push_str(&arg.display_java());
                        }
                        out.push('>');
                    }
                }
                out
            }
        }
    }
}

/// Formal generic type parameter declaration (`<T:ClassBound:IfaceBound>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TypeParam {
    /// Parameter identifier.
    pub name: String,
    /// Optional class bound (`None` when omitted, e.g., `<T::Ljava/lang/Comparable<TT;>;>`).
    pub class_bound: Option<GenericType>,
    /// Zero or more interface bounds.
    pub interface_bounds: Vec<GenericType>,
}

/// Parsed generic class signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassSignature {
    /// Formal class type parameters.
    pub type_params: Vec<TypeParam>,
    /// Generic superclass type.
    pub superclass: GenericType,
    /// Generic superinterface types.
    pub interfaces: Vec<GenericType>,
}

/// Parsed generic method signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodSignature {
    /// Formal method type parameters.
    pub type_params: Vec<TypeParam>,
    /// Parameter types in declaration order.
    pub params: Vec<GenericType>,
    /// Return type (may be [`GenericType::Void`]).
    pub return_type: GenericType,
    /// Declared generic `throws` types.
    pub throws: Vec<GenericType>,
}

/// Parsed generic field signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldSignature {
    /// Generic field type.
    pub field_type: GenericType,
}

/// Parses a generic class signature string.
pub fn parse_class_signature(input: &str) -> Result<ClassSignature, String> {
    let mut p = SigParser::new(input);
    let type_params = if p.peek() == Some('<') {
        p.parse_type_params(0)?
    } else {
        Vec::new()
    };
    let superclass = p.parse_class_type(0)?;
    let mut interfaces = Vec::new();
    while !p.is_eof() {
        interfaces.push(p.parse_class_type(0)?);
    }
    Ok(ClassSignature {
        type_params,
        superclass,
        interfaces,
    })
}

/// Parses a generic method signature string.
pub fn parse_method_signature(input: &str) -> Result<MethodSignature, String> {
    let mut p = SigParser::new(input);
    let type_params = if p.peek() == Some('<') {
        p.parse_type_params(0)?
    } else {
        Vec::new()
    };
    p.expect('(')?;
    let mut params = Vec::new();
    while p.peek() != Some(')') {
        if p.is_eof() {
            return Err("unterminated method parameter list in signature".to_string());
        }
        params.push(p.parse_java_type(0)?);
    }
    p.expect(')')?;
    let return_type = if p.peek() == Some('V') {
        p.advance();
        GenericType::Void
    } else {
        p.parse_java_type(0)?
    };
    let mut throws = Vec::new();
    while p.peek() == Some('^') {
        p.advance();
        let thrown = match p.peek() {
            Some('L') => p.parse_class_type(0)?,
            Some('T') => p.parse_type_var()?,
            other => {
                return Err(format!(
                    "expected class or type variable after '^' at byte {}, got {other:?}",
                    p.pos
                ));
            }
        };
        throws.push(thrown);
    }
    if !p.is_eof() {
        return Err(format!(
            "unexpected trailing characters in method signature at byte {}: {:?}",
            p.pos,
            &input[p.pos..]
        ));
    }
    Ok(MethodSignature {
        type_params,
        params,
        return_type,
        throws,
    })
}

/// Parses a generic field signature string.
pub fn parse_field_signature(input: &str) -> Result<FieldSignature, String> {
    let mut p = SigParser::new(input);
    let field_type = p.parse_reference_type(0)?;
    if !p.is_eof() {
        return Err(format!(
            "unexpected trailing characters in field signature at byte {}: {:?}",
            p.pos,
            &input[p.pos..]
        ));
    }
    Ok(FieldSignature { field_type })
}

/// Extracts and concatenates the `Ldalvik/annotation/Signature;` string value from `annotations`.
///
/// Returns `None` if no matching annotation with a valid `value` string array is present.
pub fn extract_signature_string(
    module: &DexModule,
    annotations: &[AnnotationItem],
) -> Option<String> {
    for ann in annotations {
        let desc = module.type_desc(ann.annotation.type_idx).ok()?;
        if desc.to_string_lossy() != SIGNATURE_ANNOTATION_DESC {
            continue;
        }
        for elem in &ann.annotation.elements {
            let name = module.string(elem.name_idx).ok()?;
            if name.to_string_lossy() != "value" {
                continue;
            }
            if let EncodedValue::Array(items) = &elem.value {
                if items.is_empty() {
                    return None;
                }
                let mut combined = String::new();
                for item in items {
                    let EncodedValue::String(str_idx) = *item else {
                        return None;
                    };
                    let part = module.string(str_idx).ok()?;
                    combined.push_str(&part.to_string_lossy());
                }
                return Some(combined);
            }
        }
    }
    None
}

struct SigParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> SigParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.input.len()
    }

    fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn expect(&mut self, expected: char) -> Result<(), String> {
        match self.advance() {
            Some(ch) if ch == expected => Ok(()),
            other => Err(format!(
                "expected '{expected}' at byte {}, got {other:?}",
                self.pos
            )),
        }
    }

    fn check_depth(depth: usize) -> Result<(), String> {
        if depth >= MAX_SIG_DEPTH {
            Err("signature nesting depth exceeded".to_string())
        } else {
            Ok(())
        }
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if matches!(ch, ';' | '.' | '/' | '[' | ':' | '<' | '>') {
                break;
            }
            self.pos += ch.len_utf8();
        }
        if self.pos == start {
            return Err(format!("expected identifier at byte {}", self.pos));
        }
        Ok(self.input[start..self.pos].to_string())
    }

    fn parse_type_params(&mut self, depth: usize) -> Result<Vec<TypeParam>, String> {
        Self::check_depth(depth)?;
        self.expect('<')?;
        let mut params = Vec::new();
        while self.peek() != Some('>') {
            if self.is_eof() {
                return Err("unterminated type parameter list".to_string());
            }
            params.push(self.parse_type_param(depth + 1)?);
        }
        self.expect('>')?;
        if params.is_empty() {
            return Err("empty type parameter list".to_string());
        }
        Ok(params)
    }

    fn parse_type_param(&mut self, depth: usize) -> Result<TypeParam, String> {
        let name = self.parse_ident()?;
        self.expect(':')?;
        let class_bound = match self.peek() {
            Some(':' | '>') => None,
            Some('L' | 'T' | '[') => Some(self.parse_reference_type(depth + 1)?),
            other => {
                return Err(format!(
                    "expected class bound or ':' at byte {}, got {other:?}",
                    self.pos
                ));
            }
        };
        let mut interface_bounds = Vec::new();
        while self.peek() == Some(':') {
            self.advance();
            interface_bounds.push(self.parse_reference_type(depth + 1)?);
        }
        Ok(TypeParam {
            name,
            class_bound,
            interface_bounds,
        })
    }

    fn parse_java_type(&mut self, depth: usize) -> Result<GenericType, String> {
        match self.peek() {
            Some(ch @ ('B' | 'C' | 'D' | 'F' | 'I' | 'J' | 'S' | 'Z')) => {
                self.advance();
                Ok(GenericType::Primitive(ch))
            }
            Some('L' | 'T' | '[') => self.parse_reference_type(depth),
            other => Err(format!(
                "expected Java type signature at byte {}, got {other:?}",
                self.pos
            )),
        }
    }

    fn parse_reference_type(&mut self, depth: usize) -> Result<GenericType, String> {
        Self::check_depth(depth)?;
        match self.peek() {
            Some('L') => self.parse_class_type(depth),
            Some('T') => self.parse_type_var(),
            Some('[') => {
                self.advance();
                let elem = self.parse_java_type(depth + 1)?;
                Ok(GenericType::Array(Box::new(elem)))
            }
            other => Err(format!(
                "expected reference type signature at byte {}, got {other:?}",
                self.pos
            )),
        }
    }

    fn parse_type_var(&mut self) -> Result<GenericType, String> {
        self.expect('T')?;
        let name = self.parse_ident()?;
        self.expect(';')?;
        Ok(GenericType::TypeVar(name))
    }

    fn parse_class_type(&mut self, depth: usize) -> Result<GenericType, String> {
        Self::check_depth(depth)?;
        self.expect('L')?;

        let mut first_name = self.parse_ident()?;
        while self.peek() == Some('/') {
            self.advance();
            first_name.push('/');
            let part = self.parse_ident()?;
            first_name.push_str(&part);
        }
        let first_args = if self.peek() == Some('<') {
            self.parse_type_args(depth + 1)?
        } else {
            Vec::new()
        };
        let mut segments = vec![(first_name, first_args)];

        while self.peek() == Some('.') {
            self.advance();
            let seg_name = self.parse_ident()?;
            let seg_args = if self.peek() == Some('<') {
                self.parse_type_args(depth + 1)?
            } else {
                Vec::new()
            };
            segments.push((seg_name, seg_args));
        }

        self.expect(';')?;
        Ok(GenericType::Class { segments })
    }

    fn parse_type_args(&mut self, depth: usize) -> Result<Vec<TypeArg>, String> {
        Self::check_depth(depth)?;
        self.expect('<')?;
        let mut args = Vec::new();
        while self.peek() != Some('>') {
            if self.is_eof() {
                return Err("unterminated type argument list".to_string());
            }
            let arg = match self.peek() {
                Some('*') => {
                    self.advance();
                    TypeArg::Any
                }
                Some('+') => {
                    self.advance();
                    TypeArg::Extends(self.parse_reference_type(depth + 1)?)
                }
                Some('-') => {
                    self.advance();
                    TypeArg::Super(self.parse_reference_type(depth + 1)?)
                }
                Some(_) => TypeArg::Exact(self.parse_reference_type(depth + 1)?),
                None => return Err("unterminated type argument list".to_string()),
            };
            args.push(arg);
        }
        self.expect('>')?;
        if args.is_empty() {
            return Err("empty type argument list".to_string());
        }
        Ok(args)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use dexutils_dex::annotations::AnnotationVisibility;
    use dexutils_dex::encoded_value::{AnnotationElement, EncodedAnnotation};
    use dexutils_dex::model::DexProvenance;
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;

    use super::*;

    #[test]
    fn parse_class_signature_with_bounds_and_interfaces() {
        let sig = "<K:Ljava/lang/Object;V::Ljava/lang/Comparable<TV;>;>Ljava/util/AbstractMap<TK;TV;>;Ljava/io/Serializable;";
        let parsed = parse_class_signature(sig).unwrap();
        assert_eq!(parsed.type_params.len(), 2);
        assert_eq!(parsed.type_params[0].name, "K");
        assert!(parsed.type_params[0].class_bound.is_some());
        assert_eq!(parsed.type_params[1].name, "V");
        assert!(parsed.type_params[1].class_bound.is_none());
        assert_eq!(parsed.type_params[1].interface_bounds.len(), 1);
        assert_eq!(parsed.superclass.to_descriptor(), "Ljava/util/AbstractMap;");
        assert_eq!(
            parsed.superclass.display_java(),
            "java.util.AbstractMap<K, V>"
        );
        assert_eq!(parsed.interfaces.len(), 1);
        assert_eq!(
            parsed.interfaces[0].to_descriptor(),
            "Ljava/io/Serializable;"
        );
    }

    #[test]
    fn parse_nested_inner_class_and_wildcards() {
        let sig = "Ljava/util/Map<Ljava/lang/String;+Ljava/lang/Number;>.Entry<*-[Ljava/lang/CharSequence;>;";
        let parsed = parse_field_signature(sig).unwrap();
        assert_eq!(parsed.field_type.to_descriptor(), "Ljava/util/Map$Entry;");
        assert_eq!(
            parsed.field_type.display_java(),
            "java.util.Map<java.lang.String, ? extends java.lang.Number>.Entry<?, ? super java.lang.CharSequence[]>"
        );
    }

    #[test]
    fn parse_method_signature_with_throws() {
        let sig =
            "<T:Ljava/lang/Exception;>(ILjava/util/List<+TT;>;[D)TT;^TT;^Ljava/io/IOException;";
        let parsed = parse_method_signature(sig).unwrap();
        assert_eq!(parsed.type_params.len(), 1);
        assert_eq!(parsed.params.len(), 3);
        assert_eq!(parsed.params[0], GenericType::Primitive('I'));
        assert_eq!(parsed.params[0].display_java(), "int");
        assert_eq!(parsed.params[2].to_descriptor(), "[D");
        assert_eq!(parsed.params[2].display_java(), "double[]");
        assert_eq!(parsed.return_type, GenericType::TypeVar("T".to_string()));
        assert_eq!(parsed.return_type.to_descriptor(), "Ljava/lang/Object;");
        assert_eq!(parsed.throws.len(), 2);
        assert_eq!(parsed.throws[1].to_descriptor(), "Ljava/io/IOException;");
    }

    #[test]
    fn parse_void_method_signature() {
        let parsed = parse_method_signature("()V").unwrap();
        assert!(parsed.type_params.is_empty());
        assert!(parsed.params.is_empty());
        assert_eq!(parsed.return_type, GenericType::Void);
        assert_eq!(parsed.return_type.to_descriptor(), "V");
        assert_eq!(parsed.return_type.display_java(), "void");
    }

    #[test]
    fn reject_invalid_signatures() {
        assert!(parse_field_signature("").is_err());
        assert!(parse_field_signature("I").is_err());
        assert!(parse_field_signature("Ljava/lang/String").is_err());
        assert!(parse_field_signature("Ljava/lang/String<>;").is_err());
        assert!(parse_method_signature("(I").is_err());
        assert!(parse_method_signature("()Vextra").is_err());
        assert!(parse_class_signature("<>Ljava/lang/Object;").is_err());
    }

    #[test]
    fn extract_signature_from_annotations() {
        let module = DexModule {
            provenance: DexProvenance {
                version: DexVersion::V035,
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
                Mutf8String::from_str_lossy(SIGNATURE_ANNOTATION_DESC),
                Mutf8String::from_str_lossy("value"),
                Mutf8String::from_str_lossy("Ljava/util/List<"),
                Mutf8String::from_str_lossy("Ljava/lang/String;"),
                Mutf8String::from_str_lossy(">;"),
            ],
            types: vec![StringIdx(0)],
            protos: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            call_sites: Vec::new(),
            method_handles: Vec::new(),
            classes: Vec::new(),
            has_hiddenapi_section: false,
            warnings: Vec::new(),
        };

        let anns = vec![AnnotationItem {
            visibility: AnnotationVisibility::System,
            annotation: EncodedAnnotation {
                type_idx: TypeIdx(0),
                elements: vec![AnnotationElement {
                    name_idx: StringIdx(1),
                    value: EncodedValue::Array(vec![
                        EncodedValue::String(StringIdx(2)),
                        EncodedValue::String(StringIdx(3)),
                        EncodedValue::String(StringIdx(4)),
                    ]),
                }],
            },
        }];

        let sig = extract_signature_string(&module, &anns).unwrap();
        assert_eq!(sig, "Ljava/util/List<Ljava/lang/String;>;");
        let parsed = parse_field_signature(&sig).unwrap();
        assert_eq!(parsed.field_type.to_descriptor(), "Ljava/util/List;");
    }
}
