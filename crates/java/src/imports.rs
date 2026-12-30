//! Deterministic import collection and type reference formatting.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    ImportSet, JavaAnnotation, JavaClass, JavaExpr, JavaField, JavaMethod, JavaParam, JavaStmt,
    JavaType, JavaTypeArg, JavaUnit, LambdaBody,
};

/// Collects all referenced types in `unit.top_level`, resolves simple-name collisions
/// deterministically, and populates `unit.imports`.
///
/// Types in the default package, `java.lang` (direct package only), and `unit.package`
/// are never added to `unit.imports.imports`, though they still participate in collision
/// detection so imported types never shadow them.
pub fn build_imports(unit: &mut JavaUnit) {
    let mut name_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    let literal_dollar_descs = std::mem::take(&mut unit.imports.literal_dollar_descs);
    let default_package = unit.imports.default_package.take();
    let nested_names = std::mem::take(&mut unit.imports.nested_names);
    let nested_fqcns: BTreeSet<String> = nested_names
        .keys()
        .filter_map(|d| {
            let (fqcn, _, _, _) =
                normalize_class_desc(d, &literal_dollar_descs, default_package.as_deref())?;
            Some(fqcn)
        })
        .collect();

    // Seed declared type names so imports never shadow the unit's own declarations.
    collect_declared_class_names(
        &unit.top_level,
        unit.package.as_deref(),
        &literal_dollar_descs,
        default_package.as_deref(),
        &mut name_map,
    );
    collect_class(
        &unit.top_level,
        &literal_dollar_descs,
        default_package.as_deref(),
        &mut name_map,
    );

    let mut value_names: BTreeSet<String> = BTreeSet::new();
    collect_value_names(&unit.top_level, &mut value_names);

    let mut import_set = ImportSet {
        nested_names,
        literal_dollar_descs,
        default_package,
        ..ImportSet::default()
    };
    let current_pkg = unit.package.as_deref();

    for (simple, fqcns) in name_map {
        let shadowed_by_value = value_names.contains(&simple);
        if fqcns.len() > 1 {
            import_set.ambiguous_simple_names.insert(simple);
            continue;
        }
        if let Some(fqcn) = fqcns.into_iter().next() {
            if nested_fqcns.contains(&fqcn) {
                continue;
            }
            let (pkg, is_member_inner) =
                fqcn_package_and_member(&fqcn, &import_set.literal_dollar_descs);
            if pkg.is_none() {
                continue;
            }
            if shadowed_by_value {
                import_set.ambiguous_simple_names.insert(simple);
                continue;
            }
            if !is_member_inner
                && (pkg.as_deref() == current_pkg || pkg.as_deref() == Some("java.lang"))
            {
                continue;
            }
            if is_member_inner && pkg.as_deref() == current_pkg {
                // Member inner classes in the current package can be imported directly.
                import_set.imports.insert(fqcn);
                continue;
            }
            import_set.imports.insert(fqcn);
        }
    }

    unit.imports = import_set;
}

/// Formats a [`JavaType`] using simple names when unambiguous and in scope, or
/// fully qualified names otherwise.
pub fn format_type_ref(ty: &JavaType, current_pkg: Option<&str>, imports: &ImportSet) -> String {
    match ty {
        JavaType::Void => "void".to_string(),
        JavaType::Boolean => "boolean".to_string(),
        JavaType::Byte => "byte".to_string(),
        JavaType::Short => "short".to_string(),
        JavaType::Char => "char".to_string(),
        JavaType::Int => "int".to_string(),
        JavaType::Long => "long".to_string(),
        JavaType::Float => "float".to_string(),
        JavaType::Double => "double".to_string(),
        JavaType::TypeVar(name) => name.clone(),
        JavaType::Array(elem) => format!("{}[]", format_type_ref(elem, current_pkg, imports)),
        JavaType::Class {
            descriptor,
            type_args,
        } => {
            if let Some(nested) = imports.nested_names.get(descriptor) {
                let mut out = nested.clone();
                if !type_args.is_empty() {
                    out.push('<');
                    for (i, arg) in type_args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&format_type_arg(arg, current_pkg, imports));
                    }
                    out.push('>');
                }
                return out;
            }
            let base = match normalize_class_desc(
                descriptor,
                &imports.literal_dollar_descs,
                imports.default_package.as_deref(),
            ) {
                None => sanitize_type_segment(ty.simple_name()),
                Some((fqcn, simple, pkg, is_member_inner)) => {
                    if imports.ambiguous_simple_names.contains(&simple) {
                        fqcn
                    } else if imports.imports.contains(&fqcn)
                        || (!is_member_inner
                            && (pkg.as_deref() == current_pkg
                                || pkg.as_deref() == Some("java.lang")))
                    {
                        simple
                    } else {
                        fqcn
                    }
                }
            };
            if type_args.is_empty() {
                base
            } else {
                let mut out = base;
                out.push('<');
                for (i, arg) in type_args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&format_type_arg(arg, current_pkg, imports));
                }
                out.push('>');
                out
            }
        }
    }
}

fn format_type_arg(arg: &JavaTypeArg, current_pkg: Option<&str>, imports: &ImportSet) -> String {
    match arg {
        JavaTypeArg::Any => "?".to_string(),
        JavaTypeArg::Exact(ty) => format_type_ref(ty, current_pkg, imports),
        JavaTypeArg::Extends(ty) => {
            format!("? extends {}", format_type_ref(ty, current_pkg, imports))
        }
        JavaTypeArg::Super(ty) => {
            format!("? super {}", format_type_ref(ty, current_pkg, imports))
        }
    }
}

fn sanitize_type_segment(raw: &str) -> String {
    raw.replace('-', "_")
}

fn is_member_inner_name(name: &str) -> bool {
    if !name.contains('$') {
        return false;
    }
    name.split('$').all(|seg| {
        let mut chars = seg.chars();
        matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// Returns `(fqcn, simple_name, package_opt, is_member_inner)` for a valid class descriptor.
fn normalize_class_desc(
    descriptor: &str,
    literal_dollar_descs: &BTreeSet<String>,
    default_package: Option<&str>,
) -> Option<(String, String, Option<String>, bool)> {
    let inner = descriptor.strip_prefix('L')?.strip_suffix(';')?;
    if inner.is_empty() {
        return None;
    }
    let (pkg, raw_cls) = match inner.rfind('/') {
        Some(0) => (default_package.map(str::to_string), &inner[1..]),
        Some(slash) => (Some(inner[..slash].replace('/', ".")), &inner[slash + 1..]),
        None => (default_package.map(str::to_string), inner),
    };
    let sanitized_cls = sanitize_type_segment(raw_cls);
    let is_member_inner =
        !literal_dollar_descs.contains(descriptor) && is_member_inner_name(&sanitized_cls);
    let display_cls = if is_member_inner {
        sanitized_cls.replace('$', ".")
    } else {
        sanitized_cls
    };
    let fqcn = match &pkg {
        Some(p) => format!("{p}.{display_cls}"),
        None => display_cls.clone(),
    };
    let simple = display_cls
        .rsplit('.')
        .next()
        .unwrap_or(&display_cls)
        .to_string();
    Some((fqcn, simple, pkg, is_member_inner))
}

fn fqcn_package_and_member(
    fqcn: &str,
    literal_dollar_descs: &BTreeSet<String>,
) -> (Option<String>, bool) {
    let Some(dot) = fqcn.rfind('.') else {
        return (None, false);
    };
    let is_literal = literal_dollar_descs.iter().any(|d| {
        normalize_class_desc(d, literal_dollar_descs, None).is_some_and(|(f, _, _, _)| f == fqcn)
    });
    if is_literal {
        return (Some(fqcn[..dot].to_string()), false);
    }
    // Find whether any segment before the last starts with an uppercase ASCII letter,
    // which indicates a member inner class (e.g. `java.util.Map.Entry`).
    let mut parts = fqcn.split('.').peekable();
    let mut pkg_parts = Vec::new();
    let mut member = false;
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            break;
        }
        if !member && part.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            member = true;
        }
        if !member {
            pkg_parts.push(part);
        }
    }
    let pkg = if pkg_parts.is_empty() {
        None
    } else {
        Some(pkg_parts.join("."))
    };
    (pkg, member)
}

fn record_type_desc(
    desc: &str,
    literal_dollar_descs: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let ty = JavaType::from_descriptor(desc);
    record_type(&ty, literal_dollar_descs, def_pkg, name_map);
}

fn record_type(
    ty: &JavaType,
    literal_dollar_descs: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    match ty {
        JavaType::Class {
            descriptor,
            type_args,
        } => {
            if let Some((fqcn, simple, _, _)) =
                normalize_class_desc(descriptor, literal_dollar_descs, def_pkg)
            {
                name_map.entry(simple).or_default().insert(fqcn);
            }
            for arg in type_args {
                match arg {
                    JavaTypeArg::Any => {}
                    JavaTypeArg::Exact(inner)
                    | JavaTypeArg::Extends(inner)
                    | JavaTypeArg::Super(inner) => {
                        record_type(inner, literal_dollar_descs, def_pkg, name_map)
                    }
                }
            }
        }
        JavaType::Array(elem) => record_type(elem, literal_dollar_descs, def_pkg, name_map),
        JavaType::Void
        | JavaType::Boolean
        | JavaType::Byte
        | JavaType::Short
        | JavaType::Char
        | JavaType::Int
        | JavaType::Long
        | JavaType::Float
        | JavaType::Double
        | JavaType::TypeVar(_) => {}
    }
}

fn collect_declared_class_names(
    cls: &JavaClass,
    pkg: Option<&str>,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    if let Some((fqcn, simple, _, _)) = normalize_class_desc(&cls.descriptor, lit, def_pkg) {
        name_map.entry(simple).or_default().insert(fqcn);
    } else if !cls.name.is_empty() {
        let fqcn = match pkg {
            Some(p) => format!("{p}.{}", cls.name),
            None => cls.name.clone(),
        };
        name_map.entry(cls.name.clone()).or_default().insert(fqcn);
    }

    for inner in &cls.inner_classes {
        collect_declared_class_names(inner, pkg, lit, def_pkg, name_map);
    }
}

fn collect_value_names(cls: &JavaClass, out: &mut BTreeSet<String>) {
    for f in &cls.fields {
        out.insert(f.name.clone());
    }
    for (_, cname) in &cls.record_components {
        out.insert(cname.clone());
    }
    for (cname, _) in &cls.enum_constants {
        out.insert(cname.clone());
    }
    for m in &cls.methods {
        for p in &m.params {
            out.insert(p.name.clone());
        }
        if let Some(body) = &m.body {
            collect_stmt_local_names(body, out);
        }
    }
    for body_methods in cls.enum_constant_bodies.values() {
        for m in body_methods {
            for p in &m.params {
                out.insert(p.name.clone());
            }
            if let Some(body) = &m.body {
                collect_stmt_local_names(body, out);
            }
        }
    }
    for inner in &cls.inner_classes {
        collect_value_names(inner, out);
    }
}

fn collect_stmt_local_names(stmts: &[JavaStmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            JavaStmt::VarDecl { name, .. } => {
                out.insert(name.clone());
            }
            JavaStmt::Block { stmts: inner, .. }
            | JavaStmt::While { body: inner, .. }
            | JavaStmt::DoWhile { body: inner, .. }
            | JavaStmt::Synchronized { body: inner, .. } => {
                collect_stmt_local_names(inner, out);
            }
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_stmt_local_names(then_body, out);
                collect_stmt_local_names(else_body, out);
            }
            JavaStmt::For { init, body, .. } => {
                collect_stmt_local_names(init, out);
                collect_stmt_local_names(body, out);
            }
            JavaStmt::ForEach { name, body, .. } => {
                out.insert(name.clone());
                collect_stmt_local_names(body, out);
            }
            JavaStmt::Switch { cases, .. } => {
                for c in cases {
                    collect_stmt_local_names(&c.body, out);
                }
            }
            JavaStmt::Try {
                resources,
                body,
                catches,
                finally,
            } => {
                for r in resources {
                    out.insert(r.name.clone());
                }
                collect_stmt_local_names(body, out);
                for c in catches {
                    out.insert(c.var_name.clone());
                    collect_stmt_local_names(&c.body, out);
                }
                collect_stmt_local_names(finally, out);
            }
            _ => {}
        }
    }
}

fn collect_class(
    cls: &JavaClass,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for ann in &cls.annotations {
        collect_annotation(ann, lit, def_pkg, name_map);
    }
    if let Some(sup) = &cls.superclass {
        record_type(sup, lit, def_pkg, name_map);
    }
    for iface in &cls.interfaces {
        record_type(iface, lit, def_pkg, name_map);
    }
    for (_, args) in &cls.enum_constants {
        for arg in args {
            collect_expr(arg, lit, def_pkg, name_map);
        }
    }
    for body_methods in cls.enum_constant_bodies.values() {
        for method in body_methods {
            collect_method(method, lit, def_pkg, name_map);
        }
    }
    for (ty, _) in &cls.record_components {
        record_type(ty, lit, def_pkg, name_map);
    }
    for field in &cls.fields {
        collect_field(field, lit, def_pkg, name_map);
    }
    for method in &cls.methods {
        collect_method(method, lit, def_pkg, name_map);
    }
    for inner in &cls.inner_classes {
        collect_class(inner, lit, def_pkg, name_map);
    }
}

fn collect_annotation(
    ann: &JavaAnnotation,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    record_type_desc(&ann.type_desc, lit, def_pkg, name_map);
    for (_, expr) in &ann.elements {
        collect_expr(expr, lit, def_pkg, name_map);
    }
}

fn collect_field(
    field: &JavaField,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for ann in &field.annotations {
        collect_annotation(ann, lit, def_pkg, name_map);
    }
    record_type(&field.ty, lit, def_pkg, name_map);
    if let Some(init) = &field.init {
        collect_expr(init, lit, def_pkg, name_map);
    }
}

fn collect_param(
    param: &JavaParam,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for ann in &param.annotations {
        collect_annotation(ann, lit, def_pkg, name_map);
    }
    record_type(&param.ty, lit, def_pkg, name_map);
}

fn collect_method(
    method: &JavaMethod,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for ann in &method.annotations {
        collect_annotation(ann, lit, def_pkg, name_map);
    }
    record_type(&method.return_type, lit, def_pkg, name_map);
    for param in &method.params {
        collect_param(param, lit, def_pkg, name_map);
    }
    for exc in &method.throws {
        record_type(exc, lit, def_pkg, name_map);
    }
    if let Some(body) = &method.body {
        for stmt in body {
            collect_stmt(stmt, lit, def_pkg, name_map);
        }
    }
}

fn collect_stmt(
    stmt: &JavaStmt,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    match stmt {
        JavaStmt::Empty | JavaStmt::Comment(_) | JavaStmt::Break(_) | JavaStmt::Continue(_) => {}
        JavaStmt::Expr(expr) | JavaStmt::Throw(expr) => collect_expr(expr, lit, def_pkg, name_map),
        JavaStmt::Return(Some(expr)) => collect_expr(expr, lit, def_pkg, name_map),
        JavaStmt::Return(None) => {}
        JavaStmt::VarDecl { ty, init, .. } => {
            record_type(ty, lit, def_pkg, name_map);
            if let Some(expr) = init {
                collect_expr(expr, lit, def_pkg, name_map);
            }
        }
        JavaStmt::Block { stmts, .. } => {
            for s in stmts {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_expr(cond, lit, def_pkg, name_map);
            for s in then_body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
            for s in else_body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::While { cond, body, .. } | JavaStmt::DoWhile { body, cond, .. } => {
            collect_expr(cond, lit, def_pkg, name_map);
            for s in body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::For {
            init,
            cond,
            step,
            body,
            ..
        } => {
            for s in init {
                collect_stmt(s, lit, def_pkg, name_map);
            }
            if let Some(c) = cond {
                collect_expr(c, lit, def_pkg, name_map);
            }
            for e in step {
                collect_expr(e, lit, def_pkg, name_map);
            }
            for s in body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::ForEach {
            ty, iterable, body, ..
        } => {
            record_type(ty, lit, def_pkg, name_map);
            collect_expr(iterable, lit, def_pkg, name_map);
            for s in body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::Switch { expr, cases, .. } => {
            collect_expr(expr, lit, def_pkg, name_map);
            for case in cases {
                for label in &case.labels {
                    collect_expr(label, lit, def_pkg, name_map);
                }
                for s in &case.body {
                    collect_stmt(s, lit, def_pkg, name_map);
                }
            }
        }
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => {
            for res in resources {
                record_type(&res.ty, lit, def_pkg, name_map);
                collect_expr(&res.init, lit, def_pkg, name_map);
            }
            for s in body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
            for catch in catches {
                for exc in &catch.exc_types {
                    record_type(exc, lit, def_pkg, name_map);
                }
                for s in &catch.body {
                    collect_stmt(s, lit, def_pkg, name_map);
                }
            }
            for s in finally {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::Synchronized { lock, body } => {
            collect_expr(lock, lit, def_pkg, name_map);
            for s in body {
                collect_stmt(s, lit, def_pkg, name_map);
            }
        }
        JavaStmt::Assert { cond, message } => {
            collect_expr(cond, lit, def_pkg, name_map);
            if let Some(msg) = message {
                collect_expr(msg, lit, def_pkg, name_map);
            }
        }
    }
}

fn collect_expr(
    expr: &JavaExpr,
    lit: &BTreeSet<String>,
    def_pkg: Option<&str>,
    name_map: &mut BTreeMap<String, BTreeSet<String>>,
) {
    match expr {
        JavaExpr::Lit(crate::ast::Literal::Class(ty)) => record_type(ty, lit, def_pkg, name_map),
        JavaExpr::Lit(_)
        | JavaExpr::Local(_)
        | JavaExpr::This
        | JavaExpr::Super
        | JavaExpr::RawComment(_) => {}
        JavaExpr::Field {
            receiver, owner, ..
        } => {
            if let Some(r) = receiver {
                collect_expr(r, lit, def_pkg, name_map);
            } else {
                record_type(owner, lit, def_pkg, name_map);
            }
        }
        JavaExpr::ArrayAccess { array, index } => {
            collect_expr(array, lit, def_pkg, name_map);
            collect_expr(index, lit, def_pkg, name_map);
        }
        JavaExpr::ArrayLength(arr) => collect_expr(arr, lit, def_pkg, name_map),
        JavaExpr::New { ty, args } => {
            record_type(ty, lit, def_pkg, name_map);
            for arg in args {
                collect_expr(arg, lit, def_pkg, name_map);
            }
        }
        JavaExpr::NewArray { elem_type, size } => {
            record_type(elem_type, lit, def_pkg, name_map);
            collect_expr(size, lit, def_pkg, name_map);
        }
        JavaExpr::ArrayInit {
            elem_type,
            elements,
        } => {
            record_type(elem_type, lit, def_pkg, name_map);
            for elem in elements {
                collect_expr(elem, lit, def_pkg, name_map);
            }
        }
        JavaExpr::Invoke {
            receiver,
            owner,
            args,
            ..
        } => {
            if let Some(r) = receiver {
                collect_expr(r, lit, def_pkg, name_map);
            } else if let Some(o) = owner {
                record_type(o, lit, def_pkg, name_map);
            }
            for arg in args {
                collect_expr(arg, lit, def_pkg, name_map);
            }
        }
        JavaExpr::Cast { ty, expr } | JavaExpr::InstanceOf { expr, ty } => {
            record_type(ty, lit, def_pkg, name_map);
            collect_expr(expr, lit, def_pkg, name_map);
        }
        JavaExpr::Unary { expr, .. } => collect_expr(expr, lit, def_pkg, name_map),
        JavaExpr::Binary { lhs, rhs, .. } => {
            collect_expr(lhs, lit, def_pkg, name_map);
            collect_expr(rhs, lit, def_pkg, name_map);
        }
        JavaExpr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_expr(cond, lit, def_pkg, name_map);
            collect_expr(then_expr, lit, def_pkg, name_map);
            collect_expr(else_expr, lit, def_pkg, name_map);
        }
        JavaExpr::Assign { target, value, .. } => {
            collect_expr(target, lit, def_pkg, name_map);
            collect_expr(value, lit, def_pkg, name_map);
        }
        JavaExpr::Lambda { body, .. } => match body {
            LambdaBody::Expr(expr) => collect_expr(expr, lit, def_pkg, name_map),
            LambdaBody::Block(stmts) => {
                for s in stmts {
                    collect_stmt(s, lit, def_pkg, name_map);
                }
            }
        },
        JavaExpr::MethodRef {
            owner, receiver, ..
        } => {
            if let Some(r) = receiver {
                collect_expr(r, lit, def_pkg, name_map);
            } else if let Some(o) = owner {
                record_type(o, lit, def_pkg, name_map);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::ast::{JavaModifiers, Literal, MethodKind, TypeKind};
    use dexutils_ir::diagnostics::DiagnosticSink;

    fn empty_unit(pkg: Option<&str>, name: &str, descriptor: &str) -> JavaUnit {
        JavaUnit {
            package: pkg.map(str::to_string),
            imports: ImportSet::default(),
            top_level: JavaClass {
                kind: TypeKind::Class,
                modifiers: JavaModifiers::default(),
                annotations: Vec::new(),
                name: name.to_string(),
                descriptor: descriptor.to_string(),
                type_params: Vec::new(),
                superclass: None,
                interfaces: Vec::new(),
                enum_constants: Vec::new(),
                enum_constant_bodies: BTreeMap::new(),
                record_components: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                inner_classes: Vec::new(),
                comments: Vec::new(),
            },
            diagnostics: DiagnosticSink::new(),
        }
    }

    #[test]
    fn skips_primitives_java_lang_and_same_package() {
        let mut unit = empty_unit(Some("com.example"), "App", "Lcom/example/App;");
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::Int,
            name: "count".to_string(),
            init: None,
        });
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Ljava/lang/String;"),
            name: "label".to_string(),
            init: None,
        });
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Lcom/example/Helper;"),
            name: "helper".to_string(),
            init: None,
        });
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::Class {
                descriptor: "Ljava/util/List;".to_string(),
                type_args: vec![JavaTypeArg::Exact(JavaType::from_descriptor(
                    "Ljava/lang/reflect/Method;",
                ))],
            },
            name: "methods".to_string(),
            init: None,
        });

        build_imports(&mut unit);
        let expected: BTreeSet<String> = [
            "java.lang.reflect.Method".to_string(),
            "java.util.List".to_string(),
        ]
        .into_iter()
        .collect();
        assert_eq!(unit.imports.imports, expected);
        assert!(unit.imports.ambiguous_simple_names.is_empty());

        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Ljava/util/List;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "List"
        );
        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Ljava/lang/String;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "String"
        );
        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Lcom/example/Helper;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "Helper"
        );
    }

    #[test]
    fn detects_simple_name_collisions_and_keeps_fqcn() {
        let mut unit = empty_unit(Some("com.example"), "App", "Lcom/example/App;");
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Ljava/util/Date;"),
            name: "utilDate".to_string(),
            init: None,
        });
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Ljava/sql/Date;"),
            name: "sqlDate".to_string(),
            init: None,
        });
        // Collision with java.lang.String
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Ljava/lang/String;"),
            name: "s1".to_string(),
            init: None,
        });
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Lcom/other/String;"),
            name: "s2".to_string(),
            init: None,
        });

        build_imports(&mut unit);
        assert!(unit.imports.imports.is_empty());
        assert!(unit.imports.ambiguous_simple_names.contains("Date"));
        assert!(unit.imports.ambiguous_simple_names.contains("String"));

        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Ljava/util/Date;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "java.util.Date"
        );
        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Ljava/sql/Date;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "java.sql.Date"
        );
        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Ljava/lang/String;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "java.lang.String"
        );
    }

    #[test]
    fn collects_types_inside_methods_annotations_and_exprs() {
        let mut unit = empty_unit(Some("com.example"), "Demo", "Lcom/example/Demo;");
        unit.top_level.annotations.push(JavaAnnotation {
            type_desc: "Ljava/lang/annotation/Documented;".to_string(),
            elements: Vec::new(),
        });
        unit.top_level.methods.push(JavaMethod {
            kind: MethodKind::Regular,
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            type_params: Vec::new(),
            return_type: JavaType::Void,
            name: "run".to_string(),
            params: Vec::new(),
            throws: vec![JavaType::from_descriptor("Ljava/io/IOException;")],
            body: Some(vec![JavaStmt::Expr(JavaExpr::Lit(Literal::Class(
                JavaType::from_descriptor("Ljava/util/UUID;"),
            )))]),
            comments: Vec::new(),
            is_override: false,
        });

        build_imports(&mut unit);
        assert!(unit.imports.imports.contains("java.io.IOException"));
        assert!(unit.imports.imports.contains("java.util.UUID"));
        assert!(
            unit.imports
                .imports
                .contains("java.lang.annotation.Documented")
        );
    }

    #[test]
    fn does_not_import_type_shadowing_top_level_class() {
        let mut unit = empty_unit(Some("com.example"), "List", "Lcom/example/List;");
        unit.top_level.fields.push(JavaField {
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            ty: JavaType::from_descriptor("Ljava/util/List;"),
            name: "items".to_string(),
            init: None,
        });

        build_imports(&mut unit);
        assert!(unit.imports.imports.is_empty());
        assert!(unit.imports.ambiguous_simple_names.contains("List"));
        assert_eq!(
            format_type_ref(
                &JavaType::from_descriptor("Ljava/util/List;"),
                unit.package.as_deref(),
                &unit.imports
            ),
            "java.util.List"
        );
    }
}
