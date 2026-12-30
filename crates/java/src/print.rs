//! Read-only pretty-printer transforming a [`JavaUnit`] into formatted Java source.

use std::fmt::Write as _;

use dexutils_dex::mutf8::Mutf8String;

use crate::ast::{
    BinaryOp, CatchClause, ImportSet, JavaAnnotation, JavaClass, JavaExpr, JavaField, JavaMethod,
    JavaModifiers, JavaParam, JavaStmt, JavaType, JavaUnit, LambdaBody, Literal, MethodKind,
    SwitchCase, TryResource, TypeKind, UnaryOp,
};
use crate::imports::format_type_ref;
use crate::java_float::{format_java_double, format_java_float};

const INDENT: &str = "    ";
const PREC_ASSIGN: u8 = 1;
const PREC_TERNARY: u8 = 2;
const PREC_INSTANCEOF: u8 = 9;
const PREC_UNARY_OR_CAST: u8 = 13;
const PREC_POSTFIX: u8 = 14;
const PREC_PRIMARY: u8 = 15;

/// Renders a complete [`JavaUnit`] into deterministic, properly indented Java source.
///
/// This printer is strictly read-only and never mutates `unit` or performs post-pass
/// string splicing.
pub fn print_unit(unit: &JavaUnit) -> String {
    let mut p = Printer {
        out: String::with_capacity(1024),
        indent: 0,
        current_pkg: unit.package.as_deref(),
        imports: &unit.imports,
    };

    if let Some(pkg) = &unit.package {
        let _ = writeln!(p.out, "package {pkg};");
        p.out.push('\n');
    }

    if !unit.imports.imports.is_empty() {
        let mut prev_group: Option<&str> = None;
        for fqcn in &unit.imports.imports {
            let group = fqcn.split('.').next().unwrap_or(fqcn.as_str());
            if let Some(prev) = prev_group
                && prev != group
            {
                p.out.push('\n');
            }
            let _ = writeln!(p.out, "import {fqcn};");
            prev_group = Some(group);
        }
        p.out.push('\n');
    }

    if !unit.diagnostics.is_empty() {
        for diag in unit.diagnostics.items() {
            p.write_comment_lines(&diag.to_string());
        }
    }

    p.print_class(&unit.top_level);
    p.out
}

struct Printer<'a> {
    out: String,
    indent: usize,
    current_pkg: Option<&'a str>,
    imports: &'a ImportSet,
}

impl<'a> Printer<'a> {
    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str(INDENT);
        }
    }

    fn write_comment_lines(&mut self, comment: &str) {
        for line in comment.lines() {
            self.write_indent();
            if line.is_empty() {
                self.out.push_str("//\n");
            } else {
                self.out.push_str("// ");
                self.out.push_str(line);
                self.out.push('\n');
            }
        }
    }

    fn fmt_type(&self, ty: &JavaType) -> String {
        format_type_ref(ty, self.current_pkg, self.imports)
    }

    fn fmt_type_desc(&self, desc: &str) -> String {
        let ty = JavaType::from_descriptor(desc);
        self.fmt_type(&ty)
    }

    fn print_modifiers(&mut self, mods: &JavaModifiers) {
        if let Some(vis) = mods.visibility {
            self.out.push_str(vis);
            self.out.push(' ');
        }
        if mods.is_static {
            self.out.push_str("static ");
        }
        if mods.is_final {
            self.out.push_str("final ");
        }
        if mods.is_abstract {
            self.out.push_str("abstract ");
        }
        if mods.is_default {
            self.out.push_str("default ");
        }
        if mods.is_synchronized {
            self.out.push_str("synchronized ");
        }
        if mods.is_native {
            self.out.push_str("native ");
        }
        if mods.is_strictfp {
            self.out.push_str("strictfp ");
        }
        if mods.is_volatile {
            self.out.push_str("volatile ");
        }
        if mods.is_transient {
            self.out.push_str("transient ");
        }
    }

    fn fmt_annotation(&self, ann: &JavaAnnotation) -> String {
        let mut s = String::new();
        s.push('@');
        s.push_str(&self.fmt_type_desc(&ann.type_desc));
        if !ann.elements.is_empty() {
            s.push('(');
            if ann.elements.len() == 1 && ann.elements[0].0 == "value" {
                self.fmt_expr_into(&ann.elements[0].1, 0, true, &mut s);
            } else {
                for (i, (k, v)) in ann.elements.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(k);
                    s.push_str(" = ");
                    self.fmt_expr_into(v, 0, true, &mut s);
                }
            }
            s.push(')');
        }
        s
    }

    fn print_annotations(&mut self, anns: &[JavaAnnotation]) {
        for ann in anns {
            self.write_indent();
            let rendered = self.fmt_annotation(ann);
            self.out.push_str(&rendered);
            self.out.push('\n');
        }
    }

    fn print_class(&mut self, cls: &JavaClass) {
        for comment in &cls.comments {
            self.write_comment_lines(comment);
        }
        self.print_annotations(&cls.annotations);

        self.write_indent();
        self.print_modifiers(&cls.modifiers);

        let kw = match cls.kind {
            TypeKind::Class => "class",
            TypeKind::Interface => "interface",
            TypeKind::Enum => "enum",
            TypeKind::Annotation => "@interface",
            TypeKind::Record => "record",
        };
        self.out.push_str(kw);
        self.out.push(' ');
        self.out.push_str(&cls.name);

        if !cls.type_params.is_empty() {
            self.out.push('<');
            for (i, tp) in cls.type_params.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.out.push_str(tp);
            }
            self.out.push('>');
        }

        if cls.kind == TypeKind::Record {
            self.out.push('(');
            for (i, (ty, name)) in cls.record_components.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                let ty_s = self.fmt_type(ty);
                self.out.push_str(&ty_s);
                self.out.push(' ');
                self.out.push_str(name);
            }
            self.out.push(')');
        }

        if cls.kind == TypeKind::Class
            && let Some(sup) = &cls.superclass
            && !is_java_lang_object(sup)
        {
            let sup_s = self.fmt_type(sup);
            self.out.push_str(" extends ");
            self.out.push_str(&sup_s);
        }

        if !cls.interfaces.is_empty() && cls.kind != TypeKind::Annotation {
            let clause = if cls.kind == TypeKind::Interface {
                " extends "
            } else {
                " implements "
            };
            self.out.push_str(clause);
            for (i, iface) in cls.interfaces.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                let iface_s = self.fmt_type(iface);
                self.out.push_str(&iface_s);
            }
        }

        self.out.push_str(" {\n");
        self.indent += 1;

        let has_members =
            !cls.fields.is_empty() || !cls.methods.is_empty() || !cls.inner_classes.is_empty();
        let mut need_blank = false;

        if cls.kind == TypeKind::Enum && !cls.enum_constants.is_empty() {
            for (i, (const_name, args)) in cls.enum_constants.iter().enumerate() {
                self.write_indent();
                self.out.push_str(const_name);
                if !args.is_empty() {
                    self.out.push('(');
                    let mut buf = String::new();
                    for (j, arg) in args.iter().enumerate() {
                        if j > 0 {
                            buf.push_str(", ");
                        }
                        self.fmt_expr_into(arg, 0, false, &mut buf);
                    }
                    self.out.push_str(&buf);
                    self.out.push(')');
                }
                if let Some(body_methods) = cls.enum_constant_bodies.get(const_name)
                    && !body_methods.is_empty()
                {
                    self.out.push_str(" {\n");
                    self.indent += 1;
                    for (m_idx, m) in body_methods.iter().enumerate() {
                        if m_idx > 0 {
                            self.out.push('\n');
                        }
                        self.print_method(m, const_name);
                    }
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push('}');
                }
                if i + 1 < cls.enum_constants.len() {
                    self.out.push_str(",\n");
                } else if has_members {
                    self.out.push_str(";\n");
                } else {
                    self.out.push('\n');
                }
            }
            need_blank = true;
        }

        if !cls.fields.is_empty() {
            if need_blank {
                self.out.push('\n');
            }
            for field in &cls.fields {
                self.print_field(field);
            }
            need_blank = true;
        }

        for method in &cls.methods {
            if need_blank {
                self.out.push('\n');
            }
            self.print_method(method, &cls.name);
            need_blank = true;
        }

        for inner in &cls.inner_classes {
            if need_blank {
                self.out.push('\n');
            }
            self.print_class(inner);
            need_blank = true;
        }

        self.indent -= 1;
        self.write_indent();
        self.out.push_str("}\n");
    }

    fn print_field(&mut self, field: &JavaField) {
        self.print_annotations(&field.annotations);
        self.write_indent();
        self.print_modifiers(&field.modifiers);
        let ty_s = self.fmt_type(&field.ty);
        self.out.push_str(&ty_s);
        self.out.push(' ');
        self.out.push_str(&field.name);
        if let Some(init) = &field.init {
            self.out.push_str(" = ");
            let mut buf = String::new();
            self.fmt_expr_into(init, 0, true, &mut buf);
            self.out.push_str(&buf);
        }
        self.out.push_str(";\n");
    }

    fn print_method(&mut self, method: &JavaMethod, enclosing_name: &str) {
        for comment in &method.comments {
            self.write_comment_lines(comment);
        }

        if method.kind == MethodKind::StaticInit {
            self.write_indent();
            self.out.push_str("static {\n");
            self.indent += 1;
            if let Some(body) = &method.body {
                self.print_stmts(body);
            }
            self.indent -= 1;
            self.write_indent();
            self.out.push_str("}\n");
            return;
        }

        if method.is_override && !has_override_annotation(&method.annotations) {
            self.write_indent();
            self.out.push_str("@Override\n");
        }
        self.print_annotations(&method.annotations);

        self.write_indent();
        self.print_modifiers(&method.modifiers);

        if !method.type_params.is_empty() {
            self.out.push('<');
            for (i, tp) in method.type_params.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.out.push_str(tp);
            }
            self.out.push_str("> ");
        }

        match method.kind {
            MethodKind::Constructor => {
                self.out.push_str(enclosing_name);
            }
            MethodKind::Regular => {
                let ret_s = self.fmt_type(&method.return_type);
                self.out.push_str(&ret_s);
                self.out.push(' ');
                self.out.push_str(&method.name);
            }
            MethodKind::StaticInit => {}
        }

        self.out.push('(');
        for (i, param) in method.params.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.print_param(param);
        }
        self.out.push(')');

        if !method.throws.is_empty() {
            self.out.push_str(" throws ");
            for (i, exc) in method.throws.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                let exc_s = self.fmt_type(exc);
                self.out.push_str(&exc_s);
            }
        }

        match &method.body {
            Some(body) => {
                self.out.push_str(" {\n");
                self.indent += 1;
                self.print_stmts(body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            None => {
                self.out.push_str(";\n");
            }
        }
    }

    fn print_param(&mut self, param: &JavaParam) {
        for ann in &param.annotations {
            let rendered = self.fmt_annotation(ann);
            self.out.push_str(&rendered);
            self.out.push(' ');
        }
        if param.is_final {
            self.out.push_str("final ");
        }
        if param.is_varargs
            && let JavaType::Array(elem) = &param.ty
        {
            let elem_s = self.fmt_type(elem);
            self.out.push_str(&elem_s);
            self.out.push_str("...");
        } else {
            let ty_s = self.fmt_type(&param.ty);
            self.out.push_str(&ty_s);
        }
        self.out.push(' ');
        self.out.push_str(&param.name);
    }

    fn print_stmts(&mut self, stmts: &[JavaStmt]) {
        for stmt in stmts {
            self.print_stmt(stmt);
        }
    }

    fn print_stmt(&mut self, stmt: &JavaStmt) {
        match stmt {
            JavaStmt::Empty => {
                self.write_indent();
                self.out.push_str(";\n");
            }
            JavaStmt::Comment(text) => {
                self.write_comment_lines(text);
            }
            JavaStmt::Expr(expr) => {
                self.write_indent();
                let mut buf = String::new();
                self.fmt_expr_into(expr, 0, false, &mut buf);
                self.out.push_str(&buf);
                self.out.push_str(";\n");
            }
            JavaStmt::VarDecl {
                ty,
                name,
                is_final,
                init,
            } => {
                self.write_indent();
                self.print_var_decl_inline(ty, name, *is_final, init.as_ref());
                self.out.push_str(";\n");
            }
            JavaStmt::Block { label, stmts } => {
                self.write_indent();
                self.print_label(label.as_deref());
                self.out.push_str("{\n");
                self.indent += 1;
                self.print_stmts(stmts);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            JavaStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                self.write_indent();
                self.print_if_chain(cond, then_body, else_body);
            }
            JavaStmt::While { label, cond, body } => {
                self.write_indent();
                self.print_label(label.as_deref());
                let mut cond_s = String::new();
                self.fmt_expr_into(cond, 0, false, &mut cond_s);
                let _ = writeln!(self.out, "while ({cond_s}) {{");
                self.indent += 1;
                self.print_stmts(body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            JavaStmt::DoWhile { label, body, cond } => {
                self.write_indent();
                self.print_label(label.as_deref());
                self.out.push_str("do {\n");
                self.indent += 1;
                self.print_stmts(body);
                self.indent -= 1;
                self.write_indent();
                let mut cond_s = String::new();
                self.fmt_expr_into(cond, 0, false, &mut cond_s);
                let _ = writeln!(self.out, "}} while ({cond_s});");
            }
            JavaStmt::For {
                label,
                init,
                cond,
                step,
                body,
            } => {
                self.write_indent();
                self.print_label(label.as_deref());
                self.out.push_str("for (");
                self.print_for_inits(init);
                self.out.push(';');
                if let Some(c) = cond {
                    self.out.push(' ');
                    let mut cond_s = String::new();
                    self.fmt_expr_into(c, 0, false, &mut cond_s);
                    self.out.push_str(&cond_s);
                }
                self.out.push(';');
                if !step.is_empty() {
                    self.out.push(' ');
                    let mut step_s = String::new();
                    for (i, expr) in step.iter().enumerate() {
                        if i > 0 {
                            step_s.push_str(", ");
                        }
                        self.fmt_expr_into(expr, 0, false, &mut step_s);
                    }
                    self.out.push_str(&step_s);
                }
                self.out.push_str(") {\n");
                self.indent += 1;
                self.print_stmts(body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            JavaStmt::ForEach {
                label,
                ty,
                name,
                iterable,
                body,
            } => {
                self.write_indent();
                self.print_label(label.as_deref());
                let ty_s = self.fmt_type(ty);
                let mut iter_s = String::new();
                self.fmt_expr_into(iterable, 0, false, &mut iter_s);
                let _ = writeln!(self.out, "for ({ty_s} {name} : {iter_s}) {{");
                self.indent += 1;
                self.print_stmts(body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            JavaStmt::Switch { label, expr, cases } => {
                self.write_indent();
                self.print_label(label.as_deref());
                let mut expr_s = String::new();
                self.fmt_expr_into(expr, 0, false, &mut expr_s);
                let _ = writeln!(self.out, "switch ({expr_s}) {{");
                self.indent += 1;
                for case in cases {
                    self.print_switch_case(case);
                }
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            JavaStmt::Try {
                resources,
                body,
                catches,
                finally,
            } => {
                self.print_try(resources, body, catches, finally);
            }
            JavaStmt::Synchronized { lock, body } => {
                self.write_indent();
                let mut lock_s = String::new();
                self.fmt_expr_into(lock, 0, false, &mut lock_s);
                let _ = writeln!(self.out, "synchronized ({lock_s}) {{");
                self.indent += 1;
                self.print_stmts(body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            JavaStmt::Return(expr) => {
                self.write_indent();
                match expr {
                    Some(e) => {
                        let mut buf = String::new();
                        self.fmt_expr_into(e, 0, false, &mut buf);
                        let _ = writeln!(self.out, "return {buf};");
                    }
                    None => self.out.push_str("return;\n"),
                }
            }
            JavaStmt::Throw(expr) => {
                self.write_indent();
                let mut buf = String::new();
                self.fmt_expr_into(expr, 0, false, &mut buf);
                let _ = writeln!(self.out, "throw {buf};");
            }
            JavaStmt::Break(label) => {
                self.write_indent();
                match label {
                    Some(lbl) => {
                        let _ = writeln!(self.out, "break {lbl};");
                    }
                    None => self.out.push_str("break;\n"),
                }
            }
            JavaStmt::Continue(label) => {
                self.write_indent();
                match label {
                    Some(lbl) => {
                        let _ = writeln!(self.out, "continue {lbl};");
                    }
                    None => self.out.push_str("continue;\n"),
                }
            }
            JavaStmt::Assert { cond, message } => {
                self.write_indent();
                let mut cond_s = String::new();
                self.fmt_expr_into(cond, 0, false, &mut cond_s);
                match message {
                    Some(msg) => {
                        let mut msg_s = String::new();
                        self.fmt_expr_into(msg, 0, false, &mut msg_s);
                        let _ = writeln!(self.out, "assert {cond_s} : {msg_s};");
                    }
                    None => {
                        let _ = writeln!(self.out, "assert {cond_s};");
                    }
                }
            }
        }
    }

    fn print_label(&mut self, label: Option<&str>) {
        if let Some(lbl) = label {
            self.out.push_str(lbl);
            self.out.push_str(": ");
        }
    }

    fn print_var_decl_inline(
        &mut self,
        ty: &JavaType,
        name: &str,
        is_final: bool,
        init: Option<&JavaExpr>,
    ) {
        if is_final {
            self.out.push_str("final ");
        }
        let ty_s = self.fmt_type(ty);
        self.out.push_str(&ty_s);
        self.out.push(' ');
        self.out.push_str(name);
        if let Some(expr) = init {
            self.out.push_str(" = ");
            let mut buf = String::new();
            self.fmt_expr_into(expr, 0, true, &mut buf);
            self.out.push_str(&buf);
        }
    }

    fn print_for_inits(&mut self, init: &[JavaStmt]) {
        let mut first = true;
        for stmt in init {
            if !first {
                self.out.push_str(", ");
            }
            match stmt {
                JavaStmt::VarDecl {
                    ty,
                    name,
                    is_final,
                    init,
                } => {
                    self.print_var_decl_inline(ty, name, *is_final, init.as_ref());
                    first = false;
                }
                JavaStmt::Expr(expr) => {
                    let mut buf = String::new();
                    self.fmt_expr_into(expr, 0, false, &mut buf);
                    self.out.push_str(&buf);
                    first = false;
                }
                _ => {}
            }
        }
    }

    fn print_if_chain(&mut self, cond: &JavaExpr, then_body: &[JavaStmt], else_body: &[JavaStmt]) {
        let mut cond_s = String::new();
        self.fmt_expr_into(cond, 0, false, &mut cond_s);
        let _ = writeln!(self.out, "if ({cond_s}) {{");
        self.indent += 1;
        self.print_stmts(then_body);
        self.indent -= 1;
        self.write_indent();
        if else_body.is_empty() {
            self.out.push_str("}\n");
        } else if else_body.len() == 1
            && let JavaStmt::If {
                cond: next_cond,
                then_body: next_then,
                else_body: next_else,
            } = &else_body[0]
        {
            self.out.push_str("} else ");
            self.print_if_chain(next_cond, next_then, next_else);
        } else {
            self.out.push_str("} else {\n");
            self.indent += 1;
            self.print_stmts(else_body);
            self.indent -= 1;
            self.write_indent();
            self.out.push_str("}\n");
        }
    }

    fn print_switch_case(&mut self, case: &SwitchCase) {
        for label in &case.labels {
            self.write_indent();
            let mut buf = String::new();
            self.fmt_expr_into(label, 0, false, &mut buf);
            let _ = writeln!(self.out, "case {buf}:");
        }
        if case.is_default {
            self.write_indent();
            self.out.push_str("default:\n");
        }
        self.indent += 1;
        self.print_stmts(&case.body);
        self.indent -= 1;
    }

    fn print_try(
        &mut self,
        resources: &[TryResource],
        body: &[JavaStmt],
        catches: &[CatchClause],
        finally: &[JavaStmt],
    ) {
        self.write_indent();
        self.out.push_str("try");
        if !resources.is_empty() {
            self.out.push_str(" (");
            for (i, res) in resources.iter().enumerate() {
                if i > 0 {
                    self.out.push_str("; ");
                }
                let ty_s = self.fmt_type(&res.ty);
                let mut init_s = String::new();
                self.fmt_expr_into(&res.init, 0, false, &mut init_s);
                let _ = write!(self.out, "{ty_s} {} = {init_s}", res.name);
            }
            self.out.push(')');
        }
        self.out.push_str(" {\n");
        self.indent += 1;
        self.print_stmts(body);
        self.indent -= 1;
        self.write_indent();
        self.out.push('}');

        for catch in catches {
            self.out.push_str(" catch (");
            for (i, exc) in catch.exc_types.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(" | ");
                }
                let exc_s = self.fmt_type(exc);
                self.out.push_str(&exc_s);
            }
            let _ = writeln!(self.out, " {}) {{", catch.var_name);
            self.indent += 1;
            self.print_stmts(&catch.body);
            self.indent -= 1;
            self.write_indent();
            self.out.push('}');
        }

        if !finally.is_empty() {
            self.out.push_str(" finally {\n");
            self.indent += 1;
            self.print_stmts(finally);
            self.indent -= 1;
            self.write_indent();
            self.out.push('}');
        }

        self.out.push('\n');
    }

    fn fmt_expr_into(
        &self,
        expr: &JavaExpr,
        parent_prec: u8,
        allow_bare_init: bool,
        s: &mut String,
    ) {
        let my_prec = expr_precedence(expr);
        let need_parens = my_prec < parent_prec;
        if need_parens {
            s.push('(');
        }

        match expr {
            JavaExpr::Lit(lit) => self.fmt_literal_into(lit, s),
            JavaExpr::Local(name) => s.push_str(name),
            JavaExpr::This => s.push_str("this"),
            JavaExpr::Super => s.push_str("super"),
            JavaExpr::Field {
                receiver,
                owner,
                name,
            } => {
                match receiver {
                    Some(r) => self.fmt_expr_into(r, PREC_POSTFIX, false, s),
                    None => s.push_str(&self.fmt_type(owner)),
                }
                s.push('.');
                s.push_str(name);
            }
            JavaExpr::ArrayAccess { array, index } => {
                self.fmt_expr_into(array, PREC_POSTFIX, false, s);
                s.push('[');
                self.fmt_expr_into(index, 0, false, s);
                s.push(']');
            }
            JavaExpr::ArrayLength(arr) => {
                self.fmt_expr_into(arr, PREC_POSTFIX, false, s);
                s.push_str(".length");
            }
            JavaExpr::New { ty, args } => {
                s.push_str("new ");
                s.push_str(&self.fmt_type(ty));
                s.push('(');
                self.fmt_args_into(args, s);
                s.push(')');
            }
            JavaExpr::NewArray { elem_type, size } => {
                s.push_str("new ");
                let (base, extra_dims) = peel_array_dims(elem_type);
                s.push_str(&self.fmt_type(base));
                s.push('[');
                self.fmt_expr_into(size, 0, false, s);
                s.push(']');
                for _ in 0..extra_dims {
                    s.push_str("[]");
                }
            }
            JavaExpr::ArrayInit {
                elem_type,
                elements,
            } => {
                if !allow_bare_init {
                    s.push_str("new ");
                    s.push_str(&self.fmt_type(elem_type));
                    s.push_str("[] ");
                }
                s.push('{');
                for (i, elem) in elements.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    self.fmt_expr_into(elem, 0, allow_bare_init, s);
                }
                s.push('}');
            }
            JavaExpr::Invoke {
                receiver,
                owner,
                name,
                args,
                is_super,
            } => {
                if *is_super {
                    if receiver.is_none()
                        && let Some(o) = owner
                    {
                        s.push_str(&self.fmt_type(o));
                        s.push('.');
                    }
                    s.push_str("super.");
                } else if let Some(r) = receiver {
                    self.fmt_expr_into(r, PREC_POSTFIX, false, s);
                    s.push('.');
                } else if let Some(o) = owner {
                    s.push_str(&self.fmt_type(o));
                    s.push('.');
                }
                s.push_str(name);
                s.push('(');
                self.fmt_args_into(args, s);
                s.push(')');
            }
            JavaExpr::Cast { ty, expr } => {
                s.push('(');
                s.push_str(&self.fmt_type(ty));
                s.push_str(") ");
                let wrap_unary_minus = ty.is_reference() && starts_with_unary_sign(expr);
                if wrap_unary_minus {
                    s.push('(');
                    self.fmt_expr_into(expr, 0, false, s);
                    s.push(')');
                } else {
                    self.fmt_expr_into(expr, PREC_UNARY_OR_CAST, false, s);
                }
            }
            JavaExpr::InstanceOf { expr, ty } => {
                // `instanceof` is non-associative and shares precedence with relational ops.
                let wrap_lhs = expr_precedence(expr) <= PREC_INSTANCEOF;
                if wrap_lhs {
                    s.push('(');
                    self.fmt_expr_into(expr, 0, false, s);
                    s.push(')');
                } else {
                    self.fmt_expr_into(expr, PREC_INSTANCEOF, false, s);
                }
                s.push_str(" instanceof ");
                s.push_str(&self.fmt_type(ty));
            }
            JavaExpr::Unary { op, expr } => match op {
                UnaryOp::Neg => {
                    s.push('-');
                    if needs_parens_after_minus(expr) {
                        s.push('(');
                        self.fmt_expr_into(expr, 0, false, s);
                        s.push(')');
                    } else {
                        self.fmt_expr_into(expr, PREC_UNARY_OR_CAST, false, s);
                    }
                }
                UnaryOp::BitNot => {
                    s.push('~');
                    self.fmt_expr_into(expr, PREC_UNARY_OR_CAST, false, s);
                }
                UnaryOp::LogNot => {
                    s.push('!');
                    self.fmt_expr_into(expr, PREC_UNARY_OR_CAST, false, s);
                }
                UnaryOp::PreInc => {
                    s.push_str("++");
                    self.fmt_expr_into(expr, PREC_UNARY_OR_CAST, false, s);
                }
                UnaryOp::PreDec => {
                    s.push_str("--");
                    self.fmt_expr_into(expr, PREC_UNARY_OR_CAST, false, s);
                }
                UnaryOp::PostInc => {
                    self.fmt_expr_into(expr, PREC_POSTFIX, false, s);
                    s.push_str("++");
                }
                UnaryOp::PostDec => {
                    self.fmt_expr_into(expr, PREC_POSTFIX, false, s);
                    s.push_str("--");
                }
            },
            JavaExpr::Binary { op, lhs, rhs } => {
                let op_prec = op.precedence();
                self.fmt_expr_into(lhs, op_prec, false, s);
                s.push(' ');
                s.push_str(op.as_str());
                s.push(' ');
                let rhs_prec = expr_precedence(rhs);
                let rhs_same_assoc = matches!(
                    rhs.as_ref(),
                    JavaExpr::Binary { op: rhs_op, .. }
                        if *rhs_op == *op && is_associative_op(*op)
                );
                if rhs_prec < op_prec || (rhs_prec == op_prec && !rhs_same_assoc) {
                    s.push('(');
                    self.fmt_expr_into(rhs, 0, false, s);
                    s.push(')');
                } else {
                    self.fmt_expr_into(rhs, op_prec, false, s);
                }
            }
            JavaExpr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                // Parenthesize nested ternary in condition/then for clarity and precedence safety.
                let cond_prec = expr_precedence(cond);
                if cond_prec <= PREC_TERNARY {
                    s.push('(');
                    self.fmt_expr_into(cond, 0, false, s);
                    s.push(')');
                } else {
                    self.fmt_expr_into(cond, PREC_TERNARY, false, s);
                }
                s.push_str(" ? ");
                let then_prec = expr_precedence(then_expr);
                if then_prec <= PREC_TERNARY {
                    s.push('(');
                    self.fmt_expr_into(then_expr, 0, false, s);
                    s.push(')');
                } else {
                    self.fmt_expr_into(then_expr, PREC_TERNARY, false, s);
                }
                s.push_str(" : ");
                self.fmt_expr_into(else_expr, PREC_TERNARY, false, s);
            }
            JavaExpr::Assign { target, op, value } => {
                self.fmt_expr_into(target, PREC_POSTFIX, false, s);
                s.push(' ');
                if let Some(bin) = op {
                    s.push_str(bin.as_str());
                }
                s.push_str("= ");
                self.fmt_expr_into(value, PREC_ASSIGN, false, s);
            }
            JavaExpr::Lambda { params, body } => {
                if params.len() == 1 {
                    s.push_str(&params[0]);
                } else {
                    s.push('(');
                    for (i, p) in params.iter().enumerate() {
                        if i > 0 {
                            s.push_str(", ");
                        }
                        s.push_str(p);
                    }
                    s.push(')');
                }
                s.push_str(" -> ");
                match body {
                    LambdaBody::Expr(expr) => {
                        self.fmt_expr_into(expr, 0, false, s);
                    }
                    LambdaBody::Block(stmts) => {
                        if stmts.is_empty() {
                            s.push_str("{}");
                        } else {
                            let mut sub = Printer {
                                out: String::new(),
                                indent: self.indent + 1,
                                current_pkg: self.current_pkg,
                                imports: self.imports,
                            };
                            sub.print_stmts(stmts);
                            s.push_str("{\n");
                            s.push_str(&sub.out);
                            for _ in 0..self.indent {
                                s.push_str(INDENT);
                            }
                            s.push('}');
                        }
                    }
                }
            }
            JavaExpr::MethodRef {
                owner,
                receiver,
                name,
            } => {
                if let Some(r) = receiver {
                    self.fmt_expr_into(r, PREC_POSTFIX, false, s);
                } else if let Some(o) = owner {
                    s.push_str(&self.fmt_type(o));
                }
                s.push_str("::");
                s.push_str(name);
            }
            JavaExpr::RawComment(text) => {
                s.push_str("/* ");
                s.push_str(&text.replace("*/", "* /"));
                s.push_str(" */");
            }
        }

        if need_parens {
            s.push(')');
        }
    }

    fn fmt_args_into(&self, args: &[JavaExpr], s: &mut String) {
        for (i, arg) in args.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            self.fmt_expr_into(arg, 0, false, s);
        }
    }

    fn fmt_literal_into(&self, lit: &Literal, s: &mut String) {
        match lit {
            Literal::Null => s.push_str("null"),
            Literal::Boolean(b) => s.push_str(if *b { "true" } else { "false" }),
            Literal::Byte(v) => {
                let _ = write!(s, "{v}");
            }
            Literal::Short(v) => {
                let _ = write!(s, "{v}");
            }
            Literal::Char(code) => {
                s.push('\'');
                escape_utf16_unit(*code, true, s);
                s.push('\'');
            }
            Literal::Int(v) => {
                let _ = write!(s, "{v}");
            }
            Literal::Long(v) => {
                let _ = write!(s, "{v}L");
            }
            Literal::FloatBits(bits) => {
                let formatted = format_java_float(*bits);
                match formatted.as_str() {
                    "NaN" => s.push_str("Float.NaN"),
                    "Infinity" => s.push_str("Float.POSITIVE_INFINITY"),
                    "-Infinity" => s.push_str("Float.NEGATIVE_INFINITY"),
                    _ => {
                        s.push_str(&formatted);
                        s.push('f');
                    }
                }
            }
            Literal::DoubleBits(bits) => {
                let formatted = format_java_double(*bits);
                match formatted.as_str() {
                    "NaN" => s.push_str("Double.NaN"),
                    "Infinity" => s.push_str("Double.POSITIVE_INFINITY"),
                    "-Infinity" => s.push_str("Double.NEGATIVE_INFINITY"),
                    _ => s.push_str(&formatted),
                }
            }
            Literal::String(ms) => {
                format_java_string(ms, s);
            }
            Literal::Class(ty) => {
                s.push_str(&self.fmt_type(ty));
                s.push_str(".class");
            }
        }
    }
}

fn is_java_lang_object(ty: &JavaType) -> bool {
    matches!(ty, JavaType::Class { descriptor, type_args } if descriptor == "Ljava/lang/Object;" && type_args.is_empty())
}

fn has_override_annotation(anns: &[JavaAnnotation]) -> bool {
    anns.iter()
        .any(|ann| ann.type_desc == "Ljava/lang/Override;")
}

fn peel_array_dims(ty: &JavaType) -> (&JavaType, usize) {
    let mut cur = ty;
    let mut dims = 0;
    while let JavaType::Array(inner) = cur {
        dims += 1;
        cur = inner;
    }
    (cur, dims)
}

fn expr_precedence(expr: &JavaExpr) -> u8 {
    match expr {
        JavaExpr::Assign { .. } | JavaExpr::Lambda { .. } => PREC_ASSIGN,
        JavaExpr::Ternary { .. } => PREC_TERNARY,
        JavaExpr::Binary { op, .. } => op.precedence(),
        JavaExpr::InstanceOf { .. } => PREC_INSTANCEOF,
        JavaExpr::Cast { .. } => PREC_UNARY_OR_CAST,
        JavaExpr::Unary { op, .. } => match op {
            UnaryOp::PostInc | UnaryOp::PostDec => PREC_POSTFIX,
            _ => PREC_UNARY_OR_CAST,
        },
        JavaExpr::Field { .. }
        | JavaExpr::ArrayAccess { .. }
        | JavaExpr::ArrayLength(_)
        | JavaExpr::Invoke { .. }
        | JavaExpr::MethodRef { .. } => PREC_POSTFIX,
        JavaExpr::Lit(_)
        | JavaExpr::Local(_)
        | JavaExpr::This
        | JavaExpr::Super
        | JavaExpr::New { .. }
        | JavaExpr::NewArray { .. }
        | JavaExpr::ArrayInit { .. }
        | JavaExpr::RawComment(_) => PREC_PRIMARY,
    }
}

fn is_associative_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::LogAnd | BinaryOp::LogOr | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor
    )
}

fn starts_with_unary_sign(expr: &JavaExpr) -> bool {
    match expr {
        JavaExpr::Unary {
            op: UnaryOp::Neg | UnaryOp::PreDec | UnaryOp::PreInc | UnaryOp::BitNot,
            ..
        } => true,
        JavaExpr::Lit(lit) => is_negative_literal(lit),
        _ => false,
    }
}

fn needs_parens_after_minus(expr: &JavaExpr) -> bool {
    match expr {
        JavaExpr::Unary {
            op: UnaryOp::Neg | UnaryOp::PreDec,
            ..
        } => true,
        JavaExpr::Lit(lit) => is_negative_literal(lit),
        _ => false,
    }
}

fn is_negative_literal(lit: &Literal) -> bool {
    match lit {
        Literal::Byte(v) => *v < 0,
        Literal::Short(v) => *v < 0,
        Literal::Int(v) => *v < 0,
        Literal::Long(v) => *v < 0,
        Literal::FloatBits(bits) => {
            // NaN prints as `Float.NaN` (no leading `-`).
            let exp = (bits >> 23) & 0xff;
            let mant = bits & ((1 << 23) - 1);
            (bits >> 31) != 0 && !(exp == 0xff && mant != 0)
        }
        Literal::DoubleBits(bits) => {
            let exp = (bits >> 52) & 0x7ff;
            let mant = bits & ((1 << 52) - 1);
            (bits >> 63) != 0 && !(exp == 0x7ff && mant != 0)
        }
        Literal::Null
        | Literal::Boolean(_)
        | Literal::Char(_)
        | Literal::String(_)
        | Literal::Class(_) => false,
    }
}

fn format_java_string(ms: &Mutf8String, s: &mut String) {
    s.push('"');
    let units = ms.utf16_units();
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if (0xD800..=0xDBFF).contains(&u)
            && let Some(&lo) = units.get(i + 1)
            && (0xDC00..=0xDFFF).contains(&lo)
        {
            let cp = 0x1_0000 + ((u32::from(u) - 0xD800) << 10) + (u32::from(lo) - 0xDC00);
            if let Some(ch) = char::from_u32(cp)
                && !ch.is_control()
            {
                s.push(ch);
            } else {
                let _ = write!(s, "\\u{u:04x}\\u{lo:04x}");
            }
            i += 2;
            continue;
        }
        escape_utf16_unit(u, false, s);
        i += 1;
    }
    s.push('"');
}

fn escape_utf16_unit(unit: u16, is_char_literal: bool, s: &mut String) {
    match unit {
        0x08 => s.push_str("\\b"),
        0x09 => s.push_str("\\t"),
        0x0A => s.push_str("\\n"),
        0x0C => s.push_str("\\f"),
        0x0D => s.push_str("\\r"),
        0x22 if !is_char_literal => s.push_str("\\\""),
        0x27 if is_char_literal => s.push_str("\\'"),
        0x5C => s.push_str("\\\\"),
        0x20..=0x7E => s.push(unit as u8 as char),
        0xD800..=0xDFFF | 0x0000..=0x001F | 0x007F..=0x009F | 0x2028 | 0x2029 => {
            let _ = write!(s, "\\u{unit:04x}");
        }
        _ => match char::from_u32(u32::from(unit)) {
            Some(ch) => s.push(ch),
            None => {
                let _ = write!(s, "\\u{unit:04x}");
            }
        },
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::imports::build_imports;
    use dexutils_ir::diagnostics::DiagnosticSink;

    fn sample_unit(pkg: Option<&str>, cls: JavaClass) -> JavaUnit {
        let mut unit = JavaUnit {
            package: pkg.map(str::to_string),
            imports: ImportSet::default(),
            top_level: cls,
            diagnostics: DiagnosticSink::new(),
        };
        build_imports(&mut unit);
        unit
    }

    fn base_class(kind: TypeKind, name: &str, desc: &str) -> JavaClass {
        JavaClass {
            kind,
            modifiers: JavaModifiers {
                visibility: Some("public"),
                ..JavaModifiers::default()
            },
            annotations: Vec::new(),
            name: name.to_string(),
            descriptor: desc.to_string(),
            type_params: Vec::new(),
            superclass: None,
            interfaces: Vec::new(),
            enum_constants: Vec::new(),
            enum_constant_bodies: std::collections::BTreeMap::new(),
            record_components: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            inner_classes: Vec::new(),
            comments: Vec::new(),
        }
    }

    #[test]
    fn prints_package_sorted_imports_and_class_structure() {
        let mut cls = base_class(TypeKind::Class, "Example", "Lcom/example/Example;");
        cls.interfaces
            .push(JavaType::from_descriptor("Ljava/io/Serializable;"));
        cls.interfaces
            .push(JavaType::from_descriptor("Ljava/util/List;"));
        cls.fields.push(JavaField {
            modifiers: JavaModifiers {
                visibility: Some("private"),
                is_static: true,
                is_final: true,
                ..JavaModifiers::default()
            },
            annotations: Vec::new(),
            ty: JavaType::Long,
            name: "MIN_VAL".to_string(),
            init: Some(JavaExpr::Lit(Literal::Long(i64::MIN))),
        });
        cls.methods.push(JavaMethod {
            kind: MethodKind::StaticInit,
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            type_params: Vec::new(),
            return_type: JavaType::Void,
            name: "<clinit>".to_string(),
            params: Vec::new(),
            throws: Vec::new(),
            body: Some(vec![JavaStmt::Comment("init".to_string())]),
            comments: Vec::new(),
            is_override: false,
        });
        cls.methods.push(JavaMethod {
            kind: MethodKind::Constructor,
            modifiers: JavaModifiers {
                visibility: Some("public"),
                ..JavaModifiers::default()
            },
            annotations: Vec::new(),
            type_params: Vec::new(),
            return_type: JavaType::Void,
            name: "<init>".to_string(),
            params: vec![JavaParam {
                ty: JavaType::Int,
                name: "x".to_string(),
                is_final: false,
                is_varargs: false,
                annotations: Vec::new(),
            }],
            throws: vec![JavaType::from_descriptor("Ljava/io/IOException;")],
            body: Some(vec![JavaStmt::Return(None)]),
            comments: Vec::new(),
            is_override: false,
        });
        cls.methods.push(JavaMethod {
            kind: MethodKind::Regular,
            modifiers: JavaModifiers {
                visibility: Some("public"),
                ..JavaModifiers::default()
            },
            annotations: Vec::new(),
            type_params: Vec::new(),
            return_type: JavaType::from_descriptor("Ljava/lang/String;"),
            name: "toString".to_string(),
            params: Vec::new(),
            throws: Vec::new(),
            body: Some(vec![JavaStmt::Return(Some(JavaExpr::Lit(
                Literal::String(Mutf8String::from_str_lossy("hi\n\"\\")),
            )))]),
            comments: Vec::new(),
            is_override: true,
        });

        let unit = sample_unit(Some("com.example"), cls);
        let text = print_unit(&unit);
        let expected = "\
package com.example;

import java.io.IOException;
import java.io.Serializable;
import java.util.List;

public class Example implements Serializable, List {
    private static final long MIN_VAL = -9223372036854775808L;

    static {
        // init
    }

    public Example(int x) throws IOException {
        return;
    }

    @Override
    public String toString() {
        return \"hi\\n\\\"\\\\\";
    }
}
";
        assert_eq!(text, expected);
    }

    #[test]
    fn minimal_precedence_parentheses() {
        let p = Printer {
            out: String::new(),
            indent: 0,
            current_pkg: Some("com.example"),
            imports: &ImportSet::default(),
        };

        let render = |e: &JavaExpr| {
            let mut s = String::new();
            p.fmt_expr_into(e, 0, false, &mut s);
            s
        };

        let a = || Box::new(JavaExpr::Local("a".to_string()));
        let b = || Box::new(JavaExpr::Local("b".to_string()));
        let c = || Box::new(JavaExpr::Local("c".to_string()));

        // (a + b) * c
        let e1 = JavaExpr::Binary {
            op: BinaryOp::Mul,
            lhs: Box::new(JavaExpr::Binary {
                op: BinaryOp::Add,
                lhs: a(),
                rhs: b(),
            }),
            rhs: c(),
        };
        assert_eq!(render(&e1), "(a + b) * c");

        // a + b * c
        let e2 = JavaExpr::Binary {
            op: BinaryOp::Add,
            lhs: a(),
            rhs: Box::new(JavaExpr::Binary {
                op: BinaryOp::Mul,
                lhs: b(),
                rhs: c(),
            }),
        };
        assert_eq!(render(&e2), "a + b * c");

        // a - (b - c) preserves parens on rhs
        let e3 = JavaExpr::Binary {
            op: BinaryOp::Sub,
            lhs: a(),
            rhs: Box::new(JavaExpr::Binary {
                op: BinaryOp::Sub,
                lhs: b(),
                rhs: c(),
            }),
        };
        assert_eq!(render(&e3), "a - (b - c)");

        // (a - b) - c drops redundant parens on lhs
        let e4 = JavaExpr::Binary {
            op: BinaryOp::Sub,
            lhs: Box::new(JavaExpr::Binary {
                op: BinaryOp::Sub,
                lhs: a(),
                rhs: b(),
            }),
            rhs: c(),
        };
        assert_eq!(render(&e4), "a - b - c");

        // a && b && c drops parens for associative logical op
        let e5 = JavaExpr::Binary {
            op: BinaryOp::LogAnd,
            lhs: a(),
            rhs: Box::new(JavaExpr::Binary {
                op: BinaryOp::LogAnd,
                lhs: b(),
                rhs: c(),
            }),
        };
        assert_eq!(render(&e5), "a && b && c");

        // -(-1) prevents `--1`
        let e6 = JavaExpr::Unary {
            op: UnaryOp::Neg,
            expr: Box::new(JavaExpr::Lit(Literal::Int(i32::MIN))),
        };
        assert_eq!(render(&e6), "-(-2147483648)");

        // ((Object) x).toString()
        let e7 = JavaExpr::Invoke {
            receiver: Some(Box::new(JavaExpr::Cast {
                ty: JavaType::from_descriptor("Ljava/lang/Object;"),
                expr: Box::new(JavaExpr::Local("x".to_string())),
            })),
            owner: None,
            name: "toString".to_string(),
            args: Vec::new(),
            is_super: false,
        };
        assert_eq!(render(&e7), "((Object) x).toString()");

        // (Object) (-1) avoids Java grammar ambiguity
        let e8 = JavaExpr::Cast {
            ty: JavaType::from_descriptor("Ljava/lang/Object;"),
            expr: Box::new(JavaExpr::Lit(Literal::Int(-1))),
        };
        assert_eq!(render(&e8), "(Object) (-1)");
    }

    #[test]
    fn literal_formatting_and_utf16_escapes() {
        let p = Printer {
            out: String::new(),
            indent: 0,
            current_pkg: None,
            imports: &ImportSet::default(),
        };
        let render = |lit: Literal| {
            let mut s = String::new();
            p.fmt_literal_into(&lit, &mut s);
            s
        };

        assert_eq!(render(Literal::Null), "null");
        assert_eq!(render(Literal::Boolean(true)), "true");
        assert_eq!(render(Literal::Int(i32::MIN)), "-2147483648");
        assert_eq!(render(Literal::Long(i64::MIN)), "-9223372036854775808L");
        assert_eq!(render(Literal::FloatBits(0x7fc0_0000)), "Float.NaN");
        assert_eq!(
            render(Literal::FloatBits(0x7f80_0000)),
            "Float.POSITIVE_INFINITY"
        );
        assert_eq!(
            render(Literal::FloatBits(0xff80_0000)),
            "Float.NEGATIVE_INFINITY"
        );
        assert_eq!(render(Literal::FloatBits(1.5f32.to_bits())), "1.5f");
        assert_eq!(
            render(Literal::DoubleBits(0x7ff8_0000_0000_0000)),
            "Double.NaN"
        );
        assert_eq!(
            render(Literal::DoubleBits(core::f64::consts::PI.to_bits())),
            "3.141592653589793"
        );
        assert_eq!(render(Literal::Char(b'\'' as u16)), "'\\''");
        assert_eq!(render(Literal::Char(0xD800)), "'\\ud800'");
        assert_eq!(
            render(Literal::String(Mutf8String::from_utf16(vec![
                b'a' as u16,
                0xD800,
                0x0000,
                b'\n' as u16,
            ]))),
            "\"a\\ud800\\u0000\\n\""
        );
        assert_eq!(
            render(Literal::String(Mutf8String::from_utf16(vec![
                0xD83D, 0xDE00,
            ]))),
            "\"😀\""
        );
    }

    #[test]
    fn prints_enum_interface_and_control_flow() {
        let mut en = base_class(TypeKind::Enum, "Color", "Lcom/example/Color;");
        en.enum_constants.push(("RED".to_string(), Vec::new()));
        en.enum_constants
            .push(("RGB".to_string(), vec![JavaExpr::Lit(Literal::Int(1))]));
        let unit = sample_unit(Some("com.example"), en);
        assert_eq!(
            print_unit(&unit),
            "\
package com.example;

public enum Color {
    RED,
    RGB(1)
}
"
        );

        let mut iface = base_class(TypeKind::Interface, "Service", "Lcom/example/Service;");
        iface
            .interfaces
            .push(JavaType::from_descriptor("Ljava/lang/AutoCloseable;"));
        iface.methods.push(JavaMethod {
            kind: MethodKind::Regular,
            modifiers: JavaModifiers::default(),
            annotations: Vec::new(),
            type_params: Vec::new(),
            return_type: JavaType::Void,
            name: "run".to_string(),
            params: vec![JavaParam {
                ty: JavaType::Array(Box::new(JavaType::from_descriptor("Ljava/lang/String;"))),
                name: "args".to_string(),
                is_final: false,
                is_varargs: true,
                annotations: Vec::new(),
            }],
            throws: Vec::new(),
            body: None,
            comments: Vec::new(),
            is_override: false,
        });
        let iface_unit = sample_unit(Some("com.example"), iface);
        assert_eq!(
            print_unit(&iface_unit),
            "\
package com.example;

public interface Service extends AutoCloseable {
    void run(String... args);
}
"
        );
    }
}
