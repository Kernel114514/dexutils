//! Structural `finally` block recovery over Java AST statements.

use crate::ast::{CatchClause, JavaExpr, JavaStmt, JavaType};

/// Recovers `finally` clauses from exact duplicated cleanup sequences inside
/// `try { ... } catch (Throwable t) { <cleanup>; throw t; }`.
///
/// Only collapses a catch-all rethrow clause when the cleanup statement sequence
/// matches with exact AST equality along the normal fallthrough path and every
/// `return` path inside the `try` body. Unmatched or partial patterns are left
/// unchanged.
pub fn recover_finally(stmts: Vec<JavaStmt>) -> Vec<JavaStmt> {
    stmts.into_iter().map(transform_stmt).collect()
}

fn transform_stmt(stmt: JavaStmt) -> JavaStmt {
    match stmt {
        JavaStmt::Block { label, stmts } => JavaStmt::Block {
            label,
            stmts: recover_finally(stmts),
        },
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => JavaStmt::If {
            cond,
            then_body: recover_finally(then_body),
            else_body: recover_finally(else_body),
        },
        JavaStmt::While { label, cond, body } => JavaStmt::While {
            label,
            cond,
            body: recover_finally(body),
        },
        JavaStmt::DoWhile { label, body, cond } => JavaStmt::DoWhile {
            label,
            body: recover_finally(body),
            cond,
        },
        JavaStmt::For {
            label,
            init,
            cond,
            step,
            body,
        } => JavaStmt::For {
            label,
            init: recover_finally(init),
            cond,
            step,
            body: recover_finally(body),
        },
        JavaStmt::ForEach {
            label,
            ty,
            name,
            iterable,
            body,
        } => JavaStmt::ForEach {
            label,
            ty,
            name,
            iterable,
            body: recover_finally(body),
        },
        JavaStmt::Switch {
            label,
            expr,
            mut cases,
        } => {
            for c in &mut cases {
                let body = std::mem::take(&mut c.body);
                c.body = recover_finally(body);
            }
            JavaStmt::Switch { label, expr, cases }
        }
        JavaStmt::Synchronized { lock, body } => JavaStmt::Synchronized {
            lock,
            body: recover_finally(body),
        },
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => {
            let mut body = recover_finally(body);
            let mut catches: Vec<CatchClause> = catches
                .into_iter()
                .map(|c| CatchClause {
                    exc_types: c.exc_types,
                    var_name: c.var_name,
                    body: recover_finally(c.body),
                })
                .collect();
            let finally = recover_finally(finally);
            if catches.iter().any(|c| c.exc_types.iter().any(is_throwable)) {
                strip_empty_shadowed_throwable_catches(&mut body);
                for c in &mut catches {
                    strip_empty_shadowed_throwable_catches(&mut c.body);
                }
            }
            try_collapse_finally(resources, body, catches, finally)
        }
        other => other,
    }
}

fn strip_empty_shadowed_throwable_catches(stmts: &mut Vec<JavaStmt>) {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts.drain(..) {
        match stmt {
            JavaStmt::Try {
                resources,
                mut body,
                mut catches,
                finally,
            } if resources.is_empty()
                && finally.is_empty()
                && catches.len() == 1
                && catches[0].exc_types.len() == 1
                && is_throwable(&catches[0].exc_types[0])
                && catches[0].body.is_empty() =>
            {
                strip_empty_shadowed_throwable_catches(&mut body);
                out.extend(body);
                let _ = catches.pop();
            }
            JavaStmt::Try {
                resources,
                mut body,
                mut catches,
                mut finally,
            } => {
                strip_empty_shadowed_throwable_catches(&mut body);
                for c in &mut catches {
                    strip_empty_shadowed_throwable_catches(&mut c.body);
                }
                strip_empty_shadowed_throwable_catches(&mut finally);
                out.push(JavaStmt::Try {
                    resources,
                    body,
                    catches,
                    finally,
                });
            }
            JavaStmt::Block { label, mut stmts } => {
                strip_empty_shadowed_throwable_catches(&mut stmts);
                out.push(JavaStmt::Block { label, stmts });
            }
            JavaStmt::If {
                cond,
                mut then_body,
                mut else_body,
            } => {
                strip_empty_shadowed_throwable_catches(&mut then_body);
                strip_empty_shadowed_throwable_catches(&mut else_body);
                out.push(JavaStmt::If {
                    cond,
                    then_body,
                    else_body,
                });
            }
            other => out.push(other),
        }
    }
    *stmts = out;
}

fn try_collapse_finally(
    resources: Vec<crate::ast::TryResource>,
    body: Vec<JavaStmt>,
    catches: Vec<CatchClause>,
    finally: Vec<JavaStmt>,
) -> JavaStmt {
    if !finally.is_empty() {
        return JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        };
    }

    let Some(cleanup) = catches.last().and_then(extract_rethrow_cleanup) else {
        return JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        };
    };

    // Every catch clause before the catch-all must also not lose cleanup if it exits,
    // wait: in Java bytecode, a catch-all covering `try` does not cover sibling catches,
    // so only `body` (and normal/return exits from `body`) carry the duplicated cleanup.
    let mut new_body = body.clone();
    let normal_ok = match strip_trailing_exit_cleanup(&mut new_body, &cleanup) {
        Some(ok) => ok,
        None => {
            return JavaStmt::Try {
                resources,
                body,
                catches,
                finally,
            };
        }
    };

    if !normal_ok || !strip_nested_returns(&mut new_body, &cleanup, 0) {
        return JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        };
    }

    // In Java, a `finally` block also runs when any sibling `catch` exits
    // normally or via `return`. Verify and strip `cleanup` from every sibling
    // catch clause so cleanup is never executed twice.
    let mut sibling_catches = catches[..catches.len() - 1].to_vec();
    for catch in &mut sibling_catches {
        let ok = strip_trailing_exit_cleanup(&mut catch.body, &cleanup) == Some(true)
            && strip_nested_returns(&mut catch.body, &cleanup, 0);
        if !ok {
            return JavaStmt::Try {
                resources,
                body,
                catches,
                finally,
            };
        }
    }

    JavaStmt::Try {
        resources,
        body: new_body,
        catches: sibling_catches,
        finally: cleanup,
    }
}

fn is_throwable(ty: &JavaType) -> bool {
    matches!(ty, JavaType::Class { descriptor, .. } if descriptor == "Ljava/lang/Throwable;")
}

fn extract_rethrow_cleanup(catch: &CatchClause) -> Option<Vec<JavaStmt>> {
    if catch.exc_types.len() != 1 || !is_throwable(&catch.exc_types[0]) {
        return None;
    }
    if catch.body.len() < 2 {
        return None;
    }
    let is_rethrow = matches!(
        catch.body.last(),
        Some(JavaStmt::Throw(JavaExpr::Local(name))) if name == &catch.var_name
    );
    if !is_rethrow {
        return None;
    }
    let cleanup = &catch.body[..catch.body.len() - 1];
    if stmts_reference_local(cleanup, &catch.var_name) {
        return None;
    }
    Some(cleanup.to_vec())
}

fn stmts_reference_local(stmts: &[JavaStmt], name: &str) -> bool {
    stmts.iter().any(|s| stmt_references_local(s, name))
}

fn stmt_references_local(stmt: &JavaStmt, name: &str) -> bool {
    match stmt {
        JavaStmt::Empty | JavaStmt::Comment(_) | JavaStmt::Break(_) | JavaStmt::Continue(_) => {
            false
        }
        JavaStmt::Expr(e) | JavaStmt::Throw(e) => expr_references_local(e, name),
        JavaStmt::Return(Some(e)) => expr_references_local(e, name),
        JavaStmt::Return(None) => false,
        JavaStmt::VarDecl { init: Some(e), .. } => expr_references_local(e, name),
        JavaStmt::VarDecl { init: None, .. } => false,
        JavaStmt::Block { stmts, .. } => stmts_reference_local(stmts, name),
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_references_local(cond, name)
                || stmts_reference_local(then_body, name)
                || stmts_reference_local(else_body, name)
        }
        JavaStmt::While { cond, body, .. } | JavaStmt::DoWhile { body, cond, .. } => {
            expr_references_local(cond, name) || stmts_reference_local(body, name)
        }
        JavaStmt::For {
            init,
            cond,
            step,
            body,
            ..
        } => {
            stmts_reference_local(init, name)
                || cond
                    .as_ref()
                    .is_some_and(|e| expr_references_local(e, name))
                || step.iter().any(|e| expr_references_local(e, name))
                || stmts_reference_local(body, name)
        }
        JavaStmt::ForEach { iterable, body, .. } => {
            expr_references_local(iterable, name) || stmts_reference_local(body, name)
        }
        JavaStmt::Switch { expr, cases, .. } => {
            expr_references_local(expr, name)
                || cases.iter().any(|c| {
                    c.labels.iter().any(|e| expr_references_local(e, name))
                        || stmts_reference_local(&c.body, name)
                })
        }
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => {
            resources
                .iter()
                .any(|r| expr_references_local(&r.init, name))
                || stmts_reference_local(body, name)
                || catches
                    .iter()
                    .any(|c| c.var_name != name && stmts_reference_local(&c.body, name))
                || stmts_reference_local(finally, name)
        }
        JavaStmt::Synchronized { lock, body } => {
            expr_references_local(lock, name) || stmts_reference_local(body, name)
        }
        JavaStmt::Assert { cond, message } => {
            expr_references_local(cond, name)
                || message
                    .as_ref()
                    .is_some_and(|e| expr_references_local(e, name))
        }
    }
}

fn expr_references_local(expr: &JavaExpr, name: &str) -> bool {
    match expr {
        JavaExpr::Local(n) => n == name,
        JavaExpr::Lit(_) | JavaExpr::This | JavaExpr::Super | JavaExpr::RawComment(_) => false,
        JavaExpr::Field { receiver, .. } | JavaExpr::MethodRef { receiver, .. } => receiver
            .as_deref()
            .is_some_and(|r| expr_references_local(r, name)),
        JavaExpr::ArrayAccess { array, index } => {
            expr_references_local(array, name) || expr_references_local(index, name)
        }
        JavaExpr::ArrayLength(a) => expr_references_local(a, name),
        JavaExpr::New { args, .. } => args.iter().any(|a| expr_references_local(a, name)),
        JavaExpr::NewArray { size, .. } => expr_references_local(size, name),
        JavaExpr::ArrayInit { elements, .. } => {
            elements.iter().any(|e| expr_references_local(e, name))
        }
        JavaExpr::Invoke { receiver, args, .. } => {
            receiver
                .as_deref()
                .is_some_and(|r| expr_references_local(r, name))
                || args.iter().any(|a| expr_references_local(a, name))
        }
        JavaExpr::Cast { expr, .. }
        | JavaExpr::InstanceOf { expr, .. }
        | JavaExpr::Unary { expr, .. } => expr_references_local(expr, name),
        JavaExpr::Binary { lhs, rhs, .. } => {
            expr_references_local(lhs, name) || expr_references_local(rhs, name)
        }
        JavaExpr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_references_local(cond, name)
                || expr_references_local(then_expr, name)
                || expr_references_local(else_expr, name)
        }
        JavaExpr::Assign { target, value, .. } => {
            expr_references_local(target, name) || expr_references_local(value, name)
        }
        JavaExpr::Lambda { body, .. } => match body {
            crate::ast::LambdaBody::Expr(e) => expr_references_local(e, name),
            crate::ast::LambdaBody::Block(s) => stmts_reference_local(s, name),
        },
    }
}

/// Checks and strips `cleanup` from the normal fallthrough end of `body`.
/// Returns `Some(true)` if matched & stripped (or if body ends abruptly so fallthrough is unreachable),
/// or `Some(false)` / `None` if cleanup is missing on the normal fallthrough path.
fn strip_trailing_exit_cleanup(body: &mut Vec<JavaStmt>, cleanup: &[JavaStmt]) -> Option<bool> {
    if body.is_empty() {
        return None;
    }
    if matches!(
        body.last(),
        Some(JavaStmt::Return(_) | JavaStmt::Throw(_) | JavaStmt::Break(_) | JavaStmt::Continue(_))
    ) {
        // The nested return/exit verifier validates these exits.
        return Some(true);
    }
    if body.len() >= cleanup.len() && body[body.len() - cleanup.len()..] == *cleanup {
        body.truncate(body.len() - cleanup.len());
        return Some(true);
    }
    None
}

/// Verifies and strips exact `cleanup` sequences immediately preceding every
/// `return` (and `break`/`continue` leaving the `try` scope) inside `stmts`.
fn strip_nested_returns(
    stmts: &mut Vec<JavaStmt>,
    cleanup: &[JavaStmt],
    loop_depth: usize,
) -> bool {
    // Pass 1: recurse into compound statements.
    for stmt in stmts.iter_mut() {
        let ok = match stmt {
            JavaStmt::Block { stmts: inner, .. } => {
                strip_nested_returns(inner, cleanup, loop_depth)
            }
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                strip_nested_returns(then_body, cleanup, loop_depth)
                    && strip_nested_returns(else_body, cleanup, loop_depth)
            }
            JavaStmt::While { body, .. }
            | JavaStmt::DoWhile { body, .. }
            | JavaStmt::ForEach { body, .. } => strip_nested_returns(body, cleanup, loop_depth + 1),
            JavaStmt::For { body, .. } => strip_nested_returns(body, cleanup, loop_depth + 1),
            JavaStmt::Switch { cases, .. } => cases
                .iter_mut()
                .all(|c| strip_nested_returns(&mut c.body, cleanup, loop_depth + 1)),
            JavaStmt::Synchronized { body, .. } => strip_nested_returns(body, cleanup, loop_depth),
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                // Returns inside an inner try/catch still exit the outer try.
                strip_nested_returns(body, cleanup, loop_depth)
                    && catches
                        .iter_mut()
                        .all(|c| strip_nested_returns(&mut c.body, cleanup, loop_depth))
                    && strip_nested_returns(finally, cleanup, loop_depth)
            }
            _ => true,
        };
        if !ok {
            return false;
        }
    }

    // Pass 2: verify and strip cleanup immediately preceding abrupt exits at this level.
    let mut i = 0;
    while i < stmts.len() {
        let needs_cleanup = match &stmts[i] {
            JavaStmt::Return(_) => true,
            JavaStmt::Break(None) | JavaStmt::Continue(None) => loop_depth == 0,
            JavaStmt::Break(Some(_)) | JavaStmt::Continue(Some(_)) => true,
            _ => false,
        };
        if needs_cleanup {
            if i < cleanup.len() || stmts[i - cleanup.len()..i] != *cleanup {
                return false;
            }
            let start = i - cleanup.len();
            stmts.drain(start..i);
            i = start + 1;
        } else {
            i += 1;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str) -> JavaStmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: None,
            owner: None,
            name: name.to_string(),
            args: Vec::new(),
            is_super: false,
        })
    }

    fn throwable() -> JavaType {
        JavaType::from_descriptor("Ljava/lang/Throwable;")
    }

    #[test]
    fn collapses_exact_matching_finally() {
        let stmts = vec![JavaStmt::Try {
            resources: Vec::new(),
            body: vec![call("work"), call("cleanup")],
            catches: vec![CatchClause {
                exc_types: vec![throwable()],
                var_name: "t".to_string(),
                body: vec![
                    call("cleanup"),
                    JavaStmt::Throw(JavaExpr::Local("t".to_string())),
                ],
            }],
            finally: Vec::new(),
        }];

        let out = recover_finally(stmts);
        assert_eq!(out.len(), 1);
        match &out[0] {
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                assert_eq!(body, &vec![call("work")]);
                assert!(catches.is_empty());
                assert_eq!(finally, &vec![call("cleanup")]);
            }
            other => panic!("expected try/finally, got {other:?}"),
        }
    }

    #[test]
    fn leaves_mismatched_cleanup_untouched() {
        let orig = vec![JavaStmt::Try {
            resources: Vec::new(),
            body: vec![call("work"), call("cleanupA")],
            catches: vec![CatchClause {
                exc_types: vec![throwable()],
                var_name: "t".to_string(),
                body: vec![
                    call("cleanupB"),
                    JavaStmt::Throw(JavaExpr::Local("t".to_string())),
                ],
            }],
            finally: Vec::new(),
        }];

        let out = recover_finally(orig.clone());
        assert_eq!(out, orig);
    }

    #[test]
    fn collapses_when_return_path_matches_cleanup() {
        let stmts = vec![JavaStmt::Try {
            resources: Vec::new(),
            body: vec![
                JavaStmt::If {
                    cond: JavaExpr::Local("flag".to_string()),
                    then_body: vec![
                        call("cleanup"),
                        JavaStmt::Return(Some(JavaExpr::Local("x".to_string()))),
                    ],
                    else_body: Vec::new(),
                },
                call("cleanup"),
            ],
            catches: vec![CatchClause {
                exc_types: vec![throwable()],
                var_name: "t".to_string(),
                body: vec![
                    call("cleanup"),
                    JavaStmt::Throw(JavaExpr::Local("t".to_string())),
                ],
            }],
            finally: Vec::new(),
        }];

        let out = recover_finally(stmts);
        match &out[0] {
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                assert!(catches.is_empty());
                assert_eq!(finally, &vec![call("cleanup")]);
                assert_eq!(body.len(), 1);
                match &body[0] {
                    JavaStmt::If { then_body, .. } => {
                        assert_eq!(
                            then_body,
                            &vec![JavaStmt::Return(Some(JavaExpr::Local("x".to_string())))]
                        );
                    }
                    other => panic!("expected if, got {other:?}"),
                }
            }
            other => panic!("expected try/finally, got {other:?}"),
        }
    }
}
