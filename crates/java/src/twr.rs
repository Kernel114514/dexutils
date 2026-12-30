//! Evidence-gated Java `try`-with-resources AST recovery.
//!
//! Collapses compiler-lowered `try`/`catch (Throwable)`/`addSuppressed`/rethrow
//! resource management patterns into structured `try (T r = init) { ... }`
//! statements strictly for resource variables proven by `dexutils-resugar`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{CatchClause, JavaExpr, JavaStmt, JavaType, TryResource};

/// Recovers Java `try`-with-resources statements for resources present in
/// `proven_resources`.
///
/// Unproven variables or blocks whose `close()`, `addSuppressed()`, rethrow,
/// or normal-path `close()` sequence do not match strictly are left untouched.
pub fn recover_twr(
    stmts: Vec<JavaStmt>,
    proven_resources: &BTreeSet<String>,
    local_types: &BTreeMap<String, JavaType>,
) -> Vec<JavaStmt> {
    if proven_resources.is_empty() {
        return stmts;
    }
    let mut cur = stmts;
    for _ in 0..16 {
        let (next, changed) = recover_pass(cur, proven_resources, local_types);
        cur = next;
        if !changed {
            break;
        }
    }
    cur
}

fn recover_pass(
    stmts: Vec<JavaStmt>,
    proven_resources: &BTreeSet<String>,
    local_types: &BTreeMap<String, JavaType>,
) -> (Vec<JavaStmt>, bool) {
    let mut changed = false;
    let mut recursed = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let (s, c) = recurse_stmt(stmt, proven_resources, local_types);
        recursed.push(s);
        changed |= c;
    }

    let (collapsed, c2) = collapse_slice(recursed, proven_resources, local_types);
    (collapsed, changed || c2)
}

fn recurse_stmt(
    stmt: JavaStmt,
    proven_resources: &BTreeSet<String>,
    local_types: &BTreeMap<String, JavaType>,
) -> (JavaStmt, bool) {
    match stmt {
        JavaStmt::Block { label, stmts } => {
            let (s, c) = recover_pass(stmts, proven_resources, local_types);
            (JavaStmt::Block { label, stmts: s }, c)
        }
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let (t, c1) = recover_pass(then_body, proven_resources, local_types);
            let (e, c2) = recover_pass(else_body, proven_resources, local_types);
            (
                JavaStmt::If {
                    cond,
                    then_body: t,
                    else_body: e,
                },
                c1 || c2,
            )
        }
        JavaStmt::While { label, cond, body } => {
            let (b, c) = recover_pass(body, proven_resources, local_types);
            (
                JavaStmt::While {
                    label,
                    cond,
                    body: b,
                },
                c,
            )
        }
        JavaStmt::DoWhile { label, body, cond } => {
            let (b, c) = recover_pass(body, proven_resources, local_types);
            (
                JavaStmt::DoWhile {
                    label,
                    body: b,
                    cond,
                },
                c,
            )
        }
        JavaStmt::For {
            label,
            init,
            cond,
            step,
            body,
        } => {
            let (b, c) = recover_pass(body, proven_resources, local_types);
            (
                JavaStmt::For {
                    label,
                    init,
                    cond,
                    step,
                    body: b,
                },
                c,
            )
        }
        JavaStmt::ForEach {
            label,
            ty,
            name,
            iterable,
            body,
        } => {
            let (b, c) = recover_pass(body, proven_resources, local_types);
            (
                JavaStmt::ForEach {
                    label,
                    ty,
                    name,
                    iterable,
                    body: b,
                },
                c,
            )
        }
        JavaStmt::Switch {
            label,
            expr,
            mut cases,
        } => {
            let mut c = false;
            for arm in &mut cases {
                let body = std::mem::take(&mut arm.body);
                let (nb, nc) = recover_pass(body, proven_resources, local_types);
                arm.body = nb;
                c |= nc;
            }
            (JavaStmt::Switch { label, expr, cases }, c)
        }
        JavaStmt::Synchronized { lock, body } => {
            let (b, c) = recover_pass(body, proven_resources, local_types);
            (JavaStmt::Synchronized { lock, body: b }, c)
        }
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => {
            let (nb, mut c) = recover_pass(body, proven_resources, local_types);
            let mut new_catches = Vec::with_capacity(catches.len());
            for cc in catches {
                let (cb, cc_changed) = recover_pass(cc.body, proven_resources, local_types);
                c |= cc_changed;
                new_catches.push(CatchClause {
                    exc_types: cc.exc_types,
                    var_name: cc.var_name,
                    body: cb,
                });
            }
            let (nf, cf) = recover_pass(finally, proven_resources, local_types);
            c |= cf;
            let mut final_resources = resources;
            let mut final_body = nb;
            if !final_resources.is_empty()
                && final_body.len() == 1
                && matches!(
                    &final_body[0],
                    JavaStmt::Try {
                        resources: inner_res,
                        catches: inner_catches,
                        finally: inner_finally,
                        ..
                    } if !inner_res.is_empty() && inner_catches.is_empty() && inner_finally.is_empty()
                )
                && let Some(JavaStmt::Try {
                    resources: inner_res,
                    body: inner_body,
                    ..
                }) = final_body.pop()
            {
                final_resources.extend(inner_res);
                final_body = inner_body;
                c = true;
            }
            (
                JavaStmt::Try {
                    resources: final_resources,
                    body: final_body,
                    catches: new_catches,
                    finally: nf,
                },
                c,
            )
        }
        other => (other, false),
    }
}

fn collapse_slice(
    stmts: Vec<JavaStmt>,
    proven_resources: &BTreeSet<String>,
    local_types: &BTreeMap<String, JavaType>,
) -> (Vec<JavaStmt>, bool) {
    let mut out = Vec::with_capacity(stmts.len());
    let mut i = 0usize;
    let mut changed = false;

    while i < stmts.len() {
        // Attempt to match a proven TWR sequence starting at `stmts[i]`.
        if let Some((twr_stmt, consumed, trailing)) =
            try_match_twr_at(&stmts[i..], proven_resources, local_types)
        {
            out.push(twr_stmt);
            out.extend(trailing);
            i += consumed;
            changed = true;
            continue;
        }
        out.push(stmts[i].clone());
        i += 1;
    }

    (out, changed)
}

/// Attempts to match a complete TWR sequence starting at `slice[0]`:
///
/// ```text
/// [try {] r = init; [} catch (E e) { ... }]
/// try { body } catch (Throwable p) { try { r.close(); } catch (Throwable s) { p.addSuppressed(s); ... } throw p; }
/// [r.close();  OR  if (cond) { throw ...; } else { r.close(); rest... }]
/// ```
///
/// Returns `(reconstructed_try, num_consumed_stmts, remaining_after_close)`.
fn try_match_twr_at(
    slice: &[JavaStmt],
    proven_resources: &BTreeSet<String>,
    local_types: &BTreeMap<String, JavaType>,
) -> Option<(JavaStmt, usize, Vec<JavaStmt>)> {
    if slice.len() < 2 {
        return None;
    }

    // 1. Match resource initialization (bare assignment or wrapped in outer catch(es)).
    let ResourceInitMatch {
        prefix: prefix_stmts,
        name: res_name,
        init: init_expr,
        outer_catches,
        wrapper_catches,
    } = match_resource_init(&slice[0])?;
    if !proven_resources.contains(&res_name) {
        return None;
    }

    // 2. Match the immediately following TWR catch-all try block for `res_name`.
    let JavaStmt::Try {
        resources: inner_res,
        body: raw_body,
        catches: try_catches,
        finally: try_finally,
    } = &slice[1]
    else {
        return None;
    };
    if !try_finally.is_empty() || !is_twr_catch_all(try_catches, &res_name) {
        return None;
    }
    if is_local_reassigned(raw_body, &res_name) {
        return None;
    }

    // 3. Match normal-path `res_name.close()` right after the try block,
    //    absorbing any chained sibling TWR blocks for resources opened inside
    //    `raw_body` (exact javac/D8 lowering for multi-resource TWR).
    let mut consumed = 2usize;
    let mut body = raw_body.clone();
    let mut after_close: Vec<JavaStmt> = Vec::new();
    let mut found_normal_close = false;

    while let Some(next) = slice.get(consumed) {
        if let JavaStmt::Try {
            catches: inner_catches,
            finally: inner_finally,
            ..
        } = next
            && inner_finally.is_empty()
            && let Some(inner_res_name) = twr_catch_resource_name(inner_catches, proven_resources)
            && inner_res_name != res_name
            && body_inits_local(&body, &inner_res_name)
        {
            body.push(next.clone());
            consumed += 1;
            continue;
        }
        break;
    }

    while let Some(after) = slice.get(consumed) {
        if is_close_stmt(after, &res_name) {
            consumed += 1;
            found_normal_close = true;
            break;
        } else if let Some((guard_stmt, rest_after)) = split_guard_if_with_close(after, &res_name) {
            // Keep any preceding inner `close()` calls inside `body` so the
            // next pass can collapse the inner resource cleanly.
            if let JavaStmt::If { else_body, .. } = after
                && let Some(close_pos) = else_body.iter().position(|s| is_close_stmt(s, &res_name))
            {
                body.push(guard_stmt);
                body.extend(else_body[..close_pos].iter().cloned());
            } else {
                body.push(guard_stmt);
            }
            after_close = rest_after;
            consumed += 1;
            found_normal_close = true;
            break;
        } else if let JavaStmt::If {
            then_body,
            else_body,
            ..
        } = after
            && else_body.is_empty()
            && ends_abruptly(then_body)
            && !is_local_reassigned(then_body, &res_name)
        {
            body.push(after.clone());
            consumed += 1;
            continue;
        }
        break;
    }

    if !found_normal_close && !strip_trailing_close(&mut body, &res_name) && !ends_abruptly(&body) {
        return None;
    }

    let ty = local_types
        .get(&res_name)
        .cloned()
        .unwrap_or_else(|| JavaType::from_descriptor("Ljava/lang/AutoCloseable;"));
    let mut resources = vec![TryResource {
        ty,
        name: res_name,
        init: init_expr,
    }];

    // Flatten directly nested single-resource TWR inside `body` when there are
    // no extra catches or finally blocks on the inner TWR and no statements
    // before it in `body` (e.g., `try (R1 r1 = ...; R2 r2 = ...) { ... }`).
    let mut final_body = body;
    if final_body.len() == 1
        && matches!(
            &final_body[0],
            JavaStmt::Try {
                resources,
                catches,
                finally,
                ..
            } if !resources.is_empty() && catches.is_empty() && finally.is_empty()
        )
        && let Some(JavaStmt::Try {
            resources: nested_res,
            body: nested_body,
            ..
        }) = final_body.pop()
    {
        resources.extend(nested_res);
        final_body = nested_body;
    } else if !final_body.is_empty()
        && let Some(last_pos) = final_body.iter().position(|s| {
            matches!(
                s,
                JavaStmt::Try {
                    resources,
                    catches,
                    finally,
                    ..
                } if !resources.is_empty() && catches.is_empty() && finally.is_empty()
            )
        })
        && last_pos == final_body.len() - 1
    {
        // When `final_body` is `[r2 = init;, try (R2 r2) { ... }]` after
        // outer flattening, wait for the next pass to merge `r2 = init;`.
        let _ = last_pos;
    }

    if !inner_res.is_empty() {
        resources.extend(inner_res.clone());
    }

    let try_stmt = if !prefix_stmts.is_empty() && !outer_catches.is_empty() {
        let inner_twr = JavaStmt::Try {
            resources,
            body: final_body,
            catches: Vec::new(),
            finally: Vec::new(),
        };
        let mut outer_body = prefix_stmts;
        outer_body.push(inner_twr);
        JavaStmt::Try {
            resources: Vec::new(),
            body: outer_body,
            catches: outer_catches,
            finally: Vec::new(),
        }
    } else {
        JavaStmt::Try {
            resources,
            body: final_body,
            catches: outer_catches,
            finally: Vec::new(),
        }
    };

    let try_stmt = if !wrapper_catches.is_empty() {
        JavaStmt::Try {
            resources: Vec::new(),
            body: vec![try_stmt],
            catches: wrapper_catches,
            finally: Vec::new(),
        }
    } else {
        try_stmt
    };

    Some((try_stmt, consumed, after_close))
}

fn twr_catch_resource_name(
    catches: &[CatchClause],
    proven_resources: &BTreeSet<String>,
) -> Option<String> {
    if catches.len() != 1 {
        return None;
    }
    let catch = &catches[0];
    if catch.exc_types.len() != 1 || !is_throwable(&catch.exc_types[0]) || catch.body.len() != 2 {
        return None;
    }
    let JavaStmt::Try { body, .. } = &catch.body[0] else {
        return None;
    };
    if body.len() != 1 {
        return None;
    }
    let candidate = extract_close_receiver(&body[0])?;
    if proven_resources.contains(&candidate) && is_twr_catch_all(catches, &candidate) {
        Some(candidate)
    } else {
        None
    }
}

fn extract_close_receiver(stmt: &JavaStmt) -> Option<String> {
    match stmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: Some(recv),
            name,
            args,
            ..
        }) if name == "close" && args.is_empty() => match recv.as_ref() {
            JavaExpr::Local(n) => Some(n.clone()),
            _ => None,
        },
        JavaStmt::Try {
            resources,
            body,
            finally,
            ..
        } if resources.is_empty() && finally.is_empty() && body.len() == 1 => {
            extract_close_receiver(&body[0])
        }
        _ => None,
    }
}

struct ResourceInitMatch {
    prefix: Vec<JavaStmt>,
    name: String,
    init: JavaExpr,
    outer_catches: Vec<CatchClause>,
    wrapper_catches: Vec<CatchClause>,
}

fn body_inits_local(stmts: &[JavaStmt], name: &str) -> bool {
    stmts
        .iter()
        .any(|s| match_resource_init(s).is_some_and(|m| m.name == name))
}

fn match_resource_init(stmt: &JavaStmt) -> Option<ResourceInitMatch> {
    match stmt {
        JavaStmt::Expr(JavaExpr::Assign {
            target,
            op: None,
            value,
        }) => match target.as_ref() {
            JavaExpr::Local(name) => Some(ResourceInitMatch {
                prefix: Vec::new(),
                name: name.clone(),
                init: value.as_ref().clone(),
                outer_catches: Vec::new(),
                wrapper_catches: Vec::new(),
            }),
            _ => None,
        },
        JavaStmt::VarDecl {
            name,
            init: Some(init),
            ..
        } => Some(ResourceInitMatch {
            prefix: Vec::new(),
            name: name.clone(),
            init: init.clone(),
            outer_catches: Vec::new(),
            wrapper_catches: Vec::new(),
        }),
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } if resources.is_empty()
            && finally.is_empty()
            && !catches.is_empty()
            && !body.is_empty() =>
        {
            let inner = match_resource_init(body.last()?)?;
            if !inner.wrapper_catches.is_empty() {
                return None;
            }
            let mut prefix = body[..body.len() - 1].to_vec();
            prefix.extend(inner.prefix);
            let (outer_catches, wrapper_catches) = if inner.outer_catches.is_empty() {
                (catches.clone(), Vec::new())
            } else {
                (inner.outer_catches, catches.clone())
            };
            Some(ResourceInitMatch {
                prefix,
                name: inner.name,
                init: inner.init,
                outer_catches,
                wrapper_catches,
            })
        }
        _ => None,
    }
}

fn is_throwable(ty: &JavaType) -> bool {
    matches!(ty, JavaType::Class { descriptor, .. } if descriptor == "Ljava/lang/Throwable;")
}

fn is_twr_catch_all(catches: &[CatchClause], res_name: &str) -> bool {
    if catches.len() != 1 {
        return false;
    }
    let catch = &catches[0];
    if catch.exc_types.len() != 1 || !is_throwable(&catch.exc_types[0]) {
        return false;
    }
    let primary = &catch.var_name;
    if catch.body.len() != 2 {
        return false;
    }
    if !matches!(
        &catch.body[1],
        JavaStmt::Throw(JavaExpr::Local(n)) if n == primary
    ) {
        return false;
    }
    matches_close_with_suppressed(&catch.body[0], res_name, primary)
}

fn matches_close_with_suppressed(stmt: &JavaStmt, res_name: &str, primary: &str) -> bool {
    let JavaStmt::Try {
        resources,
        body,
        catches,
        finally,
    } = stmt
    else {
        return false;
    };
    if !resources.is_empty() || !finally.is_empty() || body.len() != 1 || catches.len() != 1 {
        return false;
    }
    if !is_close_stmt(&body[0], res_name) {
        return false;
    }
    let supp_catch = &catches[0];
    if supp_catch.exc_types.len() != 1 || !is_throwable(&supp_catch.exc_types[0]) {
        return false;
    }
    contains_add_suppressed(&supp_catch.body, primary, &supp_catch.var_name)
}

fn contains_add_suppressed(stmts: &[JavaStmt], primary: &str, supp: &str) -> bool {
    stmts.iter().any(|s| match s {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: Some(recv),
            name,
            args,
            ..
        }) if name == "addSuppressed"
            && matches!(recv.as_ref(), JavaExpr::Local(n) if n == primary)
            && args.len() == 1
            && matches!(&args[0], JavaExpr::Local(n) if n == supp) =>
        {
            true
        }
        JavaStmt::Try { body, .. } | JavaStmt::Block { stmts: body, .. } => {
            contains_add_suppressed(body, primary, supp)
        }
        _ => false,
    })
}

fn is_close_stmt(stmt: &JavaStmt, res_name: &str) -> bool {
    match stmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: Some(recv),
            name,
            args,
            ..
        }) => {
            name == "close"
                && args.is_empty()
                && matches!(recv.as_ref(), JavaExpr::Local(n) if n == res_name)
        }
        JavaStmt::Try {
            resources,
            body,
            finally,
            ..
        } if resources.is_empty() && finally.is_empty() && body.len() == 1 => {
            is_close_stmt(&body[0], res_name)
        }
        _ => false,
    }
}

/// Splits `if (guard) { throw ...; } else { <optional close of inner>; <res>.close(); <rest...> }`
/// into `(if (guard) { throw ...; }, <rest...>)` with the exact close of `res` removed.
fn split_guard_if_with_close(stmt: &JavaStmt, res_name: &str) -> Option<(JavaStmt, Vec<JavaStmt>)> {
    let JavaStmt::If {
        cond,
        then_body,
        else_body,
    } = stmt
    else {
        return None;
    };
    if !ends_abruptly(then_body) {
        return None;
    }
    let close_pos = else_body.iter().position(|s| is_close_stmt(s, res_name))?;
    // Ensure statements before `close_pos` are only other `close()` calls.
    if !else_body[..close_pos].iter().all(is_any_close_stmt) {
        return None;
    }
    let mut unwrapped_then = then_body.clone();
    if unwrapped_then.len() == 1
        && let JavaStmt::Try {
            resources,
            body,
            finally,
            ..
        } = &unwrapped_then[0]
        && resources.is_empty()
        && finally.is_empty()
        && ends_abruptly(body)
    {
        unwrapped_then = body.clone();
    }
    let guard = JavaStmt::If {
        cond: cond.clone(),
        then_body: unwrapped_then,
        else_body: Vec::new(),
    };
    let rest = else_body[close_pos + 1..].to_vec();
    Some((guard, rest))
}

fn is_any_close_stmt(stmt: &JavaStmt) -> bool {
    match stmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: Some(_),
            name,
            args,
            ..
        }) => name == "close" && args.is_empty(),
        JavaStmt::Try {
            resources,
            body,
            finally,
            ..
        } if resources.is_empty() && finally.is_empty() && body.len() == 1 => {
            is_any_close_stmt(&body[0])
        }
        _ => false,
    }
}

fn strip_trailing_close(body: &mut Vec<JavaStmt>, res_name: &str) -> bool {
    if let Some(last) = body.last()
        && is_close_stmt(last, res_name)
    {
        body.pop();
        return true;
    }
    false
}

fn ends_abruptly(stmts: &[JavaStmt]) -> bool {
    match stmts.last() {
        Some(
            JavaStmt::Return(_) | JavaStmt::Throw(_) | JavaStmt::Break(_) | JavaStmt::Continue(_),
        ) => true,
        Some(JavaStmt::Try {
            resources,
            body,
            finally,
            ..
        }) if resources.is_empty() && finally.is_empty() => ends_abruptly(body),
        _ => false,
    }
}

fn is_local_reassigned(stmts: &[JavaStmt], name: &str) -> bool {
    stmts.iter().any(|s| match s {
        JavaStmt::Expr(JavaExpr::Assign { target, value, .. }) => {
            matches!(target.as_ref(), JavaExpr::Local(n) if n == name)
                || expr_assigns_local(value, name)
        }
        JavaStmt::Block { stmts, .. } | JavaStmt::Synchronized { body: stmts, .. } => {
            is_local_reassigned(stmts, name)
        }
        JavaStmt::If {
            then_body,
            else_body,
            ..
        } => is_local_reassigned(then_body, name) || is_local_reassigned(else_body, name),
        JavaStmt::While { body, .. }
        | JavaStmt::DoWhile { body, .. }
        | JavaStmt::For { body, .. }
        | JavaStmt::ForEach { body, .. } => is_local_reassigned(body, name),
        JavaStmt::Switch { cases, .. } => cases.iter().any(|c| is_local_reassigned(&c.body, name)),
        JavaStmt::Try {
            body,
            catches,
            finally,
            ..
        } => {
            is_local_reassigned(body, name)
                || catches.iter().any(|c| is_local_reassigned(&c.body, name))
                || is_local_reassigned(finally, name)
        }
        _ => false,
    })
}

fn expr_assigns_local(expr: &JavaExpr, name: &str) -> bool {
    match expr {
        JavaExpr::Assign { target, value, .. } => {
            matches!(target.as_ref(), JavaExpr::Local(n) if n == name)
                || expr_assigns_local(value, name)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Literal, UnaryOp};

    fn throwable() -> JavaType {
        JavaType::from_descriptor("Ljava/lang/Throwable;")
    }

    fn close_stmt(res: &str) -> JavaStmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: Some(Box::new(JavaExpr::Local(res.to_string()))),
            owner: None,
            name: "close".to_string(),
            args: Vec::new(),
            is_super: false,
        })
    }

    fn twr_try(res: &str, body: Vec<JavaStmt>) -> JavaStmt {
        JavaStmt::Try {
            resources: Vec::new(),
            body,
            catches: vec![CatchClause {
                exc_types: vec![throwable()],
                var_name: "t".to_string(),
                body: vec![
                    JavaStmt::Try {
                        resources: Vec::new(),
                        body: vec![close_stmt(res)],
                        catches: vec![CatchClause {
                            exc_types: vec![throwable()],
                            var_name: "s".to_string(),
                            body: vec![JavaStmt::Expr(JavaExpr::Invoke {
                                receiver: Some(Box::new(JavaExpr::Local("t".to_string()))),
                                owner: None,
                                name: "addSuppressed".to_string(),
                                args: vec![JavaExpr::Local("s".to_string())],
                                is_super: false,
                            })],
                        }],
                        finally: Vec::new(),
                    },
                    JavaStmt::Throw(JavaExpr::Local("t".to_string())),
                ],
            }],
            finally: Vec::new(),
        }
    }

    #[test]
    fn recovers_proven_single_resource_twr() {
        let init = JavaExpr::New {
            ty: JavaType::from_descriptor("Lpkg/Res;"),
            args: Vec::new(),
        };
        let stmts = vec![
            JavaStmt::Expr(JavaExpr::Assign {
                target: Box::new(JavaExpr::Local("r".to_string())),
                op: None,
                value: Box::new(init),
            }),
            twr_try("r", vec![JavaStmt::Comment("use".to_string())]),
            close_stmt("r"),
        ];
        let mut proven = BTreeSet::new();
        proven.insert("r".to_string());
        let mut types = BTreeMap::new();
        types.insert("r".to_string(), JavaType::from_descriptor("Lpkg/Res;"));

        let out = recover_twr(stmts, &proven, &types);
        assert_eq!(out.len(), 1);
        assert!(matches!(
            &out[0],
            JavaStmt::Try { resources, catches, finally, .. }
                if resources.len() == 1 && resources[0].name == "r" && catches.is_empty() && finally.is_empty()
        ));
    }

    #[test]
    fn skips_unproven_resource() {
        let stmts = vec![
            JavaStmt::Expr(JavaExpr::Assign {
                target: Box::new(JavaExpr::Local("r".to_string())),
                op: None,
                value: Box::new(JavaExpr::Lit(Literal::Null)),
            }),
            twr_try("r", vec![JavaStmt::Comment("use".to_string())]),
            close_stmt("r"),
        ];
        let out = recover_twr(stmts.clone(), &BTreeSet::new(), &BTreeMap::new());
        assert_eq!(out, stmts);
    }

    #[test]
    fn skips_reassigned_resource() {
        let stmts = vec![
            JavaStmt::Expr(JavaExpr::Assign {
                target: Box::new(JavaExpr::Local("r".to_string())),
                op: None,
                value: Box::new(JavaExpr::Lit(Literal::Null)),
            }),
            twr_try(
                "r",
                vec![JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(JavaExpr::Local("r".to_string())),
                    op: None,
                    value: Box::new(JavaExpr::Unary {
                        op: UnaryOp::LogNot,
                        expr: Box::new(JavaExpr::Lit(Literal::Boolean(false))),
                    }),
                })],
            ),
            close_stmt("r"),
        ];
        let mut proven = BTreeSet::new();
        proven.insert("r".to_string());
        let out = recover_twr(stmts.clone(), &proven, &BTreeMap::new());
        assert_eq!(out, stmts);
    }
}
