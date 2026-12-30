//! Structural `synchronized` block recovery from monitor marker pairs.

use crate::ast::{CatchClause, JavaExpr, JavaStmt, JavaType};
use crate::expr_fold::{MONITOR_ENTER_MARKER, MONITOR_EXIT_MARKER};

/// Recovers `synchronized (lock) { ... }` blocks from paired monitor markers
/// surrounding a `try/catch (Throwable)` or `try/finally` region.
///
/// Unmatched or unbalanced monitor instructions are left untouched so no
/// locking semantics are silently dropped.
pub fn recover_synchronized(stmts: Vec<JavaStmt>) -> Vec<JavaStmt> {
    let transformed: Vec<JavaStmt> = stmts.into_iter().map(transform_stmt).collect();
    collapse_monitor_pairs(transformed)
}

fn transform_stmt(stmt: JavaStmt) -> JavaStmt {
    match stmt {
        JavaStmt::Block { label, stmts } => JavaStmt::Block {
            label,
            stmts: recover_synchronized(stmts),
        },
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => JavaStmt::If {
            cond,
            then_body: recover_synchronized(then_body),
            else_body: recover_synchronized(else_body),
        },
        JavaStmt::While { label, cond, body } => JavaStmt::While {
            label,
            cond,
            body: recover_synchronized(body),
        },
        JavaStmt::DoWhile { label, body, cond } => JavaStmt::DoWhile {
            label,
            body: recover_synchronized(body),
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
            init: recover_synchronized(init),
            cond,
            step,
            body: recover_synchronized(body),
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
            body: recover_synchronized(body),
        },
        JavaStmt::Switch {
            label,
            expr,
            mut cases,
        } => {
            for c in &mut cases {
                let body = std::mem::take(&mut c.body);
                c.body = recover_synchronized(body);
            }
            JavaStmt::Switch { label, expr, cases }
        }
        JavaStmt::Synchronized { lock, body } => JavaStmt::Synchronized {
            lock,
            body: recover_synchronized(body),
        },
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => JavaStmt::Try {
            resources,
            body: recover_synchronized(body),
            catches: catches
                .into_iter()
                .map(|c| CatchClause {
                    exc_types: c.exc_types,
                    var_name: c.var_name,
                    body: recover_synchronized(c.body),
                })
                .collect(),
            finally: recover_synchronized(finally),
        },
        other => other,
    }
}

fn collapse_monitor_pairs(stmts: Vec<JavaStmt>) -> Vec<JavaStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    let mut iter = stmts.into_iter().peekable();

    while let Some(stmt) = iter.next() {
        if let Some(lock) = match_monitor_enter(&stmt)
            && let Some(next) = iter.peek()
            && let Some((sync_stmt, consume_trailing_exit)) = try_match_monitor_try(&lock, next)
        {
            let _ = iter.next();
            if consume_trailing_exit
                && iter
                    .peek()
                    .is_some_and(|after| is_monitor_exit(after, &lock))
            {
                let _ = iter.next();
            }
            out.push(sync_stmt);
            continue;
        }
        if let Some(next) = iter.peek()
            && let Some(merged) = try_merge_outer_try_monitor(&stmt, next)
        {
            let _ = iter.next();
            out.push(merged);
            continue;
        }
        out.push(stmt);
    }

    out
}

fn try_merge_outer_try_monitor(first: &JavaStmt, second: &JavaStmt) -> Option<JavaStmt> {
    let JavaStmt::Try {
        resources,
        body: outer_body,
        catches: outer_catches,
        finally: outer_finally,
    } = first
    else {
        return None;
    };
    if !resources.is_empty() || !outer_finally.is_empty() || outer_catches.is_empty() {
        return None;
    }

    let (nested_outer, lock) = if let Some(l) = outer_body.last().and_then(match_monitor_enter) {
        (false, l)
    } else if outer_body.len() == 1
        && let JavaStmt::Try {
            resources: r,
            body: inner_outer_body,
            catches: inner_outer_catches,
            finally: f,
        } = &outer_body[0]
        && r.is_empty()
        && f.is_empty()
        && !inner_outer_catches.is_empty()
        && let Some(l) = inner_outer_body.last().and_then(match_monitor_enter)
    {
        (true, l)
    } else {
        return None;
    };

    let JavaStmt::Try {
        resources: inner_res,
        body: inner_body,
        catches: inner_catches,
        finally: inner_finally,
    } = second
    else {
        return None;
    };
    if !inner_res.is_empty() || !inner_finally.is_empty() || inner_catches.len() != 1 {
        return None;
    }
    let c = &inner_catches[0];
    if c.exc_types.len() != 1 || !is_throwable(&c.exc_types[0]) {
        return None;
    }
    if c.body.len() != 2 || !is_monitor_exit(&c.body[0], &lock) {
        return None;
    }
    let rethrows_into_outer = is_rethrow_try_matching(&c.body[1], &c.var_name);
    if !rethrows_into_outer {
        return None;
    }
    let mut new_inner = inner_body.clone();
    if !strip_monitor_exits(&mut new_inner, &lock, true) {
        return None;
    }
    let sync_stmt = JavaStmt::Synchronized {
        lock,
        body: new_inner,
    };
    if nested_outer
        && let JavaStmt::Try {
            body: inner_outer_body,
            catches: inner_outer_catches,
            ..
        } = &outer_body[0]
    {
        let mut new_inner_outer = inner_outer_body[..inner_outer_body.len() - 1].to_vec();
        new_inner_outer.push(sync_stmt);
        Some(JavaStmt::Try {
            resources: Vec::new(),
            body: vec![JavaStmt::Try {
                resources: Vec::new(),
                body: new_inner_outer,
                catches: inner_outer_catches.clone(),
                finally: Vec::new(),
            }],
            catches: outer_catches.clone(),
            finally: Vec::new(),
        })
    } else {
        let mut new_outer_body = outer_body[..outer_body.len() - 1].to_vec();
        new_outer_body.push(sync_stmt);
        Some(JavaStmt::Try {
            resources: Vec::new(),
            body: new_outer_body,
            catches: outer_catches.clone(),
            finally: Vec::new(),
        })
    }
}

fn is_rethrow_try_matching(stmt: &JavaStmt, var_name: &str) -> bool {
    match stmt {
        JavaStmt::Throw(JavaExpr::Local(n)) => n == var_name,
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } if resources.is_empty()
            && finally.is_empty()
            && body.len() == 1
            && !catches.is_empty() =>
        {
            is_rethrow_try_matching(&body[0], var_name)
        }
        _ => false,
    }
}

fn match_monitor_enter(stmt: &JavaStmt) -> Option<JavaExpr> {
    match stmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: None,
            owner: None,
            name,
            args,
            is_super: false,
        }) if name == MONITOR_ENTER_MARKER && args.len() == 1 => Some(args[0].clone()),
        _ => None,
    }
}

fn is_monitor_exit(stmt: &JavaStmt, expected_lock: &JavaExpr) -> bool {
    match stmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: None,
            owner: None,
            name,
            args,
            is_super: false,
        }) => name == MONITOR_EXIT_MARKER && args.len() == 1 && &args[0] == expected_lock,
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } if resources.is_empty()
            && finally.is_empty()
            && body.len() == 1
            && is_monitor_exit(&body[0], expected_lock)
            && catches.len() == 1
            && catches[0].exc_types.len() == 1
            && is_throwable(&catches[0].exc_types[0])
            && catches[0].body.is_empty() =>
        {
            true
        }
        _ => false,
    }
}

fn is_throwable(ty: &JavaType) -> bool {
    matches!(ty, JavaType::Class { descriptor, .. } if descriptor == "Ljava/lang/Throwable;")
}

fn is_monitor_exit_catch(catch: &CatchClause, lock: &JavaExpr) -> bool {
    catch.exc_types.len() == 1
        && is_throwable(&catch.exc_types[0])
        && catch.body.len() == 2
        && is_monitor_exit(&catch.body[0], lock)
        && matches!(
            &catch.body[1],
            JavaStmt::Throw(JavaExpr::Local(n)) if n == &catch.var_name
        )
}

fn try_match_monitor_try(lock: &JavaExpr, stmt: &JavaStmt) -> Option<(JavaStmt, bool)> {
    let JavaStmt::Try {
        resources,
        body,
        catches,
        finally,
    } = stmt
    else {
        return None;
    };
    if !resources.is_empty() {
        return None;
    }

    // Form 1: already collapsed by `recover_finally` into `try { ... } finally { monitorexit(lock); }`.
    if catches.is_empty() && finally.len() == 1 && is_monitor_exit(&finally[0], lock) {
        return Some((
            JavaStmt::Synchronized {
                lock: lock.clone(),
                body: body.clone(),
            },
            false,
        ));
    }

    // Form 2: `try { ... monitorexit(lock); } catch (Throwable t) { monitorexit(lock); throw t; }`
    // or with `monitorexit(lock);` immediately following the try/catch.
    if finally.is_empty() && catches.len() == 1 && is_monitor_exit_catch(&catches[0], lock) {
        let mut new_body = body.clone();
        if strip_monitor_exits(&mut new_body, lock, true) {
            return Some((
                JavaStmt::Synchronized {
                    lock: lock.clone(),
                    body: new_body,
                },
                false,
            ));
        }
        return Some((
            JavaStmt::Synchronized {
                lock: lock.clone(),
                body: body.clone(),
            },
            true,
        ));
    }

    // Form 3: extra catch clauses before the monitor-exit catch-all; preserve inner try/catch.
    if finally.is_empty()
        && catches.len() > 1
        && catches
            .last()
            .is_some_and(|last| is_monitor_exit_catch(last, lock))
    {
        let mut new_body = body.clone();
        if !strip_monitor_exits(&mut new_body, lock, true) {
            return None;
        }
        let inner_catches = catches[..catches.len() - 1].to_vec();
        return Some((
            JavaStmt::Synchronized {
                lock: lock.clone(),
                body: vec![JavaStmt::Try {
                    resources: Vec::new(),
                    body: new_body,
                    catches: inner_catches,
                    finally: Vec::new(),
                }],
            },
            false,
        ));
    }

    None
}

fn strip_monitor_exits(stmts: &mut Vec<JavaStmt>, lock: &JavaExpr, is_top_level: bool) -> bool {
    if is_top_level {
        if stmts.is_empty() {
            return false;
        }
        if !matches!(
            stmts.last(),
            Some(
                JavaStmt::Return(_)
                    | JavaStmt::Throw(_)
                    | JavaStmt::Break(_)
                    | JavaStmt::Continue(_)
            )
        ) {
            let Some(last) = stmts.last() else {
                return false;
            };
            if !is_monitor_exit(last, lock) {
                return false;
            }
            stmts.pop();
        }
    }

    strip_nested_return_exits(stmts, lock, 0)
}

fn strip_nested_return_exits(
    stmts: &mut Vec<JavaStmt>,
    lock: &JavaExpr,
    loop_depth: usize,
) -> bool {
    for stmt in stmts.iter_mut() {
        let ok = match stmt {
            JavaStmt::Block { stmts: inner, .. } => {
                strip_nested_return_exits(inner, lock, loop_depth)
            }
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                strip_nested_return_exits(then_body, lock, loop_depth)
                    && strip_nested_return_exits(else_body, lock, loop_depth)
            }
            JavaStmt::While { body, .. }
            | JavaStmt::DoWhile { body, .. }
            | JavaStmt::ForEach { body, .. }
            | JavaStmt::For { body, .. } => strip_nested_return_exits(body, lock, loop_depth + 1),
            JavaStmt::Switch { cases, .. } => cases
                .iter_mut()
                .all(|c| strip_nested_return_exits(&mut c.body, lock, loop_depth + 1)),
            JavaStmt::Synchronized { body, .. } => {
                strip_nested_return_exits(body, lock, loop_depth)
            }
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                strip_nested_return_exits(body, lock, loop_depth)
                    && catches
                        .iter_mut()
                        .all(|c| strip_nested_return_exits(&mut c.body, lock, loop_depth))
                    && strip_nested_return_exits(finally, lock, loop_depth)
            }
            _ => true,
        };
        if !ok {
            return false;
        }
    }

    let mut i = 0;
    while i < stmts.len() {
        let needs_exit = match &stmts[i] {
            JavaStmt::Return(_) => true,
            JavaStmt::Break(None) | JavaStmt::Continue(None) => loop_depth == 0,
            JavaStmt::Break(Some(_)) | JavaStmt::Continue(Some(_)) => true,
            _ => false,
        };
        if needs_exit {
            if i == 0 || !is_monitor_exit(&stmts[i - 1], lock) {
                return false;
            }
            stmts.remove(i - 1);
            // `stmts[i - 1]` is now the exit statement; advance past it.
        } else {
            i += 1;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitor_call(marker: &str, lock: JavaExpr) -> JavaStmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: None,
            owner: None,
            name: marker.to_string(),
            args: vec![lock],
            is_super: false,
        })
    }

    fn work() -> JavaStmt {
        JavaStmt::Expr(JavaExpr::Invoke {
            receiver: None,
            owner: None,
            name: "work".to_string(),
            args: Vec::new(),
            is_super: false,
        })
    }

    #[test]
    fn recovers_synchronized_from_try_catch() {
        let lock = JavaExpr::Local("lock".to_string());
        let stmts = vec![
            monitor_call(MONITOR_ENTER_MARKER, lock.clone()),
            JavaStmt::Try {
                resources: Vec::new(),
                body: vec![work(), monitor_call(MONITOR_EXIT_MARKER, lock.clone())],
                catches: vec![CatchClause {
                    exc_types: vec![JavaType::from_descriptor("Ljava/lang/Throwable;")],
                    var_name: "t".to_string(),
                    body: vec![
                        monitor_call(MONITOR_EXIT_MARKER, lock.clone()),
                        JavaStmt::Throw(JavaExpr::Local("t".to_string())),
                    ],
                }],
                finally: Vec::new(),
            },
        ];

        let out = recover_synchronized(stmts);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0],
            JavaStmt::Synchronized {
                lock,
                body: vec![work()],
            }
        );
    }

    #[test]
    fn recovers_synchronized_from_try_finally() {
        let lock = JavaExpr::Local("lock".to_string());
        let stmts = vec![
            monitor_call(MONITOR_ENTER_MARKER, lock.clone()),
            JavaStmt::Try {
                resources: Vec::new(),
                body: vec![work()],
                catches: Vec::new(),
                finally: vec![monitor_call(MONITOR_EXIT_MARKER, lock.clone())],
            },
        ];

        let out = recover_synchronized(stmts);
        assert_eq!(
            out,
            vec![JavaStmt::Synchronized {
                lock,
                body: vec![work()],
            }]
        );
    }

    #[test]
    fn leaves_mismatched_lock_untouched() {
        let lock_a = JavaExpr::Local("a".to_string());
        let lock_b = JavaExpr::Local("b".to_string());
        let orig = vec![
            monitor_call(MONITOR_ENTER_MARKER, lock_a),
            JavaStmt::Try {
                resources: Vec::new(),
                body: vec![work(), monitor_call(MONITOR_EXIT_MARKER, lock_b.clone())],
                catches: vec![CatchClause {
                    exc_types: vec![JavaType::from_descriptor("Ljava/lang/Throwable;")],
                    var_name: "t".to_string(),
                    body: vec![
                        monitor_call(MONITOR_EXIT_MARKER, lock_b),
                        JavaStmt::Throw(JavaExpr::Local("t".to_string())),
                    ],
                }],
                finally: Vec::new(),
            },
        ];

        let out = recover_synchronized(orig.clone());
        assert_eq!(out, orig);
    }
}
