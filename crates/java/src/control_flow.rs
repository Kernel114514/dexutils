//! Post-structuring Java AST control-flow and expression cleanups.

use crate::ast::{BinaryOp, CatchClause, JavaExpr, JavaStmt, Literal, UnaryOp};

const MAX_FIXPOINT_ITERS: usize = 4;

/// Simplifies structured Java statements to a bounded fixed point.
///
/// Applies conservative, semantics-preserving rewrites:
/// - Nested `if (a) { if (b) { ... } }` (without `else`) to `if (a && b) { ... }`.
/// - Short-circuit `&&`/`||` folding and condition negation (including De Morgan).
/// - Flattening redundant `else` after unconditional abrupt exits and trailing
///   bare `return;` at the method top level.
/// - `while (true) { if (!cond) break; body; }` to `while (cond) { body; }`.
/// - Simple `init; while (cond) { body; step; }` to `for (init; cond; step) { body; }`
///   when no `continue` in `body` would skip `step`.
/// - Simple pure `if (c) { x = a; } else { x = b; }` to `x = c ? a : b;`.
/// - Compound assignments (`x = x + y` → `x += y`) and standalone `x = x ± 1` → `x++`/`x--`.
pub fn cleanup_control_flow(mut stmts: Vec<JavaStmt>) -> Vec<JavaStmt> {
    for _ in 0..MAX_FIXPOINT_ITERS {
        let next = cleanup_list(stmts.clone(), true);
        if next == stmts {
            break;
        }
        stmts = next;
    }
    stmts
}

fn cleanup_list(stmts: Vec<JavaStmt>, is_method_top: bool) -> Vec<JavaStmt> {
    // Pass 1: recurse and apply per-statement rewrites.
    let mut pass1: Vec<JavaStmt> = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let s = cleanup_stmt(stmt);
        // Flatten redundant `else` after unconditional abrupt exit in `then_body`.
        if let JavaStmt::If {
            cond,
            then_body,
            else_body,
        } = s
        {
            if !else_body.is_empty() && ends_unconditionally(&then_body) {
                pass1.push(JavaStmt::If {
                    cond,
                    then_body,
                    else_body: Vec::new(),
                });
                pass1.extend(else_body);
                continue;
            }
            pass1.push(JavaStmt::If {
                cond,
                then_body,
                else_body,
            });
            continue;
        }
        pass1.push(s);
    }

    // Pass 2: combine adjacent `init; while (cond) { body; step; }` into `for`.
    let mut out: Vec<JavaStmt> = Vec::with_capacity(pass1.len());
    let mut i = 0;
    while i < pass1.len() {
        if i + 1 < pass1.len()
            && let Some(for_stmt) = try_fold_while_to_for(&pass1[i], &pass1[i + 1])
        {
            out.push(for_stmt);
            i += 2;
            continue;
        }
        out.push(pass1[i].clone());
        i += 1;
    }

    // Pass 3: strip trailing bare `return;` at the top level of a void method.
    if is_method_top && matches!(out.last(), Some(JavaStmt::Return(None))) {
        out.pop();
    }

    out
}

fn cleanup_stmt(stmt: JavaStmt) -> JavaStmt {
    match stmt {
        JavaStmt::Block { label, stmts } => JavaStmt::Block {
            label,
            stmts: cleanup_list(stmts, false),
        },
        JavaStmt::Expr(expr) => JavaStmt::Expr(simplify_stmt_expr(expr)),
        JavaStmt::VarDecl {
            ty,
            name,
            is_final,
            init,
        } => JavaStmt::VarDecl {
            ty,
            name,
            is_final,
            init: init.map(simplify_expr),
        },
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let cond = simplify_expr(cond);
            let then_body = cleanup_list(then_body, false);
            let else_body = cleanup_list(else_body, false);
            simplify_if(cond, then_body, else_body)
        }
        JavaStmt::While { label, cond, body } => {
            let cond = simplify_expr(cond);
            let body = cleanup_list(body, false);
            simplify_while(label, cond, body)
        }
        JavaStmt::DoWhile { label, body, cond } => JavaStmt::DoWhile {
            label,
            body: cleanup_list(body, false),
            cond: simplify_expr(cond),
        },
        JavaStmt::For {
            label,
            init,
            cond,
            step,
            body,
        } => JavaStmt::For {
            label,
            init: cleanup_list(init, false),
            cond: cond.map(simplify_expr),
            step: step.into_iter().map(simplify_stmt_expr).collect(),
            body: cleanup_list(body, false),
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
            iterable: simplify_expr(iterable),
            body: cleanup_list(body, false),
        },
        JavaStmt::Switch {
            label,
            expr,
            mut cases,
        } => {
            for c in &mut cases {
                let body = std::mem::take(&mut c.body);
                c.body = cleanup_list(body, false);
            }
            JavaStmt::Switch {
                label,
                expr: simplify_expr(expr),
                cases,
            }
        }
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => JavaStmt::Try {
            resources,
            body: cleanup_list(body, false),
            catches: catches
                .into_iter()
                .map(|c| CatchClause {
                    exc_types: c.exc_types,
                    var_name: c.var_name,
                    body: cleanup_list(c.body, false),
                })
                .collect(),
            finally: cleanup_list(finally, false),
        },
        JavaStmt::Synchronized { lock, body } => JavaStmt::Synchronized {
            lock: simplify_expr(lock),
            body: cleanup_list(body, false),
        },
        JavaStmt::Return(expr) => JavaStmt::Return(expr.map(simplify_expr)),
        JavaStmt::Throw(expr) => JavaStmt::Throw(simplify_expr(expr)),
        JavaStmt::Assert { cond, message } => JavaStmt::Assert {
            cond: simplify_expr(cond),
            message: message.map(simplify_expr),
        },
        other => other,
    }
}

fn simplify_if(cond: JavaExpr, then_body: Vec<JavaStmt>, else_body: Vec<JavaStmt>) -> JavaStmt {
    // `if (a) { if (b) { X } }` -> `if (a && b) { X }` (only without any `else`).
    if else_body.is_empty()
        && then_body.len() == 1
        && let JavaStmt::If {
            cond: inner_cond,
            then_body: inner_then,
            else_body: inner_else,
        } = &then_body[0]
        && inner_else.is_empty()
    {
        return JavaStmt::If {
            cond: simplify_expr(JavaExpr::Binary {
                op: BinaryOp::LogAnd,
                lhs: Box::new(cond),
                rhs: Box::new(inner_cond.clone()),
            }),
            then_body: inner_then.clone(),
            else_body: Vec::new(),
        };
    }

    // `if (c) { x = a; } else { x = b; }` -> `x = c ? a : b;` (pure expressions only).
    if then_body.len() == 1
        && else_body.len() == 1
        && let (
            JavaStmt::Expr(JavaExpr::Assign {
                target: t1,
                op: None,
                value: v1,
            }),
            JavaStmt::Expr(JavaExpr::Assign {
                target: t2,
                op: None,
                value: v2,
            }),
        ) = (&then_body[0], &else_body[0])
        && t1 == t2
        && is_simple_assign_target(t1)
        && is_pure_expr(&cond)
        && is_pure_expr(v1)
        && is_pure_expr(v2)
    {
        return JavaStmt::Expr(JavaExpr::Assign {
            target: t1.clone(),
            op: None,
            value: Box::new(JavaExpr::Ternary {
                cond: Box::new(cond),
                then_expr: v1.clone(),
                else_expr: v2.clone(),
            }),
        });
    }

    JavaStmt::If {
        cond,
        then_body,
        else_body,
    }
}

fn simplify_while(label: Option<String>, cond: JavaExpr, body: Vec<JavaStmt>) -> JavaStmt {
    // `while (true) { if (!cond) { break; } rest... }` -> `while (cond) { rest... }`
    if matches!(cond, JavaExpr::Lit(Literal::Boolean(true)))
        && let Some(JavaStmt::If {
            cond: guard,
            then_body,
            else_body,
        }) = body.first()
        && else_body.is_empty()
        && then_body.len() == 1
        && matches!(&then_body[0], JavaStmt::Break(None))
    {
        let new_cond = negate_cond(guard.clone());
        return JavaStmt::While {
            label,
            cond: new_cond,
            body: body[1..].to_vec(),
        };
    }

    JavaStmt::While { label, cond, body }
}

fn try_fold_while_to_for(init_stmt: &JavaStmt, while_stmt: &JavaStmt) -> Option<JavaStmt> {
    let JavaStmt::While {
        label: None,
        cond,
        body,
    } = while_stmt
    else {
        return None;
    };
    if matches!(cond, JavaExpr::Lit(Literal::Boolean(true))) || body.len() < 2 {
        return None;
    }

    let is_simple_init = matches!(
        init_stmt,
        JavaStmt::VarDecl { .. } | JavaStmt::Expr(JavaExpr::Assign { .. })
    );
    if !is_simple_init {
        return None;
    }

    let Some(JavaStmt::Expr(step_expr)) = body.last() else {
        return None;
    };
    let is_simple_step = matches!(
        step_expr,
        JavaExpr::Assign { .. }
            | JavaExpr::Unary {
                op: UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec,
                ..
            }
    );
    if !is_simple_step {
        return None;
    }

    let inner_body = &body[..body.len() - 1];
    // Never hoist `step` into `for` header if any `continue` in `inner_body`
    // would skip `step`!
    if contains_continue_targeting_loop(inner_body, 0) {
        return None;
    }

    Some(JavaStmt::For {
        label: None,
        init: vec![init_stmt.clone()],
        cond: Some(cond.clone()),
        step: vec![step_expr.clone()],
        body: inner_body.to_vec(),
    })
}

fn contains_continue_targeting_loop(stmts: &[JavaStmt], nested_loop_depth: usize) -> bool {
    for stmt in stmts {
        let found = match stmt {
            JavaStmt::Continue(None) => nested_loop_depth == 0,
            JavaStmt::Continue(Some(_)) => true,
            JavaStmt::Block { stmts: inner, .. } => {
                contains_continue_targeting_loop(inner, nested_loop_depth)
            }
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                contains_continue_targeting_loop(then_body, nested_loop_depth)
                    || contains_continue_targeting_loop(else_body, nested_loop_depth)
            }
            JavaStmt::While { body, .. }
            | JavaStmt::DoWhile { body, .. }
            | JavaStmt::For { body, .. }
            | JavaStmt::ForEach { body, .. } => {
                contains_continue_targeting_loop(body, nested_loop_depth + 1)
            }
            JavaStmt::Switch { cases, .. } => cases
                .iter()
                .any(|c| contains_continue_targeting_loop(&c.body, nested_loop_depth)),
            JavaStmt::Synchronized { body, .. } => {
                contains_continue_targeting_loop(body, nested_loop_depth)
            }
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                contains_continue_targeting_loop(body, nested_loop_depth)
                    || catches
                        .iter()
                        .any(|c| contains_continue_targeting_loop(&c.body, nested_loop_depth))
                    || contains_continue_targeting_loop(finally, nested_loop_depth)
            }
            _ => false,
        };
        if found {
            return true;
        }
    }
    false
}

/// Simplifies a standalone expression statement, including compound assignments
/// (`x = x + y` → `x += y`) and `x = x ± 1` → `x++` / `x--`.
fn simplify_stmt_expr(expr: JavaExpr) -> JavaExpr {
    let expr = simplify_expr(expr);
    if let JavaExpr::Assign {
        target,
        op: None,
        value,
    } = expr
    {
        if is_simple_assign_target(&target)
            && let JavaExpr::Binary { op, lhs, rhs } = value.as_ref()
            && lhs.as_ref() == target.as_ref()
            && is_compound_assignable(*op)
        {
            if *op == BinaryOp::Add && matches!(rhs.as_ref(), JavaExpr::Lit(Literal::Int(1))) {
                return JavaExpr::Unary {
                    op: UnaryOp::PostInc,
                    expr: target,
                };
            }
            if *op == BinaryOp::Sub && matches!(rhs.as_ref(), JavaExpr::Lit(Literal::Int(1))) {
                return JavaExpr::Unary {
                    op: UnaryOp::PostDec,
                    expr: target,
                };
            }
            return JavaExpr::Assign {
                target,
                op: Some(*op),
                value: rhs.clone(),
            };
        }
        return JavaExpr::Assign {
            target,
            op: None,
            value,
        };
    }
    expr
}

fn simplify_expr(expr: JavaExpr) -> JavaExpr {
    match expr {
        JavaExpr::Unary {
            op: UnaryOp::LogNot,
            expr,
        } => negate_cond(simplify_expr(*expr)),
        JavaExpr::Unary { op, expr } => JavaExpr::Unary {
            op,
            expr: Box::new(simplify_expr(*expr)),
        },
        JavaExpr::Binary { op, lhs, rhs } => {
            let lhs = simplify_expr(*lhs);
            let rhs = simplify_expr(*rhs);
            match op {
                BinaryOp::LogAnd => {
                    if matches!(lhs, JavaExpr::Lit(Literal::Boolean(true))) {
                        return rhs;
                    }
                    if matches!(rhs, JavaExpr::Lit(Literal::Boolean(true))) {
                        return lhs;
                    }
                    JavaExpr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }
                }
                BinaryOp::LogOr => {
                    if matches!(lhs, JavaExpr::Lit(Literal::Boolean(false))) {
                        return rhs;
                    }
                    if matches!(rhs, JavaExpr::Lit(Literal::Boolean(false))) {
                        return lhs;
                    }
                    JavaExpr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }
                }
                _ => JavaExpr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            }
        }
        JavaExpr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => JavaExpr::Ternary {
            cond: Box::new(simplify_expr(*cond)),
            then_expr: Box::new(simplify_expr(*then_expr)),
            else_expr: Box::new(simplify_expr(*else_expr)),
        },
        JavaExpr::Assign { target, op, value } => JavaExpr::Assign {
            target: Box::new(simplify_expr(*target)),
            op,
            value: Box::new(simplify_expr(*value)),
        },
        JavaExpr::Cast { ty, expr } => JavaExpr::Cast {
            ty,
            expr: Box::new(simplify_expr(*expr)),
        },
        JavaExpr::InstanceOf { expr, ty } => JavaExpr::InstanceOf {
            expr: Box::new(simplify_expr(*expr)),
            ty,
        },
        JavaExpr::Field {
            receiver,
            owner,
            name,
        } => JavaExpr::Field {
            receiver: receiver.map(|r| Box::new(simplify_expr(*r))),
            owner,
            name,
        },
        JavaExpr::ArrayAccess { array, index } => JavaExpr::ArrayAccess {
            array: Box::new(simplify_expr(*array)),
            index: Box::new(simplify_expr(*index)),
        },
        JavaExpr::ArrayLength(arr) => JavaExpr::ArrayLength(Box::new(simplify_expr(*arr))),
        JavaExpr::New { ty, args } => JavaExpr::New {
            ty,
            args: args.into_iter().map(simplify_expr).collect(),
        },
        JavaExpr::NewArray { elem_type, size } => JavaExpr::NewArray {
            elem_type,
            size: Box::new(simplify_expr(*size)),
        },
        JavaExpr::ArrayInit {
            elem_type,
            elements,
        } => JavaExpr::ArrayInit {
            elem_type,
            elements: elements.into_iter().map(simplify_expr).collect(),
        },
        JavaExpr::Invoke {
            receiver,
            owner,
            name,
            args,
            is_super,
        } => JavaExpr::Invoke {
            receiver: receiver.map(|r| Box::new(simplify_expr(*r))),
            owner,
            name,
            args: args.into_iter().map(simplify_expr).collect(),
            is_super,
        },
        other => other,
    }
}

fn negate_cond(expr: JavaExpr) -> JavaExpr {
    match expr {
        JavaExpr::Lit(Literal::Boolean(b)) => JavaExpr::Lit(Literal::Boolean(!b)),
        JavaExpr::Unary {
            op: UnaryOp::LogNot,
            expr,
        } => *expr,
        JavaExpr::Binary { op, lhs, rhs } => match op {
            BinaryOp::Eq => JavaExpr::Binary {
                op: BinaryOp::Ne,
                lhs,
                rhs,
            },
            BinaryOp::Ne => JavaExpr::Binary {
                op: BinaryOp::Eq,
                lhs,
                rhs,
            },
            BinaryOp::Lt => JavaExpr::Binary {
                op: BinaryOp::Ge,
                lhs,
                rhs,
            },
            BinaryOp::Ge => JavaExpr::Binary {
                op: BinaryOp::Lt,
                lhs,
                rhs,
            },
            BinaryOp::Gt => JavaExpr::Binary {
                op: BinaryOp::Le,
                lhs,
                rhs,
            },
            BinaryOp::Le => JavaExpr::Binary {
                op: BinaryOp::Gt,
                lhs,
                rhs,
            },
            BinaryOp::LogAnd => JavaExpr::Binary {
                op: BinaryOp::LogOr,
                lhs: Box::new(negate_cond(*lhs)),
                rhs: Box::new(negate_cond(*rhs)),
            },
            BinaryOp::LogOr => JavaExpr::Binary {
                op: BinaryOp::LogAnd,
                lhs: Box::new(negate_cond(*lhs)),
                rhs: Box::new(negate_cond(*rhs)),
            },
            other => JavaExpr::Unary {
                op: UnaryOp::LogNot,
                expr: Box::new(JavaExpr::Binary {
                    op: other,
                    lhs,
                    rhs,
                }),
            },
        },
        other => JavaExpr::Unary {
            op: UnaryOp::LogNot,
            expr: Box::new(other),
        },
    }
}

fn is_compound_assignable(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Ushr
    )
}

fn is_simple_assign_target(expr: &JavaExpr) -> bool {
    match expr {
        JavaExpr::Local(_) => true,
        JavaExpr::Field { receiver: None, .. } => true,
        JavaExpr::Field {
            receiver: Some(r), ..
        } => matches!(r.as_ref(), JavaExpr::This | JavaExpr::Local(_)),
        _ => false,
    }
}

fn is_pure_expr(expr: &JavaExpr) -> bool {
    match expr {
        JavaExpr::Lit(_) | JavaExpr::Local(_) | JavaExpr::This | JavaExpr::Super => true,
        JavaExpr::Unary {
            op: UnaryOp::Neg | UnaryOp::BitNot | UnaryOp::LogNot,
            expr,
        } => is_pure_expr(expr),
        JavaExpr::Binary { op, lhs, rhs } => {
            !matches!(op, BinaryOp::Div | BinaryOp::Rem) && is_pure_expr(lhs) && is_pure_expr(rhs)
        }
        JavaExpr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => is_pure_expr(cond) && is_pure_expr(then_expr) && is_pure_expr(else_expr),
        JavaExpr::Cast { expr, .. } | JavaExpr::InstanceOf { expr, .. } => is_pure_expr(expr),
        _ => false,
    }
}

fn ends_unconditionally(stmts: &[JavaStmt]) -> bool {
    matches!(
        stmts.last(),
        Some(JavaStmt::Return(_) | JavaStmt::Throw(_) | JavaStmt::Break(_) | JavaStmt::Continue(_))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::JavaType;

    fn local(name: &str) -> JavaExpr {
        JavaExpr::Local(name.to_string())
    }

    fn int_lit(n: i32) -> JavaExpr {
        JavaExpr::Lit(Literal::Int(n))
    }

    #[test]
    fn merges_nested_ifs_without_else() {
        let stmts = vec![JavaStmt::If {
            cond: local("a"),
            then_body: vec![JavaStmt::If {
                cond: local("b"),
                then_body: vec![JavaStmt::Return(Some(int_lit(1)))],
                else_body: Vec::new(),
            }],
            else_body: Vec::new(),
        }];

        let out = cleanup_control_flow(stmts);
        assert_eq!(
            out,
            vec![JavaStmt::If {
                cond: JavaExpr::Binary {
                    op: BinaryOp::LogAnd,
                    lhs: Box::new(local("a")),
                    rhs: Box::new(local("b")),
                },
                then_body: vec![JavaStmt::Return(Some(int_lit(1)))],
                else_body: Vec::new(),
            }]
        );
    }

    #[test]
    fn simplifies_negated_comparisons_and_de_morgan() {
        let stmts = vec![JavaStmt::If {
            cond: JavaExpr::Unary {
                op: UnaryOp::LogNot,
                expr: Box::new(JavaExpr::Binary {
                    op: BinaryOp::LogAnd,
                    lhs: Box::new(JavaExpr::Binary {
                        op: BinaryOp::Eq,
                        lhs: Box::new(local("a")),
                        rhs: Box::new(local("b")),
                    }),
                    rhs: Box::new(local("c")),
                }),
            },
            then_body: Vec::new(),
            else_body: Vec::new(),
        }];

        let out = cleanup_control_flow(stmts);
        match &out[0] {
            JavaStmt::If { cond, .. } => {
                assert_eq!(
                    cond,
                    &JavaExpr::Binary {
                        op: BinaryOp::LogOr,
                        lhs: Box::new(JavaExpr::Binary {
                            op: BinaryOp::Ne,
                            lhs: Box::new(local("a")),
                            rhs: Box::new(local("b")),
                        }),
                        rhs: Box::new(JavaExpr::Unary {
                            op: UnaryOp::LogNot,
                            expr: Box::new(local("c")),
                        }),
                    }
                );
            }
            other => panic!("expected if, got {other:?}"),
        }
    }

    #[test]
    fn flattens_redundant_else_and_strips_trailing_return() {
        let stmts = vec![JavaStmt::If {
            cond: local("c"),
            then_body: vec![JavaStmt::Return(None)],
            else_body: vec![JavaStmt::Expr(local("x")), JavaStmt::Return(None)],
        }];

        let out = cleanup_control_flow(stmts);
        assert_eq!(
            out,
            vec![
                JavaStmt::If {
                    cond: local("c"),
                    then_body: vec![JavaStmt::Return(None)],
                    else_body: Vec::new(),
                },
                JavaStmt::Expr(local("x")),
            ]
        );
    }

    #[test]
    fn converts_while_true_and_folds_for_loop() {
        let stmts = vec![
            JavaStmt::VarDecl {
                ty: JavaType::Int,
                name: "i".to_string(),
                is_final: false,
                init: Some(int_lit(0)),
            },
            JavaStmt::While {
                label: None,
                cond: JavaExpr::Lit(Literal::Boolean(true)),
                body: vec![
                    JavaStmt::If {
                        cond: JavaExpr::Binary {
                            op: BinaryOp::Ge,
                            lhs: Box::new(local("i")),
                            rhs: Box::new(int_lit(10)),
                        },
                        then_body: vec![JavaStmt::Break(None)],
                        else_body: Vec::new(),
                    },
                    JavaStmt::Expr(JavaExpr::Invoke {
                        receiver: None,
                        owner: None,
                        name: "body".to_string(),
                        args: vec![local("i")],
                        is_super: false,
                    }),
                    JavaStmt::Expr(JavaExpr::Assign {
                        target: Box::new(local("i")),
                        op: None,
                        value: Box::new(JavaExpr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(local("i")),
                            rhs: Box::new(int_lit(1)),
                        }),
                    }),
                ],
            },
        ];

        let out = cleanup_control_flow(stmts);
        assert_eq!(out.len(), 1);
        match &out[0] {
            JavaStmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                assert_eq!(init.len(), 1);
                assert_eq!(
                    cond,
                    &Some(JavaExpr::Binary {
                        op: BinaryOp::Lt,
                        lhs: Box::new(local("i")),
                        rhs: Box::new(int_lit(10)),
                    })
                );
                assert_eq!(
                    step,
                    &vec![JavaExpr::Unary {
                        op: UnaryOp::PostInc,
                        expr: Box::new(local("i")),
                    }]
                );
                assert_eq!(body.len(), 1);
            }
            other => panic!("expected for loop, got {other:?}"),
        }
    }

    #[test]
    fn skips_for_fold_when_continue_present() {
        let stmts = vec![
            JavaStmt::VarDecl {
                ty: JavaType::Int,
                name: "i".to_string(),
                is_final: false,
                init: Some(int_lit(0)),
            },
            JavaStmt::While {
                label: None,
                cond: JavaExpr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(local("i")),
                    rhs: Box::new(int_lit(10)),
                },
                body: vec![
                    JavaStmt::Continue(None),
                    JavaStmt::Expr(JavaExpr::Assign {
                        target: Box::new(local("i")),
                        op: None,
                        value: Box::new(JavaExpr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(local("i")),
                            rhs: Box::new(int_lit(1)),
                        }),
                    }),
                ],
            },
        ];

        let out = cleanup_control_flow(stmts);
        assert_eq!(out.len(), 2);
        assert!(matches!(&out[1], JavaStmt::While { .. }));
    }

    #[test]
    fn folds_ternary_and_compound_assign() {
        let stmts = vec![
            JavaStmt::If {
                cond: local("flag"),
                then_body: vec![JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(local("x")),
                    op: None,
                    value: Box::new(int_lit(1)),
                })],
                else_body: vec![JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(local("x")),
                    op: None,
                    value: Box::new(int_lit(2)),
                })],
            },
            JavaStmt::Expr(JavaExpr::Assign {
                target: Box::new(local("x")),
                op: None,
                value: Box::new(JavaExpr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(local("x")),
                    rhs: Box::new(int_lit(5)),
                }),
            }),
        ];

        let out = cleanup_control_flow(stmts);
        assert_eq!(
            out,
            vec![
                JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(local("x")),
                    op: None,
                    value: Box::new(JavaExpr::Ternary {
                        cond: Box::new(local("flag")),
                        then_expr: Box::new(int_lit(1)),
                        else_expr: Box::new(int_lit(2)),
                    }),
                }),
                JavaStmt::Expr(JavaExpr::Assign {
                    target: Box::new(local("x")),
                    op: Some(BinaryOp::Add),
                    value: Box::new(int_lit(5)),
                }),
            ]
        );
    }
}
