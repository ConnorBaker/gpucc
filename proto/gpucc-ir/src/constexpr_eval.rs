//! Clean-Room C++17/20 `constexpr` Compile-Time Evaluator, NTTP Solver,
//! `static_assert` Checker, and `if constexpr` Branch Pruner.
//!
//! Evaluates compile-time C++17 expressions and imperative/recursive `constexpr` functions
//! with deterministic integer width semantics, step-budget & recursion-depth safety guards,
//! variadic C++17 fold expressions (`(xs + ...)`, `(... * xs)`, `(init + ... + xs)`),
//! `static constexpr` struct/template members, and `static_assert` diagnostics.

use rustc_hash::FxHashMap;
use std::collections::HashMap;

/// Exact C++ integer width and signedness for `constexpr` arithmetic & NTTP values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstIntKind {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

impl ConstIntKind {
    #[inline]
    pub fn is_unsigned(self) -> bool {
        matches!(self, Self::Bool | Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    #[inline]
    pub fn bit_width(self) -> u32 {
        match self {
            Self::Bool => 1,
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 => 32,
            Self::I64 | Self::U64 => 64,
        }
    }

    /// Normalize an `i128` value to the exact bit width & signedness of `self`.
    #[inline]
    pub fn normalize(self, v: i128) -> i128 {
        match self {
            Self::Bool => i128::from(v != 0),
            Self::I8 => i128::from(v as i8),
            Self::U8 => i128::from(v as u8),
            Self::I16 => i128::from(v as i16),
            Self::U16 => i128::from(v as u16),
            Self::I32 => i128::from(v as i32),
            Self::U32 => i128::from(v as u32),
            Self::I64 => i128::from(v as i64),
            Self::U64 => i128::from(v as u64),
        }
    }

    /// Usual C++ integer promotion + binary arithmetic conversion rank.
    pub fn common_arith_type(a: Self, b: Self) -> Self {
        let promote = |k: Self| match k {
            Self::Bool | Self::I8 | Self::U8 | Self::I16 | Self::U16 => Self::I32,
            other => other,
        };
        let pa = promote(a);
        let pb = promote(b);
        if pa == pb {
            return pa;
        }
        match (pa, pb) {
            (Self::U64, _) | (_, Self::U64) => Self::U64,
            (Self::I64, Self::U32) | (Self::U32, Self::I64) => Self::I64,
            (Self::I64, _) | (_, Self::I64) => Self::I64,
            (Self::U32, _) | (_, Self::U32) => Self::U32,
            _ => Self::I32,
        }
    }
}

/// Compile-time evaluated C++17 `constexpr` value.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstVal {
    Void,
    Bool(bool),
    Int {
        val: i128,
        kind: ConstIntKind,
    },
    Float(f32),
    Struct {
        type_name: String,
        fields: Vec<(String, ConstVal)>,
    },
}

impl ConstVal {
    #[inline]
    pub fn i32(v: i32) -> Self {
        Self::Int {
            val: i128::from(v),
            kind: ConstIntKind::I32,
        }
    }

    #[inline]
    pub fn i64(v: i64) -> Self {
        Self::Int {
            val: i128::from(v),
            kind: ConstIntKind::I64,
        }
    }

    #[inline]
    pub fn u64(v: u64) -> Self {
        Self::Int {
            val: i128::from(v),
            kind: ConstIntKind::U64,
        }
    }

    #[inline]
    pub fn typed_int(val: i128, kind: ConstIntKind) -> Self {
        if kind == ConstIntKind::Bool {
            Self::Bool(val != 0)
        } else {
            Self::Int {
                val: kind.normalize(val),
                kind,
            }
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            Self::Int { val, .. } => Ok(*val != 0),
            Self::Float(f) => Ok(*f != 0.0),
            other => Err(format!(
                "cannot convert `{other:?}` to boolean in constexpr context"
            )),
        }
    }

    pub fn as_i128(&self) -> Result<i128, String> {
        match self {
            Self::Bool(b) => Ok(i128::from(*b)),
            Self::Int { val, .. } => Ok(*val),
            Self::Float(f) => Ok(*f as i128),
            other => Err(format!(
                "expected integral constexpr value, got `{other:?}`"
            )),
        }
    }

    pub fn as_i64(&self) -> Result<i64, String> {
        Ok(self.as_i128()? as i64)
    }

    pub fn as_f32(&self) -> Result<f32, String> {
        match self {
            Self::Float(f) => Ok(*f),
            Self::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Self::Int { val, .. } => Ok(*val as f32),
            other => Err(format!(
                "expected arithmetic constexpr value, got `{other:?}`"
            )),
        }
    }

    pub fn int_kind(&self) -> Option<ConstIntKind> {
        match self {
            Self::Bool(_) => Some(ConstIntKind::Bool),
            Self::Int { kind, .. } => Some(*kind),
            _ => None,
        }
    }

    pub fn cast_to_int(&self, target: ConstIntKind) -> Result<Self, String> {
        let raw = match self {
            Self::Bool(b) => i128::from(*b),
            Self::Int { val, .. } => *val,
            Self::Float(f) => *f as i128,
            other => {
                return Err(format!(
                    "cannot cast `{other:?}` to integral type in constexpr"
                ))
            }
        };
        Ok(Self::typed_int(raw, target))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstUnaryOp {
    Plus,
    Neg,
    BitNot,
    LogNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LogAnd,
    LogOr,
    Comma,
}

impl ConstBinOp {
    /// Identity value for C++17 unary fold over an empty parameter pack `[temp.variadic]/9`.
    pub fn empty_fold_identity(self) -> Result<ConstVal, String> {
        match self {
            Self::LogAnd => Ok(ConstVal::Bool(true)),
            Self::LogOr => Ok(ConstVal::Bool(false)),
            Self::Comma => Ok(ConstVal::Void),
            // Convenient algebraic extensions for 0-arity numeric folds in CuTe tuple helpers:
            Self::Add => Ok(ConstVal::i32(0)),
            Self::Mul => Ok(ConstVal::i32(1)),
            Self::BitOr | Self::BitXor => Ok(ConstVal::i32(0)),
            Self::BitAnd => Ok(ConstVal::i32(-1)),
            other => Err(format!(
                "unary fold expression with `{other:?}` over empty parameter pack has no identity"
            )),
        }
    }
}

/// Pure compile-time expression tree evaluated by `ConstEnv`.
#[derive(Clone, Debug)]
pub enum ConstExpr {
    Lit(ConstVal),
    Var(String),
    Unary {
        op: ConstUnaryOp,
        arg: Box<ConstExpr>,
    },
    Binary {
        op: ConstBinOp,
        lhs: Box<ConstExpr>,
        rhs: Box<ConstExpr>,
    },
    Ternary {
        cond: Box<ConstExpr>,
        then_expr: Box<ConstExpr>,
        else_expr: Box<ConstExpr>,
    },
    CastInt {
        arg: Box<ConstExpr>,
        kind: ConstIntKind,
    },
    CastFloat(Box<ConstExpr>),
    CastBool(Box<ConstExpr>),
    Field {
        base: Box<ConstExpr>,
        field: String,
    },
    StructInit {
        type_name: String,
        fields: Vec<(String, ConstExpr)>,
    },
    Call {
        callee: String,
        args: Vec<ConstExpr>,
    },
    MethodCall {
        base: Box<ConstExpr>,
        callee: String,
        args: Vec<ConstExpr>,
    },
    /// C++17 unary fold expression `(pack op ...)` (`is_right_fold = true`) or `(... op pack)`.
    FoldUnary {
        op: ConstBinOp,
        elems: Vec<ConstExpr>,
        is_right_fold: bool,
    },
    /// C++17 binary fold expression `(pack op ... op init)` (`is_right_fold = true`) or `(init op ... op pack)`.
    FoldBinary {
        op: ConstBinOp,
        init: Box<ConstExpr>,
        elems: Vec<ConstExpr>,
        is_right_fold: bool,
    },
}

/// Pure compile-time statement tree supporting C++14/17/20 imperative & recursive `constexpr` functions.
#[derive(Clone, Debug)]
pub enum ConstStmt {
    VarDecl {
        name: String,
        kind: Option<ConstIntKind>,
        init: Option<ConstExpr>,
    },
    Assign {
        name: String,
        op: Option<ConstBinOp>,
        value: ConstExpr,
    },
    FieldAssign {
        var_name: String,
        field: String,
        op: Option<ConstBinOp>,
        value: ConstExpr,
    },
    Expr(ConstExpr),
    Block(Vec<ConstStmt>),
    If {
        cond: ConstExpr,
        then_body: Vec<ConstStmt>,
        else_body: Vec<ConstStmt>,
    },
    While {
        cond: ConstExpr,
        body: Vec<ConstStmt>,
    },
    For {
        init: Option<Box<ConstStmt>>,
        cond: Option<ConstExpr>,
        step: Option<Box<ConstStmt>>,
        body: Vec<ConstStmt>,
    },
    StaticAssert {
        cond: ConstExpr,
        message: String,
    },
    Return(Option<ConstExpr>),
    /// `break;` out of the innermost enclosing `While` / `For`.
    Break,
    /// `continue;` the innermost enclosing `While` / `For` (a `For` still runs its `step`).
    Continue,
}

/// How a `constexpr` statement left its enclosing block when it did not simply fall through.
enum ConstFlow {
    Break,
    Continue,
    Return(ConstVal),
}

/// Registered `constexpr` function or method definition.
#[derive(Clone, Debug)]
pub struct ConstFuncDef {
    pub symbol: String,
    pub params: Vec<(String, Option<ConstIntKind>)>,
    pub has_this: bool,
    pub ret_int_kind: Option<ConstIntKind>,
    pub body: Vec<ConstStmt>,
}

/// Environment for compile-time C++17/20 `constexpr` evaluation.
#[derive(Clone, Debug)]
pub struct ConstEnv {
    /// Global, namespace-scoped, and `static constexpr` class member constants (`"ns::kVal"`, `"Size<Shape<4,8>>::value"`).
    pub constants: FxHashMap<String, ConstVal>,
    /// `constexpr` functions keyed by canonical/mangled symbol name (plus unmangled lookup alias when unambiguous).
    pub funcs: FxHashMap<String, ConstFuncDef>,
    /// Maximum evaluation steps per top-level `constexpr` query (guards infinite loops).
    pub max_steps: usize,
    /// Maximum call recursion depth (guards infinite recursion).
    pub max_depth: usize,
}

impl Default for ConstEnv {
    fn default() -> Self {
        Self::new()
    }
}

struct EvalBudget {
    steps_left: usize,
    depth: usize,
    max_depth: usize,
}

impl EvalBudget {
    #[inline]
    fn tick(&mut self) -> Result<(), String> {
        if self.steps_left == 0 {
            return Err("constexpr evaluation exceeded maximum step budget".to_string());
        }
        self.steps_left -= 1;
        Ok(())
    }
}

impl ConstEnv {
    pub fn new() -> Self {
        Self {
            constants: FxHashMap::default(),
            funcs: FxHashMap::default(),
            max_steps: 200_000,
            max_depth: 128,
        }
    }

    pub fn insert_const(&mut self, key: impl Into<String>, val: ConstVal) {
        self.constants.insert(key.into(), val);
    }

    pub fn get_const(&self, key: &str) -> Option<&ConstVal> {
        self.constants.get(key)
    }

    pub fn register_func(&mut self, def: ConstFuncDef) {
        self.funcs.insert(def.symbol.clone(), def);
    }

    /// Evaluate a compile-time `ConstExpr` with optional local `constexpr` bindings.
    /// Borrow any hasher so frontend-owned locals need no conversion or copying;
    /// the evaluator's own environments and call frames use `FxHashMap`.
    pub fn eval_expr(
        &self,
        expr: &ConstExpr,
        locals: &HashMap<String, ConstVal, impl std::hash::BuildHasher>,
    ) -> Result<ConstVal, String> {
        let mut budget = EvalBudget {
            steps_left: self.max_steps,
            depth: 0,
            max_depth: self.max_depth,
        };
        self.eval_expr_inner(expr, locals, &mut budget)
    }

    /// Invoke a registered `constexpr` function directly with concrete `ConstVal` arguments.
    pub fn eval_call(&self, callee: &str, args: &[ConstVal]) -> Result<ConstVal, String> {
        let mut budget = EvalBudget {
            steps_left: self.max_steps,
            depth: 0,
            max_depth: self.max_depth,
        };
        self.invoke_func(callee, None, args, &mut budget)
    }

    /// Check `static_assert(cond, message)` at compile time, returning `Err(...)` if `cond` is `false`.
    pub fn eval_static_assert(
        &self,
        cond: &ConstExpr,
        message: &str,
        locals: &HashMap<String, ConstVal, impl std::hash::BuildHasher>,
    ) -> Result<(), String> {
        let val = self.eval_expr(cond, locals)?;
        if val.as_bool()? {
            Ok(())
        } else if message.is_empty() {
            Err("static_assert failed".to_string())
        } else {
            Err(format!("static_assert failed: {message}"))
        }
    }

    /// Evaluate `if constexpr (cond)` condition at compile time to `true` (take `then`) or `false` (take `else`).
    pub fn eval_if_constexpr(
        &self,
        cond: &ConstExpr,
        locals: &HashMap<String, ConstVal, impl std::hash::BuildHasher>,
    ) -> Result<bool, String> {
        self.eval_expr(cond, locals)?.as_bool()
    }

    fn eval_expr_inner(
        &self,
        expr: &ConstExpr,
        locals: &HashMap<String, ConstVal, impl std::hash::BuildHasher>,
        budget: &mut EvalBudget,
    ) -> Result<ConstVal, String> {
        budget.tick()?;
        match expr {
            ConstExpr::Lit(v) => Ok(v.clone()),
            ConstExpr::Var(name) => {
                if let Some(v) = locals.get(name) {
                    Ok(v.clone())
                } else if let Some(v) = self.constants.get(name) {
                    Ok(v.clone())
                } else {
                    Err(format!("identifier `{name}` is not a constexpr constant"))
                }
            }
            ConstExpr::Unary { op, arg } => {
                let v = self.eval_expr_inner(arg, locals, budget)?;
                eval_unary(*op, v)
            }
            ConstExpr::Binary { op, lhs, rhs } => {
                // Short-circuit `&&`, `||`, and `,`!
                match op {
                    ConstBinOp::LogAnd => {
                        let l = self.eval_expr_inner(lhs, locals, budget)?.as_bool()?;
                        if !l {
                            return Ok(ConstVal::Bool(false));
                        }
                        let r = self.eval_expr_inner(rhs, locals, budget)?.as_bool()?;
                        return Ok(ConstVal::Bool(r));
                    }
                    ConstBinOp::LogOr => {
                        let l = self.eval_expr_inner(lhs, locals, budget)?.as_bool()?;
                        if l {
                            return Ok(ConstVal::Bool(true));
                        }
                        let r = self.eval_expr_inner(rhs, locals, budget)?.as_bool()?;
                        return Ok(ConstVal::Bool(r));
                    }
                    ConstBinOp::Comma => {
                        let _ = self.eval_expr_inner(lhs, locals, budget)?;
                        return self.eval_expr_inner(rhs, locals, budget);
                    }
                    _ => {}
                }
                let l = self.eval_expr_inner(lhs, locals, budget)?;
                let r = self.eval_expr_inner(rhs, locals, budget)?;
                eval_binary(*op, l, r)
            }
            ConstExpr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.eval_expr_inner(cond, locals, budget)?.as_bool()? {
                    self.eval_expr_inner(then_expr, locals, budget)
                } else {
                    self.eval_expr_inner(else_expr, locals, budget)
                }
            }
            ConstExpr::CastInt { arg, kind } => {
                let v = self.eval_expr_inner(arg, locals, budget)?;
                v.cast_to_int(*kind)
            }
            ConstExpr::CastFloat(arg) => {
                let v = self.eval_expr_inner(arg, locals, budget)?;
                Ok(ConstVal::Float(v.as_f32()?))
            }
            ConstExpr::CastBool(arg) => {
                let v = self.eval_expr_inner(arg, locals, budget)?;
                Ok(ConstVal::Bool(v.as_bool()?))
            }
            ConstExpr::Field { base, field } => {
                let b = self.eval_expr_inner(base, locals, budget)?;
                match b {
                    ConstVal::Struct { type_name, fields } => fields
                        .into_iter()
                        .find(|(n, _)| n == field)
                        .map(|(_, v)| v)
                        .ok_or_else(|| {
                            format!("unknown constexpr struct field `{field}` on `{type_name}`")
                        }),
                    other => Err(format!(
                        "cannot access field `{field}` on non-struct constexpr value `{other:?}`"
                    )),
                }
            }
            ConstExpr::StructInit { type_name, fields } => {
                let mut out = Vec::with_capacity(fields.len());
                for (fname, fexpr) in fields {
                    out.push((fname.clone(), self.eval_expr_inner(fexpr, locals, budget)?));
                }
                Ok(ConstVal::Struct {
                    type_name: type_name.clone(),
                    fields: out,
                })
            }
            ConstExpr::Call { callee, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_expr_inner(a, locals, budget)?);
                }
                self.invoke_func(callee, None, &vals, budget)
            }
            ConstExpr::MethodCall { base, callee, args } => {
                let this_val = self.eval_expr_inner(base, locals, budget)?;
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_expr_inner(a, locals, budget)?);
                }
                self.invoke_func(callee, Some(this_val), &vals, budget)
            }
            ConstExpr::FoldUnary {
                op,
                elems,
                is_right_fold,
            } => {
                if elems.is_empty() {
                    return op.empty_fold_identity();
                }
                if *is_right_fold {
                    // `(E_0 op (E_1 op (... op E_{n-1})))`
                    let last = elems.len() - 1;
                    let mut acc = self.eval_expr_inner(&elems[last], locals, budget)?;
                    for e in elems[..last].iter().rev() {
                        // Respect short-circuiting on right fold!
                        match op {
                            ConstBinOp::LogAnd => {
                                let lv = self.eval_expr_inner(e, locals, budget)?.as_bool()?;
                                acc = ConstVal::Bool(if !lv { false } else { acc.as_bool()? });
                            }
                            ConstBinOp::LogOr => {
                                let lv = self.eval_expr_inner(e, locals, budget)?.as_bool()?;
                                acc = ConstVal::Bool(if lv { true } else { acc.as_bool()? });
                            }
                            _ => {
                                let lv = self.eval_expr_inner(e, locals, budget)?;
                                acc = eval_binary(*op, lv, acc)?;
                            }
                        }
                    }
                    Ok(acc)
                } else {
                    // `(((E_0 op E_1) op ...) op E_{n-1})`
                    let mut acc = self.eval_expr_inner(&elems[0], locals, budget)?;
                    for e in &elems[1..] {
                        match op {
                            ConstBinOp::LogAnd => {
                                if !acc.as_bool()? {
                                    acc = ConstVal::Bool(false);
                                } else {
                                    acc = ConstVal::Bool(
                                        self.eval_expr_inner(e, locals, budget)?.as_bool()?,
                                    );
                                }
                            }
                            ConstBinOp::LogOr => {
                                if acc.as_bool()? {
                                    acc = ConstVal::Bool(true);
                                } else {
                                    acc = ConstVal::Bool(
                                        self.eval_expr_inner(e, locals, budget)?.as_bool()?,
                                    );
                                }
                            }
                            _ => {
                                let rv = self.eval_expr_inner(e, locals, budget)?;
                                acc = eval_binary(*op, acc, rv)?;
                            }
                        }
                    }
                    Ok(acc)
                }
            }
            ConstExpr::FoldBinary {
                op,
                init,
                elems,
                is_right_fold,
            } => {
                if *is_right_fold {
                    // `(E_0 op (E_1 op (... op (E_{n-1} op Init))))`
                    let mut acc = self.eval_expr_inner(init, locals, budget)?;
                    for e in elems.iter().rev() {
                        let lv = self.eval_expr_inner(e, locals, budget)?;
                        acc = eval_binary(*op, lv, acc)?;
                    }
                    Ok(acc)
                } else {
                    // `(((Init op E_0) op E_1) op ... op E_{n-1})`
                    let mut acc = self.eval_expr_inner(init, locals, budget)?;
                    for e in elems {
                        let rv = self.eval_expr_inner(e, locals, budget)?;
                        acc = eval_binary(*op, acc, rv)?;
                    }
                    Ok(acc)
                }
            }
        }
    }

    fn invoke_func(
        &self,
        callee: &str,
        this_obj: Option<ConstVal>,
        args: &[ConstVal],
        budget: &mut EvalBudget,
    ) -> Result<ConstVal, String> {
        let def = self
            .funcs
            .get(callee)
            .ok_or_else(|| format!("function `{callee}` is not a registered constexpr function"))?;
        if budget.depth >= budget.max_depth {
            return Err(format!(
                "constexpr recursion depth limit ({}) exceeded in `{callee}`",
                budget.max_depth
            ));
        }
        if args.len() != def.params.len() {
            return Err(format!(
                "constexpr function `{callee}` expects {} arguments, got {}",
                def.params.len(),
                args.len()
            ));
        }

        budget.depth += 1;
        let mut frame = FxHashMap::with_capacity_and_hasher(def.params.len() + 2, Default::default());
        if let Some(ConstVal::Struct { ref fields, .. }) = this_obj {
            for (fname, fval) in fields {
                frame.insert(fname.clone(), fval.clone());
            }
            frame.insert("this".to_string(), this_obj.unwrap());
        }
        for ((pname, pkind), aval) in def.params.iter().zip(args.iter()) {
            let bound = if let Some(k) = pkind {
                aval.cast_to_int(*k)?
            } else {
                aval.clone()
            };
            frame.insert(pname.clone(), bound);
        }

        let ret = self.exec_block(&def.body, &mut frame, budget)?;
        budget.depth -= 1;

        let out = match ret {
            Some(ConstFlow::Return(v)) => v,
            // Falling off the end (or a stray `break` / `continue`) yields no value.
            Some(ConstFlow::Break | ConstFlow::Continue) | None => ConstVal::Void,
        };
        if let Some(rk) = def.ret_int_kind {
            out.cast_to_int(rk)
        } else {
            Ok(out)
        }
    }

    fn exec_block(
        &self,
        stmts: &[ConstStmt],
        frame: &mut FxHashMap<String, ConstVal>,
        budget: &mut EvalBudget,
    ) -> Result<Option<ConstFlow>, String> {
        for stmt in stmts {
            budget.tick()?;
            if let Some(flow) = self.exec_stmt(stmt, frame, budget)? {
                return Ok(Some(flow));
            }
        }
        Ok(None)
    }

    fn exec_stmt(
        &self,
        stmt: &ConstStmt,
        frame: &mut FxHashMap<String, ConstVal>,
        budget: &mut EvalBudget,
    ) -> Result<Option<ConstFlow>, String> {
        budget.tick()?;
        match stmt {
            ConstStmt::VarDecl { name, kind, init } => {
                let mut val = match init {
                    Some(e) => self.eval_expr_inner(e, frame, budget)?,
                    None => ConstVal::i32(0),
                };
                if let Some(k) = kind {
                    val = val.cast_to_int(*k)?;
                }
                frame.insert(name.clone(), val);
                Ok(None)
            }
            ConstStmt::Assign { name, op, value } => {
                let rhs = self.eval_expr_inner(value, frame, budget)?;
                let cur = frame
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("assignment to unknown constexpr local `{name}`"))?;
                let target_kind = cur.int_kind();
                let mut next = if let Some(bop) = op {
                    eval_binary(*bop, cur, rhs)?
                } else {
                    rhs
                };
                if let Some(k) = target_kind {
                    next = next.cast_to_int(k)?;
                }
                frame.insert(name.clone(), next);
                Ok(None)
            }
            ConstStmt::FieldAssign {
                var_name,
                field,
                op,
                value,
            } => {
                let rhs = self.eval_expr_inner(value, frame, budget)?;
                let Some(ConstVal::Struct { type_name, mut fields }) = frame.remove(var_name) else {
                    return Err(format!("`{var_name}` is not a mutable struct in constexpr"));
                };
                let mut found = false;
                for (fname, fval) in &mut fields {
                    if fname == field {
                        let k = fval.int_kind();
                        let mut updated = if let Some(bop) = op {
                            eval_binary(*bop, fval.clone(), rhs.clone())?
                        } else {
                            rhs.clone()
                        };
                        if let Some(ik) = k {
                            updated = updated.cast_to_int(ik)?;
                        }
                        *fval = updated;
                        found = true;
                        break;
                    }
                }
                frame.insert(var_name.clone(), ConstVal::Struct { type_name, fields });
                if !found {
                    return Err(format!("unknown field `{field}` on `{var_name}`"));
                }
                Ok(None)
            }
            ConstStmt::Expr(e) => {
                let _ = self.eval_expr_inner(e, frame, budget)?;
                Ok(None)
            }
            ConstStmt::Block(inner) => {
                let saved_keys: Vec<(String, Option<ConstVal>)> = inner
                    .iter()
                    .filter_map(|s| match s {
                        ConstStmt::VarDecl { name, .. } => {
                            Some((name.clone(), frame.get(name).cloned()))
                        }
                        _ => None,
                    })
                    .collect();
                let res = self.exec_block(inner, frame, budget);
                for (k, prev) in saved_keys.into_iter().rev() {
                    if let Some(v) = prev {
                        frame.insert(k, v);
                    } else {
                        frame.remove(&k);
                    }
                }
                res
            }
            ConstStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if self.eval_expr_inner(cond, frame, budget)?.as_bool()? {
                    self.exec_stmt(&ConstStmt::Block(then_body.clone()), frame, budget)
                } else if !else_body.is_empty() {
                    self.exec_stmt(&ConstStmt::Block(else_body.clone()), frame, budget)
                } else {
                    Ok(None)
                }
            }
            ConstStmt::While { cond, body } => {
                while self.eval_expr_inner(cond, frame, budget)?.as_bool()? {
                    budget.tick()?;
                    match self.exec_block(body, frame, budget)? {
                        Some(ConstFlow::Break) => break,
                        Some(ConstFlow::Continue) | None => {}
                        Some(ret @ ConstFlow::Return(_)) => return Ok(Some(ret)),
                    }
                }
                Ok(None)
            }
            ConstStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let saved_init = if let Some(ConstStmt::VarDecl { name, .. }) = init.as_deref() {
                    Some((name.clone(), frame.get(name).cloned()))
                } else {
                    None
                };
                if let Some(i_stmt) = init {
                    let _ = self.exec_stmt(i_stmt, frame, budget)?;
                }
                let mut ret_val = None;
                loop {
                    budget.tick()?;
                    let keep_going = match cond {
                        Some(c) => self.eval_expr_inner(c, frame, budget)?.as_bool()?,
                        None => true,
                    };
                    if !keep_going {
                        break;
                    }
                    match self.exec_block(body, frame, budget)? {
                        Some(ConstFlow::Break) => break,
                        // `continue` still runs the `step` below before re-testing `cond`.
                        Some(ConstFlow::Continue) | None => {}
                        Some(ret @ ConstFlow::Return(_)) => {
                            ret_val = Some(ret);
                            break;
                        }
                    }
                    if let Some(s_stmt) = step {
                        let _ = self.exec_stmt(s_stmt, frame, budget)?;
                    }
                }
                if let Some((k, prev)) = saved_init {
                    if let Some(v) = prev {
                        frame.insert(k, v);
                    } else {
                        frame.remove(&k);
                    }
                }
                Ok(ret_val)
            }
            ConstStmt::StaticAssert { cond, message } => {
                let ok = self.eval_expr_inner(cond, frame, budget)?.as_bool()?;
                if !ok {
                    if message.is_empty() {
                        return Err("static_assert failed".to_string());
                    }
                    return Err(format!("static_assert failed: {message}"));
                }
                Ok(None)
            }
            ConstStmt::Return(expr) => match expr {
                Some(e) => Ok(Some(ConstFlow::Return(self.eval_expr_inner(e, frame, budget)?))),
                None => Ok(Some(ConstFlow::Return(ConstVal::Void))),
            },
            ConstStmt::Break => Ok(Some(ConstFlow::Break)),
            ConstStmt::Continue => Ok(Some(ConstFlow::Continue)),
        }
    }
}

fn eval_unary(op: ConstUnaryOp, val: ConstVal) -> Result<ConstVal, String> {
    match op {
        ConstUnaryOp::Plus => match val {
            ConstVal::Bool(b) => Ok(ConstVal::i32(i32::from(b))),
            ConstVal::Int { val: v, kind } => {
                let pk = ConstIntKind::common_arith_type(kind, kind);
                Ok(ConstVal::typed_int(v, pk))
            }
            ConstVal::Float(f) => Ok(ConstVal::Float(f)),
            other => Err(format!("invalid unary `+` on `{other:?}`")),
        },
        ConstUnaryOp::Neg => match val {
            ConstVal::Bool(b) => Ok(ConstVal::i32(-i32::from(b))),
            ConstVal::Int { val: v, kind } => {
                let pk = ConstIntKind::common_arith_type(kind, kind);
                Ok(ConstVal::typed_int(v.wrapping_neg(), pk))
            }
            ConstVal::Float(f) => Ok(ConstVal::Float(-f)),
            other => Err(format!("invalid unary `-` on `{other:?}`")),
        },
        ConstUnaryOp::BitNot => match val {
            ConstVal::Bool(b) => Ok(ConstVal::i32(!i32::from(b))),
            ConstVal::Int { val: v, kind } => {
                let pk = ConstIntKind::common_arith_type(kind, kind);
                Ok(ConstVal::typed_int(!v, pk))
            }
            other => Err(format!("invalid bitwise `~` on `{other:?}`")),
        },
        ConstUnaryOp::LogNot => Ok(ConstVal::Bool(!val.as_bool()?)),
    }
}

fn eval_binary(op: ConstBinOp, lhs: ConstVal, rhs: ConstVal) -> Result<ConstVal, String> {
    // Float promotion if either operand is `Float`
    if matches!(lhs, ConstVal::Float(_)) || matches!(rhs, ConstVal::Float(_)) {
        let lf = lhs.as_f32()?;
        let rf = rhs.as_f32()?;
        return match op {
            ConstBinOp::Add => Ok(ConstVal::Float(lf + rf)),
            ConstBinOp::Sub => Ok(ConstVal::Float(lf - rf)),
            ConstBinOp::Mul => Ok(ConstVal::Float(lf * rf)),
            ConstBinOp::Div => Ok(ConstVal::Float(lf / rf)),
            ConstBinOp::Eq => Ok(ConstVal::Bool(lf == rf)),
            ConstBinOp::Ne => Ok(ConstVal::Bool(lf != rf)),
            ConstBinOp::Lt => Ok(ConstVal::Bool(lf < rf)),
            ConstBinOp::Le => Ok(ConstVal::Bool(lf <= rf)),
            ConstBinOp::Gt => Ok(ConstVal::Bool(lf > rf)),
            ConstBinOp::Ge => Ok(ConstVal::Bool(lf >= rf)),
            ConstBinOp::LogAnd => Ok(ConstVal::Bool((lf != 0.0) && (rf != 0.0))),
            ConstBinOp::LogOr => Ok(ConstVal::Bool((lf != 0.0) || (rf != 0.0))),
            ConstBinOp::Comma => Ok(ConstVal::Float(rf)),
            other => Err(format!("invalid float constexpr operator `{other:?}`")),
        };
    }

    let lk = lhs
        .int_kind()
        .ok_or_else(|| format!("expected scalar LHS in constexpr binary op, got `{lhs:?}`"))?;
    let rk = rhs
        .int_kind()
        .ok_or_else(|| format!("expected scalar RHS in constexpr binary op, got `{rhs:?}`"))?;

    if matches!(op, ConstBinOp::LogAnd) {
        return Ok(ConstVal::Bool(lhs.as_bool()? && rhs.as_bool()?));
    }
    if matches!(op, ConstBinOp::LogOr) {
        return Ok(ConstVal::Bool(lhs.as_bool()? || rhs.as_bool()?));
    }
    if matches!(op, ConstBinOp::Comma) {
        return Ok(rhs);
    }

    if matches!(op, ConstBinOp::Shl | ConstBinOp::Shr) {
        let pk = ConstIntKind::common_arith_type(lk, lk);
        let lv = pk.normalize(lhs.as_i128()?);
        let sh = rhs.as_i128()?;
        let width = i128::from(pk.bit_width());
        if sh < 0 || sh >= width {
            return Err(format!(
                "undefined shift count {sh} for {width}-bit integer in constexpr"
            ));
        }
        let sh_u = sh as u32;
        let out = if op == ConstBinOp::Shl {
            lv.wrapping_shl(sh_u)
        } else if pk.is_unsigned() {
            ((lv as u128) >> sh_u) as i128
        } else {
            lv >> sh_u
        };
        return Ok(ConstVal::typed_int(out, pk));
    }

    let common = ConstIntKind::common_arith_type(lk, rk);
    let a = common.normalize(lhs.as_i128()?);
    let b = common.normalize(rhs.as_i128()?);

    match op {
        ConstBinOp::Add => Ok(ConstVal::typed_int(a.wrapping_add(b), common)),
        ConstBinOp::Sub => Ok(ConstVal::typed_int(a.wrapping_sub(b), common)),
        ConstBinOp::Mul => Ok(ConstVal::typed_int(a.wrapping_mul(b), common)),
        ConstBinOp::Div => {
            if b == 0 {
                return Err("division by zero in constexpr evaluation".to_string());
            }
            let q = if common.is_unsigned() {
                ((a as u128) / (b as u128)) as i128
            } else {
                a.wrapping_div(b)
            };
            Ok(ConstVal::typed_int(q, common))
        }
        ConstBinOp::Rem => {
            if b == 0 {
                return Err("remainder by zero in constexpr evaluation".to_string());
            }
            let r = if common.is_unsigned() {
                ((a as u128) % (b as u128)) as i128
            } else {
                a.wrapping_rem(b)
            };
            Ok(ConstVal::typed_int(r, common))
        }
        ConstBinOp::BitAnd => Ok(ConstVal::typed_int(a & b, common)),
        ConstBinOp::BitOr => Ok(ConstVal::typed_int(a | b, common)),
        ConstBinOp::BitXor => Ok(ConstVal::typed_int(a ^ b, common)),
        ConstBinOp::Eq => Ok(ConstVal::Bool(a == b)),
        ConstBinOp::Ne => Ok(ConstVal::Bool(a != b)),
        ConstBinOp::Lt => Ok(ConstVal::Bool(if common.is_unsigned() {
            (a as u128) < (b as u128)
        } else {
            a < b
        })),
        ConstBinOp::Le => Ok(ConstVal::Bool(if common.is_unsigned() {
            (a as u128) <= (b as u128)
        } else {
            a <= b
        })),
        ConstBinOp::Gt => Ok(ConstVal::Bool(if common.is_unsigned() {
            (a as u128) > (b as u128)
        } else {
            a > b
        })),
        ConstBinOp::Ge => Ok(ConstVal::Bool(if common.is_unsigned() {
            (a as u128) >= (b as u128)
        } else {
            a >= b
        })),
        ConstBinOp::Shl
        | ConstBinOp::Shr
        | ConstBinOp::LogAnd
        | ConstBinOp::LogOr
        | ConstBinOp::Comma => unreachable!(),
    }
}
