//! Exercise the checked dialect, the owned nanopasses, and optimized MIR as a
//! unit. Execute scalar control flow in-process: no object writer, cross tools
//! or host C runtime are needed, including in the pure sandbox.
#![forbid(unsafe_code)]

use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_cir::{
    CirExprKind as E, CirStmtKind as S, CirTypeId as Ty, CirTypeTable as T, RecordMemberSpec as M,
    *,
};
use gpucc_ir::lower_cir::{CirSymbols, cir_goto, cir_label, lower_cir_with_symbols};
use gpucc_ir::mir::simd::*;
use gpucc_ir::mir::{
    AapcsSmallRet, GlobalSectionKind as Section, MirCond, MirFunc, MirInst, MirOp as Op,
    MirType as Mt, NO_VREG, SmallStructRetDesc, SymLinkage, SymVisibility, string_literal_bytes,
};
use gpucc_ir::{MirPipeline, TargetArch, lower_cir_module_to_mir, lower_cir_to_mir};

const SP: Span = Span::DUMMY;
const TARGETS: [TargetArch; 3] = [TargetArch::AArch64, TargetArch::X86_64, TargetArch::Ptx];

#[derive(Default)]
struct Program {
    t: T,
    a: CirArena,
}

impl Program {
    fn for_target(target: TargetArch) -> Self {
        let model = match target {
            TargetArch::AArch64 => TargetLayoutConfig::aapcs64(),
            TargetArch::X86_64 => TargetLayoutConfig::sysv_amd64(),
            TargetArch::Ptx => TargetLayoutConfig::nvptx64(),
        };
        Self {
            t: T::new(model),
            a: CirArena::new(),
        }
    }
    fn e(&mut self, kind: E) -> ExprId {
        self.a.push_untyped_expr(kind, SP)
    }
    fn s(&mut self, kind: S) -> StmtId {
        self.a.push_stmt(kind, SP)
    }
    fn i(&mut self, n: i128) -> ExprId {
        self.a.int_lit(n, T::I32, SP)
    }
    fn bin(&mut self, op: BinOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.e(E::Binary { op, lhs, rhs })
    }
    fn unary(&mut self, op: UnaryOp, operand: ExprId) -> ExprId {
        self.e(E::Unary { op, operand })
    }
    fn cast(&mut self, kind: CastKind, src: ExprId, target_ty: Ty) -> ExprId {
        self.e(E::Cast {
            kind,
            src,
            target_ty,
        })
    }
    fn assign(&mut self, lhs: ExprId, op: AssignOp, rhs: ExprId) -> StmtId {
        let e = self.e(E::Assign { op, lhs, rhs });
        self.s(S::Expr(e))
    }
    fn call(&mut self, callee: ExprId, args: &[ExprId]) -> ExprId {
        let args = self.a.push_expr_slice(args);
        self.e(E::Call { callee, args })
    }
    fn init(&mut self, items: &[(InitDesignator, ExprId)]) -> ExprId {
        let items: Vec<_> = items
            .iter()
            .map(|&(designator, value)| InitElem { designator, value })
            .collect();
        let elems = self.a.push_init_elems(&items);
        self.e(E::InitList { elems })
    }
    fn var(&mut self, name: &str, ty: Ty, is_param: bool) -> (VarId, ExprId) {
        let name = self.a.intern_str(name);
        let id = self.a.push_var(CirVar {
            name,
            ty,
            is_param,
            is_temporary: false,
            span: SP,
            addr_space: AddrSpace::Default,
            align_override: None,
        });
        (id, self.e(E::VarRef(id)))
    }
    fn decl(&mut self, var: VarId, init: ExprId) -> StmtId {
        self.s(S::VarDecl {
            var,
            init: Some(init),
        })
    }
    fn scope(&mut self, stmts: &[StmtId], actions: &[CleanupAction]) -> StmtId {
        let body = self.a.push_stmt_slice(stmts);
        let cleanups = self.a.push_cleanup_slice(actions);
        self.s(S::Scope { body, cleanups })
    }
    fn func(
        &mut self,
        name: &str,
        ret_ty: Ty,
        params: &[VarId],
        body: Option<StmtId>,
        exec_space: ExecSpace,
    ) -> DeclId {
        let name = self.a.intern_str(name);
        let (sig, func_ty) = self.t.intern_func(FuncSig {
            ret_ty,
            params: params.iter().map(|&v| self.a.var(v).ty).collect(),
            is_variadic: false,
        });
        self.a.push_decl(CirDecl::Function {
            name,
            sig,
            func_ty,
            params: params.to_vec(),
            body,
            exec_space,
            linkage: Linkage::External,
            span: SP,
        })
    }
    fn host(&mut self, name: &str, ret_ty: Ty, params: &[VarId], body: StmtId) -> DeclId {
        self.func(name, ret_ty, params, Some(body), ExecSpace::Host)
    }
    fn global(
        &mut self,
        name: &str,
        ty: Ty,
        linkage: Linkage,
        init: Option<ExprId>,
        is_const: bool,
        is_tls: bool,
    ) -> DeclId {
        let name = self.a.intern_str(name);
        self.a.push_decl(CirDecl::GlobalVar {
            name,
            ty,
            init,
            linkage,
            is_const,
            is_tls,
            span: SP,
            addr_space: AddrSpace::Default,
            align_override: None,
        })
    }
    fn check(&mut self) {
        TypeChecker::new(&mut self.t, false)
            .check_module(&mut self.a)
            .unwrap();
    }
    fn lower(&mut self, target: TargetArch) -> MirPipeline {
        self.check();
        let before = (self.t.len(), self.a.exprs.len(), self.a.vars.len());
        let out = lower_cir_module_to_mir(&self.t, &self.a, target, &SequentialBackend).unwrap();
        assert_eq!(
            before,
            (self.t.len(), self.a.exprs.len(), self.a.vars.len())
        );
        for f in &out.mir.funcs {
            let mut next = 0;
            for b in &f.blocks {
                assert_eq!(next, b.start_inst);
                next += b.inst_len;
                let block = &f.insts[b.start_inst as usize..next as usize];
                let (t, prefix) = block.split_last().unwrap();
                assert!(!prefix.iter().any(MirInst::is_terminator));
                assert!(b.succs.iter().all(|&s| (s as usize) < f.blocks.len()));
                match t.op {
                    Op::Ret => assert!(b.succs.is_empty()),
                    Op::Br => assert_eq!(b.succs, [t.src0]),
                    Op::BrCond => assert_eq!(b.succs, [t.src1, u32::from(t.aux)]),
                    _ => panic!("missing terminator: {t:?}"),
                }
            }
            assert_eq!(next as usize, f.insts.len());
            for i in &f.insts {
                if i.dst != NO_VREG {
                    assert_eq!(i.ty, f.vreg_types[i.dst as usize]);
                }
                let (uses, n) = i.inline_uses();
                assert!(uses[..n].iter().all(|&r| (r as usize) < f.vreg_types.len()));
                assert_ne!(i.op, Op::Nop);
            }
        }
        out
    }
}

fn has(f: &MirFunc, op: Op) -> bool {
    f.insts.iter().any(|i| i.op == op)
}

// A deliberately small oracle for the optimized integer/FP subset used below.
// Addresses are offsets into this call frame, initialized to non-zero poison.
fn execute(f: &MirFunc, args: &[u64], calls: &mut Vec<String>) -> u64 {
    run(std::slice::from_ref(f), f, args, calls, &mut |_, _, _| {})
}

fn run(
    module: &[MirFunc],
    f: &MirFunc,
    args: &[u64],
    calls: &mut Vec<String>,
    access: &mut dyn FnMut(Op, usize, usize),
) -> u64 {
    run_with_runtime(module, f, args, calls, access, &mut |name, argv, mem| {
        if name == "__cudaPushCallConfiguration" {
            // Both paths of the original scalar-configuration fixture.
            for (&ptr, dim) in argv[..2].iter().zip([17u32, 64]) {
                let addr = ptr as usize;
                assert_eq!(
                    &mem[addr..addr + 16],
                    &[dim, 1, 1, 0].map(u32::to_le_bytes).concat()
                );
            }
        }
        None
    })
}

fn run_with_runtime(
    module: &[MirFunc],
    f: &MirFunc,
    args: &[u64],
    calls: &mut Vec<String>,
    access: &mut dyn FnMut(Op, usize, usize),
    runtime: &mut dyn FnMut(&str, &[u64], &mut [u8]) -> Option<u64>,
) -> u64 {
    let mut regs = vec![None; f.vreg_types.len()];
    let mut mem = vec![0xcd; 16];
    let slots: Vec<_> = f
        .stack_slots
        .iter()
        .map(|s| {
            let start = mem.len().next_multiple_of(s.align as usize);
            mem.resize(start + s.size as usize, 0xcd);
            start as u64
        })
        .collect();
    let mut next = 0;
    let mut staged = Vec::new();
    for _ in 0..10000 {
        let inst = f.insts[next];
        next += 1;
        let MirInst {
            op,
            ty,
            dst,
            src0: x,
            src1: y,
            aux,
        } = inst;
        let get = |r: u32| -> u64 {
            regs[r as usize].unwrap_or_else(|| panic!("uninitialized v{r} in {inst:?}"))
        };
        let a = || get(x);
        let b = || get(y);
        let fp = |v: u64| {
            if ty == Mt::F32 {
                f32::from_bits(v as u32) as f64
            } else {
                f64::from_bits(v)
            }
        };
        let bits = |v: f64| {
            if ty == Mt::F32 {
                u64::from((v as f32).to_bits())
            } else {
                v.to_bits()
            }
        };
        let v = match op {
            Op::ConstInt | Op::ConstF64 | Op::ConstF32 => inst.const_int_val() as u64,
            Op::Param => args[x as usize],
            Op::ParamStructCopy => {
                // The runtime fixture supplies a single packed eightbyte.
                let addr = a() as usize;
                mem[addr..addr + y as usize]
                    .copy_from_slice(&args[aux as usize].to_le_bytes()[..y as usize]);
                continue;
            }
            Op::SymbolAddr => 0x10000 + u64::from(x),
            Op::StackAddr => slots[x as usize],
            Op::Copy | Op::ZExt32To64 | Op::Trunc64To32 => a(),
            Op::ZExt8 => a() & 255,
            Op::ZExt16 => a() & 65535,
            Op::SExt8 => a() as i8 as u64,
            Op::SExt16 => a() as i16 as u64,
            Op::SExt32To64 => a() as i32 as u64,
            Op::Load => {
                let addr = a() as usize;
                let n = ty.byte_size() as usize;
                access(op, addr, n);
                let mut buf = [0; 8];
                buf[..n].copy_from_slice(&mem[addr..addr + n]);
                u64::from_le_bytes(buf)
            }
            Op::Store => {
                let addr = a() as usize;
                let n = ty.byte_size() as usize;
                access(op, addr, n);
                mem[addr..addr + n].copy_from_slice(&b().to_le_bytes()[..n]);
                continue;
            }
            Op::Add if ty.is_float() => bits(fp(a()) + fp(b())),
            Op::Sub if ty.is_float() => bits(fp(a()) - fp(b())),
            Op::Mul if ty.is_float() => bits(fp(a()) * fp(b())),
            Op::SDiv if ty.is_float() => bits(fp(a()) / fp(b())),
            Op::Neg if ty.is_float() => bits(-fp(a())),
            Op::Neg => a().wrapping_neg(),
            Op::BitNot => !a(),
            Op::Add | Op::PtrAdd => a().wrapping_add(b()),
            Op::Sub => a().wrapping_sub(b()),
            Op::Mul => a().wrapping_mul(b()),
            Op::SDiv if ty.is_64bit() => ((a() as i64) / (b() as i64)) as u64,
            Op::SDiv => ((a() as i32) / (b() as i32)) as u64,
            Op::SRem if ty.is_64bit() => ((a() as i64) % (b() as i64)) as u64,
            Op::SRem => ((a() as i32) % (b() as i32)) as u64,
            Op::UDiv => a() / b(),
            Op::URem => a() % b(),
            Op::And => a() & b(),
            Op::Or => a() | b(),
            Op::Xor => a() ^ b(),
            Op::Shl => a() << b(),
            Op::LShr => a() >> b(),
            Op::AShr if ty.is_64bit() => ((a() as i64) >> b()) as u64,
            Op::AShr => ((a() as i32) >> b()) as u64,
            Op::Cmp => {
                let lt = f.vreg_types[x as usize];
                let (l, r) = (a(), b());
                let cmp = MirCond::from_u16(aux);
                let ord = if lt == Mt::F32 {
                    f32::from_bits(l as u32).partial_cmp(&f32::from_bits(r as u32))
                } else if lt == Mt::F64 {
                    f64::from_bits(l).partial_cmp(&f64::from_bits(r))
                } else if matches!(
                    cmp,
                    MirCond::SLt | MirCond::SLe | MirCond::SGt | MirCond::SGe
                ) {
                    if lt.is_64bit() {
                        Some((l as i64).cmp(&(r as i64)))
                    } else {
                        Some((l as i32).cmp(&(r as i32)))
                    }
                } else {
                    Some(l.cmp(&r))
                };
                use std::cmp::Ordering::*;
                u64::from(match cmp {
                    MirCond::Eq => ord == Some(Equal),
                    MirCond::Ne => ord != Some(Equal),
                    MirCond::SLt | MirCond::ULt => ord == Some(Less),
                    MirCond::SLe | MirCond::ULe => matches!(ord, Some(Less | Equal)),
                    MirCond::SGt | MirCond::UGt => ord == Some(Greater),
                    MirCond::SGe | MirCond::UGe => matches!(ord, Some(Greater | Equal)),
                })
            }
            Op::Br | Op::BrCond => {
                let target = if op == Op::Br {
                    x
                } else if a() != 0 {
                    y
                } else {
                    u32::from(aux)
                };
                next = f.blocks[target as usize].start_inst as usize;
                continue;
            }
            Op::CallArgStruct => {
                assert_eq!(aux as usize, staged.len());
                let addr = a() as usize;
                let (size, align) = inst.call_arg_struct_layout();
                assert_eq!(addr % align as usize, 0);
                assert!(addr + size as usize <= mem.len());
                if (size, align) == (12, 4) {
                    // The entire dim3 ABI slot, not just its live bytes.
                    assert_eq!(&mem[addr + 12..addr + 16], &[0; 4]);
                }
                staged.push(a());
                continue;
            }
            Op::CallArg => {
                assert_eq!(aux as usize, staged.len());
                staged.push(a());
                continue;
            }
            Op::Call => {
                let name = &f.call_symbols[x as usize];
                calls.push(name.clone());
                assert_eq!(aux as usize, staged.len());
                let argv = std::mem::take(&mut staged);
                if name == "__cudaPushCallConfiguration" {
                    for dim in &f.insts[next - 5..next - 3] {
                        assert_eq!(dim.op, Op::CallArgStruct);
                        assert_eq!(dim.call_arg_struct_layout(), (12, 4));
                    }
                }
                if let Some(result) = runtime(name, &argv, &mut mem) {
                    if ty == Mt::Void {
                        continue;
                    }
                    result
                } else if let Some(callee) = module.iter().find(|other| &other.name == name) {
                    let result = run_with_runtime(module, callee, &argv, calls, access, runtime);
                    if ty == Mt::Void {
                        continue;
                    }
                    result
                } else if ty == Mt::Void {
                    if let [address] = argv[..] {
                        // Destructors clobber the pointed-to local.
                        let p = address as usize;
                        mem[p..p + 4].fill(0xee);
                    }
                    continue;
                } else {
                    1
                }
            }
            Op::Ret => return if x == NO_VREG { 0 } else { a() },
            other => panic!("unhandled in test: {other:?}"),
        };
        regs[dst as usize] = Some(if ty.byte_size() <= 4 {
            v as u32 as u64
        } else {
            v
        });
    }
    panic!("loop did not terminate")
}

#[test]
fn recursive_call_short_circuit_and_conditional_do_not_speculate() {
    let mut p = Program::default();
    let (var, n) = p.var("n", T::I32, true);
    let fact = p.func("fact", T::I32, &[var], None, ExecSpace::Host);
    let callee = p.e(E::GlobalRef(fact));
    let one = p.i(1);
    let pred = p.bin(BinOp::Sub, n, one);
    let recursive = p.call(callee, &[pred]);
    let product = p.bin(BinOp::Mul, n, recursive);
    let result = p.e(E::Select {
        cond: n,
        then_expr: product,
        else_expr: one,
    });
    let ret = p.s(S::Return(Some(result)));
    let CirDecl::Function { body, .. } = p.a.decl_mut(fact) else {
        unreachable!()
    };
    *body = Some(ret);
    let tick = p.func("tick", T::I32, &[], None, ExecSpace::Host);
    let tick = p.e(E::GlobalRef(tick));
    let call = p.call(tick, &[]);
    let (cond, c) = p.var("cond", T::I32, true);
    for (name, op) in [("and", BinOp::LogicalAnd), ("or", BinOp::LogicalOr)] {
        let v = p.bin(op, c, call);
        let selected = p.e(E::Select {
            cond: v,
            then_expr: one,
            else_expr: n,
        });
        let ret = p.s(S::Return(Some(selected)));
        p.host(name, T::I32, &[cond, var], ret);
    }
    let mut calls = vec![];
    let out = p.lower(TargetArch::X86_64);
    let f = &out.mir.funcs;
    assert_eq!(execute(&f[0], &[6], &mut calls), 720);
    assert_eq!(calls, vec!["fact"; 6]);
    for (i, c, answer, count) in [(1, 0, 42, 0), (1, 1, 1, 1), (2, 0, 1, 1), (2, 1, 1, 0)] {
        calls.clear();
        assert_eq!(execute(&f[i], &[c, 42], &mut calls), answer);
        assert_eq!(calls, vec!["tick"; count]);
    }
}

#[test]
fn loops_switch_fallthrough_do_while_and_goto() {
    let mut p = Program::default();
    let (idx, i) = p.var("i", T::I32, false);
    let (sumvar, sum) = p.var("sum", T::I32, false);
    let zero = p.i(0);
    let one = p.i(1);
    let two = p.i(2);
    let four = p.i(4);
    let init = p.decl(idx, zero);
    let total = p.decl(sumvar, zero);
    let cond = p.bin(BinOp::Lt, i, four);
    let step = p.unary(UnaryOp::PostInc, i);
    let skip = p.s(S::Continue);
    let plus_one = p.assign(sum, AssignOp::AddAssign, one);
    let plus_two = p.assign(sum, AssignOp::AddAssign, two);
    let stop = p.s(S::Break);
    let cases = [
        SwitchCase {
            value: Some(0),
            body: p.a.push_stmt_slice(&[skip]),
        },
        SwitchCase {
            value: Some(1),
            body: p.a.push_stmt_slice(&[plus_one]),
        },
        SwitchCase {
            value: Some(2),
            body: p.a.push_stmt_slice(&[plus_two, stop]),
        },
        SwitchCase {
            value: None,
            body: p.a.push_stmt_slice(&[plus_one]),
        },
    ];
    let cases = p.a.push_switch_cases(&cases);
    let body = p.s(S::Switch { cond: i, cases });
    let for_stmt = p.s(S::For {
        init: Some(init),
        cond: Some(cond),
        step: Some(step),
        body,
    });
    let dec = p.unary(UnaryOp::PreDec, i);
    let dec = p.s(S::Expr(dec));
    let do_stmt = p.s(S::While {
        cond: i,
        body: dec,
        is_do_while: true,
    });
    let jump = cir_goto(&mut p.a, "done", SP);
    let label = cir_label(&mut p.a, "done", SP);
    let add = p.bin(BinOp::Add, sum, i);
    let ret = p.s(S::Return(Some(add)));
    let body = p.scope(&[total, for_stmt, do_stmt, jump, plus_two, label, ret], &[]);
    p.host("sum", T::I32, &[], body);
    let out = p.lower(TargetArch::AArch64);
    let f = &out.mir.funcs[0];
    assert!(f.call_symbols.is_empty());
    assert_eq!(execute(f, &[], &mut vec![]), 6);
}

#[test]
fn lifo_cleanup_on_return_break_continue_goto_and_fallthrough() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (arg, _) = p.var("address", ptr, true);
    let dtor = p.func("destroy", T::VOID, &[arg], None, ExecSpace::Host);
    let attr = p.func("release", T::VOID, &[arg], None, ExecSpace::Host);
    let outer = p.func("outer", T::VOID, &[arg], None, ExecSpace::Host);
    let (mode, m) = p.var("mode", T::I32, true);
    let (v, x) = p.var("x", T::I32, false);
    let (w, _) = p.var("y", T::I32, false);
    let (z, surviving) = p.var("outer", T::I32, false);
    let value = p.i(79);
    let zero = p.i(0);
    let one = p.i(1);
    let two = p.i(2);
    let three = p.i(3);
    let init = p.decl(v, value);
    let second = p.decl(w, one);
    let outside = p.decl(z, one);
    let ret = p.s(S::Return(Some(x)));
    let br = p.s(S::Break);
    let cont = p.s(S::Continue);
    let go = cir_goto(&mut p.a, "exit", SP);
    let mut stmts = vec![init, second];
    for (test, action) in [(zero, ret), (one, br), (two, cont), (three, go)] {
        let cond = p.bin(BinOp::Eq, m, test);
        stmts.push(p.s(S::If {
            cond,
            then_branch: action,
            else_branch: None,
        }));
    }
    let body = p.scope(
        &stmts,
        &[
            CleanupAction::RaiiDtor { var: v, dtor },
            CleanupAction::AttrCleanup {
                var: w,
                cleanup_fn: attr,
            },
        ],
    );
    let while_s = p.s(S::While {
        cond: zero,
        body,
        is_do_while: true,
    });
    let label = cir_label(&mut p.a, "exit", SP);
    // A break/continue/goto must not destroy the still-live outer value.
    let normal = p.s(S::Return(Some(surviving)));
    let body = p.scope(
        &[outside, while_s, label, normal],
        &[CleanupAction::RaiiDtor {
            var: z,
            dtor: outer,
        }],
    );
    p.host("scoped", T::I32, &[mode], body);
    let out = p.lower(TargetArch::X86_64);
    for mode in 0..=4 {
        let mut calls = vec![];
        assert_eq!(
            execute(&out.mir.funcs[0], &[mode], &mut calls),
            if mode == 0 { 79 } else { 1 }
        );
        assert_eq!(calls, ["release", "destroy", "outer"]);
    }
}

#[test]
fn nested_designators_packed_signed_bitfields_and_union_overlay() {
    use InitDesignator::*;
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let mut spec = RecordSpec::c_struct(
            Some("Bits"),
            vec![
                M::bitfield(Some("flag"), T::U32, 5),
                M::bitfield(Some("value"), T::I32, 11),
            ],
        );
        spec.packed = true;
        let (bits, bty) = p.t.register_record(spec).unwrap();
        let (union, uty) =
            p.t.register_record(RecordSpec::c_union(
                None,
                vec![M::field("bits", bty), M::field("raw", T::U16)],
            ))
            .unwrap();
        let (outer, oty) =
            p.t.register_record(RecordSpec::c_struct(
                None,
                vec![
                    M::field("tag", T::I8),
                    M::field("pad", T::I64),
                    M::field("u", uty),
                ],
            ))
            .unwrap();
        assert_eq!(p.t.field_offset(outer, 2), Some(16));
        assert_eq!(
            p.t.record_layout(outer).unwrap().affine_monoid.apply_u64(0),
            24
        );
        let flag = p.i(29);
        let minus = p.i(-53);
        let binit = p.init(&[(Bitfield(0), flag), (Bitfield(1), minus)]);
        let uinit = p.init(&[(Field(0), binit)]);
        let init = p.init(&[(Field(2), uinit)]);
        p.global("g", oty, Linkage::Internal, Some(init), true, false);
        let (obj, record) = p.var("r", oty, false);
        let decl = p.decl(obj, init);
        let ptr = p.unary(UnaryOp::AddrOf, record);
        let base = p.e(E::MemberAccess {
            base: ptr,
            record: outer,
            field_idx: 2,
            is_arrow: true,
        });
        let b = p.e(E::MemberAccess {
            base,
            record: union,
            field_idx: 0,
            is_arrow: false,
        });
        let value = p.e(E::BitfieldAccess {
            base: b,
            record: bits,
            bitfield_idx: 1,
            is_arrow: false,
        });
        let raw = p.e(E::MemberAccess {
            base,
            record: union,
            field_idx: 1,
            is_arrow: false,
        });
        let two = p.i(2);
        let add = p.assign(value, AssignOp::AddAssign, two);
        let mask = p.i(31);
        let low = p.bin(BinOp::BitAnd, raw, mask);
        let result = p.bin(BinOp::Add, low, value);
        let ret = p.s(S::Return(Some(result)));
        let body = p.scope(&[decl, add, ret], &[]);
        p.host("update", T::I32, &[], body);
        let out = p.lower(target);
        let data = &out.mir.globals[0];
        let mut expect = [0; 24];
        expect[16..18].copy_from_slice(&((-53_i16 << 5) | 29).to_le_bytes());
        assert_eq!(data.section, Section::Rodata);
        assert_eq!(data.init_bytes, expect);
        let f = &out.mir.funcs[0];
        assert!(has(f, Op::AShr) && has(f, Op::And) && has(f, Op::Or));
        assert_eq!(execute(f, &[], &mut vec![]) as i32, -22);
    }
}

#[test]
fn arrays_subscripts_pointer_scaling_difference_and_statement_value() {
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let ty = p.t.intern_array(T::I32, Some(5));
        let ptr = p.t.intern_ptr(T::I32);
        let (arg, n) = p.var("n", T::I32, true);
        let (v, a) = p.var("a", ty, false);
        let z = p.i(42);
        let one = p.i(1);
        let three = p.i(3);
        let init = p.init(&[(InitDesignator::ArrayIndex(3), z)]);
        let decl = p.decl(v, init);
        let (pv, base) = p.var("ptr", ptr, false);
        let decayed = p.cast(CastKind::ArrayToPtrDecay, a, ptr);
        let bind = p.decl(pv, decayed);
        let index = p.bin(BinOp::Add, n, base);
        let after = p.bin(BinOp::Sub, index, one);
        let value = p.unary(UnaryOp::Deref, after);
        let sub = p.e(E::Subscript {
            base: a,
            index: three,
        });
        let increment = p.unary(UnaryOp::PostInc, sub);
        let inc = p.s(S::Expr(increment));
        let diff = p.bin(BinOp::Sub, after, base);
        let result = p.bin(BinOp::Add, value, diff);
        let stmts = p.scope(&[decl, bind, inc], &[]);
        let statement = p.e(E::StmtExpr {
            body: stmts,
            result: Some(result),
        });
        let ret = p.s(S::Return(Some(statement)));
        p.host("get", T::I64, &[arg], ret);
        let out = p.lower(target);
        let f = &out.mir.funcs[0];
        assert!(has(f, Op::PtrAdd) && has(f, Op::SDiv));
        assert!(has(f, Op::Shl) || has(f, Op::Mul));
        for (arg, expected) in [(1, 0), (2, 1), (3, 2), (4, 46), (5, 4)] {
            assert_eq!(execute(f, &[arg], &mut vec![]), expected);
        }
    }
}

#[test]
fn complex_runtime_operators_projection_mutation_and_abi() {
    for target in TARGETS {
        for (bits, real_ty, mt) in [(32, T::F32, Mt::F32), (64, T::F64, Mt::F64)] {
            let mut p = Program::for_target(target);
            let zty = p.t.intern_complex(bits, FloatFormat::Ieee);
            let (var, x) = p.var("x", real_ty, true);
            let mut literal = |v: f64| {
                if bits == 32 {
                    p.a.f32_lit(v as f32, SP)
                } else {
                    p.a.f64_lit(v, SP)
                }
            };
            let one = literal(1.);
            let two = literal(2.);
            let three = literal(3.);
            let a = p.e(E::ComplexMake { real: x, imag: one });
            let b = p.e(E::ComplexMake {
                real: two,
                imag: three,
            });
            let (obj, z) = p.var("z", zty, false);
            let init = p.decl(obj, a);
            let re = p.unary(UnaryOp::ComplexReal, z);
            let im = p.unary(UnaryOp::ComplexImag, z);
            let shift = p.assign(re, AssignOp::AddAssign, two);
            let mutate = p.assign(im, AssignOp::Assign, x);
            // For x=4, (6+4i + 2+3i)*(2+3i)/(2+3i) = 8+7i.
            let add = p.bin(BinOp::Add, z, b);
            let mul = p.bin(BinOp::Mul, add, b);
            let div = p.bin(BinOp::Div, mul, b);
            let set = p.assign(z, AssignOp::Assign, div);
            let imag_scaled = p.bin(BinOp::Mul, im, three);
            let answer = p.bin(BinOp::Add, re, imag_scaled);
            let ret = p.s(S::Return(Some(answer)));
            let body = p.scope(&[init, shift, mutate, set, ret], &[]);
            p.host("complex", real_ty, &[var], body);
            let (param, value) = p.var("c", zty, true);
            let ret = p.s(S::Return(Some(value)));
            p.host("complex_identity", zty, &[param], ret);
            let out = p.lower(target);
            let f = &out.mir.funcs[0];
            for op in [Op::Add, Op::Mul, Op::SDiv] {
                assert!(f.insts.iter().any(|i| i.ty == mt && i.op == op));
            }
            let input = if bits == 32 {
                4f32.to_bits() as u64
            } else {
                4f64.to_bits()
            };
            let answer = execute(f, &[input], &mut vec![]);
            let answer = if bits == 32 {
                f32::from_bits(answer as u32) as f64
            } else {
                f64::from_bits(answer)
            };
            assert!((answer - 29.).abs() < 1e-4, "{bits} {target:?}: {answer}");
            let g = &out.mir.funcs[1];
            let d = g.ret_struct_desc.unwrap();
            assert_eq!(d.byte_size, bits as u8 / 4);
            assert_eq!(
                d.aapcs,
                if bits == 32 {
                    AapcsSmallRet::HfaF32(2)
                } else {
                    AapcsSmallRet::HfaF64(2)
                }
            );
            assert!(d.sysv_eb0_sse);
            assert_eq!(d.sysv_eb1_sse, bits == 64);
            assert_eq!(
                g.param_struct_layouts,
                [Some((u32::from(bits) / 4, u32::from(bits) / 8))]
            );
        }
    }
}

#[test]
fn direct_indirect_nested_and_aggregate_calls_match_parameter_abi() {
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let (_, pair) =
            p.t.register_record(RecordSpec::c_struct(
                None,
                vec![M::field("a", T::I32), M::field("b", T::F64)],
            ))
            .unwrap();
        let (arg, x) = p.var("x", pair, true);
        let ret = p.s(S::Return(Some(x)));
        let identity = p.host("id", pair, &[arg], ret);
        let CirDecl::Function { func_ty, .. } = *p.a.decl(identity) else {
            unreachable!()
        };
        let fptr = p.t.intern_ptr(func_ty);
        let f = p.e(E::GlobalRef(identity));
        let addr = p.cast(CastKind::FuncToPtrDecay, f, fptr);
        let (ptr, callee) = p.var("fp", fptr, false);
        let local = p.decl(ptr, addr);
        let direct = p.call(f, &[x]);
        let indirect = p.call(callee, &[direct]);
        let ret = p.s(S::Return(Some(indirect)));
        let body = p.scope(&[local, ret], &[]);
        p.host("both", pair, &[arg], body);
        let out = p.lower(target);
        let f = &out.mir.funcs[1];
        let desc = f.ret_struct_desc.unwrap();
        assert_eq!(desc.aapcs, AapcsSmallRet::Gprs(2));
        assert!(!desc.sysv_eb0_sse && desc.sysv_eb1_sse);
        assert_eq!(f.param_struct_layouts, [Some((16, 8))]);
        assert!(has(f, Op::ParamStructCopy) && has(f, Op::SymbolAddr));
        for op in [Op::Call, Op::CallIndirect] {
            let idx = f.insts.iter().position(|i| i.op == op).unwrap();
            let i = f.insts[idx];
            let arg = f.insts[idx - 1];
            assert_eq!(arg.op, Op::CallArgStruct);
            assert_eq!(arg.call_arg_struct_layout(), (16, 8));
            assert!(arg.call_arg_struct_abi().2.sysv_eb1_sse);
            assert_eq!(i.aux, 1);
            assert_eq!(SmallStructRetDesc::decode_u16(i.src1 as u16), desc);
            assert_eq!(f.stack_slots[(i.src1 >> 16) as usize].size, 16);
        }
        assert_eq!(f.insts.last().unwrap().src1, u32::from(desc.encode_u16()));
    }
}

#[test]
fn sret_and_indirect_by_reference_are_explicit_on_definitions_and_calls() {
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let mut spec = RecordSpec::c_struct(
            None,
            vec![
                M::field("a", T::I64),
                M::field("b", T::I64),
                M::field("c", T::I64),
            ],
        );
        if target == TargetArch::Ptx {
            spec.kind = RecordKind::CxxClass;
            spec.special_members = RecordSpecialMembers::nontrivial_copy_or_dtor();
        }
        let (_, record) = p.t.register_record(spec).unwrap();
        let (arg, x) = p.var("x", record, true);
        let ret = p.s(S::Return(Some(x)));
        let d = p.host("callee", record, &[arg], ret);
        let f = p.e(E::GlobalRef(d));
        let call = p.call(f, &[x]);
        let ret = p.s(S::Return(Some(call)));
        p.host("caller", record, &[arg], ret);
        let out = p.lower(target);
        for f in &out.mir.funcs {
            assert!(f.has_sret);
            assert_eq!(f.ret_struct_desc, None);
            assert_eq!(f.param_tys[0], Mt::Ptr);
            assert_eq!(f.param_struct_layouts[0], None);
            assert_eq!(
                f.param_struct_layouts[1],
                (target == TargetArch::X86_64).then_some((24, 8))
            );
            let ret = f.insts.last().unwrap();
            assert_eq!(ret.op, Op::Ret);
            assert_eq!(ret.src0, f.insts[0].dst);
        }
        let ins = &out.mir.funcs[1].insts;
        let idx = ins.iter().position(|i| i.op == Op::Call).unwrap();
        assert_eq!(ins[idx].aux, 2);
        assert_eq!(
            (ins[idx - 2].op, ins[idx - 2].aux, ins[idx - 2].src1),
            (Op::CallArg, 0, 1)
        );
        assert_eq!(
            ins[idx - 1].op,
            if target == TargetArch::X86_64 {
                Op::CallArgStruct
            } else {
                Op::CallArg
            }
        );
    }
}

#[test]
fn simd_lane_packing_arithmetic_splat_and_shuffle() {
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut p = Program::for_target(arch);
        let ty = p.t.intern_vector(T::F32, 4);
        let (arg, x) = p.var("x", ty, true);
        let three = p.a.f32_lit(3., SP);
        let scale = p.bin(BinOp::Mul, x, three);
        let neg = p.unary(UnaryOp::Neg, x);
        let sum = p.bin(BinOp::Add, scale, neg);
        let one = p.i(1);
        let insert = p.e(E::VectorInsertLane {
            vec_expr: sum,
            lane_index: one,
            value: three,
        });
        let mask = p.a.push_shuffle_mask(&[1, 7, 0, 5]);
        let shuffled = p.e(E::VectorShuffle {
            lhs: insert,
            rhs: x,
            mask,
        });
        let ret = p.s(S::Return(Some(shuffled)));
        p.host("shuffle", ty, &[arg], ret);
        let lane = p.e(E::VectorSubscript {
            vec_expr: x,
            lane_index: one,
        });
        let ret = p.s(S::Return(Some(lane)));
        p.host("extract", T::F32, &[arg], ret);
        let out = p.lower(arch);
        let f = &out.mir.funcs[0];
        assert_eq!(f.ret_ty, Mt::V128);
        assert_eq!(f.param_tys, [Mt::V128]);
        let aux = |op| f.insts.iter().find(|i| i.op == op).unwrap().aux;
        assert_eq!(unpack_shuffle32(aux(Op::SimdShuffle32)), [1, 7, 0, 5]);
        assert_eq!(
            SimdLaneKind::from_u16(aux(Op::SimdSplat)),
            SimdLaneKind::F32x4
        );
        assert_eq!(
            unpack_simd_lane_idx(aux(Op::SimdInsertLane)),
            (1, SimdLaneKind::F32x4)
        );
        assert_eq!(
            unpack_simd_unary(aux(Op::SimdUnary)),
            (SimdUnaryOp::Neg, SimdLaneKind::F32x4)
        );
        let ops: Vec<_> = f
            .insts
            .iter()
            .filter(|i| i.op == Op::SimdBinary)
            .map(|i| unpack_simd_bin(i.aux))
            .collect();
        assert_eq!(
            ops,
            [
                (SimdBinOp::Mul, SimdLaneKind::F32x4),
                (SimdBinOp::Add, SimdLaneKind::F32x4)
            ]
        );
        assert!(has(&out.mir.funcs[1], Op::SimdExtractLane));
    }
}

#[test]
fn global_sections_tls_visibility_relocations_and_raw_string_bytes() {
    let mut p = Program::default();
    let n = p.i(18);
    let m = p.i(24);
    let sum = p.bin(BinOp::Add, n, m);
    let a = p.global("a", T::I32, Linkage::Internal, Some(sum), false, true);
    let b = p.global("b", T::I32, Linkage::Common, None, false, true);
    let c = p.global("c", T::I32, Linkage::External, None, false, true);
    let d = p.global("d", T::I32, Linkage::External, None, false, false);
    let e = p.global("e", T::I32, Linkage::WeakODR, Some(m), false, false);
    let f = p.global("f", T::I32, Linkage::Common, None, false, false);
    let arr = p.t.intern_array(T::I32, Some(4));
    let init = p.init(&[(InitDesignator::ArrayIndex(2), sum)]);
    let g = p.global("g", arr, Linkage::Internal, Some(init), true, false);
    let base = p.e(E::GlobalRef(g));
    let two = p.i(2);
    let sub = p.e(E::Subscript { base, index: two });
    let addr = p.unary(UnaryOp::AddrOf, sub);
    let int_ptr = p.t.intern_ptr(T::I32);
    let h = p.global("h", int_ptr, Linkage::External, Some(addr), false, false);
    let j = p.global("j", T::I32, Linkage::External, None, false, false);
    let bytes = p.a.push_bytes(vec![0xff, 0, 65, 0]);
    let raw = p.e(E::StringLit(bytes));
    let ptr = p.t.intern_ptr(T::I8);
    let string = p.cast(CastKind::ArrayToPtrDecay, raw, ptr);
    let ret = p.s(S::Return(Some(string)));
    let k = p.host("string", ptr, &[], ret);
    let tls = p.e(E::GlobalRef(a));
    let ret = p.s(S::Return(Some(tls)));
    let get = p.host("get", T::I32, &[], ret);
    p.check();
    let mut info = CirSymbols::default();
    info.visibilities.insert(e, SymVisibility::Protected);
    info.visibilities.insert(k, SymVisibility::Hidden);
    info.extern_globals.insert(j, false);
    let out = lower_cir_with_symbols(
        &p.t,
        &p.a,
        &[a, b, c, d, e, f, g, h, j, k, get],
        TargetArch::X86_64,
        &SequentialBackend,
        &info,
    )
    .unwrap();
    let globals = &out.split.host.globals;
    assert!(out.split.device.globals.is_empty());
    assert_eq!(
        globals.iter().map(|g| g.section).collect::<Vec<_>>(),
        [
            Section::Tdata,
            Section::Tbss,
            Section::TlsExtern,
            Section::Extern,
            Section::Data,
            Section::Bss,
            Section::Rodata,
            Section::Data,
            Section::Bss
        ]
    );
    assert_eq!(globals[0].init_bytes, 42_i32.to_le_bytes());
    assert!(globals[2].section.is_extern() && globals[2].section.is_tls());
    assert_eq!(globals[0].linkage, SymLinkage::Local);
    assert_eq!(globals[4].linkage, SymLinkage::Weak);
    assert_eq!(&globals[6].init_bytes[8..12], &42_i32.to_le_bytes());
    let reloc = &globals[7].relocs[0];
    assert_eq!(
        (reloc.symbol.as_str(), reloc.addend, reloc.offset),
        ("g", 8, 0)
    );
    assert_eq!(
        out.split.host.sym_visibilities["e"],
        SymVisibility::Protected
    );
    assert_eq!(
        out.split.host.sym_visibilities["string"],
        SymVisibility::Hidden
    );
    assert_eq!(
        string_literal_bytes(&out.mir.rodata_strings[0]),
        [0xff, 0, 65]
    );
    assert!(has(&out.mir.funcs[0], Op::GlobalAddr));
    assert!(has(&out.mir.funcs[1], Op::SymbolAddr));
}

#[test]
fn kernel_device_calls_shared_and_constant_variables_split() {
    let mut p = Program::for_target(TargetArch::Ptx);
    let nine = p.i(9);
    let g = p.global("scale", T::I32, Linkage::Internal, Some(nine), true, false);
    let CirDecl::GlobalVar { addr_space, .. } = p.a.decl_mut(g) else {
        unreachable!()
    };
    *addr_space = AddrSpace::Constant;
    let (arg, x) = p.var("x", T::I32, true);
    let c = p.e(E::GlobalRef(g));
    let result = p.bin(BinOp::Mul, x, c);
    let ret = p.s(S::Return(Some(result)));
    let mul = p.func("scale_by", T::I32, &[arg], Some(ret), ExecSpace::HostDevice);
    let callee = p.e(E::GlobalRef(mul));
    let expr = p.call(callee, &[x]);
    let ret = p.s(S::Return(Some(expr)));
    let d = p.func("helper", T::I32, &[arg], Some(ret), ExecSpace::Device);
    let ptr = p.t.intern_ptr(T::I32);
    let (dst, out) = p.var("out", ptr, true);
    let (slot, tmp) = p.var("shared", T::I32, false);
    p.a.vars[slot.0 as usize].addr_space = AddrSpace::Shared;
    let callee = p.e(E::GlobalRef(d));
    let call = p.call(callee, &[nine]);
    let decl = p.decl(slot, call);
    let deref = p.unary(UnaryOp::Deref, out);
    let store = p.assign(deref, AssignOp::Assign, tmp);
    let body = p.scope(&[decl, store], &[]);
    p.func(
        "kernel",
        T::VOID,
        &[dst],
        Some(body),
        ExecSpace::GlobalKernel,
    );
    let ret = p.s(S::Return(None));
    p.host("host", T::VOID, &[], ret);
    let out = p.lower(TargetArch::Ptx);
    let host = &out.split.host;
    let device = &out.split.device;
    assert_eq!(
        host.funcs
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["scale_by", "host"]
    );
    assert_eq!(
        device
            .funcs
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["scale_by", "helper", "kernel"]
    );
    assert!(has(&host.funcs[0], Op::SymbolAddr));
    assert!(has(&device.funcs[0], Op::ConstVarAddr));
    assert_eq!(
        device.const_vars[0].init_bytes.as_deref(),
        Some(9_i32.to_le_bytes().as_slice())
    );
    assert_eq!(device.funcs[2].shared_vars[0].size, 4);
    assert!(has(&device.funcs[2], Op::SharedAddr) && has(&device.funcs[2], Op::Call));
    assert_eq!(device.funcs[2].call_symbols, ["helper"]);
    assert_eq!(
        device.funcs[2].exec_space,
        gpucc_ir::mir::ExecSpace::GlobalKernel
    );
}

#[test]
fn casts_unsigned_comparisons_and_dead_values() {
    let mut p = Program::default();
    let (arg, x) = p.var("x", T::U64, true);
    let a = p.cast(CastKind::IntegralTrunc, x, T::I16);
    let b = p.cast(CastKind::IntegralExtend, a, T::I64);
    let c = p.cast(CastKind::IntToFloat, b, T::F32);
    let d = p.cast(CastKind::FloatExtend, c, T::F64);
    let e = p.cast(CastKind::FloatTrunc, d, T::F32);
    let f = p.cast(CastKind::FloatToInt, e, T::U32);
    let ptr = p.t.intern_ptr(T::I8);
    let g = p.cast(CastKind::IntToPtr, f, ptr);
    let h = p.cast(CastKind::PtrToInt, g, T::U64);
    let null = p.e(E::NullPtrLit);
    let ne = p.bin(BinOp::Ne, g, null);
    let cmp = p.bin(BinOp::Lt, x, h);
    let both = p.bin(BinOp::BitAnd, ne, cmp);
    let dead = p.unary(UnaryOp::BitNot, x);
    let ignore = p.s(S::Expr(dead));
    let ret = p.s(S::Return(Some(both)));
    let body = p.scope(&[ignore, ret], &[]);
    p.host("convert", T::I32, &[arg], body);
    let out = p.lower(TargetArch::X86_64);
    let f = &out.mir.funcs[0];
    for op in [
        Op::SExt16,
        Op::SIToF32,
        Op::F32ToF64,
        Op::F64ToF32,
        Op::F32ToUI,
        Op::ZExt32To64,
    ] {
        assert!(has(f, op), "{op:?}");
    }
    assert!(
        f.insts
            .iter()
            .any(|i| i.op == Op::Cmp && i.aux == MirCond::ULt as u16)
    );
    assert!(!has(f, Op::BitNot));
}

#[test]
fn selected_declarations_errors_and_instruction_layout() {
    assert_eq!(size_of::<MirInst>(), 16);
    let mut p = Program::default();
    let r = p.s(S::Return(None));
    let good = p.host("ok", T::VOID, &[], r);
    let jump = cir_goto(&mut p.a, "missing", SP);
    let bad = p.host("bad", T::VOID, &[], jump);
    let b = p.s(S::Break);
    let invalid = p.host("invalid", T::VOID, &[], b);
    let lower = |decls: &[DeclId]| {
        lower_cir_to_mir(&p.t, &p.a, decls, TargetArch::AArch64, &SequentialBackend)
    };
    assert_eq!(lower(&[good, good]).unwrap().mir.funcs.len(), 1);
    assert!(lower(&[]).unwrap().mir.funcs.is_empty());
    assert!(lower(&[DeclId(999)]).is_err());
    assert!(lower(&[bad]).unwrap_err().contains("undefined label"));
    assert!(lower(&[invalid]).unwrap_err().contains("break outside"));
}

#[test]
fn ptx_param_memory_return_is_not_host_sret() {
    let mut p = Program::for_target(TargetArch::Ptx);
    let (_, record) =
        p.t.register_record(RecordSpec::c_struct(
            None,
            vec![
                M::field("x", T::I64),
                M::field("y", T::I64),
                M::field("z", T::I64),
            ],
        ))
        .unwrap();
    let (arg, x) = p.var("x", record, true);
    let ret = p.s(S::Return(Some(x)));
    let d = p.func("device_id", record, &[arg], Some(ret), ExecSpace::Device);
    let callee = p.e(E::GlobalRef(d));
    let call = p.call(callee, &[x]);
    let ret = p.s(S::Return(Some(call)));
    p.func("device_call", record, &[arg], Some(ret), ExecSpace::Device);
    let out = p.lower(TargetArch::Ptx);
    assert!(out.split.host.funcs.is_empty());
    let funcs = &out.split.device.funcs;
    assert_eq!(funcs.len(), 2);
    for f in funcs {
        assert!(!f.has_sret);
        assert_eq!(f.param_struct_layouts, [Some((24, 8))]);
        let desc = f.ret_struct_desc.unwrap();
        assert_eq!((desc.byte_size, desc.align()), (24, 8));
        for i in &f.insts {
            if matches!(i.op, Op::Call | Op::Ret) {
                assert_eq!(SmallStructRetDesc::decode_u16(i.src1 as u16), desc);
            }
        }
    }
    assert!(has(&funcs[1], Op::CallArgStruct));
}

#[test]
fn while_and_backward_goto_with_partial_initialization() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (arg, _) = p.var("ptr", ptr, true);
    let dtor = p.func("release", T::VOID, &[arg], None, ExecSpace::Host);
    let (nvar, n) = p.var("n", T::I32, true);
    let keep = p.func("keep", T::VOID, &[arg], None, ExecSpace::Host);
    let inner = p.func("inner", T::VOID, &[arg], None, ExecSpace::Host);
    let (before, witness) = p.var("before", T::I32, false);
    let (obj, _) = p.var("x", T::I32, false);
    let (nested, _) = p.var("nested", T::I32, false);
    let start = cir_label(&mut p.a, "start", SP);
    let zero = p.i(0);
    let one = p.i(1);
    let finished = p.bin(BinOp::Eq, n, zero);
    let first = p.decl(before, one);
    let ret = p.s(S::Return(Some(witness)));
    let early = p.s(S::If {
        cond: finished,
        then_branch: ret,
        else_branch: None,
    });
    let init = p.decl(obj, one);
    let dec = p.unary(UnaryOp::PostDec, n);
    let dec = p.s(S::Expr(dec));
    let go = cir_goto(&mut p.a, "start", SP);
    let last = p.decl(nested, one);
    let block = p.scope(
        &[last, dec, go],
        &[CleanupAction::RaiiDtor {
            var: nested,
            dtor: inner,
        }],
    );
    let w = p.s(S::While {
        cond: n,
        body: block,
        is_do_while: false,
    });
    let body = p.scope(
        &[first, start, early, init, w, ret],
        &[
            CleanupAction::RaiiDtor {
                var: before,
                dtor: keep,
            },
            CleanupAction::RaiiDtor { var: obj, dtor },
        ],
    );
    p.host("back", T::I32, &[nvar], body);
    let out = p.lower(TargetArch::AArch64);
    for i in 0..=3 {
        let mut calls = Vec::new();
        assert_eq!(execute(&out.mir.funcs[0], &[i], &mut calls), 1);
        let mut expected = ["inner", "release"].repeat(i as usize);
        expected.push("keep");
        assert_eq!(calls, expected);
    }
}

#[test]
fn volatile_load_survives_dce_but_unevaluated_load_does_not() {
    let mut p = Program::default();
    let ty = p.t.intern_qualified(T::I32, TypeQuals::VOLATILE);
    let g = p.global("volatile", ty, Linkage::External, None, false, false);
    let v = p.e(E::GlobalRef(g));
    let read = p.s(S::Expr(v));
    let inc = p.unary(UnaryOp::PostInc, v);
    let size = p.e(E::SizeOfExpr(inc));
    let ret = p.s(S::Return(Some(size)));
    let body = p.scope(&[read, ret], &[]);
    p.host("query", T::U64, &[], body);
    let out = p.lower(TargetArch::X86_64);
    let f = &out.mir.funcs[0];
    assert_eq!(
        f.insts
            .iter()
            .filter(|i| i.op == Op::Load && i.has_side_effects())
            .count(),
        1
    );
    assert!(!has(f, Op::Store));
    assert!(
        f.insts
            .iter()
            .any(|i| i.op == Op::ConstInt && i.const_int_val() == 4)
    );
}

#[test]
fn constexpr_environment_owns_fx_maps_and_borrows_caller_locals() {
    use gpucc_ir::constexpr_eval::{ConstEnv, ConstExpr, ConstFuncDef, ConstStmt, ConstVal};
    use rustc_hash::FxHashMap;
    let mut env = ConstEnv::new();
    env.insert_const("n", ConstVal::i32(7));
    let _: &FxHashMap<_, _> = &env.constants;
    let _: &FxHashMap<_, _> = &env.funcs;
    let x = ConstExpr::Var("n".into());
    let locals = std::collections::HashMap::from([("n".into(), ConstVal::i32(11))]);
    assert_eq!(env.eval_expr(&x, &locals).unwrap(), ConstVal::i32(11));
    assert_eq!(
        env.eval_expr(&x, &FxHashMap::default()).unwrap(),
        ConstVal::i32(7)
    );
    env.register_func(ConstFuncDef {
        symbol: "id".into(),
        params: vec![("n".into(), None)],
        has_this: false,
        ret_int_kind: None,
        body: vec![ConstStmt::Return(Some(x))],
    });
    assert_eq!(
        env.eval_call("id", &[ConstVal::i32(91)]).unwrap(),
        ConstVal::i32(91)
    );
}

#[test]
fn host_device_body_specializes_signature_and_nested_calls_for_ptx() {
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut p = Program::for_target(target);
        let words = p.t.intern_array(T::I64, Some(3));
        let (_, record) =
            p.t.register_record(RecordSpec::c_struct(None, vec![M::field("v", words)]))
                .unwrap();
        let (arg, x) = p.var("x", record, true);
        let ext = p.func("dual_extern", record, &[arg], None, ExecSpace::HostDevice);
        let callee = p.e(E::GlobalRef(ext));
        let call = p.call(callee, &[x]);
        let ret = p.s(S::Return(Some(call)));
        p.func("dual", record, &[arg], Some(ret), ExecSpace::HostDevice);
        let out = p.lower(target);
        let host = &out.split.host;
        let device = &out.split.device;
        assert!(host.funcs[0].has_sret);
        assert_eq!(host.externs[0].param_tys[0], Mt::Ptr);
        let host_call = host.funcs[0]
            .insts
            .iter()
            .find(|i| i.op == Op::Call)
            .unwrap();
        assert_eq!(host_call.aux, 2);
        assert!(!device.funcs[0].has_sret);
        assert_eq!(device.funcs[0].ret_struct_desc.unwrap().byte_size, 24);
        assert_eq!(device.externs[0].param_struct_layouts, [Some((24, 8))]);
        let device_call = device.funcs[0]
            .insts
            .iter()
            .find(|i| i.op == Op::Call)
            .unwrap();
        assert_eq!(device_call.aux, 1);
        assert_eq!(
            SmallStructRetDesc::decode_u16(device_call.src1 as u16).byte_size,
            24
        );
    }
}

#[test]
fn transparent_union_call_reinterprets_member_and_uses_first_member_abi() {
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let mut spec =
            RecordSpec::c_union(None, vec![M::field("bits", T::U64), M::field("d", T::F64)]);
        spec.is_transparent_union = true;
        let (record, union) = p.t.register_record(spec).unwrap();
        let (u, base) = p.var("u", union, true);
        let bits = p.e(E::MemberAccess {
            base,
            record,
            field_idx: 0,
            is_arrow: false,
        });
        let ret = p.s(S::Return(Some(bits)));
        let callee = p.host("take", T::U64, &[u], ret);
        let f = p.e(E::GlobalRef(callee));
        let (d, value) = p.var("value", T::F64, true);
        let call = p.call(f, &[value]);
        let ret = p.s(S::Return(Some(call)));
        let caller = p.host("send", T::U64, &[d], ret);
        p.check();
        let E::Call { args, .. } = p.a.expr(call).kind else {
            panic!()
        };
        let wrapped = p.a.get_expr_slice(args)[0];
        let E::Cast {
            kind: CastKind::TransparentUnionWrap { member_index: 1 },
            src,
            ..
        } = p.a.expr(wrapped).kind
        else {
            panic!()
        };
        // Both checked and typed, still unwrapped calls are supported. The
        // latter would try to dereference a floating-point register without
        // the transparent-union nanopass.
        for arg in [wrapped, src] {
            p.a.expr_lists[args.start as usize] = arg;
            let backend = ParallelCpuBackend::with_threads_and_grain(2, 1);
            let out = lower_cir_to_mir(&p.t, &p.a, &[caller, callee], target, &backend).unwrap();
            let fs = &out.mir.funcs;
            assert_eq!(fs[1].param_tys, [Mt::U64]);
            assert_eq!(fs[1].param_struct_layouts, [None]);
            let staged = fs[0].insts.iter().find(|i| i.op == Op::CallArg).unwrap();
            assert_eq!((staged.aux, staged.ty), (0, Mt::U64));
            assert!(!has(&fs[0], Op::CallArgStruct));
            let mut calls = Vec::new();
            let value = (-4.75f64).to_bits();
            assert_eq!(
                run(fs, &fs[0], &[value], &mut calls, &mut |_, _, _| {}),
                value
            );
            assert_eq!(calls, ["take"]);
            assert_eq!(p.a.get_expr_slice(args), [arg]);
        }
    }
}

#[test]
fn reordered_roots_relocate_imports_but_preserve_symbol_overrides() {
    let mut p = Program::default();
    let import = p.func("import", T::I32, &[], None, ExecSpace::Host);
    let callee = p.e(E::GlobalRef(import));
    let call = p.call(callee, &[]);
    let ret = p.s(S::Return(Some(call)));
    let caller = p.host("caller", T::I32, &[], ret);
    let g = p.global("defined", T::I32, Linkage::External, None, false, false);
    let other = p.global("external", T::I32, Linkage::External, None, false, false);
    p.check();
    let mut info = CirSymbols::default();
    info.visibilities.insert(import, SymVisibility::Internal);
    info.visibilities.insert(caller, SymVisibility::Hidden);
    info.visibilities.insert(g, SymVisibility::Protected);
    info.extern_globals.insert(g, false);
    let roots = [g, other, caller, caller];
    let out = lower_cir_with_symbols(
        &p.t,
        &p.a,
        &roots,
        TargetArch::AArch64,
        &ParallelCpuBackend::with_threads_and_grain(2, 1),
        &info,
    )
    .unwrap();
    assert!(out.mir.externs.is_empty());
    assert_eq!(out.mir.funcs.len(), 1);
    assert_eq!(out.mir.funcs[0].call_symbols, ["import"]);
    assert_eq!(out.mir.globals[0].section, Section::Bss);
    assert_eq!(out.mir.globals[1].section, Section::Extern);
    assert_eq!(out.mir.sym_visibilities.len(), 2);
    assert_eq!(out.mir.sym_visibilities["caller"], SymVisibility::Hidden);
    assert_eq!(
        out.mir.sym_visibilities["defined"],
        SymVisibility::Protected
    );
}

#[test]
fn packed_64_bit_update_straddles_nine_bytes_and_keeps_both_neighbors() {
    use InitDesignator::Bitfield;
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let mut spec = RecordSpec::c_struct(
            None,
            vec![
                M::bitfield(Some("lo"), T::U8, 7),
                M::bitfield(Some("wide"), T::U64, 64),
                M::bitfield(Some("hi"), T::U8, 1),
            ],
        );
        spec.packed = true;
        let (record, ty) = p.t.register_record(spec).unwrap();
        assert_eq!(p.t.size_of(ty), 9);
        let (obj, base) = p.var("obj", ty, false);
        let lo = p.i(83);
        let hi = p.i(1);
        let n = 0xfedc_ba98_7654_3210_u64;
        let wide = p.a.uint_lit(n.into(), T::U64, SP);
        let init = p.init(&[(Bitfield(0), lo), (Bitfield(1), wide), (Bitfield(2), hi)]);
        let g = p.global("bytes", ty, Linkage::Internal, Some(init), false, false);
        let decl = p.decl(obj, init);
        let [low, field, high] = [0, 1, 2].map(|bitfield_idx| {
            p.e(E::BitfieldAccess {
                base,
                record,
                bitfield_idx,
                is_arrow: false,
            })
        });
        let (arg, x) = p.var("x", T::U64, true);
        let assign = p.assign(field, AssignOp::BitXorAssign, x);
        let times = p.i(7);
        let top = p.bin(BinOp::Shl, high, times);
        let neighbors = p.bin(BinOp::BitOr, low, top);
        let result = p.bin(BinOp::Add, field, neighbors);
        let ret = p.s(S::Return(Some(result)));
        let body = p.scope(&[decl, assign, ret], &[]);
        let f = p.host("straddle", T::U64, &[arg], body);
        p.check();
        let out = lower_cir_to_mir(
            &p.t,
            &p.a,
            &[g, f],
            target,
            &ParallelCpuBackend::with_threads_and_grain(2, 1),
        )
        .unwrap();
        let expected = ((u128::from(n) << 7) | (1 << 71) | 83).to_le_bytes();
        assert_eq!(out.mir.globals[0].init_bytes, &expected[..9]);
        let f = &out.mir.funcs[0];
        for x in [0, u64::MAX, 0xa55a_1111_2222_f00d] {
            assert_eq!(execute(f, &[x], &mut vec![]), (n ^ x).wrapping_add(211));
        }
    }
}

#[test]
fn bitfield_stores_respect_c11_memory_locations_and_isolated_units() {
    for (separator, ordinary) in [(true, false), (false, true), (true, true), (false, false)] {
        let mut p = Program::default();
        let mut members = vec![M::bitfield(Some("a"), T::U64, 32)];
        if separator {
            members.push(M::bitfield(None, T::I32, 0));
        }
        members.push(M::bitfield(Some("b"), T::I64, 5));
        if ordinary {
            members.push(M::field("c", T::U8));
        }
        let (record, ty) =
            p.t.register_record(RecordSpec::c_struct(None, members))
                .unwrap();
        let (obj, base) = p.var("obj", ty, false);
        let decl = p.s(S::VarDecl {
            var: obj,
            init: None,
        });
        let lhs = p.e(E::BitfieldAccess {
            base,
            record,
            bitfield_idx: 1,
            is_arrow: false,
        });
        let n = p.i(-7);
        let store = p.assign(lhs, AssignOp::Assign, n);
        let ret = p.s(S::Return(Some(lhs)));
        let body = p.scope(&[decl, store, ret], &[]);
        p.host("update", T::I64, &[], body);
        let out = p.lower(TargetArch::AArch64);
        let f = &out.mir.funcs[0];
        assert_eq!(f.stack_slots[0].size, 8);
        let mut trace = vec![];
        let mut access = |op, addr, n| {
            if (16..24).contains(&addr) {
                trace.push((op, addr - 16, n));
            }
        };
        assert_eq!(run(&[], f, &[], &mut vec![], &mut access) as i64, -7);
        let (off, width) = if separator || ordinary {
            (4, 1)
        } else {
            (0, 8)
        };
        assert_eq!(
            trace,
            [
                (Op::Load, off, width),
                (Op::Store, off, width),
                (Op::Load, off, width)
            ]
        );
    }
}

#[test]
fn goto_during_initialization_does_not_destroy_unconstructed_object() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (arg, _) = p.var("p", ptr, true);
    let dtor = p.func("destroy", T::VOID, &[arg], None, ExecSpace::Host);
    let release = p.func("release", T::VOID, &[arg], None, ExecSpace::Host);
    let (mode, cond) = p.var("mode", T::I32, true);
    let (x, _) = p.var("x", T::I32, false);
    let (y, _) = p.var("y", T::I32, false);
    let one = p.i(1);
    let first = p.decl(x, one);
    let go = cir_goto(&mut p.a, "out", SP);
    let jump = p.s(S::If {
        cond,
        then_branch: go,
        else_branch: None,
    });
    let body = p.scope(&[jump], &[]);
    let rhs = p.e(E::StmtExpr {
        body,
        result: Some(one),
    });
    let second = p.decl(y, rhs);
    let actions = [
        CleanupAction::AttrCleanup {
            var: x,
            cleanup_fn: release,
        },
        CleanupAction::RaiiDtor { var: y, dtor },
    ];
    let scope = p.scope(&[first, second], &actions);
    let label = cir_label(&mut p.a, "out", SP);
    let body = p.scope(&[scope, label], &[]);
    let good = p.host("exit", T::VOID, &[mode], body);
    // A jump *into* the initialized lifetime is not an unwind edge.
    let body = p.scope(&[go, first, label], &actions[..1]);
    let bad = p.host("enter", T::VOID, &[], body);
    p.check();
    let lower = |d| lower_cir_to_mir(&p.t, &p.a, &[d], TargetArch::AArch64, &SequentialBackend);
    assert!(lower(bad).unwrap_err().contains("enters a cleanup scope"));
    let out = lower(good).unwrap();
    let mut calls = Vec::new();
    execute(&out.mir.funcs[0], &[0], &mut calls);
    assert_eq!(calls, ["destroy", "release"]);
    calls.clear();
    execute(&out.mir.funcs[0], &[1], &mut calls);
    assert_eq!(calls, ["release"]);
}

#[test]
fn signedness_follows_checked_operands_including_promoted_plain_char() {
    use BinOp::*;
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let mut expected = vec![];
        for (ty, signed) in [
            (T::I32, true),
            (T::U32, false),
            (T::I64, true),
            (T::U64, false),
        ] {
            let (a, x) = p.var("x", ty, true);
            let (b, y) = p.var("y", ty, true);
            let raw = if p.t.size_of(ty) == 8 {
                (-17i64) as u64
            } else {
                (-17i32) as u32 as u64
            };
            let less = u64::from(signed);
            for (op, code, cmp, value) in [
                (
                    Div,
                    if signed { Op::SDiv } else { Op::UDiv },
                    None,
                    if signed { -5i64 as u64 } else { raw / 3 },
                ),
                (
                    Rem,
                    if signed { Op::SRem } else { Op::URem },
                    None,
                    if signed { -2i64 as u64 } else { raw % 3 },
                ),
                (
                    Shr,
                    if signed { Op::AShr } else { Op::LShr },
                    None,
                    if signed { -3i64 as u64 } else { raw >> 3 },
                ),
                (
                    Lt,
                    Op::Cmp,
                    Some(if signed { MirCond::SLt } else { MirCond::ULt }),
                    less,
                ),
                (
                    Le,
                    Op::Cmp,
                    Some(if signed { MirCond::SLe } else { MirCond::ULe }),
                    less,
                ),
                (
                    Gt,
                    Op::Cmp,
                    Some(if signed { MirCond::SGt } else { MirCond::UGt }),
                    1 - less,
                ),
                (
                    Ge,
                    Op::Cmp,
                    Some(if signed { MirCond::SGe } else { MirCond::UGe }),
                    1 - less,
                ),
            ] {
                // The count's signedness and width do not determine right shift.
                let rhs = if op == Shr {
                    let kind = if p.t.size_of(ty) == 8 {
                        CastKind::BitCast
                    } else {
                        CastKind::IntegralExtend
                    };
                    p.cast(kind, y, if signed { T::U64 } else { T::I64 })
                } else {
                    y
                };
                let v = p.bin(op, x, rhs);
                let ret = p.s(S::Return(Some(v)));
                let result = if op.is_comparison() { T::I32 } else { ty };
                p.host(&format!("op_{}", expected.len()), result, &[a, b], ret);
                let value = if p.t.size_of(result) == 8 {
                    value
                } else {
                    value as u32 as u64
                };
                expected.push((code, cmp, raw, value));
            }
        }
        let (c, ch) = p.var("c", p.t.plain_char_ty(), true);
        let one = p.i(1);
        let shift = p.bin(Shr, ch, one);
        let ret = p.s(S::Return(Some(shift)));
        p.host("plain_char", T::I32, &[c], ret);
        let out = p.lower(target);
        for (f, (op, cmp, x, want)) in out.mir.funcs.iter().zip(expected) {
            let i = f.insts.iter().find(|i| i.op == op).unwrap();
            if let Some(cond) = cmp {
                assert_eq!(MirCond::from_u16(i.aux), cond);
            }
            assert_eq!(execute(f, &[x, 3], &mut vec![]), want, "{}", f.name);
        }
        let f = out.mir.funcs.last().unwrap();
        // Both unsigned and signed char promote to *signed* int; the
        // extension, not the subsequent arithmetic shift, differs by target.
        let unsigned = target == TargetArch::AArch64;
        if unsigned {
            // The unsigned byte load already proves all high bits zero.
            assert!(f.insts.iter().any(|i| i.op == Op::Load && i.ty == Mt::U8));
            assert!(!has(f, Op::ZExt8) && !has(f, Op::SExt8));
        } else {
            assert!(has(f, Op::SExt8));
        }
        assert!(has(f, Op::AShr));
        assert_eq!(
            execute(f, &[0x80], &mut vec![]) as i32,
            if unsigned { 64 } else { -64 }
        );
    }
}

#[test]
fn negative_ptrdiff_and_signed_offsets_scale_in_both_directions() {
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let (_, triple) =
            p.t.register_record(RecordSpec::c_struct(
                None,
                vec![
                    M::field("a", T::I32),
                    M::field("b", T::I32),
                    M::field("c", T::I32),
                ],
            ))
            .unwrap();
        for (i, elem) in [T::I32, triple].into_iter().enumerate() {
            let ptr = p.t.intern_ptr(elem);
            let (p0, base) = p.var("p0", ptr, true);
            let (idx, n) = p.var("n", T::I32, true);
            let add = p.bin(BinOp::Add, base, n);
            let sub = p.bin(BinOp::Sub, base, n);
            let diff = p.bin(BinOp::Sub, base, add);
            for (label, expr, ret_ty) in
                [("add", add, ptr), ("sub", sub, ptr), ("diff", diff, T::I64)]
            {
                let ret = p.s(S::Return(Some(expr)));
                p.host(&format!("{label}{i}"), ret_ty, &[p0, idx], ret);
            }
            let array = p.t.intern_array(elem, Some(10));
            let g = p.global(
                &format!("array{i}"),
                array,
                Linkage::Internal,
                None,
                false,
                false,
            );
            let a = p.e(E::GlobalRef(g));
            let five = p.i(5);
            let three = p.i(-3);
            let start = p.bin(BinOp::Add, a, five);
            let at = p.bin(BinOp::Add, start, three);
            p.global(
                &format!("ref{i}"),
                ptr,
                Linkage::Internal,
                Some(at),
                false,
                false,
            );
        }
        let out = p.lower(target);
        for (i, stride) in [4, 12].into_iter().enumerate() {
            let fs = &out.mir.funcs[i * 3..];
            assert!(has(&fs[2], Op::SDiv) && !has(&fs[2], Op::UDiv));
            for n in [3i32, -3, 0] {
                let args = [0x1_0000_0000, n as u32 as u64];
                let offset = stride * i64::from(n);
                assert_eq!(
                    execute(&fs[0], &args, &mut vec![]),
                    args[0].wrapping_add_signed(offset)
                );
                assert_eq!(
                    execute(&fs[1], &args, &mut vec![]),
                    args[0].wrapping_sub_signed(offset)
                );
                assert_eq!(execute(&fs[2], &args, &mut vec![]) as i64, -i64::from(n));
            }
            let reloc = &out.mir.globals[2 * i + 1].relocs[0];
            assert_eq!(reloc.symbol, format!("array{i}"));
            assert_eq!(reloc.addend, 2 * stride);
        }
    }
}

#[test]
fn constant_short_circuit_and_dynamic_void_and_record_conditionals() {
    let mut p = Program::default();
    let (c, cond) = p.var("c", T::I32, true);
    let mut side_effect = |name, ty| {
        let ext = p.func(name, ty, &[], None, ExecSpace::Host);
        let f = p.e(E::GlobalRef(ext));
        p.call(f, &[])
    };
    let tick = side_effect("tick", T::I32);
    let then_expr = side_effect("yes", T::VOID);
    let else_expr = side_effect("no", T::VOID);
    for (op, value) in [(BinOp::LogicalAnd, 0), (BinOp::LogicalOr, 1)] {
        let lhs = p.i(value);
        let expr = p.bin(op, lhs, tick);
        let ret = p.s(S::Return(Some(expr)));
        p.host(&format!("short{value}"), T::I32, &[], ret);
    }
    let choice = p.e(E::Select {
        cond,
        then_expr,
        else_expr,
    });
    let ret = p.s(S::Return(Some(choice)));
    p.host("choose_void", T::VOID, &[c], ret);
    let (record, ty) =
        p.t.register_record(RecordSpec::c_struct(None, vec![M::field("n", T::I32)]))
            .unwrap();
    let [then_expr, else_expr] = [41, 93].map(|n| {
        let n = p.i(n);
        let init = p.init(&[(InitDesignator::Field(0), n)]);
        p.e(E::CompoundLiteral { ty, init })
    });
    let base = p.e(E::Select {
        cond,
        then_expr,
        else_expr,
    });
    let projection = p.e(E::MemberAccess {
        base,
        record,
        field_idx: 0,
        is_arrow: false,
    });
    let ret = p.s(S::Return(Some(projection)));
    p.host("choose_record", T::I32, &[c], ret);
    let out = p.lower(TargetArch::X86_64);
    let fs = &out.mir.funcs;
    for (i, f) in fs[..2].iter().enumerate() {
        let mut calls = vec![];
        assert_eq!(execute(f, &[], &mut calls), i as u64);
        assert!(calls.is_empty() && !has(f, Op::Call));
    }
    for (c, name, n) in [(0, "no", 93), (1, "yes", 41)] {
        let mut calls = vec![];
        execute(&fs[2], &[c], &mut calls);
        assert_eq!(calls, [name]);
        assert_eq!(execute(&fs[3], &[c], &mut vec![]), n);
    }
}

// By-value arguments enter via a definition and leave via a call to a
// declaration with the same signature. This exercises both encoder paths.
fn forward(p: &mut Program, name: &str, ty: Ty, params: &[Ty]) -> FuncSig {
    let (vars, args): (Vec<_>, Vec<_>) = params
        .iter()
        .enumerate()
        .map(|(i, &ty)| p.var(&format!("p{i}"), ty, true))
        .unzip();
    let ext = p.func(&format!("c_{name}"), ty, &vars, None, ExecSpace::Host);
    let f = p.e(E::GlobalRef(ext));
    let v = p.call(f, &args);
    let ret = p.s(S::Return(Some(v)));
    p.host(name, ty, &vars, ret);
    FuncSig {
        ret_ty: ty,
        params: params.to_vec(),
        is_variadic: false,
    }
}

fn check_forward(f: &MirFunc, ext: &gpucc_ir::mir::MirExtern) {
    assert_eq!(f.param_tys, ext.param_tys);
    assert_eq!(f.param_struct_layouts, ext.param_struct_layouts);
    assert_eq!(f.ret_ty, ext.ret_ty);
    assert_eq!(f.ret_struct_desc, ext.ret_struct_desc);
    let pos = f.insts.iter().position(|i| i.op == Op::Call).unwrap();
    let call = f.insts[pos];
    assert_eq!(call.aux as usize, f.param_tys.len());
    assert_eq!(call.ty, f.ret_ty);
    if let Some(d) = f.ret_struct_desc {
        assert_eq!(SmallStructRetDesc::decode_u16(call.src1 as u16), d);
        assert_eq!(f.insts.last().unwrap().src1, u32::from(d.encode_u16()));
        let slot = f.stack_slots[(call.src1 >> 16) as usize];
        assert!(slot.size >= u32::from(d.byte_size).next_multiple_of(8));
    } else {
        assert_eq!(call.src1, 0);
    }
    for (i, arg) in f.insts[pos - f.param_tys.len()..pos].iter().enumerate() {
        assert_eq!(arg.aux as usize, i);
        if let Some((sz, al)) = f.param_struct_layouts[i] {
            assert_eq!(arg.op, Op::CallArgStruct);
            assert_eq!(
                arg.call_arg_struct_abi(),
                (sz, al, f.param_tys[i].decode_struct_param_abi(sz))
            );
            assert!(f.insts.iter().any(|inst| inst.op == Op::ParamStructCopy
                && inst.aux as usize == i
                && inst.src1 == sz));
        } else {
            assert_eq!((arg.op, arg.ty), (Op::CallArg, f.param_tys[i]));
            assert_eq!(arg.src1, u32::from(i == 0 && f.has_sret));
        }
    }
}

fn record(p: &mut Program, types: &[Ty]) -> Ty {
    let fields = types
        .iter()
        .enumerate()
        .map(|(i, &ty)| M::field(format!("m{i}"), ty))
        .collect();
    p.t.register_record(RecordSpec::c_struct(None, fields))
        .unwrap()
        .1
}

#[test]
fn aggregate_spills_preserve_hfa_and_mixed_bank_descriptors_with_and_without_sret() {
    for (target, abi) in [
        (TargetArch::AArch64, &Aapcs64Abi as &dyn TargetAbi),
        (TargetArch::X86_64, &SysvAmd64Abi),
    ] {
        let mut p = Program::for_target(target);
        let hfa = record(&mut p, &[T::F32; 3]);
        let pair = record(&mut p, &[T::I64; 2]);
        let big = record(&mut p, &[T::I64; 3]);
        let mixed = record(&mut p, &[T::F64, T::I64]);
        let mut params = vec![T::F64; 7];
        params.extend([hfa, T::F64]);
        let sig = forward(&mut p, "spill_fp", hfa, &params);
        let plan = abi.classify_function(&p.t, &sig);
        assert_eq!(plan.stack_arg_offsets[7], Some(0));
        // AAPCS exhausts the entire FP bank; SysV rolls back an unsuccessful
        // two-XMM allocation and still uses xmm7 for the last double.
        assert_eq!(
            plan.stack_arg_offsets[8],
            (target == TargetArch::AArch64).then_some(16)
        );
        let mut params = vec![T::I64; 7];
        params.extend([pair, mixed, big, T::I64]);
        let sig = forward(&mut p, "spill_int", big, &params);
        let plan = abi.classify_function(&p.t, &sig);
        assert_eq!(
            plan.ret,
            AbiReturnPlan::IndirectSret {
                via_x8: target == TargetArch::AArch64
            }
        );
        if target == TargetArch::AArch64 {
            assert_eq!(
                plan.stack_arg_offsets[7..],
                [Some(0), Some(16), Some(32), Some(40)]
            );
        } else {
            assert_eq!(
                plan.stack_arg_offsets[7..],
                [Some(16), Some(32), Some(48), Some(72)]
            );
        }
        forward(&mut p, "mixed", mixed, &[mixed]);
        let mut spec =
            RecordSpec::c_struct(None, vec![M::field("a", T::U8), M::field("b", T::U64)]);
        spec.packed = true;
        let (_, packed) = p.t.register_record(spec).unwrap();
        forward(&mut p, "packed", packed, &[packed]);
        let out = p.lower(target);
        for (f, ext) in out.mir.funcs.iter().zip(&out.mir.externs) {
            check_forward(f, ext);
        }
        let fs = &out.mir.funcs;
        let d = fs[0].ret_struct_desc.unwrap();
        assert_eq!(d.aapcs, AapcsSmallRet::HfaF32(3));
        assert!(d.sysv_eb0_sse && d.sysv_eb1_sse);
        assert_eq!(fs[0].param_struct_layouts[7], Some((12, 4)));
        assert_eq!(
            fs[0].param_tys[7].decode_struct_param_abi(12).aapcs,
            d.aapcs
        );
        assert!(fs[1].has_sret);
        assert_eq!(
            fs[1].param_struct_layouts[8..],
            [
                Some((16, 8)),
                Some((16, 8)),
                (target == TargetArch::X86_64).then_some((24, 8)),
                None
            ]
        );
        let d = fs[2].ret_struct_desc.unwrap();
        assert!(d.sysv_eb0_sse && !d.sysv_eb1_sse);
        assert_eq!(d.aapcs, AapcsSmallRet::Gprs(2));
        assert_eq!(fs[3].has_sret, target == TargetArch::X86_64);
        let ty = *fs[3].param_tys.last().unwrap();
        assert_eq!(
            ty.decode_struct_param_abi(9).sysv_memory,
            target == TargetArch::X86_64
        );
    }
}

#[test]
fn transparent_union_array_member_passed_as_stored_not_decayed_or_returned() {
    for target in TARGETS {
        let mut p = Program::for_target(target);
        let floats = p.t.intern_array(T::F64, Some(2));
        let ints = p.t.intern_array(T::I64, Some(2));
        let mut spec = RecordSpec::c_union(None, vec![M::field("a", floats), M::field("b", ints)]);
        spec.is_transparent_union = true;
        let (_, union) = p.t.register_record(spec).unwrap();
        forward(&mut p, "arrays", union, &[union]);
        let out = p.lower(target);
        let f = &out.mir.funcs[0];
        check_forward(f, &out.mir.externs[0]);
        assert_eq!(f.param_struct_layouts, [Some((16, 8))]);
        let d = f.ret_struct_desc.unwrap();
        assert_eq!(d.aapcs, AapcsSmallRet::Gprs(2));
        assert!(!d.sysv_eb0_sse && !d.sysv_eb1_sse);
        if target != TargetArch::Ptx {
            let arg = f.param_tys[0].decode_struct_param_abi(16);
            assert_eq!(arg.aapcs, AapcsSmallRet::HfaF64(2));
            assert!(arg.sysv_eb0_sse && arg.sysv_eb1_sse);
        }
    }
}

#[test]
fn aligned_aapcs_composites_use_even_gpr_pairs_and_stack_slots() {
    let mut p = Program::for_target(TargetArch::AArch64);
    let mut first = M::field("x", T::I64);
    let M::Field { ref mut align, .. } = first else {
        unreachable!()
    };
    *align = Some(AlignSpec::IsoAlignas(16));
    let (_, pair) =
        p.t.register_record(RecordSpec::c_struct(
            None,
            vec![first, M::field("y", T::I64)],
        ))
        .unwrap();
    let mut params = vec![T::I64, pair];
    params.extend([T::I64; 5]);
    params.extend([pair, T::I64]);
    let sig = forward(&mut p, "aligned", pair, &params);
    let plan = Aapcs64Abi.classify_function(&p.t, &sig);
    assert_eq!(plan.arg_reg_indices[..3], [Some(0), Some(2), Some(4)]);
    assert_eq!(plan.stack_arg_offsets[6..], [Some(0), Some(16), Some(32)]);
    let out = p.lower(TargetArch::AArch64);
    let f = &out.mir.funcs[0];
    check_forward(f, &out.mir.externs[0]);
    // Current codegen advances by argument words with no implicit integer
    // alignment. Both register and stack gaps must be represented explicitly.
    assert_eq!(f.param_tys.len(), params.len() + 2);
    assert_eq!(f.param_struct_layouts[2], Some((16, 16)));
    assert_eq!(f.param_struct_layouts[9], Some((16, 16)));
}

#[test]
fn sysv_stack_spill_keeps_padding_that_does_not_consume_a_register() {
    let mut p = Program::for_target(TargetArch::X86_64);
    let mut spec = RecordSpec::c_struct(None, vec![M::field("value", T::I64)]);
    spec.align = Some(AlignSpec::GnuAligned(16));
    let (_, ty) = p.t.register_record(spec).unwrap();
    let mut params = vec![T::I64; 5];
    params.extend([ty, ty, T::I64]);
    let sig = forward(&mut p, "padded", ty, &params);
    let plan = SysvAmd64Abi.classify_function(&p.t, &sig);
    assert_eq!(plan.stack_arg_offsets[5..], [None, Some(0), Some(16)]);
    let out = p.lower(TargetArch::X86_64);
    let f = &out.mir.funcs[0];
    check_forward(f, &out.mir.externs[0]);
    assert_eq!(
        f.param_struct_layouts[5..],
        [Some((8, 16)), Some((16, 16)), None]
    );
}

#[test]
fn three_and_four_double_hfas_return_in_fp_registers_even_above_sixteen_bytes() {
    for count in [3, 4] {
        let mut p = Program::for_target(TargetArch::AArch64);
        let hfa = record(&mut p, &vec![T::F64; count]);
        let mut params = vec![hfa];
        params.extend(vec![T::F64; 6 - count]);
        params.extend([hfa, T::F64]);
        let sig = forward(&mut p, "doubles", hfa, &params);
        let plan = Aapcs64Abi.classify_function(&p.t, &sig);
        assert_eq!(
            plan.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::Hfa {
                elem_bits: 64,
                count: count as u8
            })
        );
        assert_eq!(
            plan.stack_arg_offsets[params.len() - 2..],
            [Some(0), Some(count as u64 * 8)]
        );
        let out = p.lower(TargetArch::AArch64);
        let f = &out.mir.funcs[0];
        check_forward(f, &out.mir.externs[0]);
        assert!(!f.has_sret);
        let desc = f.ret_struct_desc.unwrap();
        assert_eq!(desc.aapcs, AapcsSmallRet::HfaF64(count as u8));
        assert_eq!(desc.byte_size as usize, count * 8);
        assert_eq!(f.param_tys.len(), 8 + count + 1);
        assert!(f.param_tys.iter().all(|&t| t == Mt::F64));
    }
}

#[test]
fn sysv_leading_no_class_marshals_the_second_eightbyte_only() {
    let mut p = Program::for_target(TargetArch::X86_64);
    let (_, ty) =
        p.t.register_record(RecordSpec::c_struct(
            None,
            vec![M::bitfield(None, T::I64, 64), M::field("value", T::F64)],
        ))
        .unwrap();
    let sig = forward(&mut p, "leading", ty, &[ty]);
    let plan = SysvAmd64Abi.classify_function(&p.t, &sig);
    assert_eq!(plan.sysv_eightbyte_reg_indices, [[None, Some(0)]]);
    let out = p.lower(TargetArch::X86_64);
    let f = &out.mir.funcs[0];
    check_forward(f, &out.mir.externs[0]);
    let d = f.ret_struct_desc.unwrap();
    assert_eq!(d.byte_size, 8);
    assert!(d.sysv_eb0_sse && !d.sysv_eb1_sse);
    assert_eq!(f.param_struct_layouts, [Some((8, 8))]);
    assert!(f.param_tys[0].decode_struct_param_abi(8).sysv_eb0_sse);
    // The SSE word resides at +8 within the actual C object, not +0.
    for op in [Op::ParamStructCopy, Op::CallArgStruct, Op::Ret] {
        let ptr = f.insts.iter().find(|i| i.op == op).unwrap().src0;
        let add = f.insts.iter().find(|i| i.dst == ptr).unwrap();
        assert_eq!(add.op, Op::PtrAdd);
        let off = f.insts.iter().find(|i| i.dst == add.src1).unwrap();
        assert_eq!((off.op, off.const_int_val()), (Op::ConstInt, 8));
    }
}

#[test]
fn static_data_uses_checked_cir_before_runtime_simplification() {
    let mut p = Program::default();
    let (n, x) = p.var("n", T::I32, true);
    let prod = p.bin(BinOp::Mul, x, x);
    let ret = p.s(S::Return(Some(prod)));
    let square = p.host("square", T::I32, &[n], ret);
    let callee = p.e(E::GlobalRef(square));
    let seven = p.i(7);
    let value = p.call(callee, &[seven]);
    let answer = p.global(
        "answer",
        T::I32,
        Linkage::Internal,
        Some(value),
        true,
        false,
    );
    p.check();
    // The declaration is outside the lowered subset. Its body is still
    // available for constant evaluation, not emitted into the resulting MIR.
    let out = lower_cir_to_mir(
        &p.t,
        &p.a,
        &[answer],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .unwrap();
    assert!(out.mir.funcs.is_empty());
    assert_eq!(out.mir.globals[0].init_bytes, 49_i32.to_le_bytes());

    let mut p = Program::default();
    let zero = p.i(0);
    let one = p.i(1);
    let bad = p.bin(BinOp::Div, one, zero);
    let product = p.bin(BinOp::Mul, bad, zero);
    p.global("bad", T::I32, Linkage::Internal, Some(product), true, false);
    p.check();
    let error =
        lower_cir_module_to_mir(&p.t, &p.a, TargetArch::X86_64, &SequentialBackend).unwrap_err();
    assert!(error.contains("division by zero"), "{error}");
}

#[test]
fn member_one_past_and_negative_integer_relocation_addends() {
    let mut p = Program::default();
    let (record, ty) =
        p.t.register_record(RecordSpec::c_struct(
            None,
            vec![M::field("tag", T::U8), M::field("word", T::I32)],
        ))
        .unwrap();
    let arr = p.t.intern_array(T::I32, Some(3));
    let ip = p.t.intern_ptr(T::I32);
    let cp = p.t.intern_ptr(T::I8);
    let obj = p.global("obj", ty, Linkage::Internal, None, false, false);
    let array = p.global("arr", arr, Linkage::Internal, None, false, false);
    let base = p.e(E::GlobalRef(obj));
    let word = p.e(E::MemberAccess {
        base,
        record,
        field_idx: 1,
        is_arrow: false,
    });
    let addr = p.unary(UnaryOp::AddrOf, word);
    let bytes = p.cast(CastKind::BitCast, addr, cp);
    let two = p.i(2);
    let at = p.bin(BinOp::Add, bytes, two);
    p.global("mid", cp, Linkage::Internal, Some(at), true, false);
    let arr = p.e(E::GlobalRef(array));
    let index = p.i(3);
    let end = p.e(E::Subscript { base: arr, index });
    let past = p.unary(UnaryOp::AddrOf, end);
    p.global("end", ip, Linkage::Internal, Some(past), true, false);
    // Integer address arithmetic is not C array indexing. The object file
    // must retain the negative byte displacement, not scale it by sizeof(int).
    let raw = p.cast(CastKind::PtrToInt, past, T::I64);
    let delta = p.a.int_lit(19, T::I64, SP);
    let before = p.bin(BinOp::Sub, raw, delta);
    p.global(
        "delta",
        T::I64,
        Linkage::Internal,
        Some(before),
        true,
        false,
    );
    let out = p.lower(TargetArch::AArch64);
    assert_eq!(out.mir.globals.len(), 5);
    for (obj, expected) in out.mir.globals[2..]
        .iter()
        .zip([("obj", 6), ("arr", 12), ("arr", -7)])
    {
        assert_eq!(obj.section, Section::Data);
        assert_eq!(obj.init_bytes, [0; 8]);
        assert_eq!(obj.relocs.len(), 1);
        let reloc = &obj.relocs[0];
        assert_eq!(reloc.offset, 0);
        assert_eq!((reloc.symbol.as_str(), reloc.addend), expected);
    }
}

#[test]
fn zero_product_keeps_atomic_read_through_nanopasses_and_mir_dce() {
    let mut p = Program::default();
    let atomic = p.t.intern_qualified(T::I32, TypeQuals::ATOMIC);
    let g = p.global("shared", atomic, Linkage::External, None, false, false);
    let x = p.e(E::GlobalRef(g));
    let zero = p.i(0);
    let lhs = p.bin(BinOp::Mul, x, zero);
    let ret = p.s(S::Return(Some(lhs)));
    p.host("observe", T::I32, &[], ret);
    let out = p.lower(TargetArch::AArch64);
    let f = &out.mir.funcs[0];
    assert_eq!(f.insts.iter().filter(|i| i.op == Op::AtomicLoad).count(), 1);
    assert!(!has(f, Op::Mul));
}

#[test]
fn native_goto_multiple_exited_scopes_retain_common_prefix() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (param, _) = p.var("p", ptr, true);
    let [outer, first, second, third] = ["outer", "first", "second", "third"]
        .map(|s| p.func(s, T::VOID, &[param], None, ExecSpace::Host));
    let [(a, result), (b, _), (c, _), (d, _)] =
        ["a", "b", "c", "d"].map(|s| p.var(s, T::I32, false));
    let val = p.i(42);
    let [da, db, dc, dd] = [a, b, c, d].map(|v| p.decl(v, val));
    let label = p.a.intern_str("done");
    let jump = p.s(S::Goto { target: label });
    let skip = p.s(S::Return(Some(val)));
    let inner = p.scope(
        &[dc, dd, jump, skip],
        &[
            CleanupAction::AttrCleanup {
                var: c,
                cleanup_fn: second,
            },
            CleanupAction::RaiiDtor {
                var: d,
                dtor: third,
            },
        ],
    );
    let middle = p.scope(
        &[db, inner],
        &[CleanupAction::RaiiDtor {
            var: b,
            dtor: first,
        }],
    );
    let ret = p.s(S::Return(Some(result)));
    let labeled = p.s(S::Label { label, body: ret });
    let target = p.scope(&[labeled], &[]);
    let body = p.scope(
        &[da, middle, target],
        &[CleanupAction::AttrCleanup {
            var: a,
            cleanup_fn: outer,
        }],
    );
    p.host("f", T::I32, &[], body);
    let out = p.lower(TargetArch::AArch64);
    let mut calls = vec![];
    assert_eq!(execute(&out.split.host.funcs[0], &[], &mut calls), 42);
    assert_eq!(calls, ["third", "second", "first", "outer"]);
}

#[test]
fn native_goto_cannot_enter_sibling_cleanup_or_skip_init() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (param, _) = p.var("p", ptr, true);
    let dtor = p.func("destroy", T::VOID, &[param], None, ExecSpace::Host);
    let (var, _) = p.var("x", T::I32, false);
    let val = p.i(10);
    let decl = p.decl(var, val);
    let label = p.a.intern_str("sibling");
    let jump = p.s(S::Goto { target: label });
    let ret = p.s(S::Return(None));
    let land = p.s(S::Label { label, body: ret });
    let actions = [CleanupAction::RaiiDtor { var, dtor }];
    let from = p.scope(&[decl, jump], &actions);
    let to = p.scope(&[decl, land], &actions);
    let body = p.scope(&[from, to], &[]);
    let bad = p.host("bad", T::VOID, &[], body);
    let legal = p.s(S::Label { label, body: decl });
    let to = p.scope(&[legal, ret], &actions);
    let body = p.scope(&[jump, to], &[]);
    let good = p.host("legal", T::VOID, &[], body);
    let repeated = p.scope(&[land, land], &[]);
    let duplicate = p.host("duplicate", T::VOID, &[], repeated);
    p.check();
    let lower = |d| lower_cir_to_mir(&p.t, &p.a, &[d], TargetArch::X86_64, &SequentialBackend);
    assert!(lower(bad).unwrap_err().contains("enters a cleanup scope"));
    assert!(lower(duplicate).unwrap_err().contains("duplicate label"));
    let mut calls = vec![];
    execute(&lower(good).unwrap().mir.funcs[0], &[], &mut calls);
    assert_eq!(calls, ["destroy"]);
}

#[test]
fn inline_asm_has_contiguous_staged_operands_and_writeback() {
    let mut p = Program::default();
    let (x, lhs) = p.var("x", T::I32, true);
    let (y, rhs) = p.var("y", T::I32, true);
    let template = p.a.intern_str("add %w0, %w0, %w1");
    let rw = p.a.intern_str("+r");
    let out = p.a.intern_str("=r");
    let input = p.a.intern_str("r");
    let clobbers = ["memory", "cc"].map(|s| p.a.intern_str(s));
    let clobbers = p.a.push_str_slice(&clobbers);
    let outputs = p.a.push_asm_operands(&[AsmOperand {
        constraint: rw,
        expr: lhs,
    }]);
    let inputs = p.a.push_asm_operands(&[AsmOperand {
        constraint: input,
        expr: rhs,
    }]);
    let single = p.s(S::InlineAsm {
        template,
        is_volatile: true,
        outputs,
        inputs,
        clobbers,
    });
    let outputs = p.a.push_asm_operands(&[
        AsmOperand {
            constraint: rw,
            expr: lhs,
        },
        AsmOperand {
            constraint: out,
            expr: rhs,
        },
    ]);
    let pair = p.s(S::InlineAsm {
        template,
        is_volatile: false,
        outputs,
        inputs,
        clobbers,
    });
    let template = p.a.intern_str("nop");
    let nop = p.s(S::InlineAsm {
        template,
        is_volatile: true,
        outputs: Default::default(),
        inputs: Default::default(),
        clobbers: Default::default(),
    });
    let ret = p.s(S::Return(Some(lhs)));
    let body = p.scope(&[single, pair, nop, ret], &[]);
    p.host("inline", T::I32, &[x, y], body);
    let out = p.lower(TargetArch::AArch64);
    let f = &out.split.host.funcs[0];
    assert_eq!(f.inline_asms.len(), 3);
    assert_eq!(f.inline_asms[0].template, "add %w0, %w0, %w1");
    assert!(f.inline_asms[0].is_volatile);
    assert_eq!(f.inline_asms[1].output_constraints, ["+r", "=r"]);
    assert_eq!(f.inline_asms[1].input_constraints, ["r"]);
    assert_eq!(f.inline_asms[1].clobbers, ["memory", "cc"]);
    assert_eq!(f.inline_asms[1].output_is_readwrite, [true, false]);
    assert!(f.inline_asms[1].output_via_ptrs);
    for (id, expected) in [
        vec![Mt::I32, Mt::I32],
        vec![Mt::Ptr, Mt::Ptr, Mt::I32],
        vec![],
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("{}{id}", gpucc_ir::cuda_abi::PTX_INLINE_ASM_PREFIX);
        let call = f
            .insts
            .iter()
            .position(|i| i.op == Op::Call && f.call_symbols[i.src0 as usize] == name)
            .unwrap();
        let inst = f.insts[call];
        assert_eq!(inst.aux as usize, expected.len());
        assert_eq!(inst.ty, if id == 0 { Mt::I32 } else { Mt::Void });
        for (n, arg) in f.insts[call - expected.len()..call].iter().enumerate() {
            assert_eq!(
                (arg.op, arg.ty, arg.aux),
                (Op::CallArg, expected[n], n as u16)
            );
        }
        if id == 0 {
            assert!(
                f.insts[call + 1..]
                    .iter()
                    .any(|i| i.op == Op::Store && i.src1 == inst.dst)
            );
        }
    }
}

#[test]
fn elf_annotations_follow_definitions_imports_calls_and_data_relocations() {
    use gpucc_ir::mir::SymbolAlias;
    let mut p = Program::default();
    let init = p.i(15);
    let data = p.global("data", T::I32, Linkage::External, Some(init), false, false);
    let ptr = p.t.intern_ptr(T::I32);
    let g = p.e(E::GlobalRef(data));
    let addr = p.unary(UnaryOp::AddrOf, g);
    let address = p.global("address", ptr, Linkage::Internal, Some(addr), false, false);
    let import = p.func("redirect", T::VOID, &[], None, ExecSpace::Host);
    let callee = p.e(E::GlobalRef(import));
    let call = p.call(callee, &[]);
    let body = p.s(S::Expr(call));
    let entry = p.host("entry", T::VOID, &[], body);
    p.check();
    let mut attrs = CirSymbols::default();
    attrs.asm_symbol_renames.extend([
        (import, "__isoc23_redirect".into()),
        (entry, "start".into()),
        (data, "real_data".into()),
    ]);
    attrs
        .sections
        .extend([(data, ".special".into()), (entry, ".hot".into())]);
    attrs
        .linkages
        .extend([(entry, SymLinkage::Weak), (import, SymLinkage::Weak)]);
    attrs.visibilities.insert(entry, SymVisibility::Protected);
    attrs.ctors.push((entry, Some(201)));
    attrs.dtors.push((entry, None));
    attrs.top_level_asms.push(".globl other".into());
    attrs.symbol_aliases.push(SymbolAlias {
        alias_name: "alias".into(),
        target_name: "entry".into(),
        linkage: Some(SymLinkage::Weak),
        visibility: SymVisibility::Hidden,
        is_symver: false,
    });
    let pipe = lower_cir_with_symbols(
        &p.t,
        &p.a,
        &[entry, address, import, data],
        TargetArch::AArch64,
        &SequentialBackend,
        &attrs,
    )
    .unwrap();
    let host = &pipe.split.host;
    assert_eq!(host.funcs[0].name, "start");
    assert_eq!(host.funcs[0].linkage, SymLinkage::Weak);
    assert_eq!(host.funcs[0].call_symbols, ["__isoc23_redirect"]);
    assert_eq!(host.globals[0].relocs[0].symbol, "real_data");
    assert_eq!(host.sym_visibilities["start"], SymVisibility::Protected);
    assert!(host.weak_externs.contains("__isoc23_redirect"));
    assert_eq!(host.symbol_aliases[0].target_name, "start");
    assert_eq!(host.ctors[0].func_name, "start");
    assert_eq!(host.ctors[0].priority, Some(201));
    assert_eq!(host.dtors[0].priority, None);
    assert_eq!(
        pipe.split.host_annotations.sections["real_data"],
        ".special"
    );
    assert_eq!(pipe.split.host_annotations.sections["start"], ".hot");
    assert_eq!(pipe.split.host_annotations.top_level_asms, [".globl other"]);
}

/// Verify the aggregate staging instructions actually consumed by the two
/// emitters. One source argument occupies one MIR slot but two ABI GPRs.
fn check_dim3_args(f: &MirFunc, name: &str, first: usize, count: u16) {
    let index = f
        .insts
        .iter()
        .position(|i| i.op == Op::Call && f.call_symbols[i.src0 as usize] == name)
        .unwrap();
    assert_eq!(f.insts[index].aux, count);
    let args = &f.insts[index - count as usize..index];
    for (n, i) in args.iter().enumerate() {
        assert_eq!(i.aux as usize, n);
        if (first..first + 2).contains(&n) {
            assert_eq!(i.op, Op::CallArgStruct);
            let (size, align, desc) = i.call_arg_struct_abi();
            assert_eq!((size, align), (12, 4));
            assert_eq!(desc.aapcs, AapcsSmallRet::Gprs(2));
            assert!(!desc.sysv_memory && !desc.sysv_eb0_sse && !desc.sysv_eb1_sse);
            assert_eq!(size.div_ceil(8), 2);
        } else {
            assert_eq!(i.op, Op::CallArg);
        }
    }
    assert_eq!(args[count as usize - 2].ty, Mt::U64);
    assert_eq!(args[count as usize - 1].ty, Mt::Ptr);
    assert!(!has(f, Op::Shl));
}
fn mir_calls(f: &MirFunc) -> Vec<&str> {
    f.insts
        .iter()
        .filter(|i| i.op == Op::Call)
        .map(|i| f.call_symbols[i.src0 as usize].as_str())
        .collect()
}

#[test]
fn cuda_push_pop_dim3_target_abi_stub_and_registration() {
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut p = Program::for_target(target);
        let scale = p.i(18);
        let c = p.global("coeff", T::I32, Linkage::External, Some(scale), true, false);
        if let CirDecl::GlobalVar { addr_space, .. } = p.a.decl_mut(c) {
            *addr_space = AddrSpace::Constant;
        }
        let ptr = p.t.intern_ptr(T::I32);
        let (out, dest) = p.var("out", ptr, true);
        let (n, x) = p.var("n", T::I32, true);
        let lhs = p.unary(UnaryOp::Deref, dest);
        let factor = p.e(E::GlobalRef(c));
        let rhs = p.bin(BinOp::Mul, x, factor);
        let store = p.assign(lhs, AssignOp::Assign, rhs);
        let kernel = p.func(
            "scale",
            T::VOID,
            &[out, n],
            Some(store),
            ExecSpace::GlobalKernel,
        );
        let (_, dim) =
            p.t.register_record(RecordSpec::c_struct(
                Some("dim3"),
                ["x", "y", "z"].map(|s| M::field(s, T::U32)).into(),
            ))
            .unwrap();
        let (g, grid) = p.var("grid", dim, true);
        let (param, ptr_arg) = p.var("buffer", ptr, true);
        let block = p.i(128);
        let shared = p.i(64);
        let stream = p.e(E::NullPtrLit);
        let side = p.func("side_effect", T::I32, &[], None, ExecSpace::Host);
        let callee = p.e(E::GlobalRef(side));
        let value = p.call(callee, &[]);
        let args = p.a.push_expr_slice(&[ptr_arg, value]);
        let config = p.a.push_expr_slice(&[grid, block, shared, stream]);
        let callee = p.e(E::GlobalRef(kernel));
        let launch = p.e(E::CudaLaunch {
            callee,
            config,
            args,
        });
        let body = p.s(S::Expr(launch));
        p.host("submit", T::VOID, &[g, param], body);
        TypeChecker::new(&mut p.t, true)
            .check_module(&mut p.a)
            .unwrap();
        let mut attrs = CirSymbols::default();
        attrs.launch_bounds.insert(kernel, (128, Some(2)));
        attrs.visibilities.insert(kernel, SymVisibility::Hidden);
        for rdc in [false, true] {
            let cfg = CudaOutlineConfig {
                module_id: deterministic_cuda_module_id("test.cu"),
                rdc,
                embedded_fatbin_bytes: Some(vec![0x50, 0xed, 0x55, 0xba, 1]),
                global_embedded_wrapper: rdc,
                ..Default::default()
            };
            let pipe = gpucc_ir::lower_cir_cuda_with_symbols(
                &p.t,
                &p.a,
                target,
                &ParallelCpuBackend::with_threads_and_grain(2, 1),
                &cfg,
                &attrs,
            )
            .unwrap();
            let host = &pipe.split.host;
            let device = &pipe.split.device;
            assert!(
                host.has_cuda_launches && pipe.mir.has_cuda_launches && !device.has_cuda_launches
            );
            assert_eq!(device.funcs.len(), 1);
            assert_eq!(
                device.funcs[0].exec_space,
                gpucc_ir::mir::ExecSpace::GlobalKernel
            );
            assert_eq!(device.funcs[0].name, "scale");
            assert_eq!(device.funcs[0].launch_bounds, Some((128, Some(2))));
            assert!(has(&device.funcs[0], Op::ConstVarAddr));
            assert_eq!(
                device.const_vars[0].init_bytes.as_deref(),
                Some(18i32.to_le_bytes().as_slice())
            );
            assert!(
                device.globals.is_empty()
                    && device.init_array_funcs.is_empty()
                    && device.embedded_fatbin.is_none()
            );
            assert!(host.const_vars.is_empty());
            let shadow = host.globals.iter().find(|g| g.name == "coeff").unwrap();
            assert_eq!(
                shadow.linkage,
                if rdc {
                    SymLinkage::Global
                } else {
                    SymLinkage::Local
                }
            );
            assert_eq!(shadow.section, Section::Data);
            assert_eq!(shadow.init_bytes, 18i32.to_le_bytes());
            assert_eq!(host.sym_visibilities["scale"], SymVisibility::Hidden);
            let find = |name: &str| host.funcs.iter().find(|f| f.name == name).unwrap();
            let submit = find("submit");
            let stub = find("scale");
            assert_eq!(
                mir_calls(submit),
                ["__cudaPushCallConfiguration", "side_effect", "scale"]
            );
            assert_eq!(
                mir_calls(stub),
                ["__cudaPopCallConfiguration", "cudaLaunchKernel"]
            );
            assert_eq!(stub.param_tys, [Mt::Ptr, Mt::I32]);
            check_dim3_args(submit, "__cudaPushCallConfiguration", 0, 4);
            check_dim3_args(stub, "cudaLaunchKernel", 1, 6);
            let push = host
                .externs
                .iter()
                .find(|e| e.name == "__cudaPushCallConfiguration")
                .unwrap();
            assert_eq!(
                push.param_struct_layouts,
                [Some((12, 4)), Some((12, 4)), None, None]
            );
            assert!(
                stub.insts.iter().any(
                    |i| i.op == Op::SymbolAddr && stub.call_symbols[i.src0 as usize] == "scale"
                )
            );
            let pop = stub.insts.iter().position(|i| i.op == Op::Call).unwrap();
            assert_eq!(
                stub.insts[..pop]
                    .iter()
                    .filter(|i| i.op == Op::Param)
                    .count(),
                2
            );
            assert!(
                stub.stack_slots
                    .iter()
                    .any(|s| s.size == 16 && s.align == 8)
            );
            assert!(has(submit, Op::BrCond) && has(stub, Op::BrCond));
            assert!(
                host.rodata_strings.contains(&"scale".into())
                    && host.rodata_strings.contains(&"coeff".into())
            );
            let image = host.embedded_fatbin.as_ref().unwrap();
            assert_eq!(image.wrapper_symbol, "__gpucc_fatbin_wrapper");
            assert_eq!(image.rdc, rdc);
            assert_eq!(image.module_id, rdc.then(|| cfg.module_id.clone()));
            assert_eq!(image.global_wrapper, rdc);
            assert_eq!(
                Some(&image.fatbin_bytes),
                cfg.embedded_fatbin_bytes.as_ref()
            );
            if rdc {
                assert!(host.init_array_funcs.is_empty());
                let cb = find(&format!("__gpucc_register_rdc{}", cfg.module_id));
                assert_eq!(cb.linkage, SymLinkage::Global);
                assert_eq!(cb.param_tys, [Mt::Ptr]);
                assert_eq!(
                    mir_calls(cb),
                    ["__cudaRegisterFunction", "__cudaRegisterVar"]
                );
            } else {
                let ctor = format!("__cuda_module_ctor{}", cfg.module_id);
                assert_eq!(host.init_array_funcs, [ctor.clone()]);
                assert_eq!(find(&ctor).linkage, SymLinkage::Local);
                assert_eq!(
                    mir_calls(find(&ctor)),
                    [
                        "__cudaRegisterFatBinary",
                        "__cudaRegisterFunction",
                        "__cudaRegisterVar",
                        "__cudaRegisterFatBinaryEnd",
                        "atexit"
                    ]
                );
                let dtor = find(&format!("__cuda_module_dtor{}", cfg.module_id));
                assert_eq!(dtor.linkage, SymLinkage::Local);
                assert_eq!(mir_calls(dtor), ["__cudaUnregisterFatBinary"]);
            }
            let mut copy = host.clone();
            gpucc_ir::cuda_abi::synthesize_cuda_host_runtime(
                device,
                &mut copy,
                &Default::default(),
            );
            assert_eq!(copy.funcs.len(), host.funcs.len());
            assert_eq!(copy.init_array_funcs, host.init_array_funcs);
        }
    }
}

#[test]
fn cuda_static_no_arguments_and_no_spurious_registration() {
    let mut p = Program::default();
    let ret = p.s(S::Return(None));
    p.host("only_host", T::VOID, &[], ret);
    let lower = |p: &Program| {
        gpucc_ir::lower_cir_cuda_module_to_mir(
            &p.t,
            &p.a,
            TargetArch::AArch64,
            &SequentialBackend,
            &Default::default(),
        )
        .unwrap()
    };
    let empty = lower(&p);
    assert!(empty.split.host.init_array_funcs.is_empty());
    let id = p.func("static_k", T::VOID, &[], Some(ret), ExecSpace::GlobalKernel);
    if let CirDecl::Function { linkage, .. } = p.a.decl_mut(id) {
        *linkage = Linkage::Internal;
    }
    p.check();
    let pipe = lower(&p);
    let dev_sym = &pipe.split.device.device_symbols()[0];
    assert!(dev_sym.starts_with("__gpucc_static_"));
    let host = &pipe.split.host;
    assert!(host.rodata_strings.contains(dev_sym));
    assert!(!host.has_cuda_launches);
    let stub = host.funcs.iter().find(|f| f.name == "static_k").unwrap();
    let call = stub.insts.iter().rposition(|i| i.op == Op::Call).unwrap();
    let argv = stub.insts[call - 3];
    assert_eq!(argv.op, Op::CallArg);
    assert!(
        stub.insts
            .iter()
            .any(|i| i.dst == argv.src0 && i.op == Op::ConstInt && i.const_int_val() == 0)
    );
}

#[test]
fn ptx_builtins_select_by_pointee_and_value_type() {
    use gpucc_ir::cuda_abi::*;
    let mut p = Program::for_target(TargetArch::Ptx);
    let types = [T::I32, T::U32, T::F32];
    let [(s, si), (u, ui), (f, fp)] = types.map(|ty| {
        let ptr = p.t.intern_ptr(ty);
        p.var("arg", ptr, true)
    });
    let one = p.i(1);
    let mask = p.a.uint_lit(u32::MAX.into(), T::U32, SP);
    let float = p.a.f32_lit(1.5, SP);
    let mut body = vec![];
    let mut expected = vec![];
    let mut builtin = |name: &str, values: &[ExprId], symbol: &'static str| {
        let args = p.a.push_expr_slice(values);
        let e = p.e(E::Builtin(BuiltinId::cuda(name).unwrap(), args));
        body.push(p.s(S::Expr(e)));
        expected.push(symbol);
    };
    builtin("__syncthreads", &[], PTX_INTRIN_SYNCTHREADS);
    builtin("__threadfence", &[], PTX_INTRIN_THREADFENCE);
    builtin("__threadfence_block", &[], PTX_INTRIN_THREADFENCE_BLOCK);
    builtin("__syncwarp", &[mask], PTX_INTRIN_SYNCWARP);
    builtin("__shfl_sync", &[mask, one, one], PTX_INTRIN_SHFL_IDX_B32);
    builtin(
        "__shfl_down_sync",
        &[mask, float, one],
        PTX_INTRIN_SHFL_DOWN_F32,
    );
    builtin(
        "__shfl_xor_sync",
        &[mask, one, one, one],
        PTX_INTRIN_SHFL_XOR_B32,
    );
    builtin(
        "__shfl_up_sync",
        &[mask, float, one],
        "__gpucc_inline_asm_0",
    );
    builtin("__shfl_down", &[one, one], "__gpucc_inline_asm_1");
    builtin("atomicAdd", &[si, one], PTX_INTRIN_ATOMIC_ADD_S32);
    builtin("atomicAdd", &[ui, one], PTX_INTRIN_ATOMIC_ADD_U32);
    builtin("atomicAdd", &[fp, float], PTX_INTRIN_ATOMIC_ADD_F32);
    builtin("atomicMax", &[si, one], PTX_INTRIN_ATOMIC_MAX_S32);
    builtin("atomicMin", &[ui, one], PTX_INTRIN_ATOMIC_MIN_U32);
    builtin("atomicExch", &[fp, float], PTX_INTRIN_ATOMIC_EXCH_F32);
    builtin("atomicCAS", &[ui, one, one], PTX_INTRIN_ATOMIC_CAS_B32);
    builtin("fmaf", &[float, float, float], PTX_INTRIN_FMAF);
    builtin("sqrtf", &[float], PTX_INTRIN_SQRTF);
    builtin("rsqrtf", &[float], PTX_INTRIN_RSQRTF);
    builtin("fabsf", &[float], PTX_INTRIN_FABSF);
    let mut sum = p.e(E::Builtin(BuiltinId::CudaWarpSize, ArgSlice::EMPTY));
    for reg in ["threadIdx", "blockIdx", "blockDim", "gridDim"] {
        for axis in ["x", "y", "z"] {
            let bid = BuiltinId::cuda(&format!("{reg}.{axis}")).unwrap();
            let e = p.e(E::Builtin(bid, ArgSlice::EMPTY));
            sum = p.bin(BinOp::Add, sum, e);
        }
    }
    let lhs = p.unary(UnaryOp::Deref, ui);
    body.push(p.assign(lhs, AssignOp::Assign, sum));
    let body = p.scope(&body, &[]);
    p.func(
        "kernel",
        T::VOID,
        &[s, u, f],
        Some(body),
        ExecSpace::GlobalKernel,
    );
    let pipe = p.lower(TargetArch::Ptx);
    let kernel = &pipe.split.device.funcs[0];
    let mask_pos = expected
        .iter()
        .position(|s| *s == "__gpucc_inline_asm_1")
        .unwrap();
    expected.insert(mask_pos + 1, PTX_INTRIN_SHFL_DOWN_B32);
    assert_eq!(mir_calls(kernel), expected);
    let regs = kernel
        .insts
        .iter()
        .filter(|i| i.op == Op::GpuReadReg)
        .map(|i| i.aux)
        .collect::<Vec<_>>();
    assert_eq!(regs, (0..12).collect::<Vec<_>>());
    assert!(
        kernel
            .insts
            .iter()
            .any(|i| i.op == Op::ConstInt && i.const_int_val() == 32)
    );
    let args = p.a.push_expr_slice(&[fp, float]);
    let bad = p.e(E::Builtin(BuiltinId::CudaAtomicMax, args));
    assert!(
        TypeChecker::new(&mut p.t, true)
            .synth(&mut p.a, bad)
            .is_err()
    );
}

#[test]
fn cuda_adjusted_kernel_operands_and_constant_storage() {
    let mut p = Program::default();
    let reference = p.t.intern_ref(T::I32, false);
    let array = p.t.intern_array(T::U32, Some(10));
    let [(r, _), (a, _)] = [reference, array].map(|ty| p.var("arg", ty, true));
    let ret = p.s(S::Return(None));
    p.func(
        "adjusted",
        T::VOID,
        &[r, a],
        Some(ret),
        ExecSpace::GlobalKernel,
    );
    let constant = p.global("zero", T::U32, Linkage::External, None, false, false);
    if let CirDecl::GlobalVar { addr_space, .. } = p.a.decl_mut(constant) {
        *addr_space = AddrSpace::Constant;
    }
    p.check();
    let pipe = lower_cir_module_to_mir(&p.t, &p.a, TargetArch::X86_64, &SequentialBackend).unwrap();
    assert!(pipe.split.device.const_vars[0].is_extern);
    let host = &pipe.split.host;
    let stub = host.funcs.iter().find(|f| f.name == "adjusted").unwrap();
    let pop = stub.insts.iter().position(|i| i.op == Op::Call).unwrap();
    // Two incoming pointer spills, plus two copies of pointer values (not
    // the referent, nor 40 bytes copied from the adjusted array).
    assert_eq!(
        stub.insts[..pop]
            .iter()
            .filter(|i| i.op == Op::Store && i.ty == Mt::Ptr)
            .count(),
        4
    );
    assert!(!stub.stack_slots.iter().any(|s| s.size == 40));
    assert!(
        !host
            .funcs
            .iter()
            .any(|f| mir_calls(f).contains(&"__cudaRegisterVar"))
    );
    let mut symbols = CirSymbols::default();
    symbols.extern_globals.insert(constant, false);
    let cfg = CudaOutlineConfig {
        export_constant_shadows: true,
        ..Default::default()
    };
    let pipe = gpucc_ir::lower_cir_cuda_with_symbols(
        &p.t,
        &p.a,
        TargetArch::X86_64,
        &SequentialBackend,
        &cfg,
        &symbols,
    )
    .unwrap();
    assert!(!pipe.split.device.const_vars[0].is_extern);
    let shadow = pipe
        .split
        .host
        .globals
        .iter()
        .find(|g| g.name == "zero")
        .unwrap();
    assert_eq!(
        (shadow.section, shadow.linkage),
        (Section::Bss, SymLinkage::Global)
    );
    assert!(
        pipe.split
            .host
            .funcs
            .iter()
            .any(|f| mir_calls(f).contains(&"__cudaRegisterVar"))
    );
    if let CirDecl::GlobalVar { addr_space, .. } = p.a.decl_mut(constant) {
        *addr_space = AddrSpace::Global;
    }
    assert!(
        gpucc_ir::lower_cir_cuda_with_symbols(
            &p.t,
            &p.a,
            TargetArch::X86_64,
            &SequentialBackend,
            &cfg,
            &symbols
        )
        .unwrap_err()
        .contains("unsupported PTX global storage")
    );
}

#[test]
fn failed_push_skips_kernel_and_argument_evaluation() {
    let mut p = Program::default();
    let (x, _) = p.var("x", T::I32, true);
    let ret = p.s(S::Return(None));
    let kernel = p.func("k", T::VOID, &[x], Some(ret), ExecSpace::GlobalKernel);
    let side = p.func("effect", T::I32, &[], None, ExecSpace::Host);
    let callee = p.e(E::GlobalRef(side));
    let arg = p.call(callee, &[]);
    let grid = p.i(17);
    let block = p.i(64);
    let config = p.a.push_expr_slice(&[grid, block]);
    let args = p.a.push_expr_slice(&[arg]);
    let callee = p.e(E::GlobalRef(kernel));
    let launch = p.e(E::CudaLaunch {
        callee,
        config,
        args,
    });
    let body = p.s(S::Expr(launch));
    p.host("submit", T::VOID, &[], body);
    p.check();
    let pipe = lower_cir_module_to_mir(&p.t, &p.a, TargetArch::X86_64, &SequentialBackend).unwrap();
    let host = &pipe.split.host;
    let submit = host.funcs.iter().find(|f| f.name == "submit").unwrap();
    // The interpreter returns 1 for an undefined external; a definition
    // returning 0 below exercises the successful-push path on the same CFG.
    let mut calls = vec![];
    execute(submit, &[], &mut calls);
    assert_eq!(calls, ["__cudaPushCallConfiguration"]);
    let mut stub = Program::default();
    let zero = stub.i(0);
    let body = stub.s(S::Return(Some(zero)));
    stub.host("__cudaPushCallConfiguration", T::I32, &[], body);
    let stub = stub.lower(TargetArch::X86_64);
    calls.clear();
    run(&stub.mir.funcs, submit, &[], &mut calls, &mut |_, _, _| {});
    assert_eq!(calls, ["__cudaPushCallConfiguration", "effect", "k"]);
}

#[test]
fn cleanup_edges_between_switch_scopes_inside_loop() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (arg, _) = p.var("p", ptr, true);
    let [outer, common, first, last, landed] = ["outer", "common", "first", "last", "landed"]
        .map(|s| p.func(s, T::VOID, &[arg], None, ExecSpace::Host));
    let (choose, which) = p.var("which", T::I32, true);
    let [(a, _), (b, witness), (c, _), (d, _), (e, _)] =
        ["a", "b", "c", "d", "e"].map(|s| p.var(s, T::I32, false));
    let value = p.i(91);
    let [da, db, dc, dd, de] = [a, b, c, d, e].map(|var| p.decl(var, value));
    let jump = cir_goto(&mut p.a, "sibling", SP);
    let from = p.scope(
        &[dc, dd, jump],
        &[
            CleanupAction::RaiiDtor {
                var: c,
                dtor: first,
            },
            CleanupAction::AttrCleanup {
                var: d,
                cleanup_fn: last,
            },
        ],
    );
    let label = p.a.intern_str("sibling");
    let land = p.s(S::Label { label, body: de });
    let done = p.s(S::Return(Some(witness)));
    let to = p.scope(
        &[land, done],
        &[CleanupAction::RaiiDtor {
            var: e,
            dtor: landed,
        }],
    );
    for back in [false, true] {
        let mut arms = [
            SwitchCase {
                value: Some(0),
                body: p.a.push_stmt_slice(&[from]),
            },
            SwitchCase {
                value: None,
                body: p.a.push_stmt_slice(&[to]),
            },
        ];
        if back {
            arms.reverse();
        }
        let cases = p.a.push_switch_cases(&arms);
        let switch = p.s(S::Switch { cond: which, cases });
        let middle = p.scope(
            &[db, switch],
            &[CleanupAction::AttrCleanup {
                var: b,
                cleanup_fn: common,
            }],
        );
        let loop_ = p.s(S::While {
            cond: value,
            body: middle,
            is_do_while: false,
        });
        let body = p.scope(
            &[da, loop_],
            &[CleanupAction::RaiiDtor {
                var: a,
                dtor: outer,
            }],
        );
        p.host(
            if back { "back" } else { "forward" },
            T::I32,
            &[choose],
            body,
        );
    }
    let out = p.lower(TargetArch::X86_64);
    for f in &out.mir.funcs {
        let mut calls = vec![];
        assert_eq!(execute(f, &[0], &mut calls), 91);
        assert_eq!(calls, ["last", "first", "landed", "common", "outer"]);
        calls.clear();
        assert_eq!(execute(f, &[1], &mut calls), 91);
        assert_eq!(calls, ["landed", "common", "outer"]);
    }
}

#[test]
fn cleanup_lifetimes_bind_lexical_storage_even_for_shared_decl_nodes() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (arg, _) = p.var("p", ptr, true);
    let [outer, inner] =
        ["outer", "inner"].map(|s| p.func(s, T::VOID, &[arg], None, ExecSpace::Host));
    let (attempt, n) = p.var("n", T::I32, true);
    let (x, witness) = p.var("x", T::I32, false);
    let value = p.i(37);
    let decl = p.decl(x, value);
    for before in [false, true] {
        let again = cir_label(&mut p.a, "again", SP);
        let go = cir_goto(&mut p.a, "again", SP);
        let cond = p.unary(UnaryOp::PostDec, n);
        let repeat = p.s(S::If {
            cond,
            then_branch: go,
            else_branch: None,
        });
        let leave = cir_goto(&mut p.a, "done", SP);
        let mut block = [decl, again, repeat, leave];
        if before {
            block.swap(0, 1);
        }
        // The DAG shares a declaration (and thus VarId) between lexical scopes.
        let nested = p.scope(
            &block,
            &[CleanupAction::AttrCleanup {
                var: x,
                cleanup_fn: inner,
            }],
        );
        let label = cir_label(&mut p.a, "done", SP);
        let ret = p.s(S::Return(Some(witness)));
        let body = p.scope(
            &[decl, nested, label, ret],
            &[CleanupAction::RaiiDtor {
                var: x,
                dtor: outer,
            }],
        );
        p.host(
            if before { "before" } else { "after" },
            T::I32,
            &[attempt],
            body,
        );
    }
    let out = p.lower(TargetArch::AArch64);
    for f in &out.mir.funcs {
        let mut calls = vec![];
        assert_eq!(execute(f, &[2], &mut calls), 37);
        let mut expected = vec!["inner"; if f.name == "before" { 3 } else { 1 }];
        expected.push("outer");
        assert_eq!(calls, expected);
    }
}

#[test]
fn cleanup_dispatch_cannot_bypass_declaration() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let (arg, _) = p.var("p", ptr, true);
    let release = p.func("destroy", T::VOID, &[arg], None, ExecSpace::Host);
    let (x, _) = p.var("x", T::I32, false);
    let value = p.i(1);
    let decl = p.decl(x, value);
    let ret = p.s(S::Return(None));
    let label = cir_label(&mut p.a, "past_init", SP);
    let jump = cir_goto(&mut p.a, "past_init", SP);
    let arms = [
        SwitchCase {
            value: Some(0),
            body: p.a.push_stmt_slice(&[decl]),
        },
        SwitchCase {
            value: None,
            body: p.a.push_stmt_slice(&[label, ret]),
        },
    ];
    let cases = p.a.push_switch_cases(&arms);
    let switch = p.s(S::Switch { cond: value, cases });
    let mut bad = vec![];
    for (i, action) in [
        CleanupAction::AttrCleanup {
            var: x,
            cleanup_fn: release,
        },
        CleanupAction::RaiiDtor {
            var: x,
            dtor: release,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let body = p.scope(&[jump, decl, label, ret], &[action]);
        bad.push(p.host(&format!("skip_{i}"), T::VOID, &[], body));
        let body = p.scope(&[switch], &[action]);
        bad.push(p.host(&format!("switch_{i}"), T::VOID, &[], body));
    }
    p.check();
    for d in bad {
        let e =
            lower_cir_to_mir(&p.t, &p.a, &[d], TargetArch::X86_64, &SequentialBackend).unwrap_err();
        assert!(e.contains("cleanup"), "{e}");
    }
}

#[test]
fn cuda_static_registration_uses_tu_identity_for_identical_bodies() {
    let mut p = Program::default();
    let ret = p.s(S::Return(None));
    let k = p.func("k", T::VOID, &[], Some(ret), ExecSpace::GlobalKernel);
    if let CirDecl::Function { linkage, .. } = p.a.decl_mut(k) {
        *linkage = Linkage::Internal;
    }
    p.check();
    for rdc in [true, false] {
        let entries = ["one.cu", "two.cu"].map(|file| {
            let module_id = deterministic_cuda_module_id(file);
            let cfg = CudaOutlineConfig {
                module_id: module_id.clone(),
                rdc,
                ..Default::default()
            };
            let pipe = gpucc_ir::lower_cir_cuda_module_to_mir(
                &p.t,
                &p.a,
                TargetArch::X86_64,
                &SequentialBackend,
                &cfg,
            )
            .unwrap();
            let dev = &pipe.split.device;
            let host = &pipe.split.host;
            let entry = dev.device_symbols().remove(0);
            assert!(entry.contains(&module_id), "{entry}");
            assert_eq!(dev.funcs[0].linkage, SymLinkage::Local);
            assert_eq!(host.funcs[0].name, "k");
            let reg = host
                .funcs
                .iter()
                .find(|f| mir_calls(f).contains(&"__cudaRegisterFunction"))
                .unwrap();
            let call = reg
                .insts
                .iter()
                .position(|i| {
                    i.op == Op::Call
                        && reg.call_symbols[i.src0 as usize] == "__cudaRegisterFunction"
                })
                .unwrap();
            for arg in &reg.insts[call - 8..call - 6] {
                assert!(matches!(arg.aux, 2 | 3));
                let load = reg.insts.iter().find(|i| i.dst == arg.src0).unwrap();
                assert_eq!(load.op, Op::GlobalAddr);
                assert_eq!(host.rodata_strings[load.src0 as usize], entry);
            }
            entry
        });
        assert_ne!(entries[0], entries[1]);
    }
}

#[test]
fn cuda_shared_storage_distinguishes_shadowed_locals_and_dynamic_arrays() {
    let mut p = Program::default();
    let array = p.t.intern_array(T::I32, None);
    let g = p.global("dynamic", array, Linkage::External, None, false, false);
    if let CirDecl::GlobalVar {
        addr_space,
        align_override,
        ..
    } = p.a.decl_mut(g)
    {
        *addr_space = AddrSpace::Shared;
        *align_override = Some(16);
    }
    let one = p.i(1);
    let mut scopes = vec![];
    for ty in [T::I32, T::U64] {
        let (var, tmp) = p.var("buf", ty, false);
        p.a.vars[var.0 as usize].addr_space = AddrSpace::Shared;
        let decl = p.s(S::VarDecl { var, init: None });
        let store = p.assign(tmp, AssignOp::Assign, one);
        scopes.push(p.scope(&[decl, store], &[]));
    }
    let base = p.e(E::GlobalRef(g));
    let first = p.unary(UnaryOp::Deref, base);
    scopes.push(p.assign(first, AssignOp::Assign, one));
    let body = p.scope(&scopes, &[]);
    p.func("kernel", T::VOID, &[], Some(body), ExecSpace::GlobalKernel);
    let pipe = p.lower(TargetArch::X86_64);
    let k = &pipe.split.device.funcs[0];
    assert_eq!(
        k.shared_vars
            .iter()
            .map(|v| (v.size, v.align, v.is_extern_dynamic))
            .collect::<Vec<_>>(),
        [(4, 4, false), (8, 8, false), (0, 16, true)]
    );
    assert_ne!(k.shared_vars[0].name, k.shared_vars[1].name);
    assert!(k.stack_slots.is_empty());
    assert!(pipe.split.host.globals.iter().all(|g| g.name != "dynamic"));
}

#[test]
fn cuda_config_once_and_kernel_argument_bytes_survive_pop() {
    fn read(mem: &[u8], ptr: u64) -> u64 {
        let off = ptr as usize;
        u64::from_le_bytes(mem[off..off + 8].try_into().unwrap())
    }
    const PAIR: u64 = 0x11223344_55667788;
    const ADDRESS: u64 = 0xcafebabe_a1a2a3a4;
    const STREAM: u64 = 0x100000008;
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        for empty in [true, false] {
            let mut p = Program::for_target(target);
            let (_, pair) =
                p.t.register_record(RecordSpec::c_struct(
                    Some("Pair"),
                    vec![M::field("x", T::U32), M::field("y", T::U32)],
                ))
                .unwrap();
            let ptr = p.t.intern_ptr(T::VOID);
            let params = [T::I8, pair, ptr].map(|ty| p.var("arg", ty, true).0);
            let done = p.s(S::Return(None));
            let k = p.func(
                "k",
                T::VOID,
                if empty { &[] } else { &params },
                Some(done),
                ExecSpace::GlobalKernel,
            );
            let [grid, block, shared, stream, byte, buffer] = [
                ("grid", T::I32),
                ("block", T::U32),
                ("shared", T::U64),
                ("stream", ptr),
                ("byte", T::I8),
                ("buf", ptr),
            ]
            .map(|(name, ty)| {
                let d = p.func(name, ty, &[], None, ExecSpace::Host);
                let f = p.e(E::GlobalRef(d));
                p.call(f, &[])
            });
            let first = p.i(0x55667788);
            let second = p.i(0x11223344);
            let data = p.init(&[
                (InitDesignator::Positional, first),
                (InitDesignator::Positional, second),
            ]);
            let config = p.a.push_expr_slice(&[grid, block, shared, stream]);
            let args = if empty {
                ArgSlice::EMPTY
            } else {
                p.a.push_expr_slice(&[byte, data, buffer])
            };
            let callee = p.e(E::GlobalRef(k));
            let launch = p.e(E::CudaLaunch {
                callee,
                config,
                args,
            });
            let body = p.s(S::Expr(launch));
            p.host("submit", T::VOID, &[], body);
            let pipe = p.lower(target);
            let host = &pipe.split.host;
            let kernel = &pipe.split.device.funcs[0];
            let stub = host.funcs.iter().find(|f| f.name == "k").unwrap();
            let submit = host.funcs.iter().find(|f| f.name == "submit").unwrap();
            assert_eq!(kernel.param_struct_layouts, stub.param_struct_layouts);
            if !empty {
                assert_eq!(kernel.param_struct_layouts, [None, Some((8, 4)), None]);
            }
            let mut calls = Vec::new();
            let mut incoming = vec![];
            let mut dims = Vec::new();
            run_with_runtime(
                &[],
                submit,
                &[],
                &mut calls,
                &mut |_, _, _| {},
                &mut |name, args, mem| {
                    Some(match name {
                        "grid" => 9,
                        "block" => 128,
                        "shared" => 1025,
                        "stream" => STREAM,
                        "byte" => 0xff,
                        "buf" => ADDRESS,
                        "__cudaPushCallConfiguration" => {
                            for (&addr, x) in args[..2].iter().zip([9u32, 128]) {
                                let off = addr as usize;
                                let value = &mem[off..off + 12];
                                assert_eq!(value, &[x, 1, 1].map(u32::to_le_bytes).concat());
                                dims.push(value.to_vec());
                            }
                            assert_eq!(&args[2..], &[1025, STREAM]);
                            0
                        }
                        "k" => {
                            if !empty {
                                assert_eq!(args[0] as u8, 0xff);
                                assert_eq!(read(mem, args[1]), PAIR);
                                assert_eq!(args[2], ADDRESS);
                                incoming.extend([args[0], PAIR, args[2]]);
                            } else {
                                assert!(args.is_empty());
                            }
                            0
                        }
                        other => panic!("{other}"),
                    })
                },
            );
            let mut expected = vec![
                "grid",
                "block",
                "shared",
                "stream",
                "__cudaPushCallConfiguration",
            ];
            if !empty {
                expected.extend(["byte", "buf"]);
            }
            expected.push("k");
            assert_eq!(calls, expected);
            calls.clear();
            run_with_runtime(
                &[],
                stub,
                &incoming,
                &mut calls,
                &mut |_, _, _| {},
                &mut |name, args, mem| {
                    match name {
                        "__cudaPopCallConfiguration" => {
                            for (&addr, bytes) in args.iter().zip([
                                &dims[0][..],
                                &dims[1][..],
                                &1025u64.to_le_bytes(),
                                &STREAM.to_le_bytes(),
                            ]) {
                                let off = addr as usize;
                                mem[off..off + bytes.len()].copy_from_slice(bytes);
                            }
                        }
                        "cudaLaunchKernel" => {
                            assert_eq!(&stub.call_symbols[(args[0] - 0x10000) as usize], "k");
                            for (&ptr, dim) in args[1..3].iter().zip(&dims) {
                                assert_eq!(&mem[ptr as usize..ptr as usize + 12], dim);
                            }
                            assert_eq!(&args[4..], &[1025, STREAM]);
                            let argv = args[3];
                            if empty {
                                assert_eq!(argv, 0);
                            } else {
                                let byte = read(mem, argv) as usize;
                                // NVPTX promotes integer arguments narrower than 32 bits.
                                assert_eq!(&mem[byte..byte + 4], &(-1i32).to_le_bytes());
                                assert_eq!(read(mem, read(mem, argv + 8)), PAIR);
                                assert_eq!(read(mem, read(mem, argv + 16)), ADDRESS);
                            }
                        }
                        other => panic!("{other}"),
                    }
                    Some(0)
                },
            );
            assert_eq!(calls, ["__cudaPopCallConfiguration", "cudaLaunchKernel"]);
        }
    }
}

#[test]
fn goto_cannot_enter_the_middle_of_an_initializer() {
    let mut p = Program::default();
    let jump = cir_goto(&mut p.a, "middle", SP);
    let label = cir_label(&mut p.a, "middle", SP);
    let block = p.scope(&[label], &[]);
    let one = p.i(1);
    let init = p.e(E::StmtExpr {
        body: block,
        result: Some(one),
    });
    let (var, _) = p.var("x", T::I32, false);
    let x = p.decl(var, init);
    let body = p.scope(&[jump, x], &[]);
    p.host("bad", T::VOID, &[], body);
    p.check();
    let e =
        lower_cir_module_to_mir(&p.t, &p.a, TargetArch::X86_64, &SequentialBackend).unwrap_err();
    assert!(
        e.contains("goto middle enters a statement expression"),
        "{e}"
    );
}

#[test]
fn asm_saved_output_and_nested_input_calls_are_evaluated_once() {
    let mut p = Program::default();
    let ptr = p.t.intern_ptr(T::I32);
    let out = p.func("next", ptr, &[], None, ExecSpace::Host);
    let input = p.func("read", T::I32, &[], None, ExecSpace::Host);
    let [address, value] = [out, input].map(|id| {
        let f = p.e(E::GlobalRef(id));
        p.call(f, &[])
    });
    let place = p.unary(UnaryOp::Deref, address);
    let template = p.a.intern_str("add %w0, %w0, %w1");
    let mut forms = vec![];
    for (i, (dst, src)) in [
        ("+r", "r"),
        ("=", "r"),
        ("=r", "+r"),
        ("=r", "1"),
        ("=r", "m"),
    ]
    .into_iter()
    .enumerate()
    {
        let [dst, src] = [dst, src].map(|s| p.a.intern_str(s));
        let outputs = p.a.push_asm_operands(&[AsmOperand {
            constraint: dst,
            expr: place,
        }]);
        let inputs = p.a.push_asm_operands(&[AsmOperand {
            constraint: src,
            expr: value,
        }]);
        let body = p.s(S::InlineAsm {
            template,
            outputs,
            inputs,
            clobbers: Default::default(),
            is_volatile: false,
        });
        forms.push(p.host(&format!("asm{i}"), T::VOID, &[], body));
    }
    p.check();
    let lower = |id| lower_cir_to_mir(&p.t, &p.a, &[id], TargetArch::AArch64, &SequentialBackend);
    let pipeline = lower(forms[0]).unwrap();
    let f = &pipeline.split.host.funcs[0];
    assert_eq!(mir_calls(f), ["next", "read", "__gpucc_inline_asm_0"]);
    let ptr = f.insts.iter().find(|i| i.op == Op::Call).unwrap().dst;
    for op in [Op::Load, Op::Store] {
        assert!(f.insts.iter().any(|i| i.op == op && i.src0 == ptr));
    }
    for &bad in &forms[1..] {
        assert!(lower(bad).unwrap_err().contains("constraint"));
    }
}

#[test]
fn cuda_constant_shadow_matrix_and_explicit_zero_definitions() {
    let mut p = Program::default();
    let aligned = p.t.apply_gnu_typedef_align(T::U32, 32).unwrap();
    let init = p.i(31);
    let mut symbols = CirSymbols::default();
    for (name, linkage, initializer) in [
        ("initialized", Linkage::External, Some(init)),
        ("zero", Linkage::External, None),
        ("private", Linkage::Internal, None),
        ("tentative", Linkage::Common, None),
        ("declaration", Linkage::External, None),
    ] {
        let d = p.global(name, aligned, linkage, initializer, true, false);
        if let CirDecl::GlobalVar { addr_space, .. } = p.a.decl_mut(d) {
            *addr_space = AddrSpace::Constant;
        }
        if name == "zero" {
            symbols.extern_globals.insert(d, false);
        }
        if name == "initialized" || name == "declaration" {
            symbols.linkages.insert(d, SymLinkage::Weak);
        }
    }
    p.check();
    for rdc in [false, true] {
        for export_constant_shadows in [false, true] {
            let cfg = CudaOutlineConfig {
                rdc,
                export_constant_shadows,
                ..Default::default()
            };
            let pipeline = gpucc_ir::lower_cir_cuda_with_symbols(
                &p.t,
                &p.a,
                TargetArch::AArch64,
                &SequentialBackend,
                &cfg,
                &symbols,
            )
            .unwrap();
            let host = &pipeline.split.host;
            let device = &pipeline.split.device;
            assert_eq!(device.const_vars.len(), 5);
            for constant in &device.const_vars {
                let shadow = host
                    .globals
                    .iter()
                    .find(|g| g.name == constant.name)
                    .unwrap();
                assert_eq!((shadow.size, shadow.align, constant.align), (4, 32, 32));
                let is_decl = constant.name == "declaration";
                assert_eq!(constant.is_extern, is_decl);
                let expected = if is_decl || rdc || export_constant_shadows {
                    constant.linkage
                } else {
                    SymLinkage::Local
                };
                assert_eq!(shadow.linkage, expected);
                let section = match constant.name.as_str() {
                    "initialized" => Section::Data,
                    "declaration" => Section::Extern,
                    _ => Section::Bss,
                };
                assert_eq!(shadow.section, section);
                assert_eq!(
                    constant.init_bytes.as_deref().unwrap_or(&[]),
                    shadow.init_bytes
                );
                assert_eq!(host.rodata_strings.contains(&constant.name), !is_decl);
            }
            let reg = host
                .funcs
                .iter()
                .find(|f| mir_calls(f).contains(&"__cudaRegisterVar"))
                .unwrap();
            assert_eq!(
                mir_calls(reg)
                    .iter()
                    .filter(|&&name| name == "__cudaRegisterVar")
                    .count(),
                4
            );
        }
    }
}

#[test]
fn cuda_constant_array_has_writable_host_shadow_and_exact_device_contents() {
    let mut p = Program::default();
    let elem = p.t.intern_qualified(T::I32, TypeQuals::CONST);
    let array = p.t.intern_array(elem, Some(3));
    let init = [3, -1, 11].map(|x| (InitDesignator::Positional, p.i(x)));
    let values = p.init(&init);
    let d = p.global(
        "lookup",
        array,
        Linkage::External,
        Some(values),
        true,
        false,
    );
    if let CirDecl::GlobalVar { addr_space, .. } = p.a.decl_mut(d) {
        *addr_space = AddrSpace::Constant;
    }
    let pipe = p.lower(TargetArch::AArch64);
    let s = pipe
        .split
        .host
        .globals
        .iter()
        .find(|g| g.name == "lookup")
        .unwrap();
    assert_eq!(
        (s.section, s.linkage, s.size),
        (Section::Data, SymLinkage::Local, 12)
    );
    assert_eq!(s.init_bytes, [3i32, -1, 11].map(i32::to_le_bytes).concat());
    assert_eq!(
        pipe.split.device.const_vars[0].init_bytes.as_deref(),
        Some(s.init_bytes.as_slice())
    );
}
