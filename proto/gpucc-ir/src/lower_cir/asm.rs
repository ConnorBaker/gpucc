//! Both native emitters and PTX represent inline asm as a descriptor and a
//! call to a function-local intrinsic. `CallArg`s must be contiguous even
//! when computing an operand invokes another function.
use super::*;
use gpucc_cir::AsmOperand;

impl Builder<'_, '_> {
    pub(super) fn asm_call(&mut self, desc: MirInlineAsm, args: &[Reg]) -> Result<Reg> {
        let count = narrow_index(args.len())?;
        let ret = if desc.num_outputs == 1 {
            desc.output_tys[0]
        } else {
            MirType::Void
        };
        let sym = self.f.call_symbols.len() as u32;
        self.f.call_symbols.push(format!(
            "{}{}",
            crate::cuda_abi::PTX_INLINE_ASM_PREFIX,
            self.f.inline_asms.len()
        ));
        self.f.inline_asms.push(desc);
        for (i, &v) in args.iter().enumerate() {
            if v == NO_VREG {
                return Err("void inline asm operand".into());
            }
            self.emit(Self::argument(v, self.ty(v), i as u16, false));
        }
        Ok(self.value(MirOp::Call, ret, sym, 0, count))
    }

    pub(super) fn inline_asm(
        &mut self,
        template: StrId,
        is_volatile: bool,
        outputs: &[AsmOperand],
        inputs: &[AsmOperand],
        clobbers: &[StrId],
    ) -> Result<()> {
        // The direct host ABI reserves fixed argument/scratch registers.
        // Use our allocator when explicit GP clobbers might overlap them.
        let arm = self.cx.target == TargetArch::AArch64;
        let needs_allocator = outputs.len() > if arm { 4 } else { 3 }
            || inputs.len() + outputs.len() > if arm { 8 } else { 6 }
            || outputs
                .iter()
                .any(|op| !matches!(self.a.get_str(op.constraint), "=r" | "=&r" | "+r" | "+&r"))
            || inputs.iter().any(|op| self.a.get_str(op.constraint) != "r")
            || (!outputs.is_empty() || !inputs.is_empty())
                && clobbers
                    .iter()
                    .any(|&id| gp_clobber(arm, self.a.get_str(id)).is_some());
        if self.cx.target != TargetArch::Ptx && needs_allocator {
            return self.constrained_asm(template, outputs, inputs, clobbers);
        }
        let num_outputs = narrow_index(outputs.len())?;
        let output_via_ptrs = num_outputs > 1;
        let mut places = Vec::with_capacity(outputs.len());
        let mut args = Vec::with_capacity(outputs.len() + inputs.len());
        let mut desc = MirInlineAsm {
            template: self.a.get_str(template).into(),
            // GNU basic asm and extended asm with no outputs are implicitly volatile.
            is_volatile: is_volatile || outputs.is_empty(),
            num_outputs,
            output_via_ptrs,
            output_is_readwrite: Vec::new(),
            output_tys: Vec::new(),
            output_constraints: Vec::new(),
            input_constraints: Vec::new(),
            clobbers: clobbers.iter().map(|&c| self.a.get_str(c).into()).collect(),
        };
        for op in outputs {
            let constraint = self.a.get_str(op.constraint).trim();
            let rw = constraint.starts_with('+');
            if (!rw && !constraint.starts_with('='))
                || constraint[1..].contains(['=', '+'])
                || constraint[1..].trim_start_matches(['&', '%']).is_empty()
            {
                return Err(format!("invalid asm output constraint {constraint}"));
            }
            if matches!(
                constraint[1..].trim_start_matches('&'),
                "m" | "o" | "V" | "<" | ">"
            ) {
                return Err(format!(
                    "unsupported memory asm output constraint {constraint}"
                ));
            }
            // Save the address once. In particular, `+r` with *p++ must not
            // compute the address again when writing the result back.
            let place = self.place(op.expr)?;
            let ty = self.cx.reg(place.ty)?;
            if self.cx.aggregate(place.ty)
                || self.cx.types.top_quals(place.ty).is_const()
                || ty == MirType::Void
            {
                return Err("expected a modifiable scalar asm output".into());
            }
            desc.output_tys.push(ty);
            desc.output_is_readwrite.push(rw);
            desc.output_constraints.push(constraint.into());
            if output_via_ptrs {
                // Multiple results are returned via private stack slots.
                // The stubs store at least 32 bits even for narrow operands.
                let size = ty.byte_size().max(4);
                let slot = self.stack(size, size, false)?;
                let ptr = self.addr(slot);
                if rw {
                    let init = self.load(place)?;
                    let storage_ty = if ty.byte_size() < 4 { MirType::U32 } else { ty };
                    let init = self.cast(init, storage_ty)?;
                    self.store(ptr, init, storage_ty);
                }
                args.push(ptr);
            } else if rw {
                args.push(self.load(place)?);
            }
            places.push((place, ty));
        }
        for op in inputs {
            let constraint = self.a.get_str(op.constraint).trim();
            if constraint.is_empty()
                || constraint.contains(['=', '+', '&'])
                || (constraint.bytes().all(|b| b.is_ascii_digit())
                    && !constraint.parse::<usize>().is_ok_and(|i| i < outputs.len()))
            {
                return Err(format!("invalid asm input constraint {constraint}"));
            }
            // The descriptor passes input values, not memory lvalues. A
            // pointer to a copy would change the aliasing contract of `m`.
            if matches!(constraint, "m" | "o" | "V" | "<" | ">") {
                return Err(format!(
                    "unsupported memory asm input constraint {constraint}"
                ));
            }
            let ty = self.a.expr(op.expr).ty;
            if self.cx.aggregate(ty) && !matches!(self.cx.kind(ty), CirType::Array { .. }) {
                return Err("expected a scalar asm input".into());
            }
            desc.input_constraints.push(constraint.into());
            args.push(self.expr(op.expr)?);
        }
        let result = self.asm_call(desc, &args)?;
        for (i, (place, ty)) in places.into_iter().enumerate() {
            let value = if output_via_ptrs {
                self.op(MirOp::Load, ty, args[i], 0)
            } else {
                result
            };
            self.write(place, value)?;
        }
        Ok(())
    }
}

// Extended constraints are resolved here, while operand types and lvalue
// identity are available. Pass one pointer to a private staging area to the
// host stub. This avoids overlap between fixed registers, multiple outputs,
// and argument registers. Memory operands always name the original object.
#[derive(Clone, Copy)]
enum Operand {
    Immediate(i128),
    Register {
        index: usize,
        width: u32,
        memory: bool,
    },
}
const X86: [[&str; 4]; 11] = [
    ["rax", "eax", "ax", "al"],
    ["rbx", "ebx", "bx", "bl"],
    ["rcx", "ecx", "cx", "cl"],
    ["rdx", "edx", "dx", "dl"],
    ["rsi", "esi", "si", "sil"],
    ["rdi", "edi", "di", "dil"],
    ["r8", "r8d", "r8w", "r8b"],
    ["r9", "r9d", "r9w", "r9b"],
    ["r10", "r10d", "r10w", "r10b"],
    ["r11", "r11d", "r11w", "r11b"],
    ["r12", "r12d", "r12w", "r12b"],
];
fn gp_clobber(arm: bool, name: &str) -> Option<usize> {
    let name = name.trim().trim_start_matches('%').to_ascii_lowercase();
    if arm {
        match name.as_str() {
            "ip0" => Some(16),
            "ip1" => Some(17),
            s => s.strip_prefix(['x', 'w'])?.parse().ok(),
        }
    } else {
        X86.iter()
            .position(|g| g.contains(&name.as_str()))
            .or_else(|| ["ah", "bh", "ch", "dh"].iter().position(|&r| r == name))
    }
}
fn fixed(s: &str) -> Option<usize> {
    ["a", "b", "c", "d", "S", "D"].iter().position(|&c| s == c)
}
fn spelling(arm: bool, reg: usize, width: u32) -> String {
    if arm {
        return format!("{}{reg}", if width <= 4 { 'w' } else { 'x' });
    }
    let col = match width {
        1 => 3,
        2 => 2,
        4 => 1,
        _ => 0,
    };
    format!("%%{}", X86[reg][col])
}
fn substitute(template: &str, operands: &[Operand], arm: bool) -> Result<String> {
    use std::fmt::Write;
    let mut out = String::new();
    let mut it = template.chars().peekable();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        if it.next_if_eq(&'%').is_some() {
            out.push_str("%%");
            continue;
        }
        let modifier = it.next_if(|c| c.is_ascii_alphabetic());
        let mut n = 0usize;
        if !it.peek().is_some_and(char::is_ascii_digit) {
            return Err("expected positional inline asm operand".into());
        }
        while let Some(c) = it.next_if(char::is_ascii_digit) {
            n = n
                .saturating_mul(10)
                .saturating_add(c as usize - '0' as usize);
        }
        let operand = *operands.get(n).ok_or("invalid asm operand number")?;
        match operand {
            Operand::Immediate(v) => {
                if !matches!(modifier, None | Some('c' | 'n')) {
                    return Err("register modifier on immediate asm constraint".into());
                }
                if !arm && !matches!(modifier, Some('c' | 'n')) {
                    out.push('$');
                }
                write!(
                    &mut out,
                    "{}",
                    if modifier == Some('n') {
                        v.wrapping_neg()
                    } else {
                        v
                    }
                )
                .unwrap();
            }
            Operand::Register {
                index,
                width,
                memory,
            } => {
                if memory {
                    let reg = spelling(arm, index, 8);
                    if arm {
                        write!(&mut out, "[{reg}]").unwrap();
                    } else {
                        write!(&mut out, "({reg})").unwrap();
                    }
                } else {
                    let size = match (arm, modifier) {
                        (true, Some('w')) | (false, Some('k')) => 4,
                        (true, None | Some('x')) | (false, Some('q')) => 8,
                        (false, Some('w')) => 2,
                        (false, Some('b')) => 1,
                        (_, None) => width,
                        _ => return Err("invalid inline asm register modifier".into()),
                    };
                    out.push_str(&spelling(arm, index, size));
                }
            }
        }
    }
    Ok(out)
}

impl Builder<'_, '_> {
    fn constrained_asm(
        &mut self,
        template: StrId,
        outputs: &[AsmOperand],
        inputs: &[AsmOperand],
        clobbers: &[StrId],
    ) -> Result<()> {
        use std::fmt::Write;
        let arm = self.cx.target == TargetArch::AArch64;
        let mut unavailable = FxHashSet::default();
        let mut saved = vec![];
        for &id in clobbers {
            let name = self.a.get_str(id).trim_start_matches('%');
            let index = gp_clobber(arm, name);
            if let Some(n) = index {
                unavailable.insert(n);
            }
            if index != Some(if arm { 0 } else { 5 }) {
                saved.push(name.to_owned());
            }
        }
        let arena = self.a;
        let class = |op: &AsmOperand| {
            arena
                .get_str(op.constraint)
                .trim()
                .trim_start_matches(['+', '=', '&', '%'])
        };
        if !arm {
            for reg in outputs
                .iter()
                .chain(inputs)
                .filter_map(|op| fixed(class(op)))
            {
                if unavailable.contains(&reg) {
                    return Err("asm register constraint conflicts with clobber".into());
                }
            }
        }
        let mut reserved = unavailable.clone();
        if !arm {
            reserved.extend(
                outputs
                    .iter()
                    .chain(inputs)
                    .filter_map(|op| fixed(class(op))),
            );
        }
        // Prefer call-clobbered registers. If the template itself uses
        // these, the stub can preserve x19..x28 around the operation.
        // Never allocate the platform register, frame pointer or LR.
        let mut available = (0..if arm { 18 } else { X86.len() })
            .rev()
            .chain(19..if arm { 29 } else { 19 })
            .filter(|i| !reserved.contains(i));
        let frame = available.next().ok_or("no register for asm operands")?;
        let base = spelling(arm, frame, 8);
        let mut code = if arm {
            format!("mov {base}, x0\n")
        } else {
            format!("movq %%rdi, {base}\n")
        };
        let mut end = String::new();
        let mut refs = vec![];
        let mut writeback = vec![];
        let slot = self.stack(
            narrow_index(outputs.len() + inputs.len())? as u32 * 8,
            8,
            false,
        )?;
        let block = self.addr(slot);
        let mut tied = FxHashSet::default();
        for (n, op) in outputs.iter().chain(inputs).enumerate() {
            let constraint = self.a.get_str(op.constraint).trim();
            let output = n < outputs.len();
            let rw = constraint.starts_with('+');
            if output != constraint.starts_with(['=', '+'])
                || constraint[usize::from(output)..].contains(['+', '='])
                || !output && constraint.contains('&')
            {
                return Err(format!("invalid asm constraint `{constraint}`"));
            }
            let c = class(op);
            let offset = (n * 8) as u64;
            let addr = self.offset(block, offset);
            let mem = matches!(c, "m" | "o" | "Q");
            let tie = c.parse::<usize>().ok();
            if !output && matches!(c, "i" | "n" | "I" | "J" | "K" | "L" | "M" | "N") {
                let k = gpucc_cir::CirConstEval::new(self.cx.types, self.a)
                    .eval_expr(op.expr)
                    .ok()
                    .and_then(|v| v.as_i128())
                    .ok_or("immediate asm constraint requires a constant integer")?;
                refs.push(Operand::Immediate(k));
                continue;
            }
            let ty = self.a.expr(op.expr).ty;
            let t = self.cx.reg(ty)?;
            let width = if mem { 8 } else { t.byte_size() };
            let index = if let Some(i) = tie {
                if output
                    || i >= outputs.len()
                    || !tied.insert(i)
                    || self.a.get_str(outputs[i].constraint).starts_with('+')
                {
                    return Err("invalid matching asm constraint".into());
                }
                let Operand::Register {
                    index,
                    memory: false,
                    ..
                } = refs[i]
                else {
                    return Err("invalid matching asm constraint".into());
                };
                index
            } else {
                let index = if !arm && let Some(index) = fixed(c) {
                    index
                } else if mem || matches!(c, "r" | "g" | "rm" | "mr" | "q" | "R" | "ri" | "ir") {
                    available.next().ok_or("too many asm operands")?
                } else {
                    return Err(format!("unsupported asm constraint `{constraint}`"));
                };
                if !unavailable.insert(index) {
                    return Err("conflicting fixed register asm constraints".into());
                }
                if arm && index >= 19 {
                    saved.push(spelling(true, index, 8));
                } else if !arm && matches!(index, 1 | 10) {
                    saved.push(X86[index][0].into());
                }
                index
            };
            let array_input = !output && matches!(self.cx.kind(ty), CirType::Array { .. });
            if !mem
                && (t.is_fp_or_simd()
                    || self.cx.aggregate(ty) && !array_input
                    || t == MirType::Void)
            {
                return Err("invalid GP register constraint".into());
            }
            let reg = spelling(arm, index, 8);
            let value = if output || mem {
                if !self.a.expr(op.expr).value_cat.is_glvalue() {
                    return Err("asm memory or output constraint requires an lvalue".into());
                }
                let place = self.place(op.expr)?;
                if output && self.cx.types.top_quals(ty).is_const() {
                    return Err("const asm output".into());
                }
                if mem {
                    Some(place.addr)
                } else {
                    if arm {
                        writeln!(&mut end, "str {reg}, [{base}, #{offset}]").unwrap();
                    } else {
                        writeln!(&mut end, "movq {reg}, {offset}({base})").unwrap();
                    }
                    writeback.push((place, addr, t));
                    if rw { Some(self.load(place)?) } else { None }
                }
            } else {
                Some(self.expr(op.expr)?)
            };
            if let Some(v) = value {
                let value = self.cast(v, MirType::U64)?;
                self.store(addr, value, MirType::U64);
                if arm {
                    writeln!(&mut code, "ldr {reg}, [{base}, #{offset}]").unwrap();
                } else {
                    writeln!(&mut code, "movq {offset}({base}), {reg}").unwrap();
                }
            }
            refs.push(Operand::Register {
                index,
                width,
                memory: mem,
            });
        }
        if arm && frame >= 19 {
            saved.push(base);
        } else if !arm && matches!(frame, 1 | 10) {
            saved.push(X86[frame][0].into());
        }
        // Operands need not appear textually in the template. In particular
        // memory barriers and fixed-register instructions use implicit operands.
        let expanded = substitute(self.a.get_str(template), &refs, arm)?;
        writeln!(&mut code, "{expanded}").unwrap();
        code.push_str(&end);
        self.asm_call(
            MirInlineAsm {
                template: code,
                is_volatile: true,
                num_outputs: 0,
                output_via_ptrs: false,
                output_is_readwrite: vec![],
                output_tys: vec![],
                output_constraints: vec![],
                input_constraints: vec!["r".into()],
                clobbers: saved,
            },
            &[block],
        )?;
        for (place, ptr, t) in writeback {
            let value = self.op(MirOp::Load, t, ptr, 0);
            self.write(place, value)?;
        }
        Ok(())
    }
}
