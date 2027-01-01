//! Unwind tables for host code.
//!
//! The AArch64 and x86-64 code generators describe every function they emit with a
//! [`FuncUnwind`]: the shape of its frame and one record per call instruction. This module
//! turns those into `.eh_frame` (one FDE per function) and `.gcc_except_table` (an LSDA for
//! every function with a landing pad) through the `gpucc-ehframe` crate and hands the sections
//! to the ELF object writer.
//!
//! Landing pads come from [`MirOp::EhPad`] blocks: a call unwinds to the pad its block lists
//! among its successors, with the action chain spelled out by the [`MirOp::EhFilter`]
//! instructions that follow the `EhPad`.

use gpucc_ehframe::{
    Arch, CallSite, EhFrameBuilder, EhReloc, FrameUnwindPlan, GccExceptTableBuilder, Handler,
    IndirectSlot, LsdaBuilder, SymbolRef,
};

use crate::elf_obj::{
    Elf64ObjectBuilder, ExtraReloc, ExtraRelocTarget, ExtraSection, SHF_ALLOC,
};
use crate::hir::{DataReloc, GlobalSectionKind, HirGlobalVar, HirTypeTable, SymLinkage};
use crate::mir::{MirFunc, MirOp, NO_VREG};

/// The C++ personality routine of the Itanium ABI.
pub const CXX_PERSONALITY: &str = "__gxx_personality_v0";
const EXCEPT_TABLE_SECTION: &str = ".gcc_except_table";
const EH_FRAME_SECTION: &str = ".eh_frame";
const SHT_PROGBITS: u32 = 1;

/// Everything the unwinder needs to know about one emitted function.
#[derive(Clone, Debug)]
pub struct FuncUnwind {
    /// Frame layout; `personality` and `lsda` are filled in by [`emit_unwind_sections`].
    pub plan: FrameUnwindPlan,
    /// One record per call instruction, in address order.
    pub call_sites: Vec<CallSite>,
    /// `(selector value, type_info symbol)` of every clause any landing pad tests; `None` is
    /// `catch (...)`.
    pub types: Vec<(u32, Option<String>)>,
}

/// The landing pad of the calls in block `bb`: a successor that starts with `EhPad`.
pub fn landing_pad_of(func: &MirFunc, bb: usize) -> Option<usize> {
    func.blocks[bb].succs.iter().map(|&s| s as usize).find(|&s| {
        let blk = &func.blocks[s];
        blk.inst_len > 0 && func.insts[blk.start_inst as usize].op == MirOp::EhPad
    })
}

/// Clauses of the landing pad block `pad_bb`, innermost first, and whether the pad must also
/// run when none of them matches.
fn pad_clauses(func: &MirFunc, pad_bb: usize) -> (Vec<(u32, Option<String>)>, bool) {
    let blk = &func.blocks[pad_bb];
    let start = blk.start_inst as usize;
    let end = start + blk.inst_len as usize;
    let cleanup = func.insts[start].aux != 0;
    let mut clauses = Vec::new();
    for inst in &func.insts[start + 1..end] {
        if inst.op != MirOp::EhFilter {
            break;
        }
        let ty = if inst.src0 == NO_VREG {
            None
        } else {
            Some(func.call_symbols[inst.src0 as usize].clone())
        };
        clauses.push((u32::from(inst.aux), ty));
    }
    (clauses, cleanup)
}

/// Turn the call instructions a code generator recorded — `(code offset, length, block)` —
/// into call-site records once the code offset of every block is known.
pub fn resolve_call_sites(
    func: &MirFunc,
    calls: &[(u32, u32, usize)],
    block_offsets: &[usize],
) -> (Vec<CallSite>, Vec<(u32, Option<String>)>) {
    let mut sites = Vec::with_capacity(calls.len());
    let mut types: Vec<(u32, Option<String>)> = Vec::new();
    for &(start, len, bb) in calls {
        let Some(pad_bb) = landing_pad_of(func, bb) else {
            sites.push(CallSite::no_landing_pad(start, len));
            continue;
        };
        let (clauses, cleanup) = pad_clauses(func, pad_bb);
        let mut handlers: Vec<Handler> = Vec::with_capacity(clauses.len() + 1);
        for (filter, ty) in clauses {
            handlers.push(match &ty {
                Some(sym) => Handler::Catch(sym.clone()),
                None => Handler::CatchAll,
            });
            if !types.iter().any(|(f, _)| *f == filter) {
                types.push((filter, ty));
            }
        }
        if cleanup && !handlers.is_empty() {
            handlers.push(Handler::Cleanup);
        }
        sites.push(CallSite {
            start,
            len,
            landing_pad: block_offsets[pad_bb] as u32,
            handlers,
        });
    }
    (sites, types)
}

fn extra_relocs(relocs: &[EhReloc], func_names: &[&str]) -> Vec<ExtraReloc> {
    relocs
        .iter()
        .map(|r| {
            let target = if r.symbol == EXCEPT_TABLE_SECTION {
                ExtraRelocTarget::Section(EXCEPT_TABLE_SECTION.to_string())
            } else if func_names.contains(&r.symbol.as_str()) {
                ExtraRelocTarget::FuncSection(r.symbol.clone())
            } else {
                ExtraRelocTarget::Symbol(r.symbol.clone())
            };
            ExtraReloc {
                offset: r.offset,
                r_type: r.r_type,
                target,
                addend: r.addend,
            }
        })
        .collect()
}

/// Build `.eh_frame` (and `.gcc_except_table` when any function has a landing pad) for the
/// functions in `unwinds` and add them to `obj`.
///
/// The personality routine is referenced weakly: a program without a C++ runtime still links,
/// and an unwinder treats the resulting null personality as "no personality".
pub fn emit_unwind_sections(
    arch: Arch,
    unwinds: &[FuncUnwind],
    obj: &mut Elf64ObjectBuilder,
) -> Result<(), String> {
    if unwinds.is_empty() {
        return Ok(());
    }
    let func_names: Vec<&str> = unwinds.iter().map(|u| u.plan.func_symbol.as_str()).collect();
    let mut frames = EhFrameBuilder::new(arch);
    let mut table = GccExceptTableBuilder::new();
    let mut has_lsda = false;
    for unwind in unwinds {
        let mut plan = unwind.plan.clone();
        if unwind.call_sites.iter().any(|site| site.landing_pad != 0) {
            let mut lsda = LsdaBuilder::new(arch);
            for (filter, ty) in &unwind.types {
                let handler = match ty {
                    Some(sym) => Handler::Catch(sym.clone()),
                    None => Handler::CatchAll,
                };
                lsda.declare_type_at(*filter, handler).map_err(|e| {
                    format!("exception type table of `{}`: {e}", plan.func_symbol)
                })?;
            }
            for site in &unwind.call_sites {
                lsda.call_site(site.clone());
            }
            let built = lsda
                .build()
                .map_err(|e| format!("LSDA of `{}`: {e}", plan.func_symbol))?;
            let offset = table.add(&built);
            plan.personality = Some(CXX_PERSONALITY.to_string());
            plan.lsda = Some(SymbolRef::new(EXCEPT_TABLE_SECTION, offset as i64));
            has_lsda = true;
        }
        frames
            .add_function(&plan)
            .map_err(|e| format!("unwind info of `{}`: {e}", plan.func_symbol))?;
    }
    let frames = frames.finish(false);
    let table = table.finish();

    let mut slots: Vec<IndirectSlot> = Vec::new();
    for slot in table.type_slots.iter().chain(frames.personality_slots.iter()) {
        if !slots.iter().any(|s| s.symbol == slot.symbol) {
            slots.push(slot.clone());
        }
    }
    for slot in slots {
        if obj.globals.iter().any(|g| g.name == slot.symbol) {
            continue;
        }
        obj.push_global(HirGlobalVar {
            name: slot.symbol.clone(),
            ty: HirTypeTable::U64,
            linkage: SymLinkage::Local,
            section: GlobalSectionKind::Data,
            size: IndirectSlot::SIZE as u32,
            align: IndirectSlot::ALIGN as u32,
            init_bytes: vec![0; IndirectSlot::SIZE],
            relocs: vec![DataReloc {
                offset: 0,
                symbol: slot.target.clone(),
                addend: 0,
            }],
        });
    }
    if has_lsda {
        obj.weak_externs.insert(CXX_PERSONALITY.to_string());
        obj.extra_sections.push(ExtraSection {
            name: EXCEPT_TABLE_SECTION.to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC,
            align: gpucc_ehframe::GccExceptTable::ALIGN,
            relocs: extra_relocs(&table.relocs, &[]),
            bytes: table.bytes,
        });
    }
    obj.extra_sections.push(ExtraSection {
        name: EH_FRAME_SECTION.to_string(),
        sh_type: arch.eh_frame_section_type(),
        sh_flags: SHF_ALLOC,
        align: gpucc_ehframe::EhFrameSection::ALIGN,
        relocs: extra_relocs(&frames.relocs, &func_names),
        bytes: frames.bytes,
    });
    Ok(())
}
