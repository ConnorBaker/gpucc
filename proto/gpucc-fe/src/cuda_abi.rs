//! CUDA builtins, device intrinsics, launch syntax and inline PTX operands.

use gpucc_ir::cuda_abi::{
    PTX_INTRIN_ATOMIC_ADD_F32, PTX_INTRIN_ATOMIC_ADD_S32, PTX_INTRIN_ATOMIC_ADD_U32,
    PTX_INTRIN_ATOMIC_CAS_B32, PTX_INTRIN_ATOMIC_EXCH_B32, PTX_INTRIN_ATOMIC_EXCH_F32,
    PTX_INTRIN_ATOMIC_MAX_S32, PTX_INTRIN_ATOMIC_MAX_U32, PTX_INTRIN_ATOMIC_MIN_S32,
    PTX_INTRIN_ATOMIC_MIN_U32, PTX_INTRIN_FABSF, PTX_INTRIN_FMAF, PTX_INTRIN_RSQRTF,
    PTX_INTRIN_SHFL_DOWN_B32, PTX_INTRIN_SHFL_DOWN_F32, PTX_INTRIN_SHFL_IDX_B32,
    PTX_INTRIN_SHFL_IDX_F32, PTX_INTRIN_SHFL_XOR_B32, PTX_INTRIN_SHFL_XOR_F32, PTX_INTRIN_SQRTF,
    PTX_INTRIN_SYNCTHREADS, PTX_INTRIN_SYNCWARP, PTX_INTRIN_THREADFENCE,
    PTX_INTRIN_THREADFENCE_BLOCK,
};

use crate::dyck::DyckTree;
use crate::hir::{HirType, HirTypeTable, TypeId};
use crate::lexer::{TokKind, TokTable};

/// Builtin CUDA integer constants available in single-source `.cu` TUs without `#include`.
pub fn lookup_builtin_cuda_constant(name: &str) -> Option<(i64, TypeId)> {
    match name {
        "warpSize" => Some((32, HirTypeTable::I32)),
        "cudaSuccess" => Some((0, HirTypeTable::I32)),
        "cudaMemcpyHostToHost" => Some((0, HirTypeTable::I32)),
        "cudaMemcpyHostToDevice" => Some((1, HirTypeTable::I32)),
        "cudaMemcpyDeviceToHost" => Some((2, HirTypeTable::I32)),
        "cudaMemcpyDeviceToDevice" => Some((3, HirTypeTable::I32)),
        "cudaMemcpyDefault" => Some((4, HirTypeTable::I32)),
        "NULL" | "nullptr" => Some((0, HirTypeTable::U64)),
        _ => None,
    }
}

/// Resolve a CUDA device builtin/intrinsic call (`__syncthreads`, warp shuffles, atomics, fast math)
/// from its source name and lowered argument `TypeId`s, returning `(canonical_callee, ret_ty, expected_param_tys)`.
pub fn resolve_cuda_device_intrinsic(
    name: &str,
    arg_tys: &[TypeId],
    types: &mut HirTypeTable,
) -> Result<Option<(String, TypeId, Vec<TypeId>)>, String> {
    match name {
        "__syncthreads" => {
            if !arg_tys.is_empty() {
                return Err(format!(
                    "`__syncthreads` expects 0 args, got {}",
                    arg_tys.len()
                ));
            }
            Ok(Some((
                PTX_INTRIN_SYNCTHREADS.to_string(),
                HirTypeTable::VOID,
                Vec::new(),
            )))
        }
        "__threadfence" => {
            if !arg_tys.is_empty() {
                return Err(format!(
                    "`__threadfence` expects 0 args, got {}",
                    arg_tys.len()
                ));
            }
            Ok(Some((
                PTX_INTRIN_THREADFENCE.to_string(),
                HirTypeTable::VOID,
                Vec::new(),
            )))
        }
        "__threadfence_block" => {
            if !arg_tys.is_empty() {
                return Err(format!(
                    "`__threadfence_block` expects 0 args, got {}",
                    arg_tys.len()
                ));
            }
            Ok(Some((
                PTX_INTRIN_THREADFENCE_BLOCK.to_string(),
                HirTypeTable::VOID,
                Vec::new(),
            )))
        }
        "__syncwarp" => {
            let ptys = match arg_tys.len() {
                0 => Vec::new(),
                1 => vec![HirTypeTable::U32],
                other => return Err(format!("`__syncwarp` expects 0 or 1 arg, got {other}")),
            };
            Ok(Some((
                PTX_INTRIN_SYNCWARP.to_string(),
                HirTypeTable::VOID,
                ptys,
            )))
        }
        "__shfl_sync" | "__shfl_down_sync" | "__shfl_xor_sync" => {
            if arg_tys.len() != 3 && arg_tys.len() != 4 {
                return Err(format!(
                    "`{name}` expects 3 or 4 args `(mask, val, lane_or_delta[, width])`, got {}",
                    arg_tys.len()
                ));
            }
            let val_ty = arg_tys[1];
            let is_f32 = val_ty == HirTypeTable::F32;
            let ret_ty = if is_f32 {
                HirTypeTable::F32
            } else if val_ty == HirTypeTable::U32 {
                HirTypeTable::U32
            } else {
                HirTypeTable::I32
            };
            let canonical = match (name, is_f32) {
                ("__shfl_sync", false) => PTX_INTRIN_SHFL_IDX_B32,
                ("__shfl_sync", true) => PTX_INTRIN_SHFL_IDX_F32,
                ("__shfl_down_sync", false) => PTX_INTRIN_SHFL_DOWN_B32,
                ("__shfl_down_sync", true) => PTX_INTRIN_SHFL_DOWN_F32,
                ("__shfl_xor_sync", false) => PTX_INTRIN_SHFL_XOR_B32,
                ("__shfl_xor_sync", true) => PTX_INTRIN_SHFL_XOR_F32,
                _ => unreachable!(),
            };
            let mut ptys = vec![HirTypeTable::U32, ret_ty, HirTypeTable::U32];
            if arg_tys.len() == 4 {
                ptys.push(HirTypeTable::I32);
            }
            Ok(Some((canonical.to_string(), ret_ty, ptys)))
        }
        "atomicAdd" | "atomicMax" | "atomicMin" | "atomicExch" => {
            if arg_tys.len() != 2 {
                return Err(format!(
                    "`{name}` expects 2 args `(ptr, val)`, got {}",
                    arg_tys.len()
                ));
            }
            let ptr_ty = arg_tys[0];
            let HirType::Ptr(pointee) = *types.get(ptr_ty) else {
                return Err(format!("`{name}` first argument must be a pointer"));
            };
            match (name, pointee) {
                ("atomicAdd", HirTypeTable::F32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_ADD_F32.to_string(),
                    HirTypeTable::F32,
                    vec![ptr_ty, HirTypeTable::F32],
                ))),
                ("atomicAdd", HirTypeTable::U32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_ADD_U32.to_string(),
                    HirTypeTable::U32,
                    vec![ptr_ty, HirTypeTable::U32],
                ))),
                ("atomicAdd", HirTypeTable::I32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_ADD_S32.to_string(),
                    HirTypeTable::I32,
                    vec![ptr_ty, HirTypeTable::I32],
                ))),
                ("atomicMax", HirTypeTable::U32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_MAX_U32.to_string(),
                    HirTypeTable::U32,
                    vec![ptr_ty, HirTypeTable::U32],
                ))),
                ("atomicMax", HirTypeTable::I32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_MAX_S32.to_string(),
                    HirTypeTable::I32,
                    vec![ptr_ty, HirTypeTable::I32],
                ))),
                ("atomicMin", HirTypeTable::U32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_MIN_U32.to_string(),
                    HirTypeTable::U32,
                    vec![ptr_ty, HirTypeTable::U32],
                ))),
                ("atomicMin", HirTypeTable::I32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_MIN_S32.to_string(),
                    HirTypeTable::I32,
                    vec![ptr_ty, HirTypeTable::I32],
                ))),
                ("atomicExch", HirTypeTable::F32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_EXCH_F32.to_string(),
                    HirTypeTable::F32,
                    vec![ptr_ty, HirTypeTable::F32],
                ))),
                ("atomicExch", HirTypeTable::U32 | HirTypeTable::I32) => Ok(Some((
                    PTX_INTRIN_ATOMIC_EXCH_B32.to_string(),
                    pointee,
                    vec![ptr_ty, pointee],
                ))),
                _ => Err(format!(
                    "unsupported pointee type on `{name}` (supported: `int*`, `unsigned int*`{})",
                    if name == "atomicAdd" || name == "atomicExch" {
                        ", `float*`"
                    } else {
                        ""
                    }
                )),
            }
        }
        "atomicCAS" => {
            if arg_tys.len() != 3 {
                return Err(format!(
                    "`atomicCAS` expects 3 args `(ptr, compare, val)`, got {}",
                    arg_tys.len()
                ));
            }
            let ptr_ty = arg_tys[0];
            let HirType::Ptr(pointee) = *types.get(ptr_ty) else {
                return Err("`atomicCAS` first argument must be a pointer".to_string());
            };
            if pointee != HirTypeTable::I32 && pointee != HirTypeTable::U32 {
                return Err("`atomicCAS` supports `int*` or `unsigned int*`".to_string());
            }
            Ok(Some((
                PTX_INTRIN_ATOMIC_CAS_B32.to_string(),
                pointee,
                vec![ptr_ty, pointee, pointee],
            )))
        }
        "fmaf" => {
            if arg_tys.len() != 3 {
                return Err(format!("`fmaf` expects 3 args, got {}", arg_tys.len()));
            }
            Ok(Some((
                PTX_INTRIN_FMAF.to_string(),
                HirTypeTable::F32,
                vec![HirTypeTable::F32, HirTypeTable::F32, HirTypeTable::F32],
            )))
        }
        "sqrtf" => {
            if arg_tys.len() != 1 {
                return Err(format!("`sqrtf` expects 1 arg, got {}", arg_tys.len()));
            }
            Ok(Some((
                PTX_INTRIN_SQRTF.to_string(),
                HirTypeTable::F32,
                vec![HirTypeTable::F32],
            )))
        }
        "rsqrtf" => {
            if arg_tys.len() != 1 {
                return Err(format!("`rsqrtf` expects 1 arg, got {}", arg_tys.len()));
            }
            Ok(Some((
                PTX_INTRIN_RSQRTF.to_string(),
                HirTypeTable::F32,
                vec![HirTypeTable::F32],
            )))
        }
        "fabsf" => {
            if arg_tys.len() != 1 {
                return Err(format!("`fabsf` expects 1 arg, got {}", arg_tys.len()));
            }
            Ok(Some((
                PTX_INTRIN_FABSF.to_string(),
                HirTypeTable::F32,
                vec![HirTypeTable::F32],
            )))
        }
        _ => Ok(None),
    }
}

/// Builtin host `libcudart.so` runtime API function signatures available without `#include`.
pub fn resolve_builtin_cudart_host_func(
    name: &str,
    num_args: usize,
    types: &mut HirTypeTable,
) -> Option<(TypeId, Vec<TypeId>)> {
    let void_ptr = types.intern_ptr(HirTypeTable::VOID);
    let void_ptr_ptr = types.intern_ptr(void_ptr);
    let char_ptr = types.intern_ptr(HirTypeTable::I8);
    match name {
        "cudaMalloc" => Some((HirTypeTable::I32, vec![void_ptr_ptr, HirTypeTable::U64])),
        "cudaFree" => Some((HirTypeTable::I32, vec![void_ptr])),
        "cudaMemcpy" => Some((
            HirTypeTable::I32,
            vec![void_ptr, void_ptr, HirTypeTable::U64, HirTypeTable::I32],
        )),
        "cudaMemcpyToSymbol" if num_args == 5 => Some((
            HirTypeTable::I32,
            vec![
                void_ptr,
                void_ptr,
                HirTypeTable::U64,
                HirTypeTable::U64,
                HirTypeTable::I32,
            ],
        )),
        "cudaMemset" => Some((
            HirTypeTable::I32,
            vec![void_ptr, HirTypeTable::I32, HirTypeTable::U64],
        )),
        "cudaDeviceSynchronize"
        | "cudaGetLastError"
        | "cudaPeekAtLastError"
        | "cudaDeviceReset" => Some((HirTypeTable::I32, Vec::new())),
        "cudaSetDevice" => Some((HirTypeTable::I32, vec![HirTypeTable::I32])),
        "cudaGetErrorString" => Some((char_ptr, vec![HirTypeTable::I32])),
        // `cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* attr, const void* func)`
        "cudaFuncGetAttributes" => Some((HirTypeTable::I32, vec![void_ptr, void_ptr])),
        // `cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args,
        //                               size_t sharedMem, cudaStream_t stream)`:
        // both by-value 12-byte `dim3`s travel in two GPRs each (`CallArgStruct`).
        "cudaLaunchKernel" => {
            let (_, dim3_ty) = types.dim3_struct_and_type()?;
            Some((
                HirTypeTable::I32,
                vec![
                    void_ptr,
                    dim3_ty,
                    dim3_ty,
                    void_ptr_ptr,
                    HirTypeTable::U64,
                    void_ptr,
                ],
            ))
        }
        // `cudaStream_t` is an opaque pointer (`struct CUstream_st*`).
        "cudaStreamCreate" => Some((HirTypeTable::I32, vec![void_ptr_ptr])),
        "cudaStreamSynchronize" | "cudaStreamDestroy" => Some((HirTypeTable::I32, vec![void_ptr])),
        _ => None,
    }
}

/// Token ranges extracted from a `callee<<<grid, block[, smem[, stream]]>>>(args...)` expression.
#[derive(Clone, Debug)]
pub struct TripleChevronSpans {
    pub callee_range: (usize, usize),
    pub config_ranges: Vec<(usize, usize)>,
    pub call_arg_ranges: Vec<(usize, usize)>,
}

/// Detect and split a top-level triple-chevron launch `callee<<<g, b[, s[, st]]>>>(a0, a1, ...)`
/// inside `tokens[start..end]` using Pass 2 `dyck` depths in `O(span)`.
pub fn try_split_triple_chevron(
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
) -> Result<Option<TripleChevronSpans>, String> {
    if end <= start + 3 {
        return Ok(None);
    }
    let base_d = dyck.depth[start];
    let mut lll_pos = None;
    for i in start..end {
        if dyck.depth[i] == base_d && tokens.kinds[i] == TokKind::CudaLll {
            lll_pos = Some(i);
            break;
        }
    }
    let Some(lll) = lll_pos else {
        return Ok(None);
    };
    if lll == start {
        return Err("missing kernel callee before `<<<`".to_string());
    }

    let mut ggg_pos = None;
    for i in (lll + 1)..end {
        if dyck.depth[i] == base_d && tokens.kinds[i] == TokKind::CudaGgg {
            ggg_pos = Some(i);
            break;
        }
    }
    let Some(ggg) = ggg_pos else {
        return Err("unclosed CUDA `<<<` launch configuration (missing `>>>`)".to_string());
    };
    if ggg + 1 >= end || tokens.kinds[ggg + 1] != TokKind::LParen {
        return Err("expected `(` argument list after CUDA `>>>`".to_string());
    }
    let lparen = ggg + 1;
    let rparen = dyck.match_idx[lparen] as usize;
    if rparen + 1 != end {
        return Err(
            "unexpected trailing tokens after CUDA `kernel<<<...>>>(...)` launch".to_string(),
        );
    }

    // Split `<<< grid, block[, smem[, stream]] >>>` at `base_d`.
    let config_ranges = split_comma_spans(tokens, dyck, lll + 1, ggg, base_d, false)?;
    if config_ranges.len() < 2 || config_ranges.len() > 4 {
        return Err(format!(
            "CUDA `<<<...>>>` launch configuration expects 2 to 4 arguments `(grid, block[, smem[, stream]])`, got {}",
            config_ranges.len()
        ));
    }

    // Split `( arg0, arg1, ... )` at `base_d + 1`.
    let call_arg_ranges = if lparen + 1 == rparen {
        Vec::new()
    } else {
        split_comma_spans(tokens, dyck, lparen + 1, rparen, base_d + 1, false)?
    };

    Ok(Some(TripleChevronSpans {
        callee_range: (start, lll),
        config_ranges,
        call_arg_ranges,
    }))
}

/// Parsed raw token spans of an inline PTX `asm [volatile] ("..." [: outputs [: inputs [: clobbers]]]);` statement.
#[derive(Clone, Debug)]
pub struct ParsedInlineAsmSpans {
    pub template: String,
    pub is_volatile: bool,
    pub outputs: Vec<(String, (usize, usize))>,
    pub inputs: Vec<(String, (usize, usize))>,
    pub clobbers: Vec<String>,
    pub next_cursor: usize,
}

/// Parse `asm [volatile] ("template" [: "=r"(out), ... [: "r"(in), ... [: "memory"]]]);` starting at `cursor`.
pub fn parse_inline_ptx_asm_spans(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    cursor: usize,
    limit: usize,
) -> Result<ParsedInlineAsmSpans, String> {
    let mut i = cursor + 1; // past `asm` / `__asm__`
    let mut is_volatile = false;
    if i < limit && tokens.kinds[i] == TokKind::KwVolatile {
        is_volatile = true;
        i += 1;
    }
    if i >= limit || tokens.kinds[i] != TokKind::LParen {
        return Err("expected `(` after `asm`".to_string());
    }
    let lparen = i;
    let rparen = dyck.match_idx[lparen] as usize;
    if rparen >= limit || rparen + 1 >= limit || tokens.kinds[rparen + 1] != TokKind::Semi {
        return Err("expected `;` after `asm(...)` statement".to_string());
    }
    let inner_d = dyck.depth[lparen] + 1;

    // Concatenate one or more adjacent string literals forming the PTX asm template.
    let mut pos = lparen + 1;
    let mut template = String::new();
    let mut saw_str = false;
    while pos < rparen && tokens.kinds[pos] == TokKind::StringLit {
        saw_str = true;
        template.push_str(&crate::hir::repair_hir_c_inline_asm_templates(
            tokens.text(src, pos),
        ));
        pos += 1;
    }
    if !saw_str {
        return Err("expected string literal template inside `asm(...)`".to_string());
    }

    // Split optional `: outputs : inputs : clobbers` sections at `inner_d`, including
    // adjacent colons lexed as `TokKind::ColonColon` (e.g. `asm volatile ("dmb ish" ::: "memory")`
    // or `asm volatile ("dc cvau, %0" :: "r"(ptr) : "memory")`).
    let mut colon_sections: Vec<(usize, usize)> = Vec::new();
    if pos < rparen {
        let first_colons = match tokens.kinds[pos] {
            TokKind::Colon => 1usize,
            TokKind::ColonColon => 2usize,
            _ => return Err("expected `:` or `)` after `asm` template string".to_string()),
        };
        if first_colons == 2 {
            colon_sections.push((pos + 1, pos + 1));
        }
        let mut sec_start = pos + 1;
        let mut k = pos + 1;
        while k < rparen {
            if dyck.depth[k] == inner_d {
                match tokens.kinds[k] {
                    TokKind::Colon => {
                        colon_sections.push((sec_start, k));
                        sec_start = k + 1;
                    }
                    TokKind::ColonColon => {
                        colon_sections.push((sec_start, k));
                        colon_sections.push((k + 1, k + 1));
                        sec_start = k + 1;
                    }
                    _ => {}
                }
            }
            k += 1;
        }
        colon_sections.push((sec_start, rparen));
    }
    if colon_sections.len() > 3 {
        return Err("too many `:` sections in inline `asm` statement".to_string());
    }

    let parse_operands = |s: usize, e: usize| -> Result<Vec<(String, (usize, usize))>, String> {
        if s >= e {
            return Ok(Vec::new());
        }
        let items = split_comma_spans(tokens, dyck, s, e, inner_d, false)?;
        let mut out = Vec::with_capacity(items.len());
        for (is, ie) in items {
            if is + 2 >= ie
                || tokens.kinds[is] != TokKind::StringLit
                || tokens.kinds[is + 1] != TokKind::LParen
            {
                return Err(
                    "expected `\"constraint\"(expr)` in inline `asm` operand list".to_string(),
                );
            }
            let op_lp = is + 1;
            let op_rp = dyck.match_idx[op_lp] as usize;
            if op_rp + 1 != ie || op_lp + 1 >= op_rp {
                return Err("malformed `(expr)` in inline `asm` operand".to_string());
            }
            let constraint = decode_c_string_token(tokens.text(src, is));
            out.push((constraint, (op_lp + 1, op_rp)));
        }
        Ok(out)
    };

    let outputs = if let Some(&(s, e)) = colon_sections.first() {
        parse_operands(s, e)?
    } else {
        Vec::new()
    };
    let inputs = if let Some(&(s, e)) = colon_sections.get(1) {
        parse_operands(s, e)?
    } else {
        Vec::new()
    };
    let mut clobbers = Vec::new();
    if let Some(&(s, e)) = colon_sections.get(2)
        && s < e
    {
        for (cs, ce) in split_comma_spans(tokens, dyck, s, e, inner_d, false)? {
            if cs + 1 != ce || tokens.kinds[cs] != TokKind::StringLit {
                return Err("expected string literal in inline `asm` clobber list".to_string());
            }
            clobbers.push(decode_c_string_token(tokens.text(src, cs)));
        }
    }

    Ok(ParsedInlineAsmSpans {
        template,
        is_volatile,
        outputs,
        inputs,
        clobbers,
        next_cursor: rparen + 2, // past `)` and `;`
    })
}

fn split_comma_spans(
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    depth: u32,
    allow_empty: bool,
) -> Result<Vec<(usize, usize)>, String> {
    let mut spans = Vec::new();
    let mut seg_start = start;
    let mut i = start;
    while i <= end {
        if i == end || (dyck.depth[i] == depth && tokens.kinds[i] == TokKind::Comma) {
            if i <= seg_start && !allow_empty {
                return Err("empty argument in comma-separated list".to_string());
            }
            if i > seg_start {
                spans.push((seg_start, i));
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    Ok(spans)
}

fn decode_c_string_token(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("R\"(")
        && let Some(body) = rest.strip_suffix(")\"")
    {
        return body.to_string();
    }
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut out = String::with_capacity(inner.len());
    let b = inner.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            let c = match b[i + 1] {
                b'n' => '\n',
                b't' => '\t',
                b'r' => '\r',
                b'0' => '\0',
                b'\\' => '\\',
                b'"' => '"',
                other => other as char,
            };
            out.push(c);
            i += 2;
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}
