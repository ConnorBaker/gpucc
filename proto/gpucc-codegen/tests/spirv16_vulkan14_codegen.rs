#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::process::{Command, Stdio};

use gpucc_codegen::isa::{IsaId, SPIRV16_ISA, Spirv16Isa, TargetIsa};
use gpucc_codegen::parallel::{compile_spirv_kernels, compile_spirv_kernels_with_threads};
use gpucc_codegen::spirv16::{
    Binary::*,
    BuiltIn::*,
    Compare::*,
    Expr::*,
    Statement::{self, *},
    Type,
};
use gpucc_codegen::spirv16::{SpirvKernel, emit_spirv16};

fn kernel(name: &str, params: Vec<Type>, body: Vec<Statement>) -> SpirvKernel {
    SpirvKernel {
        name: name.into(),
        local_size: [64, 1, 1],
        params,
        body,
    }
}

fn saxpy() -> SpirvKernel {
    kernel(
        "saxpy_v4",
        vec![Type::U64, Type::U64, Type::F32],
        vec![
            Set(0, Param(0)),
            Set(1, Param(1)),
            Set(2, Param(2)),
            Set(3, BuiltIn(GlobalInvocationId, 0)),
            Set(4, UConvert(3, Type::U64)),
            Set(5, U64(16)),
            Set(6, Binary(Mul, 4, 5)),
            Set(0, Binary(Add, 0, 6)),
            Set(1, Binary(Add, 1, 6)),
            Set(
                7,
                Load {
                    addr: 0,
                    ty: Type::V4F32,
                    align: 16,
                },
            ),
            Set(
                8,
                Load {
                    addr: 1,
                    ty: Type::V4F32,
                    align: 16,
                },
            ),
            Set(9, Splat(2)),
            Set(7, Binary(Mul, 9, 7)),
            Set(8, Binary(Add, 7, 8)),
            Store {
                addr: 1,
                value: 8,
                align: 16,
            },
        ],
    )
}

fn strided_reduction() -> SpirvKernel {
    // Prove the byte offset (invocation * n * 16, then += 16) stays aligned
    // on every trip. With a 16-byte aligned BDA base, this supplies the
    // Aligned operand on the loop's load. Registers 8 and 2 are arbitrary.
    use gpucc_codegen::dataflow::{RewriteBlock, RewriteTerminator, analyze_cfg};
    use gpucc_codegen::rewrite::{IntWidth, RewriteInst, RewriteOp};
    let def = |v, op| RewriteInst::def(v, IntWidth::I64, op);
    let offsets = [
        RewriteBlock {
            insts: vec![
                def(5, RewriteOp::ConstInt(16)),
                def(9, RewriteOp::Mul(8, 2)),
                def(9, RewriteOp::Mul(9, 5)),
            ],
            terminator: RewriteTerminator::Jump(1),
        },
        RewriteBlock {
            insts: vec![def(9, RewriteOp::Add(9, 5))],
            terminator: RewriteTerminator::Branch {
                cond: 3,
                if_true: 1,
                if_false: 2,
            },
        },
        RewriteBlock {
            insts: vec![],
            terminator: RewriteTerminator::Return,
        },
    ];
    let flow = analyze_cfg(&offsets, 0).unwrap();
    let align = 1
        << flow.blocks[1].entry[9]
            .known_bits()
            .unwrap()
            .min_alignment_log2();
    assert_eq!(align, 16);
    // Each invocation has a distinct run of n 16-byte records. The pointer,
    // trip counter and accumulator all need loop-header phi nodes.
    kernel(
        "strided_sum",
        vec![Type::U64, Type::U64, Type::U64],
        vec![
            Set(0, Param(0)),
            Set(1, Param(1)),
            Set(2, Param(2)),
            Set(3, U64(0)),
            Set(4, U64(1)),
            Set(5, U64(16)),
            Set(6, U64(0)),
            Set(7, BuiltIn(GlobalInvocationId, 0)),
            Set(8, UConvert(7, Type::U64)),
            Set(9, Binary(Mul, 8, 2)),
            Set(9, Binary(Mul, 9, 5)),
            Set(0, Binary(Add, 0, 9)),
            While {
                test: Lt(3, 2),
                body: vec![
                    Set(
                        10,
                        Load {
                            addr: 0,
                            ty: Type::U64,
                            align,
                        },
                    ),
                    Set(6, Binary(Add, 6, 10)),
                    Set(0, Binary(Add, 0, 5)),
                    Set(3, Binary(Add, 3, 4)),
                ],
            },
            Set(11, U64(8)),
            Set(8, Binary(Mul, 8, 11)),
            Set(1, Binary(Add, 1, 8)),
            Store {
                addr: 1,
                value: 6,
                align: 8,
            },
        ],
    )
}

fn clamp() -> SpirvKernel {
    kernel(
        "clamp",
        vec![Type::U64, Type::F32, Type::F32],
        vec![
            Set(0, Param(0)),
            Set(1, Param(1)),
            Set(2, Param(2)),
            Set(3, BuiltIn(GlobalInvocationId, 0)),
            Set(4, UConvert(3, Type::U64)),
            Set(5, U64(4)),
            Set(4, Binary(Mul, 4, 5)),
            Set(0, Binary(Add, 0, 4)),
            Set(
                6,
                Load {
                    addr: 0,
                    ty: Type::F32,
                    align: 4,
                },
            ),
            If {
                test: Lt(6, 1),
                then_body: vec![Set(6, Copy(1))],
                else_body: vec![If {
                    test: Lt(2, 6),
                    then_body: vec![Set(6, Copy(2))],
                    else_body: vec![],
                }],
            },
            Store {
                addr: 0,
                value: 6,
                align: 4,
            },
        ],
    )
}

fn hash64() -> SpirvKernel {
    kernel(
        "hash64",
        vec![Type::U64],
        vec![
            Set(0, Param(0)),
            Set(1, BuiltIn(LocalInvocationId, 0)),
            Set(2, BuiltIn(WorkgroupId, 0)),
            Set(3, U32(64)),
            Set(2, Binary(Mul, 2, 3)),
            Set(1, Binary(Add, 1, 2)),
            Set(4, UConvert(1, Type::U64)),
            Set(5, U64(3)),
            Set(6, Binary(Shl, 4, 5)),
            Set(0, Binary(Add, 0, 6)),
            Set(
                7,
                Load {
                    addr: 0,
                    ty: Type::U64,
                    align: 8,
                },
            ),
            Set(8, U64(31)),
            Set(9, Binary(LShr, 7, 8)),
            Set(7, Binary(Xor, 7, 9)),
            Set(10, U64(0x9e37_79b9_7f4a_7c15)),
            Set(7, Binary(Mul, 7, 10)),
            Store {
                addr: 0,
                value: 7,
                align: 8,
            },
        ],
    )
}

fn optional_types() -> SpirvKernel {
    let mut k = kernel(
        "typed",
        vec![Type::U8, Type::U16, Type::U64, Type::F64, Type::V4I32],
        vec![
            Set(0, Param(2)),
            Set(1, Param(0)),
            Set(2, Param(1)),
            Set(
                3,
                Load {
                    addr: 0,
                    ty: Type::U8,
                    align: 1,
                },
            ),
            Set(1, Binary(And, 1, 3)),
            Set(
                4,
                Load {
                    addr: 0,
                    ty: Type::U16,
                    align: 2,
                },
            ),
            Set(2, Binary(Or, 2, 4)),
            Set(5, Param(3)),
            Set(6, F64(3.5)),
            Set(5, Binary(Div, 5, 6)),
            Set(7, UConvert(1, Type::U32)),
            Set(8, UConvert(2, Type::U32)),
            Set(9, Binary(Add, 7, 8)),
            Set(10, Splat(9)),
            Set(11, Param(4)),
            Set(11, Binary(Xor, 10, 11)),
            Set(12, F64(0.0)),
            If {
                test: Lt(5, 12),
                then_body: vec![Store {
                    addr: 0,
                    value: 5,
                    align: 8,
                }],
                else_body: vec![Store {
                    addr: 0,
                    value: 11,
                    align: 16,
                }],
            },
        ],
    );
    k.local_size = [1, 1, 1];
    k
}

fn nested() -> SpirvKernel {
    let mut k = kernel(
        "nested",
        vec![Type::U64, Type::U32],
        vec![
            Set(0, Param(0)),
            Set(1, Param(1)),
            Set(2, U32(0)),
            Set(3, U32(1)),
            Set(4, U32(0)),
            While {
                test: Lt(2, 1),
                body: vec![
                    Set(5, Binary(And, 2, 3)),
                    If {
                        test: Ne(5, 3),
                        then_body: vec![
                            Set(6, U32(0)),
                            While {
                                test: Lt(6, 2),
                                body: vec![Set(4, Binary(Add, 4, 6)), Set(6, Binary(Add, 6, 3))],
                            },
                        ],
                        else_body: vec![Set(4, Binary(Sub, 4, 2))],
                    },
                    Set(2, Binary(Add, 2, 3)),
                ],
            },
            Store {
                addr: 0,
                value: 4,
                align: 4,
            },
        ],
    );
    k.local_size = [1, 1, 1];
    k
}

fn conditional_accumulator() -> SpirvKernel {
    // Padding is necessary before both the address and the four-lane value.
    let mut k = kernel(
        "conditional_accumulator",
        vec![Type::U32, Type::U64, Type::U32, Type::V4F32],
        vec![
            Set(0, Param(0)),
            Set(1, Param(1)),
            Set(2, Param(2)),
            Set(3, Param(3)),
            Set(4, Copy(3)),
            Set(5, U32(0)),
            Set(6, U32(1)),
            While {
                test: Lt(5, 0),
                body: vec![
                    If {
                        test: Lt(5, 2),
                        then_body: vec![Set(4, Binary(Add, 4, 3))],
                        else_body: vec![Set(4, Binary(Sub, 4, 3))],
                    },
                    Set(5, Binary(Add, 5, 6)),
                ],
            },
            Store {
                addr: 1,
                value: 4,
                align: 4, // Physical access needs the vector lane alignment.
            },
        ],
    );
    k.local_size = [1, 1, 1];
    k
}

fn kernels() -> Vec<SpirvKernel> {
    vec![
        saxpy(),
        strided_reduction(),
        clamp(),
        hash64(),
        optional_types(),
        nested(),
        conditional_accumulator(),
        kernel(
            "builtin_only",
            vec![],
            vec![Set(0, BuiltIn(GlobalInvocationId, 2))],
        ),
    ]
}

// Independent decoder for the emitted subset, including actual CFG dominance
// (a textual "defined before use" check would miss a use from the wrong arm).
#[derive(Clone, Copy, Debug)]
struct Inst<'a> {
    code: u16,
    args: &'a [u32],
}

fn decode(words: &[u32]) -> Vec<Inst<'_>> {
    assert_eq!(&words[..3], &[0x0723_0203, 0x0001_0600, 0]);
    assert_eq!(words[4], 0);
    let mut stream = &words[5..];
    let mut insts = Vec::new();
    while !stream.is_empty() {
        let count = (stream[0] >> 16) as usize;
        assert!((1..=stream.len()).contains(&count));
        insts.push(Inst {
            code: stream[0] as u16,
            args: &stream[1..count],
        });
        stream = &stream[count..];
    }
    insts
}

fn result(inst: Inst<'_>) -> Option<u32> {
    match inst.code {
        19..=33 | 248 => Some(inst.args[0]),
        43 | 54 | 55 | 57 | 59 | 61 | 65 | 80 | 81 | 113 | 120 | 128..=199 | 245 => {
            Some(inst.args[1])
        }
        14..=17 | 56 | 62 | 71 | 72 | 246 | 247 | 249 | 250 | 253 | 254 => None,
        n => panic!("unexpected opcode {n}"),
    }
}

fn check_function(insts: &[Inst<'_>], globals: &BTreeSet<u32>) {
    let mut defs = BTreeMap::new();
    let mut blocks: BTreeMap<u32, Vec<Inst<'_>>> = BTreeMap::new();
    let mut entry = 0;
    let mut current = 0;
    for &inst in insts {
        match inst.code {
            55 => {
                assert_eq!(current, 0);
                defs.insert(inst.args[1], (0, 0));
            }
            248 => {
                current = inst.args[0];
                if entry == 0 {
                    entry = current;
                }
                blocks.insert(current, vec![]);
            }
            _ => {
                let seq = blocks.get_mut(&current).unwrap();
                if let Some(id) = result(inst) {
                    defs.insert(id, (current, seq.len()));
                }
                seq.push(inst);
            }
        }
    }
    let labels: BTreeSet<_> = blocks.keys().copied().collect();
    let mut preds: BTreeMap<u32, BTreeSet<u32>> =
        labels.iter().map(|&l| (l, BTreeSet::new())).collect();
    for (&label, seq) in &blocks {
        let end = seq.last().unwrap();
        let targets = match end.code {
            249 => end.args,
            250 => {
                assert!(matches!(seq[seq.len() - 2].code, 246 | 247));
                &end.args[1..]
            }
            253 | 254 => &[],
            _ => panic!("missing terminator for {label}"),
        };
        for t in targets {
            preds.get_mut(t).unwrap().insert(label);
        }
    }
    assert!(preds[&entry].is_empty());
    let mut dom: BTreeMap<_, _> = labels.iter().map(|&l| (l, labels.clone())).collect();
    dom.insert(entry, [entry].into());
    loop {
        let mut changed = false;
        for (&label, parents) in &preds {
            if label == entry {
                continue;
            }
            assert!(!parents.is_empty());
            let mut next = labels.clone();
            for p in parents {
                next.retain(|id| dom[p].contains(id));
            }
            next.insert(label);
            if dom[&label] != next {
                dom.insert(label, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let check = |value: u32, label: u32, pos: usize| {
        if globals.contains(&value) {
            return;
        }
        let &(origin, index) = defs
            .get(&value)
            .unwrap_or_else(|| panic!("undefined ID %{value}"));
        if origin == 0 {
            return;
        }
        assert!(
            dom[&label].contains(&origin),
            "%{value} in %{origin} does not dominate %{label}"
        );
        assert!(origin != label || index < pos, "forward use of %{value}");
    };
    for (&label, seq) in &blocks {
        let mut phis = true;
        for (i, inst) in seq.iter().enumerate() {
            let a = inst.args;
            if inst.code != 245 {
                phis = false;
            }
            let uses = match inst.code {
                245 => {
                    assert!(phis, "OpPhi after other instructions");
                    assert_eq!(a.len(), 2 + 2 * preds[&label].len());
                    let mut seen = BTreeSet::new();
                    for pair in a[2..].chunks_exact(2) {
                        assert!(seen.insert(pair[1]));
                        check(pair[0], pair[1], blocks[&pair[1]].len() - 1);
                    }
                    assert_eq!(seen, preds[&label]);
                    &[][..]
                }
                246 | 247 => {
                    assert_eq!(i + 2, seq.len());
                    assert_eq!(seq[i + 1].code, 250);
                    assert!(a[0] != label && dom[&a[0]].contains(&label));
                    if inst.code == 246 {
                        let latch = a[1];
                        assert_eq!(preds[&label].len(), 2);
                        assert!(dom[&latch].contains(&label));
                        assert_eq!(blocks[&latch].last().unwrap().code, 249);
                        assert_eq!(blocks[&latch].last().unwrap().args, &[label]);
                        assert_eq!(seq[i + 1].args[2], a[0]);
                    }
                    &[]
                }
                61 | 81 => &a[2..3],
                62 => &a[..2],
                57 | 65 | 80 | 113 | 120 | 128..=199 => &a[2..],
                250 | 254 => &a[..1],
                249 | 253 => &[],
                _ => panic!("unhandled instruction {inst:?}"),
            };
            if matches!(inst.code, 249 | 250 | 253 | 254) {
                assert_eq!(i + 1, seq.len());
            }
            for &v in uses {
                check(v, label, i);
            }
        }
    }
}

fn audit(k: &SpirvKernel, words: &[u32]) {
    let insts = decode(words);
    let mut ids = BTreeMap::new();
    let mut globals = BTreeSet::new();
    let mut begin = None;
    let mut capabilities = BTreeSet::new();
    let mut interfaces = BTreeSet::new();
    let mut entry = None;
    let mut push = None;
    let mut push_var = None;
    let mut aliased = BTreeSet::new();
    let mut builtins = BTreeSet::new();
    let mut counts = BTreeMap::<u16, usize>::new();
    let mut memory = vec![];
    for (i, &inst) in insts.iter().enumerate() {
        *counts.entry(inst.code).or_default() += 1;
        let a = inst.args;
        if let Some(id) = result(inst) {
            assert!((1..words[3]).contains(&id));
            assert!(ids.insert(id, inst).is_none(), "SSA id reused %{id}");
            if begin.is_none() && matches!(inst.code, 43 | 54 | 59) {
                globals.insert(id);
            }
        }
        match inst.code {
            14 => assert_eq!(a, &[5348, 1]),
            15 => {
                assert_eq!(a[0], 5);
                entry = Some(a[1]);
                let bytes: Vec<_> = a[2..].iter().flat_map(|w| w.to_le_bytes()).collect();
                let end = bytes.iter().position(|&b| b == 0).unwrap();
                assert_eq!(&bytes[..end], k.name.as_bytes());
                interfaces.extend(a[(2 + (end + 1).div_ceil(4))..].iter().copied());
            }
            16 => {
                assert_eq!(Some(a[0]), entry);
                assert_eq!(a[1], 17);
                assert_eq!(&a[2..], &k.local_size);
            }
            17 => {
                assert!(capabilities.insert(a[0]));
            }
            54 => {
                assert!(begin.replace(i + 1).is_none());
            }
            56 => check_function(&insts[begin.take().unwrap()..i], &globals),
            59 => {
                assert!(interfaces.remove(&a[1]));
                if a[2] == 9 {
                    assert!(push_var.replace(a[0]).is_none());
                }
            }
            71 => match a[1] {
                2 => {
                    assert!(push.replace(a[0]).is_none());
                }
                11 => {
                    assert!(builtins.insert(a[2]));
                }
                19 | 20 => {
                    assert!(aliased.insert(a[0]));
                }
                _ => panic!("bad decoration {a:?}"),
            },
            61 | 62 => {
                let ptr = if inst.code == 61 { a[2] } else { a[0] };
                let tid = ids[&ptr].args[0];
                assert_eq!(ids[&tid].code, 32);
                if ids[&tid].args[1] == 5349 {
                    assert_eq!(ids[&ptr].code, 55);
                    assert!(aliased.contains(&ptr));
                    let access = if inst.code == 61 { &a[3..] } else { &a[2..] };
                    assert_eq!(access.len(), 2);
                    assert_eq!(access[0], 2);
                    assert!(access[1].is_power_of_two());
                    let mut scalar = ids[&ids[&tid].args[2]];
                    if scalar.code == 23 {
                        // OpTypeVector
                        scalar = ids[&scalar.args[1]];
                    }
                    assert!(matches!(scalar.code, 21 | 22)); // OpTypeInt / OpTypeFloat
                    assert!(access[1].is_multiple_of(scalar.args[1] / 8));
                    memory.push((inst.code, access[1]));
                } else {
                    assert_eq!(inst.code, 61);
                    assert!(matches!(ids[&tid].args[1], 1 | 9));
                }
            }
            120 => {
                assert_eq!(ids[&a[0]].args[1], 5349);
                let src_type = ids[&a[2]].args[0];
                assert_eq!(ids[&src_type].code, 21);
                assert_eq!(&ids[&src_type].args[1..], &[64, 0]);
            }
            _ => {}
        }
    }
    assert_eq!(ids.len() + 1, words[3] as usize);
    assert_eq!(ids[&entry.unwrap()].code, 54);
    assert!(begin.is_none() && interfaces.is_empty());
    for code in [14, 15, 16] {
        assert_eq!(counts[&code], 1);
    }
    let mut expected_caps: BTreeSet<_> = [1, 11, 5347].into();
    if k.name == "typed" {
        expected_caps.extend([22, 39, 4433, 4435, 4448, 4450]);
    }
    let has_f64 = insts.iter().any(|i| i.code == 22 && i.args[1] == 64);
    assert_eq!(has_f64, matches!(k.name.as_str(), "typed" | "ordered_f64"));
    if has_f64 {
        expected_caps.insert(10); // Float64 iff the module uses a 64-bit float type
    }
    assert_eq!(capabilities, expected_caps);
    let offsets: Vec<_> = insts
        .iter()
        .filter(|i| i.code == 72)
        .enumerate()
        .map(|(idx, i)| {
            assert_eq!(&i.args[..3], &[push.unwrap(), idx as u32, 35]);
            i.args[3]
        })
        .collect();
    assert_eq!(offsets, k.push_constant_offsets().unwrap());
    if k.params.is_empty() {
        assert_eq!((push, push_var), (None, None));
        assert!(!counts.contains_key(&30)); // no empty OpTypeStruct
    } else {
        let structure = push.unwrap();
        assert_eq!(ids[&structure].code, 30);
        let ptr = ids[&push_var.unwrap()];
        assert_eq!(ptr.code, 32);
        assert_eq!(&ptr.args[1..], &[9, structure]);
        assert!(memory.iter().any(|&(op, _)| op == 62));
    }
    assert_eq!(counts.get(&120), counts.get(&57));
    match k.name.as_str() {
        "saxpy_v4" => {
            assert_eq!(builtins, [28].into());
            assert_eq!(memory, [(61, 16), (62, 16)]);
            assert_eq!(counts[&133], 1);
            assert_eq!(counts[&129], 1);
            assert_eq!(counts[&120], 3);
        }
        "strided_sum" => {
            assert_eq!(counts[&246], 1);
            assert_eq!(counts[&245], 3);
            assert_eq!(memory, [(61, 16), (62, 8)]);
        }
        "clamp" => {
            assert_eq!(counts[&247], 2);
            assert_eq!(counts[&245], 2);
            assert_eq!(memory, [(61, 4), (62, 4)]);
        }
        "hash64" => {
            assert_eq!(builtins, [26, 27].into());
            for op in [194, 196, 198] {
                assert_eq!(counts[&op], 1);
            }
            assert_eq!(memory, [(61, 8), (62, 8)]);
        }
        "typed" => {
            assert_eq!(offsets, [0, 2, 8, 16, 32]);
            assert_eq!(memory, [(61, 1), (61, 2), (62, 8), (62, 16)]);
        }
        "nested" => {
            assert_eq!(counts[&246], 2);
            assert_eq!(counts[&247], 1);
        }
        "conditional_accumulator" => {
            assert_eq!(offsets, [0, 8, 16, 32]);
            assert_eq!(memory, [(62, 4)]);
            assert_eq!(counts[&245], 3); // index, accumulator, arm result
            let select = insts.iter().find(|i| i.code == 247).unwrap();
            let merge = insts
                .iter()
                .position(|i| i.code == 248 && i.args[0] == select.args[0])
                .unwrap();
            let phi = insts[merge + 1];
            assert_eq!(phi.code, 245);
            let (add, sub) = (ids[&phi.args[2]], ids[&phi.args[4]]);
            assert_eq!((add.code, sub.code), (129, 131)); // FAdd / FSub
            assert_eq!(&add.args[2..], &sub.args[2..]);
            let carried = ids[&add.args[2]];
            assert_eq!(carried.code, 245);
            let latch = insts.iter().find(|i| i.code == 246).unwrap().args[1];
            assert_eq!(&carried.args[4..], &[phi.args[1], latch]);
            let store = insts.iter().find(|i| i.code == 57).unwrap();
            assert_eq!(store.args[4], carried.args[1]); // includes zero trips
        }
        "builtin_only" => {
            assert_eq!(builtins, [28].into());
            assert_eq!(counts[&59], 1);
            assert!(memory.is_empty());
        }
        "signed_unsigned" | "ordered_f32" | "ordered_f64" => {
            check_predicates(&k.name, &insts, &ids);
        }
        _ => panic!("missing checks"),
    }
}

/// Always run the pure checks. When installed, stream the exact same bytes
/// to SPIRV-Tools, with no temp files or dependency on a shell or Vulkan ICD.
fn validate(k: &SpirvKernel, words: &[u32]) {
    audit(k, words);
    let Some(validator) = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join("spirv-val"))
        .find(|path| path.is_file())
    else {
        return;
    };
    let mut child = Command::new(validator)
        .args(["--target-env", "vulkan1.4", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("launch spirv-val");
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success() && output.stderr.is_empty() && output.stdout.is_empty(),
        "spirv-val {}: {} {}",
        k.name,
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    println!(
        "spirv-val --target-env vulkan1.4 passed: {} ({} words)",
        k.name,
        words.len()
    );
}

#[test]
fn vulkan14_compute_and_rayon_determinism() {
    let cases = kernels();
    let serial: Vec<_> = cases.iter().map(|k| emit_spirv16(k).unwrap()).collect();
    for output in [
        &serial,
        &compile_spirv_kernels_with_threads(1, &cases).unwrap(),
        &compile_spirv_kernels_with_threads(8, &cases).unwrap(),
        &compile_spirv_kernels(&cases).unwrap(),
    ] {
        assert_eq!(output, &serial);
        for (k, words) in cases.iter().zip(output) {
            validate(k, words);
        }
    }
}

fn check_predicates(name: &str, insts: &[Inst<'_>], ids: &BTreeMap<u32, Inst<'_>>) {
    let expected: &[u16] = match name {
        // SDiv/UDiv, SRem/UMod, arithmetic/logical shift, signed/unsigned < and <=.
        "signed_unsigned" => &[135, 134, 138, 137, 195, 194, 177, 176, 179, 178],
        // FOrdEqual, FOrdNotEqual, FOrdLessThan, FOrdLessThanEqual.
        _ => &[180, 182, 184, 188],
    };
    let ops: Vec<_> = insts
        .iter()
        .filter(|i| (128..=199).contains(&i.code))
        .collect();
    assert_eq!(ops.iter().map(|i| i.code).collect::<Vec<_>>(), expected);
    let (lhs, rhs) = (ids[&ops[0].args[2]], ids[&ops[0].args[3]]);
    assert_eq!((lhs.code, rhs.code), (43, 43));
    assert_eq!(lhs.args[0], rhs.args[0]);
    let ty = ids[&lhs.args[0]];
    match name {
        "signed_unsigned" => {
            assert_eq!((ty.code, ty.args[1]), (21, 32));
            assert_eq!((lhs.args[2] as i32, rhs.args[2]), (-13, 3));
        }
        "ordered_f32" => {
            assert_eq!((ty.code, ty.args[1]), (22, 32));
            assert!(f32::from_bits(lhs.args[2]).is_nan());
        }
        _ => {
            assert_eq!((ty.code, ty.args[1]), (22, 64));
            let bits = u64::from(lhs.args[2]) | u64::from(lhs.args[3]) << 32;
            assert!(f64::from_bits(bits).is_nan());
        }
    }
    let conditions: Vec<_> = insts
        .iter()
        .filter(|i| i.code == 250)
        .map(|i| i.args[0])
        .collect();
    let comparisons: Vec<_> = ops
        .iter()
        .filter(|i| (170..=191).contains(&i.code))
        .map(|i| i.args[1])
        .collect();
    assert_eq!(conditions, comparisons);
    for i in ops {
        assert_eq!(&i.args[2..], &[lhs.args[1], rhs.args[1]]);
    }
}

#[test]
fn signed_negative_vs_unsigned_arithmetic_and_ordered_float_predicates() {
    let branch = |test| If {
        test,
        then_body: vec![],
        else_body: vec![],
    };
    let ints = kernel(
        "signed_unsigned",
        vec![],
        vec![
            Set(0, U32((-13i32) as u32)),
            Set(1, U32(3)),
            Set(2, Binary(SDiv, 0, 1)),
            Set(3, Binary(Div, 0, 1)),
            Set(4, Binary(SRem, 0, 1)),
            Set(5, Binary(URem, 0, 1)),
            Set(6, Binary(AShr, 0, 1)),
            Set(7, Binary(LShr, 0, 1)),
            branch(SLt(0, 1)),
            branch(Lt(0, 1)),
            branch(SLe(0, 1)),
            branch(Le(0, 1)),
        ],
    );
    validate(&ints, &emit_spirv16(&ints).unwrap());
    for (name, lhs, rhs) in [
        ("ordered_f32", F32(f32::NAN), F32(-1.0)),
        ("ordered_f64", F64(f64::NAN), F64(-1.0)),
    ] {
        let k = kernel(
            name,
            vec![],
            vec![
                Set(0, lhs),
                Set(1, rhs),
                branch(Eq(0, 1)),
                branch(Ne(0, 1)),
                branch(Lt(0, 1)),
                branch(Le(0, 1)),
            ],
        );
        validate(&k, &emit_spirv16(&k).unwrap());
        for invalid in [Set(2, Binary(SRem, 0, 1)), branch(SLt(0, 1))] {
            let mut bad = k.clone();
            bad.body.push(invalid);
            assert!(emit_spirv16(&bad).is_err());
        }
    }
}

#[test]
fn invalid_physical_alignment_is_an_error_for_both_load_and_store() {
    for align in [0, 1, 2, 3, 6, 12, u32::MAX] {
        for access in [
            Set(
                2,
                Load {
                    addr: 0,
                    ty: Type::U32,
                    align,
                },
            ),
            Store {
                addr: 0,
                value: 1,
                align,
            },
        ] {
            let k = kernel(
                "bad_align",
                vec![Type::U64],
                vec![Set(0, Param(0)), Set(1, U32(0)), access],
            );
            let err = emit_spirv16(&k).unwrap_err();
            assert!(err.contains(&format!("alignment {align} for U32")), "{err}");
        }
    }
}

#[test]
fn isa_declares_driver_allocated_virtual_ssa_and_push_abi() {
    let isa = &SPIRV16_ISA;
    isa.validate().unwrap();
    assert_eq!(isa.isa_id(), IsaId::Spirv16);
    assert_eq!(isa.name(), "spirv16");
    assert!(isa.uses_virtual_ssa());
    assert!(isa.int_arg_regs().is_empty() && isa.fp_arg_regs().is_empty());
    assert_eq!(isa.elf_machine(), None);
    assert_eq!(isa.eh_arch(), None);
    assert_eq!(Spirv16Isa::ADDRESS_BITS, 64);
    assert_eq!(Spirv16Isa::VECTOR_BITS, 128);
    assert!(isa.valid_base_offset(0, 16));
    assert!(!isa.valid_base_offset(16, 16));
    assert!(!isa.supports_scaled_index(2, 0, true, 4));
    assert!(gpucc_codegen::parallel::assemble_module_artifacts(isa, None, vec![]).is_err());
}

#[test]
fn invalid_kernels_are_rejected_without_emitting_broken_modules() {
    let mut bad = vec![];
    let mut a = saxpy();
    a.local_size[1] = 0;
    bad.push(a);
    let mut b = clamp();
    b.name = "bad\0name".into();
    bad.push(b);
    for stmt in [
        Set(2, Param(5)),
        Set(2, BuiltIn(LocalInvocationId, 3)),
        Set(3, Binary(Add, 0, 1)),
        Set(4, Copy(5)),
        Set(0, F64(1.0)),
        Store {
            addr: 0,
            value: 0,
            align: 4,
        },
        Set(
            4,
            Load {
                addr: 0,
                ty: Type::V4I32,
                align: 2,
            },
        ),
        Store {
            addr: 1,
            value: 0,
            align: 8,
        },
        Set(
            4,
            Load {
                addr: 0,
                ty: Type::F32,
                align: 3,
            },
        ),
    ] {
        bad.push(kernel(
            "bad",
            vec![],
            vec![Set(0, U64(0)), Set(1, U32(0)), stmt],
        ));
    }
    bad.push(kernel(
        "scope",
        vec![],
        vec![
            Set(0, U32(0)),
            Set(1, U32(1)),
            If {
                test: Eq(0, 1),
                then_body: vec![Set(2, U32(3))],
                else_body: vec![],
            },
            Set(3, Copy(2)),
        ],
    ));
    for k in &bad {
        assert!(emit_spirv16(k).is_err());
    }
    for threads in [1, 8] {
        let err = compile_spirv_kernels_with_threads(threads, &bad).unwrap_err();
        assert_eq!(err.func_index, 0);
        assert!(err.error.contains("local size"));
    }
}
