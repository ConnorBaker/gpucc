//! MLIR-style `IsolatedFromAbove` execution: each worker owns one definition
//! plus a read-only view of just the symbols that it references.

use super::{NanopassPipeline, Relocate, copy_declarations, copy_header};
use crate::dialect::{BytesId, CirArena, CirDecl, CirVar, DeclId};
use crate::types::CirTypeTable;
use gpucc_algebra::ComputeBackend;
use rustc_hash::FxHashMap;

/// A pass's per-definition entry point. The pipeline builds it once, then
/// shares the immutable callable across workers. State needed by a pass must
/// be local to the invocation. Only the body/initializer of `DeclId(0)` may
/// be rewritten; symbol imports, signatures, order and type definitions are
/// fixed. Append new variables and literal objects without renumbering the
/// existing ones: their original IDs are used during relocation.
pub type IsolatedRunner<'a> = Box<dyn Fn(&mut CirArena, &mut CirTypeTable) + Sync + 'a>;

/// Violations of the isolated-declaration pipeline contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelPassError {
    InvalidDeclaration(DeclId),
    DuplicateDeclaration(DeclId),
    ModulePass(&'static str),
    ChangedSymbols { pass: &'static str, decl: DeclId },
    ChangedTypes { pass: &'static str, decl: DeclId },
}

impl std::fmt::Display for ParallelPassError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDeclaration(id) => write!(f, "unknown declaration {id:?}"),
            Self::DuplicateDeclaration(id) => write!(f, "duplicate declaration {id:?}"),
            Self::ModulePass(pass) => write!(f, "{pass} cannot run on an isolated declaration"),
            Self::ChangedSymbols { pass, decl } => {
                write!(f, "{pass} changed the symbol table in {decl:?}")
            }
            Self::ChangedTypes { pass, decl } => write!(
                f,
                "{pass} changed the frozen type table in {decl:?}; pre-intern lowering types before parallel execution"
            ),
        }
    }
}

impl std::error::Error for ParallelPassError {}

struct Isolated {
    arena: CirArena,
    // Local DeclId -> source DeclId. The definition is always local slot 0.
    originals: Vec<DeclId>,
    // Source literals occupy a prefix, followed by any worker-created ones.
    byte_origins: Vec<BytesId>,
    first_new_var: usize,
}

impl Isolated {
    fn extract(src: &CirArena, id: DeclId) -> Self {
        let mut arena = CirArena::new();
        arena.next_tmp_id = src.next_tmp_id;
        let mut originals = vec![id];
        let mut byte_origins = Vec::new();
        let mut symbols = FxHashMap::default();
        symbols.insert(id, DeclId(0));
        copy_declarations(
            src,
            &mut arena,
            std::slice::from_ref(src.decl(id)),
            Relocate::Extract {
                symbols,
                variables: FxHashMap::default(),
                originals: &mut originals,
                byte_origins: &mut byte_origins,
                follow_imports: false,
                canonical: &[],
            },
        );
        for &symbol in &originals[1..] {
            let header = copy_header(src, &mut arena, src.decl(symbol));
            arena.push_decl(header);
        }
        Self {
            first_new_var: arena.vars.len(),
            arena,
            originals,
            byte_origins,
        }
    }

    // Only the root body/initializer may change. Checking the length alone
    // lets a pass reorder local IDs and silently redirect cross-references.
    fn preserves_symbols(&self, expected: &mut [CirDecl]) -> bool {
        match (&mut expected[0], self.arena.decls.first()) {
            (CirDecl::Function { body, .. }, Some(CirDecl::Function { body: new, .. })) => {
                *body = *new;
            }
            (CirDecl::GlobalVar { init, .. }, Some(CirDecl::GlobalVar { init: new, .. })) => {
                *init = *new;
            }
            _ => return false,
        }
        self.arena.decls == expected
    }

    // VarIds name only locals (including parameters and LetTmp bindings).
    // Give each unit a disjoint range; globals instead go through DeclId.
    fn copy_vars(&self, dst: &mut CirArena) -> u32 {
        let offset = dst.vars.len() as u32;
        for (i, v) in self.arena.vars.iter().enumerate() {
            let name = self.arena.get_str(v.name);
            // Workers all start at the same temporary counter. Allocate fresh
            // suffixes in input order, never reusing a source temporary's name.
            let name = if i >= self.first_new_var && v.is_temporary {
                let prefix = name.rsplit_once('_').map_or(name, |(prefix, _)| prefix);
                let unique = format!("{prefix}_{}", dst.next_tmp_id);
                dst.next_tmp_id += 1;
                dst.intern_str(&unique)
            } else {
                dst.intern_str(name)
            };
            dst.push_var(CirVar { name, ..*v });
        }
        offset
    }
}

impl NanopassPipeline {
    /// Run the full pipeline independently on each selected definition.
    ///
    /// Input must be well-formed, typed CIR. As in MLIR, symbols visible to a
    /// worker have signatures but no other bodies. No pass can export new type
    /// IDs through the frozen `types` parameter. Typechecking reserves the
    /// address and storage pointer types used by the built-in lowerings.
    ///
    /// The returned root IDs follow `decls` exactly, including for reordered
    /// subsets. References outside the subset resolve to bodyless imports
    /// after those roots. No worker arena or pass state is shared mutably.
    pub fn run_module_parallel<B: ComputeBackend>(
        &self,
        types: &CirTypeTable,
        arena: &CirArena,
        decls: &[DeclId],
        backend: &B,
    ) -> Result<(CirArena, Vec<DeclId>), ParallelPassError> {
        let mut symbols = FxHashMap::default();
        let mut roots = Vec::with_capacity(decls.len());
        for (i, &id) in decls.iter().enumerate() {
            if id.0 as usize >= arena.decls.len() {
                return Err(ParallelPassError::InvalidDeclaration(id));
            }
            let root = DeclId(i as u32);
            if symbols.insert(id, root).is_some() {
                return Err(ParallelPassError::DuplicateDeclaration(id));
            }
            roots.push(root);
        }
        let mut runners = Vec::with_capacity(self.passes.len());
        for pass in &self.passes {
            let name = pass.name();
            let runner = pass
                .isolated_runner()
                .ok_or(ParallelPassError::ModulePass(name))?;
            runners.push((name, runner));
        }
        let results = backend.parallel_map(decls.len(), |i| {
            let decl = decls[i];
            let mut unit = Isolated::extract(arena, decl);
            let mut expected = unit.arena.decls.clone();
            let mut local_types = types.clone();
            for &(pass, ref run) in &runners {
                run(&mut unit.arena, &mut local_types);
                if !types.shares_types_with(&local_types) {
                    return Err(ParallelPassError::ChangedTypes { pass, decl });
                }
                if !unit.preserves_symbols(&mut expected) {
                    return Err(ParallelPassError::ChangedSymbols { pass, decl });
                }
            }
            Ok(unit)
        });

        // parallel_map preserves index order. Allocate names/variables before
        // graph copying as in compact_arena; interning order and the first
        // diagnostic are independent of scheduling and hash iteration order.
        let mut dst = CirArena::new();
        dst.next_tmp_id = arena.next_tmp_id;
        let mut units = Vec::with_capacity(results.len());
        for result in results {
            let unit = result?;
            let var_offset = unit.copy_vars(&mut dst);
            units.push((unit, var_offset));
        }
        let mut imports = Vec::new();
        let mut literals = FxHashMap::default();
        for (unit, var_offset) in units {
            copy_declarations(
                &unit.arena,
                &mut dst,
                &unit.arena.decls[..1],
                Relocate::Merge {
                    var_offset,
                    originals: &unit.originals,
                    symbols: &mut symbols,
                    imports: &mut imports,
                    byte_origins: &unit.byte_origins,
                    literals: &mut literals,
                },
            );
        }
        for id in imports {
            let header = copy_header(arena, &mut dst, arena.decl(id));
            dst.push_decl(header);
        }
        Ok((dst, roots))
    }
}
