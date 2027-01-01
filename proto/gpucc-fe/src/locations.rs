//! Map diagnostics from `gpucc-ir`'s normalized byte coordinates to the original tokens.

use std::borrow::Cow;

use gpucc_ir::algebra::SequentialBackend;
use gpucc_ir::dyck::{DyckError, analyze_delimiters};
use gpucc_ir::lexer::lex_source;
use gpucc_preproc::{FileId, PpToken, SourceFileTable, TokenLocation};

/// A sparse map from normalized byte offsets to original source locations. Runs of tokens
/// on the same line with unchanged relative spacing need only one entry. The file table is
/// borrowed for direct input; `.i` files have their own table reconstructed from linemarkers.
#[derive(Debug)]
pub struct SourceMap<'a> {
    files: Cow<'a, SourceFileTable>,
    runs: Vec<(usize, TokenLocation)>,
    end: usize,
}

impl<'a> SourceMap<'a> {
    pub(crate) fn new(files: Cow<'a, SourceFileTable>) -> Self {
        Self {
            files,
            runs: Vec::new(),
            end: 0,
        }
    }

    pub(crate) fn record(&mut self, offset: usize, token: &PpToken) {
        self.end = offset + token.spelling().len();
        let loc = token.location();
        if let Some(&(start, prev)) = self.runs.last()
            && prev.file_id == loc.file_id
            && prev.line == loc.line
            && prev.is_system_header == loc.is_system_header
            && (loc.file_id == FileId::SYNTHETIC
                || prev.col as usize + offset - start == loc.col as usize)
        {
            return;
        }
        self.runs.push((offset, loc));
    }

    /// Original location at a normalized token start, if not a synthetic token.
    pub fn location_at(&self, offset: usize) -> Option<TokenLocation> {
        if offset > self.end {
            return None;
        }
        let i = self.runs.partition_point(|&(start, _)| start <= offset);
        let &(start, mut loc) = self.runs.get(i.checked_sub(1)?)?;
        if loc.file_id == FileId::SYNTHETIC {
            return None;
        }
        loc.col = loc.col.checked_add((offset - start).try_into().ok()?)?;
        Some(loc)
    }

    pub fn logical_name(&self, id: FileId) -> &str {
        self.files.logical_name(id)
    }

    pub(crate) fn prefix(&self, loc: TokenLocation, message: String) -> String {
        if loc.file_id == FileId::SYNTHETIC {
            return message;
        }
        let name = self.logical_name(loc.file_id);
        format!("{name}:{}:{}: {message}", loc.line, loc.col)
    }

    /// Add source coordinates only when the IR error identifies a position unambiguously.
    /// No IR tokenization or delimiter analysis is repeated on successful compilations.
    pub fn annotate_ir_error(&self, source: &str, message: String) -> String {
        match error_offset(source, &message).and_then(|offset| self.location_at(offset)) {
            Some(loc) => self.prefix(loc, message),
            None => message,
        }
    }
}

fn error_offset(source: &str, message: &str) -> Option<usize> {
    // C++ parser errors use byte offsets in the normalized input, not the original file.
    if let Some((_, offset)) = message.rsplit_once(" at byte ") {
        // At EOF the parser reports a byte after our synthesized trailing newline.
        let pos: usize = offset.parse().ok()?;
        return (pos <= source.len()).then_some(pos.min(source.len().saturating_sub(1)));
    }
    if message.contains(": delimiter error: ") {
        // C++ splits >>, ... and other operators; its token indices do not match the C
        // lexer or preprocessing tokens. Delimiter *offsets* are dialect independent.
        let tokens = lex_source(source, &SequentialBackend);
        let i = match analyze_delimiters(&tokens, &SequentialBackend).err()? {
            DyckError::UnmatchedOrMismatchedClose { tok_idx } => tok_idx,
            DyckError::UnclosedOpen { first_open_tok, .. } => first_open_tok,
        };
        return Some(*tokens.offsets.get(i)? as usize);
    }
    // Some semantic errors have no position, just a name. Never guess between multiple
    // occurrences or match a substring inside a different identifier or string literal.
    let (prefix, rest) = message.split_once('`')?;
    if !matches!(
        prefix,
        "undefined identifier "
            | "undefined C++ identifier "
            | "call to undeclared function "
            | "no matching C++ function overload for "
            | "unknown type "
            | "unknown function "
    ) {
        return None;
    }
    let (name, _) = rest.split_once('`')?;
    let tokens = lex_source(source, &SequentialBackend);
    let mut matches =
        (0..tokens.len()).filter(|&i| tokens.slice(source.as_bytes(), i) == name.as_bytes());
    let i = matches.next()?;
    matches.next().is_none().then(|| tokens.offsets[i] as usize)
}
