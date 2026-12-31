//! Fast zero-dependency columnar/arena JSON parser (`JsonArena`) for Clang `-ast-dump=json`.
//!
//! Designed specifically for multi-megabyte, deeply nested C++20 template AST dumps:
//! - **Zero call-stack recursion**: uses an explicit heap `Vec<ContainerFrame>` state machine
//!   with configurable `max_depth` (default `16_384`) so deeply nested template instantiations
//!   never overflow thread stacks.
//! - **Zero-copy string slicing**: unescaped JSON strings reference `(offset, len)` directly inside
//!   the owned input byte buffer; only strings containing `\` escape sequences allocate inside a
//!   single contiguous `unescaped_buf: Vec<u8>` arena.
//! - **Flat columnar storage**: all values live in `nodes: Vec<JsonNode>`, object fields in
//!   `fields: Vec<(StrRef, JsonNodeId)>`, and array items in `elems: Vec<JsonNodeId>`.

use std::fmt;

pub const DEFAULT_MAX_JSON_DEPTH: usize = 16_384;
const ESCAPED_TAG_BIT: u32 = 0x8000_0000;

/// Compact 32-bit index into `JsonArena::nodes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JsonNodeId(pub u32);

/// Compact 8-byte zero-copy/arena string handle (`bit 31` of `offset_tagged` selects `unescaped_buf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrRef {
    pub offset_tagged: u32,
    pub len: u32,
}

impl StrRef {
    #[inline]
    fn raw(offset: usize, len: usize) -> Result<Self, JsonParseError> {
        if offset > (u32::MAX as usize & !ESCAPED_TAG_BIT as usize) || len > u32::MAX as usize {
            return Err(JsonParseError {
                offset,
                message: "JSON input exceeds 2 GiB arena limit".to_string(),
            });
        }
        Ok(Self {
            offset_tagged: offset as u32,
            len: len as u32,
        })
    }

    #[inline]
    fn unescaped(offset: usize, len: usize) -> Result<Self, JsonParseError> {
        if offset > (u32::MAX as usize & !ESCAPED_TAG_BIT as usize) || len > u32::MAX as usize {
            return Err(JsonParseError {
                offset,
                message: "JSON unescaped string arena exceeds 2 GiB limit".to_string(),
            });
        }
        Ok(Self {
            offset_tagged: (offset as u32) | ESCAPED_TAG_BIT,
            len: len as u32,
        })
    }
}

/// Flat columnar JSON node value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JsonNode {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(StrRef),
    Array { start: u32, len: u32 },
    Object { start: u32, len: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonParseError {
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for JsonParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON parse error at byte {}: {}", self.offset, self.message)
    }
}

/// Flat arena-allocated JSON document with zero per-node heap allocations.
#[derive(Clone, Debug)]
pub struct JsonArena {
    raw_buf: Vec<u8>,
    unescaped_buf: Vec<u8>,
    nodes: Vec<JsonNode>,
    fields: Vec<(StrRef, JsonNodeId)>,
    elems: Vec<JsonNodeId>,
    root: JsonNodeId,
}

enum ContainerFrame {
    Array {
        elem_staging_start: usize,
    },
    Object {
        field_staging_start: usize,
        pending_key: Option<StrRef>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParserExpect {
    Value,
    AfterValue,
    ObjectKeyOrEnd,
    AfterObjectKey,
}

impl JsonArena {
    /// Parse a UTF-8 JSON buffer using an explicit stack capped at `DEFAULT_MAX_JSON_DEPTH`.
    pub fn parse(bytes: Vec<u8>) -> Result<Self, JsonParseError> {
        Self::parse_with_max_depth(bytes, DEFAULT_MAX_JSON_DEPTH)
    }

    /// Parse a UTF-8 JSON buffer with a custom maximum container nesting depth.
    pub fn parse_with_max_depth(bytes: Vec<u8>, max_depth: usize) -> Result<Self, JsonParseError> {
        // Validate UTF-8 upfront once so all slice accesses are safe `&str` views without `unsafe`.
        if let Err(e) = std::str::from_utf8(&bytes) {
            return Err(JsonParseError {
                offset: e.valid_up_to(),
                message: format!("invalid UTF-8 in JSON input: {e}"),
            });
        }

        let approx_nodes = (bytes.len() / 24).max(64);
        let mut nodes: Vec<JsonNode> = Vec::with_capacity(approx_nodes);
        let mut fields: Vec<(StrRef, JsonNodeId)> = Vec::with_capacity(approx_nodes);
        let mut elems: Vec<JsonNodeId> = Vec::with_capacity(approx_nodes / 2);
        let mut unescaped_buf: Vec<u8> = Vec::with_capacity(bytes.len() / 64 + 64);

        let mut stack: Vec<ContainerFrame> = Vec::with_capacity(128);
        let mut staged_fields: Vec<(StrRef, JsonNodeId)> = Vec::with_capacity(256);
        let mut staged_elems: Vec<JsonNodeId> = Vec::with_capacity(256);

        let mut pos = 0usize;
        let len = bytes.len();
        // Skip optional UTF-8 BOM
        if len >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
            pos = 3;
        }

        let mut expect = ParserExpect::Value;
        let mut root_id: Option<JsonNodeId> = None;

        while pos < len {
            skip_ws(&bytes, &mut pos);
            if pos >= len {
                break;
            }

            match expect {
                ParserExpect::ObjectKeyOrEnd => {
                    let b = bytes[pos];
                    if b == b'}' {
                        pos += 1;
                        let Some(ContainerFrame::Object {
                            field_staging_start,
                            pending_key: None,
                        }) = stack.pop()
                        else {
                            return Err(err_at(pos - 1, "unexpected `}`"));
                        };
                        let start = fields.len() as u32;
                        let count = (staged_fields.len() - field_staging_start) as u32;
                        fields.extend(staged_fields.drain(field_staging_start..));
                        let obj_id = push_node(&mut nodes, JsonNode::Object { start, len: count });
                        attach_completed_value(
                            obj_id,
                            &mut stack,
                            &mut staged_fields,
                            &mut staged_elems,
                            &mut root_id,
                            pos,
                        )?;
                        expect = ParserExpect::AfterValue;
                        continue;
                    }
                    if b != b'"' {
                        return Err(err_at(pos, "expected string key or `}` in JSON object"));
                    }
                    let key_ref = parse_json_string(&bytes, &mut pos, &mut unescaped_buf)?;
                    let Some(ContainerFrame::Object { pending_key, .. }) = stack.last_mut() else {
                        return Err(err_at(pos, "internal parser state mismatch on object key"));
                    };
                    *pending_key = Some(key_ref);
                    expect = ParserExpect::AfterObjectKey;
                }
                ParserExpect::AfterObjectKey => {
                    if bytes[pos] != b':' {
                        return Err(err_at(pos, "expected `:` after JSON object key"));
                    }
                    pos += 1;
                    expect = ParserExpect::Value;
                }
                ParserExpect::Value => {
                    let b = bytes[pos];
                    match b {
                        b'{' => {
                            if stack.len() >= max_depth {
                                return Err(err_at(
                                    pos,
                                    format!("JSON nesting exceeds max_depth ({max_depth})"),
                                ));
                            }
                            pos += 1;
                            stack.push(ContainerFrame::Object {
                                field_staging_start: staged_fields.len(),
                                pending_key: None,
                            });
                            expect = ParserExpect::ObjectKeyOrEnd;
                        }
                        b'[' => {
                            if stack.len() >= max_depth {
                                return Err(err_at(
                                    pos,
                                    format!("JSON nesting exceeds max_depth ({max_depth})"),
                                ));
                            }
                            pos += 1;
                            skip_ws(&bytes, &mut pos);
                            if pos < len && bytes[pos] == b']' {
                                pos += 1;
                                let arr_id =
                                    push_node(&mut nodes, JsonNode::Array { start: 0, len: 0 });
                                attach_completed_value(
                                    arr_id,
                                    &mut stack,
                                    &mut staged_fields,
                                    &mut staged_elems,
                                    &mut root_id,
                                    pos,
                                )?;
                                expect = ParserExpect::AfterValue;
                            } else {
                                stack.push(ContainerFrame::Array {
                                    elem_staging_start: staged_elems.len(),
                                });
                                expect = ParserExpect::Value;
                            }
                        }
                        b'"' => {
                            let sref = parse_json_string(&bytes, &mut pos, &mut unescaped_buf)?;
                            let id = push_node(&mut nodes, JsonNode::Str(sref));
                            attach_completed_value(
                                id,
                                &mut stack,
                                &mut staged_fields,
                                &mut staged_elems,
                                &mut root_id,
                                pos,
                            )?;
                            expect = ParserExpect::AfterValue;
                        }
                        b't' => {
                            if pos + 4 > len || &bytes[pos..pos + 4] != b"true" {
                                return Err(err_at(pos, "invalid literal (expected `true`)"));
                            }
                            pos += 4;
                            let id = push_node(&mut nodes, JsonNode::Bool(true));
                            attach_completed_value(
                                id,
                                &mut stack,
                                &mut staged_fields,
                                &mut staged_elems,
                                &mut root_id,
                                pos,
                            )?;
                            expect = ParserExpect::AfterValue;
                        }
                        b'f' => {
                            if pos + 5 > len || &bytes[pos..pos + 5] != b"false" {
                                return Err(err_at(pos, "invalid literal (expected `false`)"));
                            }
                            pos += 5;
                            let id = push_node(&mut nodes, JsonNode::Bool(false));
                            attach_completed_value(
                                id,
                                &mut stack,
                                &mut staged_fields,
                                &mut staged_elems,
                                &mut root_id,
                                pos,
                            )?;
                            expect = ParserExpect::AfterValue;
                        }
                        b'n' => {
                            if pos + 4 > len || &bytes[pos..pos + 4] != b"null" {
                                return Err(err_at(pos, "invalid literal (expected `null`)"));
                            }
                            pos += 4;
                            let id = push_node(&mut nodes, JsonNode::Null);
                            attach_completed_value(
                                id,
                                &mut stack,
                                &mut staged_fields,
                                &mut staged_elems,
                                &mut root_id,
                                pos,
                            )?;
                            expect = ParserExpect::AfterValue;
                        }
                        b'-' | b'0'..=b'9' => {
                            let num_node = parse_json_number(&bytes, &mut pos)?;
                            let id = push_node(&mut nodes, num_node);
                            attach_completed_value(
                                id,
                                &mut stack,
                                &mut staged_fields,
                                &mut staged_elems,
                                &mut root_id,
                                pos,
                            )?;
                            expect = ParserExpect::AfterValue;
                        }
                        _ => {
                            return Err(err_at(
                                pos,
                                format!("unexpected byte `{}` while expecting JSON value", b as char),
                            ));
                        }
                    }
                }
                ParserExpect::AfterValue => {
                    let b = bytes[pos];
                    match stack.last() {
                        None => {
                            return Err(err_at(pos, "trailing non-whitespace data after root JSON value"));
                        }
                        Some(ContainerFrame::Array { .. }) => {
                            if b == b',' {
                                pos += 1;
                                expect = ParserExpect::Value;
                            } else if b == b']' {
                                pos += 1;
                                let Some(ContainerFrame::Array { elem_staging_start }) =
                                    stack.pop()
                                else {
                                    unreachable!();
                                };
                                let start = elems.len() as u32;
                                let count = (staged_elems.len() - elem_staging_start) as u32;
                                elems.extend(staged_elems.drain(elem_staging_start..));
                                let arr_id =
                                    push_node(&mut nodes, JsonNode::Array { start, len: count });
                                attach_completed_value(
                                    arr_id,
                                    &mut stack,
                                    &mut staged_fields,
                                    &mut staged_elems,
                                    &mut root_id,
                                    pos,
                                )?;
                                expect = ParserExpect::AfterValue;
                            } else {
                                return Err(err_at(pos, "expected `,` or `]` in JSON array"));
                            }
                        }
                        Some(ContainerFrame::Object { .. }) => {
                            if b == b',' {
                                pos += 1;
                                skip_ws(&bytes, &mut pos);
                                if pos >= len || bytes[pos] != b'"' {
                                    return Err(err_at(
                                        pos,
                                        "expected string key after `,` in JSON object",
                                    ));
                                }
                                expect = ParserExpect::ObjectKeyOrEnd;
                            } else if b == b'}' {
                                pos += 1;
                                let Some(ContainerFrame::Object {
                                    field_staging_start,
                                    pending_key: None,
                                }) = stack.pop()
                                else {
                                    return Err(err_at(pos - 1, "unexpected `}` with pending key"));
                                };
                                let start = fields.len() as u32;
                                let count = (staged_fields.len() - field_staging_start) as u32;
                                fields.extend(staged_fields.drain(field_staging_start..));
                                let obj_id =
                                    push_node(&mut nodes, JsonNode::Object { start, len: count });
                                attach_completed_value(
                                    obj_id,
                                    &mut stack,
                                    &mut staged_fields,
                                    &mut staged_elems,
                                    &mut root_id,
                                    pos,
                                )?;
                                expect = ParserExpect::AfterValue;
                            } else {
                                return Err(err_at(pos, "expected `,` or `}` in JSON object"));
                            }
                        }
                    }
                }
            }
        }

        if !stack.is_empty() {
            return Err(err_at(len, "unclosed JSON object or array at EOF"));
        }
        let Some(root) = root_id else {
            return Err(err_at(0, "empty JSON input"));
        };

        Ok(Self {
            raw_buf: bytes,
            unescaped_buf,
            nodes,
            fields,
            elems,
            root,
        })
    }

    #[inline]
    pub fn root(&self) -> JsonNodeId {
        self.root
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn node(&self, id: JsonNodeId) -> JsonNode {
        self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn str_slice(&self, s: StrRef) -> &str {
        let len = s.len as usize;
        if (s.offset_tagged & ESCAPED_TAG_BIT) != 0 {
            let off = (s.offset_tagged & !ESCAPED_TAG_BIT) as usize;
            std::str::from_utf8(&self.unescaped_buf[off..off + len])
                .expect("unescaped arena holds valid UTF-8")
        } else {
            let off = s.offset_tagged as usize;
            std::str::from_utf8(&self.raw_buf[off..off + len])
                .expect("raw arena validated as UTF-8")
        }
    }

    #[inline]
    pub fn as_str(&self, id: JsonNodeId) -> Option<&str> {
        match self.node(id) {
            JsonNode::Str(s) => Some(self.str_slice(s)),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self, id: JsonNodeId) -> Option<bool> {
        match self.node(id) {
            JsonNode::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self, id: JsonNodeId) -> Option<i64> {
        match self.node(id) {
            JsonNode::Int(v) => Some(v),
            JsonNode::Uint(u) => i64::try_from(u).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self, id: JsonNodeId) -> Option<u64> {
        match self.node(id) {
            JsonNode::Uint(u) => Some(u),
            JsonNode::Int(i) => u64::try_from(i).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn obj_fields(&self, id: JsonNodeId) -> &[(StrRef, JsonNodeId)] {
        match self.node(id) {
            JsonNode::Object { start, len } => {
                let s = start as usize;
                &self.fields[s..s + len as usize]
            }
            _ => &[],
        }
    }

    #[inline]
    pub fn obj_is_empty(&self, id: JsonNodeId) -> bool {
        matches!(self.node(id), JsonNode::Object { len: 0, .. } | JsonNode::Null)
    }

    #[inline]
    pub fn obj_get(&self, id: JsonNodeId, key: &str) -> Option<JsonNodeId> {
        for &(k, val) in self.obj_fields(id) {
            if self.str_slice(k) == key {
                return Some(val);
            }
        }
        None
    }

    #[inline]
    pub fn obj_str(&self, id: JsonNodeId, key: &str) -> Option<&str> {
        self.obj_get(id, key).and_then(|v| self.as_str(v))
    }

    #[inline]
    pub fn obj_bool(&self, id: JsonNodeId, key: &str) -> Option<bool> {
        self.obj_get(id, key).and_then(|v| self.as_bool(v))
    }

    #[inline]
    pub fn obj_i64(&self, id: JsonNodeId, key: &str) -> Option<i64> {
        self.obj_get(id, key).and_then(|v| self.as_i64(v))
    }

    #[inline]
    pub fn obj_u64(&self, id: JsonNodeId, key: &str) -> Option<u64> {
        self.obj_get(id, key).and_then(|v| self.as_u64(v))
    }

    #[inline]
    pub fn array_slice(&self, id: JsonNodeId) -> &[JsonNodeId] {
        match self.node(id) {
            JsonNode::Array { start, len } => {
                let s = start as usize;
                &self.elems[s..s + len as usize]
            }
            _ => &[],
        }
    }

    /// Convenience helper for Clang AST nodes: returns `"inner": [...]` children slice.
    #[inline]
    pub fn inner(&self, id: JsonNodeId) -> &[JsonNodeId] {
        self.obj_get(id, "inner")
            .map(|arr| self.array_slice(arr))
            .unwrap_or(&[])
    }

    /// Returns Clang `"kind"` string on an AST node.
    #[inline]
    pub fn kind(&self, id: JsonNodeId) -> &str {
        self.obj_str(id, "kind").unwrap_or("")
    }

    /// Returns Clang `"type.desugaredQualType"` if available, falling back to `"type.qualType"`.
    #[inline]
    pub fn canonical_qual_type(&self, id: JsonNodeId) -> Option<&str> {
        let ty_obj = self.obj_get(id, "type")?;
        self.obj_str(ty_obj, "desugaredQualType")
            .or_else(|| self.obj_str(ty_obj, "qualType"))
    }

    /// Returns raw Clang `"type.qualType"`.
    #[inline]
    pub fn raw_qual_type(&self, id: JsonNodeId) -> Option<&str> {
        let ty_obj = self.obj_get(id, "type")?;
        self.obj_str(ty_obj, "qualType")
    }
}

#[inline]
fn err_at(offset: usize, msg: impl Into<String>) -> JsonParseError {
    JsonParseError {
        offset,
        message: msg.into(),
    }
}

#[inline]
fn push_node(nodes: &mut Vec<JsonNode>, n: JsonNode) -> JsonNodeId {
    let id = JsonNodeId(nodes.len() as u32);
    nodes.push(n);
    id
}

#[inline]
fn skip_ws(bytes: &[u8], pos: &mut usize) {
    let len = bytes.len();
    while *pos < len {
        match bytes[*pos] {
            b' ' | b'\n' | b'\r' | b'\t' => *pos += 1,
            _ => break,
        }
    }
}

#[inline]
fn attach_completed_value(
    val_id: JsonNodeId,
    stack: &mut [ContainerFrame],
    staged_fields: &mut Vec<(StrRef, JsonNodeId)>,
    staged_elems: &mut Vec<JsonNodeId>,
    root_id: &mut Option<JsonNodeId>,
    pos: usize,
) -> Result<(), JsonParseError> {
    match stack.last_mut() {
        None => {
            if root_id.is_some() {
                return Err(err_at(pos, "multiple root JSON values"));
            }
            *root_id = Some(val_id);
        }
        Some(ContainerFrame::Array { .. }) => {
            staged_elems.push(val_id);
        }
        Some(ContainerFrame::Object { pending_key, .. }) => {
            let Some(key) = pending_key.take() else {
                return Err(err_at(pos, "missing object key before value"));
            };
            staged_fields.push((key, val_id));
        }
    }
    Ok(())
}

fn parse_json_string(
    bytes: &[u8],
    pos: &mut usize,
    unescaped_buf: &mut Vec<u8>,
) -> Result<StrRef, JsonParseError> {
    debug_assert_eq!(bytes[*pos], b'"');
    *pos += 1;
    let start = *pos;
    let len = bytes.len();

    // Fast path: scan for closing `"` with zero escapes!
    while *pos < len {
        let b = bytes[*pos];
        if b == b'"' {
            let slen = *pos - start;
            *pos += 1;
            return StrRef::raw(start, slen);
        }
        if b == b'\\' {
            return parse_json_string_escaped(bytes, start, pos, unescaped_buf);
        }
        if b < 0x20 {
            return Err(err_at(*pos, "unescaped control character in JSON string"));
        }
        *pos += 1;
    }
    Err(err_at(start - 1, "unterminated JSON string"))
}

fn parse_json_string_escaped(
    bytes: &[u8],
    raw_prefix_start: usize,
    pos: &mut usize,
    unescaped_buf: &mut Vec<u8>,
) -> Result<StrRef, JsonParseError> {
    let arena_start = unescaped_buf.len();
    unescaped_buf.extend_from_slice(&bytes[raw_prefix_start..*pos]);
    let len = bytes.len();

    while *pos < len {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            let slen = unescaped_buf.len() - arena_start;
            return StrRef::unescaped(arena_start, slen);
        }
        if b == b'\\' {
            *pos += 1;
            if *pos >= len {
                return Err(err_at(*pos, "dangling `\\` at end of JSON string"));
            }
            let esc = bytes[*pos];
            *pos += 1;
            match esc {
                b'"' => unescaped_buf.push(b'"'),
                b'\\' => unescaped_buf.push(b'\\'),
                b'/' => unescaped_buf.push(b'/'),
                b'b' => unescaped_buf.push(0x08),
                b'f' => unescaped_buf.push(0x0C),
                b'n' => unescaped_buf.push(b'\n'),
                b'r' => unescaped_buf.push(b'\r'),
                b't' => unescaped_buf.push(b'\t'),
                b'u' => {
                    let hi = parse_hex4(bytes, pos)?;
                    let codepoint = if (0xD800..=0xDBFF).contains(&hi) {
                        if *pos + 2 <= len && bytes[*pos] == b'\\' && bytes[*pos + 1] == b'u' {
                            *pos += 2;
                            let lo = parse_hex4(bytes, pos)?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(err_at(*pos, "invalid UTF-16 low surrogate in `\\u`"));
                            }
                            0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00))
                        } else {
                            return Err(err_at(*pos, "missing UTF-16 low surrogate after high surrogate"));
                        }
                    } else if (0xDC00..=0xDFFF).contains(&hi) {
                        return Err(err_at(*pos, "unpaired UTF-16 low surrogate in `\\u`"));
                    } else {
                        hi as u32
                    };
                    let Some(ch) = char::from_u32(codepoint) else {
                        return Err(err_at(*pos, "invalid Unicode scalar value"));
                    };
                    let mut utf8_tmp = [0u8; 4];
                    let encoded = ch.encode_utf8(&mut utf8_tmp);
                    unescaped_buf.extend_from_slice(encoded.as_bytes());
                }
                other => {
                    return Err(err_at(
                        *pos - 1,
                        format!("unknown JSON escape `\\{}`", other as char),
                    ));
                }
            }
            continue;
        }
        if b < 0x20 {
            return Err(err_at(*pos, "unescaped control character in JSON string"));
        }
        unescaped_buf.push(b);
        *pos += 1;
    }

    Err(err_at(raw_prefix_start - 1, "unterminated escaped JSON string"))
}

fn parse_hex4(bytes: &[u8], pos: &mut usize) -> Result<u16, JsonParseError> {
    if *pos + 4 > bytes.len() {
        return Err(err_at(*pos, "truncated `\\uXXXX` escape"));
    }
    let mut val = 0u16;
    for i in 0..4 {
        let d = match bytes[*pos + i] {
            b'0'..=b'9' => bytes[*pos + i] - b'0',
            b'a'..=b'f' => bytes[*pos + i] - b'a' + 10,
            b'A'..=b'F' => bytes[*pos + i] - b'A' + 10,
            _ => return Err(err_at(*pos + i, "non-hex digit in `\\uXXXX` escape")),
        };
        val = (val << 4) | (d as u16);
    }
    *pos += 4;
    Ok(val)
}

fn parse_json_number(bytes: &[u8], pos: &mut usize) -> Result<JsonNode, JsonParseError> {
    let start = *pos;
    let len = bytes.len();
    let mut is_neg = false;
    if bytes[*pos] == b'-' {
        is_neg = true;
        *pos += 1;
        if *pos >= len || !bytes[*pos].is_ascii_digit() {
            return Err(err_at(start, "malformed negative JSON number"));
        }
    }

    if bytes[*pos] == b'0' {
        *pos += 1;
    } else {
        while *pos < len && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }

    let mut is_float = false;
    if *pos < len && bytes[*pos] == b'.' {
        is_float = true;
        *pos += 1;
        if *pos >= len || !bytes[*pos].is_ascii_digit() {
            return Err(err_at(start, "malformed fractional JSON number"));
        }
        while *pos < len && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }
    if *pos < len && (bytes[*pos] == b'e' || bytes[*pos] == b'E') {
        is_float = true;
        *pos += 1;
        if *pos < len && (bytes[*pos] == b'+' || bytes[*pos] == b'-') {
            *pos += 1;
        }
        if *pos >= len || !bytes[*pos].is_ascii_digit() {
            return Err(err_at(start, "malformed exponent in JSON number"));
        }
        while *pos < len && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }

    let slice = std::str::from_utf8(&bytes[start..*pos]).expect("ASCII number slice");
    if is_float {
        let fv = slice
            .parse::<f64>()
            .map_err(|e| err_at(start, format!("invalid float `{slice}`: {e}")))?;
        Ok(JsonNode::Float(fv))
    } else if is_neg {
        if let Ok(iv) = slice.parse::<i64>() {
            Ok(JsonNode::Int(iv))
        } else {
            let fv = slice
                .parse::<f64>()
                .map_err(|e| err_at(start, format!("invalid number `{slice}`: {e}")))?;
            Ok(JsonNode::Float(fv))
        }
    } else if let Ok(iv) = slice.parse::<i64>() {
        Ok(JsonNode::Int(iv))
    } else if let Ok(uv) = slice.parse::<u64>() {
        Ok(JsonNode::Uint(uv))
    } else {
        let fv = slice
            .parse::<f64>()
            .map_err(|e| err_at(start, format!("invalid number `{slice}`: {e}")))?;
        Ok(JsonNode::Float(fv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_parses_deeply_nested_ast_without_stack_recursion() {
        // 2,500 levels of nested JSON objects/arrays — would blow a recursive parser's stack,
        // but succeeds effortlessly on JsonArena's explicit heap stack!
        let depth = 2_500usize;
        let mut buf = String::with_capacity(depth * 18 + 64);
        for _ in 0..depth {
            buf.push_str("{\"inner\":[");
        }
        buf.push_str("{\"kind\":\"IntegerLiteral\",\"value\":\"42\",\"escaped\":\"a\\nb\\u0041\"}");
        for _ in 0..depth {
            buf.push_str("]}");
        }

        let arena = JsonArena::parse(buf.into_bytes()).expect("parse 2500-deep JSON");
        let mut cur = arena.root();
        for _ in 0..depth {
            let inner = arena.inner(cur);
            assert_eq!(inner.len(), 1);
            cur = inner[0];
        }
        assert_eq!(arena.kind(cur), "IntegerLiteral");
        assert_eq!(arena.obj_str(cur, "value"), Some("42"));
        assert_eq!(arena.obj_str(cur, "escaped"), Some("a\nbA"));
    }
}
