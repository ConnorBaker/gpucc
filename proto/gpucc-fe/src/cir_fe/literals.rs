//! Literal conversions only: the extent and kind come from token compaction.
use super::*;
use crate::expr_ansv::{
    f128_bits_from_literal, parse_hex_float, parse_int_literal, strip_float_digit_separators,
    x87_const_from_literal,
};

fn unit_width(w: &str) -> usize {
    if w.starts_with(['L', 'U']) {
        4
    } else if w.starts_with('u') && !w.starts_with("u8") {
        2
    } else {
        1
    }
}

fn decode(w: &str, width: usize, out: &mut Vec<u8>) -> Result<()> {
    let start = w.find(['\'', '"']).ok_or("missing quote")?;
    let quote = w.as_bytes()[start];
    if w.len() <= start + 1 || w.as_bytes().last() != Some(&quote) {
        return Err("unterminated literal".into());
    }
    let mut chars = w[start + 1..w.len() - 1].chars().peekable();
    while let Some(ch) = chars.next() {
        let mut unit = false;
        let n = if ch != '\\' {
            ch as u32
        } else {
            let esc = chars.next().ok_or("invalid escape")?;
            match esc {
                'a' => 7,
                'b' => 8,
                't' => 9,
                'n' => 10,
                'v' => 11,
                'f' => 12,
                'r' => 13,
                'e' => 27,
                '0'..='7' | 'x' | 'u' | 'U' => {
                    unit = !matches!(esc, 'u' | 'U');
                    let (radix, limit, mut n) = match esc {
                        'x' => (16, usize::MAX, 0),
                        'u' => (16, 4, 0),
                        'U' => (16, 8, 0),
                        _ => (8, 2, esc as u32 - '0' as u32),
                    };
                    let mut count = 0;
                    while count < limit
                        && let Some(d) = chars.peek().and_then(|c| c.to_digit(radix))
                    {
                        chars.next();
                        count += 1;
                        n = n.wrapping_mul(radix).wrapping_add(d);
                    }
                    if !unit && count != limit || esc == 'x' && count == 0 {
                        return Err("invalid escape".into());
                    }
                    n
                }
                _ => esc as u32,
            }
        };
        if unit || width == 4 {
            out.extend_from_slice(&n.to_le_bytes()[..width]);
        } else {
            let c = char::from_u32(n).ok_or("invalid code point")?;
            if width == 2 {
                for &mut u in c.encode_utf16(&mut [0; 2]) {
                    out.extend_from_slice(&u.to_le_bytes());
                }
            } else {
                out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
            }
        }
    }
    Ok(())
}

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn literal(&mut self, i: &mut usize, end: usize) -> Result<ExprId> {
        let at = *i;
        let tok = self.v.tokens[at];
        let word = self.word(at);
        *i += 1;
        if tok.kind == k::NUMBER {
            return self.number(at).map_err(|e| self.err(at, e));
        }
        let width = unit_width(word);
        let mut bytes = vec![];
        if tok.kind == k::CHARACTER {
            decode(word, width, &mut bytes).map_err(|e| self.err(at, e))?;
            if bytes.is_empty() {
                return Err(self.err(at, "empty character literal"));
            }
            let n = if bytes.len() == 1 && !self.opts.char_is_unsigned {
                i32::from(bytes[0] as i8)
            } else if width == 1 {
                bytes.into_iter().fold(0i32, |a, b| (a << 8) | i32::from(b))
            } else {
                let mut unit = [0; 4];
                unit[..width].copy_from_slice(&bytes[..width]);
                i32::from_le_bytes(unit)
            };
            return Ok(self.int(n.into(), at));
        }
        *i = at;
        self.string_literal(i, end, false)
    }
    pub(super) fn string_literal(
        &mut self,
        i: &mut usize,
        end: usize,
        init_array: bool,
    ) -> Result<ExprId> {
        let at = *i;
        let word = self.word(at);
        let span = self.span(at);
        let mut width = unit_width(word);
        let mut bytes = vec![];
        while *i < end && self.v.tokens[*i].kind == k::STRING {
            width = width.max(unit_width(self.word(*i)));
            *i += 1;
        }
        for j in at..*i {
            decode(self.word(j), width, &mut bytes).map_err(|e| self.err(j, e))?;
        }
        bytes.resize(bytes.len() + width, 0);
        let count = (bytes.len() / width) as u64;
        let unsigned = word.starts_with('U') || self.opts.target == TargetArch::AArch64;
        let id = self.a.push_bytes(bytes);
        if width == 1 {
            let expr = self.raw(E::StringLit(id), at);
            return self.synth(expr);
        }
        // StringLit synthesizes char[N]. A wide object instead has its own
        // element type and alignment, and is addressed like any static array.
        let elem = if width == 2 {
            Types::U16
        } else if unsigned {
            Types::U32
        } else {
            Types::I32
        };
        let ty = self.t.intern_array(elem, Some(count));
        let init = self.value(E::StringLit(id), ty, at);
        if init_array {
            return Ok(init);
        }
        let name = self.a.intern_str(&format!(".Lwide.{}", id.0));
        let d = self.a.push_decl(CirDecl::GlobalVar {
            name,
            ty,
            addr_space: AddrSpace::Default,
            init: Some(init),
            is_const: true,
            is_tls: false,
            linkage: Linkage::Internal,
            align_override: None,
            span,
        });
        Ok(self.raw(E::GlobalRef(d), at))
    }
    fn number(&mut self, at: usize) -> Result<ExprId> {
        let span = self.span(at);
        let raw = self.word(at);
        let hex = raw.starts_with("0x") || raw.starts_with("0X");
        let float = raw.contains('.')
            || if hex {
                raw.contains(['p', 'P'])
            } else {
                raw.contains(['e', 'E'])
            };
        let im = ['i', 'j', 'I', 'J'];
        let (body, suffix, imag) = if let Some(s) = raw.strip_suffix(im) {
            let core = if hex && !float {
                s.trim_end_matches(['l', 'L'])
            } else {
                s.trim_end_matches(['f', 'F', 'l', 'L'])
            };
            (core, &s[core.len()..], true)
        } else if let Some(s) = raw.strip_suffix(['f', 'F', 'l', 'L'])
            && let Some(core) = s.strip_suffix(im)
        {
            (core, &raw[s.len()..], true)
        } else if !float {
            let n = parse_int_literal(raw)?;
            let ty = self
                .t
                .intern_int(if n.is_long { 64 } else { 32 }, !n.is_unsigned);
            return Ok(self.a.uint_lit(n.bits.into(), ty, span));
        } else {
            let s = raw.trim_end_matches(['f', 'F', 'l', 'L', 'Q', 'q']);
            (s, &raw[s.len()..], false)
        };
        let elem = match suffix {
            "f" | "F" => Types::F32,
            "l" | "L" => match self.t.layout_config().long_double.0 {
                80 => Types::F80_X87,
                128 => Types::F128,
                _ => Types::F64,
            },
            "q" | "Q" => Types::F128,
            "" => Types::F64,
            _ => return Err("invalid floating suffix".into()),
        };
        let s = if float {
            strip_float_digit_separators(body)?
        } else {
            std::borrow::Cow::Owned(parse_int_literal(body)?.bits.to_string())
        };
        let bits = match elem {
            Types::F128 => f128_bits_from_literal(&s)?,
            Types::F80_X87 => x87_const_from_literal(&s)?.bits(),
            Types::F32 => u128::from(if hex && float {
                (parse_hex_float(&s)? as f32).to_bits()
            } else {
                s.parse::<f32>().map_err(|e| e.to_string())?.to_bits()
            }),
            _ => u128::from(
                if hex && float {
                    parse_hex_float(&s)?
                } else {
                    s.parse::<f64>().map_err(|e| e.to_string())?
                }
                .to_bits(),
            ),
        };
        let pos = self.value(E::FloatLit(bits), elem, at);
        if !imag {
            return Ok(pos);
        }
        let real = self.value(E::FloatLit(0), elem, at);
        Ok(self.raw(E::ComplexMake { real, imag: pos }, at))
    }
}
