//! The JSON reader and writer of the converter: Python's `json` as today's sender runs it.
//!
//! `flight.parse_lines` reads a line with `json.loads(line)` on its bytes, and `flight._json` writes the
//! JSON text columns with `json.dumps`. This module does both the way CPython 3.12.3 does (measured on
//! this repository's `.venv`, an Apple silicon Mac, Nov 28, 2026), where `serde_json` differs (contract
//! section 2.3, rule 11; R3 and R4):
//!
//! - **The bytes to text** (`json.detect_encoding`): a UTF-32 or UTF-16 byte order mark, a UTF-8 one,
//!   else the zero bytes of the first four, else UTF-8; decoded with `surrogatepass`, so a surrogate
//!   written in UTF-8 (`ED A0 80`) or alone in UTF-16 or UTF-32 is a code point of the text.
//! - **Literals**: `NaN`, `Infinity` and `-Infinity` besides JSON's own.
//! - **Numbers**: a token with a fraction or an exponent is a float, the nearest double (`1e400` is an
//!   infinity); any other is an integer of any size, kept exactly, but one of more than 4,300 digits is
//!   refused (`ValueError`, the interpreter's `sys.get_int_max_str_digits()` default, which 3.10.0 to 3.10.6
//!   do not have: there such an integer is read).
//! - **Strings**: the escapes of JSON; a high surrogate escape followed by a low one is one code point,
//!   a lone surrogate escape a code point of its own; a control character below U+0020 is refused
//!   (`strict=True`).
//! - **Objects** keep the line's key order, and a key given twice takes its last value at its first
//!   place, as a `dict` does.
//! - **Nesting**: at most `MAX_DEPTH` objects and arrays deep; a deeper line is refused, so it is skipped
//!   and counted (a decision for the owner: Python's own limit depends on its version, below).
//!
//! Text is held as Python holds a `str`, as code points, written in UTF-8's scheme with a surrogate
//! written as its three bytes (`ED A0 80`), never paired with its neighbour. Byte order of that form is
//! code point order, which is how Python sorts keys. A text with a surrogate is not UTF-8, and Arrow
//! cannot hold it (rule 3).

use std::borrow::Cow;
use std::fmt::Write as _;

/// How deep objects and arrays may nest in a line, the record's own object counting as one: an array
/// nested `d` deep in the record is read for `d` up to 899. A deeper line is refused, and skipped and
/// counted as a line that is not JSON.
///
/// Python has no such rule, and what it does depends on its version. Measured on Nov 28, 2026 on this Mac,
/// with `{"run_id":"r","step":0,"x":[[...]]}`, `d` the depth of the array, on the interpreters installed
/// here (3.10 and 3.11, the declared floor's, are not):
/// - `json.loads` raises `RecursionError` from `d` = 994 on 3.9.6, 9,997 on 3.12.3 and 9,998 on 3.13.9.
///   `parse_lines` does not catch it, so the sender's stream fails at that line and starts again at it,
///   and no line after it is sent.
/// - With `NaN` innermost, the sender's path (`rows_to_send` with pyarrow) leaves the line out from
///   `d` = 994 on 3.12.3 and 3.13.9: `sink._finite` recurses, `RecursionError` is an `Exception`, the
///   strict retry raises again. On 3.9.6 `flight._row` (run without pyarrow, which that interpreter
///   lacks, so the strict retry was not run) raises it from `d` = 497, where `sink._finite`'s
///   comprehension costs a frame of its own each level (before 3.12, PEP 709), and from `d` = 992 with
///   no `NaN` (`json.dumps`): the line is left out there.
///
/// So no one depth agrees with every Python's own parser. Until Dec 8, 2026 the limit here was 900, under each
/// of those limits but 3.9.6's for a `NaN` (497). Since then it is 100, the SDK's `jsontext.DEPTH_LIMIT`: the
/// SDK's JSON reader refuses a text nested deeper than that before it parses it, whatever the interpreter, so
/// the folder route and the SDK read the same lines. The record's own object is one level here
/// (`tests/folder/convert.rs`): 100 levels in all are read and 101 are skipped, as `jsontext.loads` reads 100
/// nested arrays and refuses 101 (run on Dec 8, 2026, Python 3.12, an Apple M1 Pro).
pub const MAX_DEPTH: usize = 100;

/// The most digits an integer may have (CPython's `int` limit, `sys.get_int_max_str_digits()`, 4,300 by
/// default since 3.10.7 and 3.11): 4,300 digits are read, 4,301 refuse the line. The sign is not counted.
pub const MAX_INT_DIGITS: usize = 4300;

/// A text as Python's `str` holds it (see the module's note): the bytes, and whether they are UTF-8,
/// that is, hold no surrogate.
#[derive(Clone, Debug)]
pub struct Text<'a> {
    bytes: Cow<'a, [u8]>,
    utf8: bool,
}

impl<'a> Text<'a> {
    /// The text's bytes in UTF-8's scheme (a surrogate as its three bytes).
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The text as UTF-8, or `None` when it holds a surrogate, which neither UTF-8 nor Arrow can hold.
    pub fn as_str(&self) -> Option<&str> {
        if self.utf8 {
            // Checked when the text was read: no surrogate, and the scheme is UTF-8's.
            std::str::from_utf8(&self.bytes).ok()
        } else {
            None
        }
    }

    /// Whether the text is `text`.
    pub fn is(&self, text: &str) -> bool {
        *self.bytes == *text.as_bytes()
    }
}

impl PartialEq for Text<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

/// A JSON value as Python's `json` gives it.
#[derive(Clone, Debug)]
pub enum Value<'a> {
    Null,
    Bool(bool),
    /// An integer that an `i64` holds.
    Int(i64),
    /// An integer that no `i64` holds, as its digits (with a `-` before them when negative).
    BigInt(Cow<'a, str>),
    Float(f64),
    Str(Text<'a>),
    Array(Vec<Value<'a>>),
    /// The entries in the line's order, each key once.
    Object(Vec<(Text<'a>, Value<'a>)>),
}

impl<'a> Value<'a> {
    /// The value of `key` when this is an object that holds it (`dict.get`).
    pub fn get(&self, key: &str) -> Option<&Value<'a>> {
        match self {
            Value::Object(entries) => entries.iter().find(|(name, _)| name.is(key)).map(|(_, value)| value),
            _ => None,
        }
    }

    /// Whether this is text equal to `text`.
    pub fn is_str(&self, text: &str) -> bool {
        matches!(self, Value::Str(value) if value.is(text))
    }
}

/// Whether a line is blank to `flight.parse_lines`: `bytes.strip()` leaves nothing, so it holds only
/// ASCII whitespace (space, tab, line feed, carriage return, vertical tab, form feed), or nothing.
pub fn blank(line: &[u8]) -> bool {
    line.iter()
        .all(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
}

/// A line's bytes as text, as `json.loads` decodes bytes: the text in UTF-8's scheme, and whether it holds
/// a surrogate. `None` where Python's decoder raises (`UnicodeDecodeError`).
pub fn decode(line: &[u8]) -> Option<(Cow<'_, [u8]>, bool)> {
    const UTF32_BE: &[u8] = &[0x00, 0x00, 0xFE, 0xFF];
    const UTF32_LE: &[u8] = &[0xFF, 0xFE, 0x00, 0x00];
    if line.starts_with(UTF32_BE) {
        return utf32(&line[4..], true);
    }
    if line.starts_with(UTF32_LE) {
        return utf32(&line[4..], false);
    }
    if line.starts_with(&[0xFE, 0xFF]) {
        return utf16(&line[2..], true);
    }
    if line.starts_with(&[0xFF, 0xFE]) {
        return utf16(&line[2..], false);
    }
    if let Some(rest) = line.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return utf8(rest);
    }
    if line.len() >= 4 {
        if line[0] == 0 {
            return if line[1] != 0 {
                utf16(line, true)
            } else {
                utf32(line, true)
            };
        }
        if line[1] == 0 {
            return if line[2] != 0 || line[3] != 0 {
                utf16(line, false)
            } else {
                utf32(line, false)
            };
        }
    } else if line.len() == 2 {
        if line[0] == 0 {
            return utf16(line, true);
        }
        if line[1] == 0 {
            return utf16(line, false);
        }
    }
    utf8(line)
}

/// UTF-8 with `surrogatepass`: valid UTF-8, or valid but for three-byte surrogates (`ED A0..BF 80..BF`).
fn utf8(bytes: &[u8]) -> Option<(Cow<'_, [u8]>, bool)> {
    let mut rest = bytes;
    let mut surrogates = false;
    loop {
        match std::str::from_utf8(rest) {
            Ok(_) => return Some((Cow::Borrowed(bytes), surrogates)),
            Err(error) => {
                let tail = &rest[error.valid_up_to()..];
                let surrogate = tail.len() >= 3
                    && tail[0] == 0xED
                    && (0xA0..=0xBF).contains(&tail[1])
                    && (0x80..=0xBF).contains(&tail[2]);
                if !surrogate {
                    return None;
                }
                surrogates = true;
                rest = &tail[3..];
            }
        }
    }
}

/// Appends a code point in UTF-8's scheme, a surrogate as its three bytes.
fn push_code_point(out: &mut Vec<u8>, code: u32) {
    match code {
        0..=0x7F => out.push(code as u8),
        0x80..=0x7FF => out.extend_from_slice(&[0xC0 | (code >> 6) as u8, 0x80 | (code & 0x3F) as u8]),
        0x800..=0xFFFF => out.extend_from_slice(&[
            0xE0 | (code >> 12) as u8,
            0x80 | ((code >> 6) & 0x3F) as u8,
            0x80 | (code & 0x3F) as u8,
        ]),
        _ => out.extend_from_slice(&[
            0xF0 | (code >> 18) as u8,
            0x80 | ((code >> 12) & 0x3F) as u8,
            0x80 | ((code >> 6) & 0x3F) as u8,
            0x80 | (code & 0x3F) as u8,
        ]),
    }
}

fn is_surrogate(code: u32) -> bool {
    (0xD800..=0xDFFF).contains(&code)
}

/// UTF-16 with `surrogatepass`: an odd length is refused; a high surrogate followed by a low one is one
/// code point; any other surrogate is a code point of its own (measured: the bytes `41 00 3D D8` in
/// UTF-16-LE decode to U+0041 U+D83D).
fn utf16(bytes: &[u8], big: bool) -> Option<(Cow<'_, [u8]>, bool)> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let pair = *pair;
            u32::from(if big {
                u16::from_be_bytes(pair)
            } else {
                u16::from_le_bytes(pair)
            })
        })
        .collect();
    let mut out = Vec::with_capacity(bytes.len());
    let mut surrogates = false;
    let mut i = 0;
    while i < units.len() {
        let unit = units[i];
        if (0xD800..=0xDBFF).contains(&unit) && i + 1 < units.len() && (0xDC00..=0xDFFF).contains(&units[i + 1]) {
            push_code_point(&mut out, 0x10000 + ((unit - 0xD800) << 10) + (units[i + 1] - 0xDC00));
            i += 2;
            continue;
        }
        surrogates |= is_surrogate(unit);
        push_code_point(&mut out, unit);
        i += 1;
    }
    Some((Cow::Owned(out), surrogates))
}

/// UTF-32 with `surrogatepass`: a length not a multiple of 4, or a code point past U+10FFFF, is refused; a
/// surrogate is a code point of its own, never paired (measured).
fn utf32(bytes: &[u8], big: bool) -> Option<(Cow<'_, [u8]>, bool)> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut surrogates = false;
    for quad in bytes.as_chunks::<4>().0 {
        let quad = *quad;
        let code = if big {
            u32::from_be_bytes(quad)
        } else {
            u32::from_le_bytes(quad)
        };
        if code > 0x10FFFF {
            return None;
        }
        surrogates |= is_surrogate(code);
        push_code_point(&mut out, code);
    }
    Some((Cow::Owned(out), surrogates))
}

/// The value of a whole text, or `None` where `json.loads` raises a `ValueError`, and also where it nests
/// deeper than `MAX_DEPTH`. `surrogates` says whether the text may hold a surrogate (`decode`'s).
pub fn parse(text: &[u8], surrogates: bool) -> Option<Value<'_>> {
    let mut parser = Parser {
        text,
        at: 0,
        surrogates,
        depth: 0,
    };
    parser.whitespace();
    let value = parser.value()?;
    parser.whitespace();
    (parser.at == text.len()).then_some(value)
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    surrogates: bool,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn whitespace(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.text.get(self.at) {
            self.at += 1;
        }
    }

    fn word(&mut self, word: &[u8]) -> bool {
        if self.text[self.at..].starts_with(word) {
            self.at += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Option<Value<'a>> {
        match *self.text.get(self.at)? {
            b'"' => {
                self.at += 1;
                self.string().map(Value::Str)
            }
            b'{' => {
                self.at += 1;
                self.nest()?;
                let value = self.object();
                self.depth -= 1;
                value
            }
            b'[' => {
                self.at += 1;
                self.nest()?;
                let value = self.array();
                self.depth -= 1;
                value
            }
            b'n' => self.word(b"null").then_some(Value::Null),
            b't' => self.word(b"true").then_some(Value::Bool(true)),
            b'f' => self.word(b"false").then_some(Value::Bool(false)),
            b'N' => self.word(b"NaN").then_some(Value::Float(f64::NAN)),
            b'I' => self.word(b"Infinity").then_some(Value::Float(f64::INFINITY)),
            b'-' if self.text[self.at + 1..].starts_with(b"Infinity") => {
                self.at += 9;
                Some(Value::Float(f64::NEG_INFINITY))
            }
            _ => self.number(),
        }
    }

    fn nest(&mut self) -> Option<()> {
        self.depth += 1;
        (self.depth <= MAX_DEPTH).then_some(())
    }

    /// The C scanner's `_match_number_unicode`: an optional `-`, `0` or a digit from 1 and digits, then a
    /// `.` with digits, then an `e` or `E` with an optional sign and digits. A `.` or an `e` not followed by
    /// digits is left for the caller, which then refuses the line.
    fn number(&mut self) -> Option<Value<'a>> {
        let text = self.text;
        let start = self.at;
        let mut at = start;
        let digit = |at: usize| text.get(at).is_some_and(u8::is_ascii_digit);
        if text.get(at) == Some(&b'-') {
            at += 1;
        }
        match text.get(at) {
            Some(b'0') => at += 1,
            Some(b'1'..=b'9') => {
                while digit(at) {
                    at += 1;
                }
            }
            _ => return None,
        }
        let mut float = false;
        if text.get(at) == Some(&b'.') && digit(at + 1) {
            float = true;
            at += 2;
            while digit(at) {
                at += 1;
            }
        }
        if let Some(b'e' | b'E') = text.get(at) {
            let mut end = at + 1;
            if let Some(b'-' | b'+') = text.get(end) {
                end += 1;
            }
            if digit(end) {
                while digit(end) {
                    end += 1;
                }
                float = true;
                at = end;
            }
        }
        self.at = at;
        // ASCII digits, signs, '.' and 'e' only.
        let token = std::str::from_utf8(&text[start..at]).ok()?;
        if float {
            return token.parse::<f64>().ok().map(Value::Float);
        }
        let digits = token.strip_prefix('-').unwrap_or(token);
        if digits.len() > MAX_INT_DIGITS {
            return None;
        }
        match token.parse::<i64>() {
            Ok(value) => Some(Value::Int(value)),
            Err(_) => Some(Value::BigInt(Cow::Borrowed(token))),
        }
    }

    fn hex4(&self, at: usize) -> Option<u32> {
        let digits = self.text.get(at..at + 4)?;
        let mut code = 0;
        for digit in digits {
            code = code * 16 + char::from(*digit).to_digit(16)?;
        }
        Some(code)
    }

    /// After the opening quote: the text up to the closing one.
    fn string(&mut self) -> Option<Text<'a>> {
        let text = self.text;
        let start = self.at;
        let mut at = start;
        // The plain run: no escape, no control character.
        loop {
            match *text.get(at)? {
                b'"' => {
                    self.at = at + 1;
                    let bytes = &text[start..at];
                    let utf8 = !self.surrogates || std::str::from_utf8(bytes).is_ok();
                    return Some(Text {
                        bytes: Cow::Borrowed(bytes),
                        utf8,
                    });
                }
                b'\\' => break,
                byte if byte < 0x20 => return None,
                _ => at += 1,
            }
        }
        let mut out: Vec<u8> = text[start..at].to_vec();
        let mut lone = false;
        loop {
            match *text.get(at)? {
                b'"' => {
                    self.at = at + 1;
                    let utf8 = !lone && (!self.surrogates || std::str::from_utf8(&out).is_ok());
                    return Some(Text {
                        bytes: Cow::Owned(out),
                        utf8,
                    });
                }
                b'\\' => {
                    let escape = *text.get(at + 1)?;
                    at += 2;
                    let byte = match escape {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'u' => {
                            let mut code = self.hex4(at)?;
                            at += 4;
                            if (0xD800..=0xDBFF).contains(&code) && text.get(at..at + 2) == Some(b"\\u") {
                                let low = self.hex4(at + 2)?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                    at += 6;
                                }
                            }
                            lone |= is_surrogate(code);
                            push_code_point(&mut out, code);
                            continue;
                        }
                        _ => return None,
                    };
                    out.push(byte);
                }
                byte if byte < 0x20 => return None,
                byte => {
                    out.push(byte);
                    at += 1;
                }
            }
        }
    }

    fn array(&mut self) -> Option<Value<'a>> {
        let mut items = Vec::new();
        self.whitespace();
        if self.text.get(self.at) == Some(&b']') {
            self.at += 1;
            return Some(Value::Array(items));
        }
        loop {
            self.whitespace();
            items.push(self.value()?);
            self.whitespace();
            match *self.text.get(self.at)? {
                b',' => self.at += 1,
                b']' => {
                    self.at += 1;
                    return Some(Value::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn object(&mut self) -> Option<Value<'a>> {
        let mut entries: Vec<(Text<'a>, Value<'a>)> = Vec::new();
        self.whitespace();
        if self.text.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Some(Value::Object(entries));
        }
        loop {
            self.whitespace();
            if self.text.get(self.at) != Some(&b'"') {
                return None;
            }
            self.at += 1;
            let key = self.string()?;
            self.whitespace();
            if self.text.get(self.at) != Some(&b':') {
                return None;
            }
            self.at += 1;
            self.whitespace();
            let value = self.value()?;
            entries.push((key, value));
            self.whitespace();
            match *self.text.get(self.at)? {
                b',' => self.at += 1,
                b'}' => {
                    self.at += 1;
                    return Some(Value::Object(once_each(entries)));
                }
                _ => return None,
            }
        }
    }
}

/// An object's entries with each key once, as a `dict` built from them in order holds them: a key given
/// again keeps its first place and takes the later value. Sorting the entries' places by key finds the
/// repeats, so an object of n entries takes time n log n whether or not a key repeats (an object of 80,000
/// keys with one repeat took 6.1 s in round 1, which rescanned every key kept for each entry).
fn once_each<'a>(entries: Vec<(Text<'a>, Value<'a>)>) -> Vec<(Text<'a>, Value<'a>)> {
    if entries.len() <= 8 {
        let repeated = entries
            .iter()
            .enumerate()
            .any(|(i, (key, _))| entries[..i].iter().any(|(earlier, _)| earlier == key));
        if !repeated {
            return entries;
        }
    }
    // Places in key order, a key's places in line order (a stable sort).
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by(|a, b| entries[*a].0.bytes().cmp(entries[*b].0.bytes()));
    // For the first place of each key, the place of its last value; usize::MAX for the places that go.
    let mut last = vec![usize::MAX; entries.len()];
    let mut repeated = false;
    let mut group = 0;
    while group < order.len() {
        let mut end = group + 1;
        while end < order.len() && entries[order[end]].0 == entries[order[group]].0 {
            end += 1;
        }
        last[order[group]] = order[end - 1];
        repeated |= end - group > 1;
        group = end;
    }
    if !repeated {
        return entries;
    }
    let mut slots: Vec<Option<(Text<'a>, Value<'a>)>> = entries.into_iter().map(Some).collect();
    let mut kept = Vec::with_capacity(slots.len());
    for first in 0..slots.len() {
        let from = last[first];
        if from == usize::MAX {
            continue;
        }
        let Some((key, value)) = slots[first].take() else {
            continue;
        };
        // The last value's place comes after the first's and is the first of no other key, so it is untaken.
        let value = if from == first {
            value
        } else {
            slots[from].take().map_or(value, |(_, later)| later)
        };
        kept.push((key, value));
    }
    kept
}

// --- The writer: `json.dumps(value, separators=(",", ":"), allow_nan=False)`, sorted or not ---

/// A value to write: one read from the line, or an object made of parts of one (what `flight._row` puts
/// in `extra_json`: the entries of a map its column could not hold, the fields of a struct).
#[derive(Debug)]
pub enum Out<'v, 'a> {
    Value(&'v Value<'a>),
    Object(Vec<(&'v Text<'a>, Out<'v, 'a>)>),
}

/// Writes `value` as `flight._json` (`sorted`) or `flight._ordered_json` does: Python's separators, its
/// float text (`float.__repr__`), `ensure_ascii`, and a float that is not finite as the text the sink
/// writes, `"nan"`, `"inf"` or `"-inf"` (`sink._finite`, L20).
pub fn write(out: &mut String, value: &Out<'_, '_>, sorted: bool) {
    match value {
        Out::Value(value) => write_value(out, value, sorted),
        Out::Object(entries) => {
            let mut order: Vec<&(&Text<'_>, Out<'_, '_>)> = entries.iter().collect();
            if sorted {
                order.sort_by(|a, b| a.0.bytes().cmp(b.0.bytes()));
            }
            out.push('{');
            for (i, (key, item)) in order.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_text(out, key.bytes());
                out.push(':');
                write(out, item, sorted);
            }
            out.push('}');
        }
    }
}

/// Writes a value read from a line (see `write`).
pub fn write_value(out: &mut String, value: &Value<'_>, sorted: bool) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(value) => {
            let _ = write!(out, "{value}");
        }
        Value::BigInt(digits) => out.push_str(digits),
        Value::Float(value) => write_float(out, *value),
        Value::Str(text) => write_text(out, text.bytes()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, item, sorted);
            }
            out.push(']');
        }
        Value::Object(entries) => {
            let mut order: Vec<&(Text<'_>, Value<'_>)> = entries.iter().collect();
            if sorted {
                order.sort_by(|a, b| a.0.bytes().cmp(b.0.bytes()));
            }
            out.push('{');
            for (i, (key, item)) in order.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_text(out, key.bytes());
                out.push(':');
                write_value(out, item, sorted);
            }
            out.push('}');
        }
    }
}

/// A float as `float.__repr__` writes it (the shortest digits that read back as the same double; a
/// decimal point when the value is at least 1e-4 and below 1e16, else `e+XX` or `e-XX`), or, when it is
/// not finite, the sink's text in quotes.
pub fn write_float(out: &mut String, value: f64) {
    if value.is_nan() {
        out.push_str("\"nan\"");
        return;
    }
    if value.is_infinite() {
        out.push_str(if value > 0.0 { "\"inf\"" } else { "\"-inf\"" });
        return;
    }
    if value == 0.0 {
        out.push_str(if value.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    // Rust's `{:e}` gives the shortest digits that read back as the same double, as Python's repr does;
    // where two texts of that length are equally near the double, Python takes the even last digit.
    let mut scientific = String::with_capacity(32);
    let _ = write!(scientific, "{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let mut digits: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).collect();
    even_at_a_tie(&mut digits, exponent, value.abs());
    let digits = String::from_utf8(digits).unwrap_or_default();
    let point = exponent + 1; // the value is 0.<digits> times ten to `point`
    if value < 0.0 {
        out.push('-');
    }
    let count = digits.len() as i32;
    if !(-4 < point && point <= 16) {
        out.push_str(&digits[..1]);
        if count > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs());
    } else if point <= 0 {
        out.push_str("0.");
        for _ in 0..-point {
            out.push('0');
        }
        out.push_str(&digits);
    } else if point >= count {
        out.push_str(&digits);
        for _ in 0..point - count {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..point as usize]);
        out.push('.');
        out.push_str(&digits[point as usize..]);
    }
}

/// Python's shortest digits where Rust's differ: when the last of `digits` (the double `value` is
/// 0.`digits` times ten to `exponent + 1`) is odd and the text one unit below or above reads back as the
/// same double with `value` exactly halfway between the two, Python's `repr` (David Gay's `dtoa`, mode 0)
/// gives the even one, and Rust the one above (seen on Nov 28, 2026: -1.21747589111328125, a float32, is
/// -1.2174758911132812 in Python and -1.2174758911132813 from Rust's `{:e}`). Both read back as the
/// same double. A double's exact decimal has at most 767 digits, so 780 is exact.
fn even_at_a_tie(digits: &mut [u8], exponent: i32, value: f64) {
    let Some(last) = digits.last().copied() else { return };
    if (last - b'0').is_multiple_of(2) {
        return;
    }
    let text = |digits: &[u8]| {
        let digits = std::str::from_utf8(digits).unwrap_or("0");
        match digits.split_at(1) {
            (first, "") => format!("{first}e{exponent}"),
            (first, rest) => format!("{first}.{rest}e{exponent}"),
        }
    };
    for step in [-1i8, 1] {
        let next = last as i8 + step;
        if !(b'0' as i8..=b'9' as i8).contains(&next) {
            continue;
        }
        let mut other = digits.to_vec();
        *other.last_mut().expect("not empty") = next as u8;
        if text(&other).parse::<f64>().ok() != Some(value) {
            continue;
        }
        // Halfway: the exact value is the lower of the two texts with a 5 after it, and nothing more.
        let lower = if step < 0 { &other } else { &*digits };
        let exact = format!("{value:.780e}");
        let exact: Vec<u8> = exact
            .split('e')
            .next()
            .unwrap_or("")
            .bytes()
            .filter(u8::is_ascii_digit)
            .collect();
        let n = lower.len();
        if exact.len() > n && exact[..n] == *lower && exact[n] == b'5' && exact[n + 1..].iter().all(|d| *d == b'0') {
            digits.copy_from_slice(&other);
            return;
        }
    }
}

/// A text as `json.dumps` writes it with `ensure_ascii`: a printable ASCII character as itself but for `"`
/// and the backslash, the short escapes, any other code point as a backslash, `u` and four lowercase hex
/// digits, one past U+FFFF as its UTF-16 pair.
fn write_text(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let unit = |out: &mut String, code: u32| {
        out.push('\\');
        out.push('u');
        for shift in [12, 8, 4, 0] {
            out.push(char::from(HEX[((code >> shift) & 0xF) as usize]));
        }
    };
    out.push('"');
    let mut at = 0;
    while at < bytes.len() {
        let byte = bytes[at];
        if byte < 0x80 {
            match byte {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                0x08 => out.push_str("\\b"),
                0x0C => out.push_str("\\f"),
                b' '..=b'~' => out.push(char::from(byte)),
                _ => unit(out, u32::from(byte)),
            }
            at += 1;
            continue;
        }
        // A code point in UTF-8's scheme (checked when read; a surrogate is three bytes like any other).
        let (code, width) = if byte >= 0xF0 {
            (
                (u32::from(byte & 0x07) << 18)
                    | (u32::from(bytes[at + 1] & 0x3F) << 12)
                    | (u32::from(bytes[at + 2] & 0x3F) << 6)
                    | u32::from(bytes[at + 3] & 0x3F),
                4,
            )
        } else if byte >= 0xE0 {
            (
                (u32::from(byte & 0x0F) << 12)
                    | (u32::from(bytes[at + 1] & 0x3F) << 6)
                    | u32::from(bytes[at + 2] & 0x3F),
                3,
            )
        } else {
            ((u32::from(byte & 0x1F) << 6) | u32::from(bytes[at + 1] & 0x3F), 2)
        };
        if code > 0xFFFF {
            let code = code - 0x10000;
            unit(out, 0xD800 | (code >> 10));
            unit(out, 0xDC00 | (code & 0x3FF));
        } else {
            unit(out, code);
        }
        at += width;
    }
    out.push('"');
}

/// Whether two JSON texts read as the same values (contract section 2.4, Q2 (a)): each object's keys in
/// the same order, an integer never equal to a float (`1` is not `1.0`), floats by their value (so Python's
/// `1e+16` and Rust's `1e16` are one), text by its code points. `None` when either text is not JSON this
/// module reads.
pub fn same_values(a: &[u8], b: &[u8]) -> Option<bool> {
    let (a, a_surrogates) = decode(a)?;
    let (b, b_surrogates) = decode(b)?;
    Some(same(&parse(&a, a_surrogates)?, &parse(&b, b_surrogates)?))
}

fn same(a: &Value<'_>, b: &Value<'_>) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::BigInt(a), Value::BigInt(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
        (Value::Str(a), Value::Str(b)) => a == b,
        (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b)),
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|((ka, va), (kb, vb))| ka == kb && same(va, vb))
        }
        _ => false,
    }
}
