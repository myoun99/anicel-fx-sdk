//! Reading a plugin's text past its comments: where a body's `{` lies, so
//! count.rs can put a charge just inside it; what the text declares and
//! names, and the floats it writes, for the check.

use std::borrow::Cow;
use std::ops::Range;

/// What the text declares at its top: the name, its keyword and where that
/// stands, and where the whole is written, its attributes and its body with
/// it.
pub(crate) struct Declaration<'a> {
    pub(crate) name: &'a str,
    keyword: (usize, &'a str),
    pub(crate) range: Range<usize>,
}

/// The text's declarations, as they are written. One ends at its `;`, or
/// with the `}` that closes its body.
pub(crate) fn declarations(source: &str) -> Vec<Declaration<'_>> {
    let bytes = source.as_bytes();
    let words = words(source);
    let mut found = Vec::new();
    let (mut start, mut depth, mut at) = (0, 0i32, 0);
    while at < bytes.len() {
        if let Some(past) = comment_end(bytes, at) {
            at = past;
            continue;
        }
        match bytes[at] {
            b'{' | b'(' | b'[' => depth += 1,
            b'}' | b')' | b']' => depth -= 1,
            _ => {}
        }
        at += 1;
        if depth == 0 && matches!(bytes[at - 1], b';' | b'}') {
            found.extend(declared(source, &words, start..at));
            start = at;
        }
    }
    found
}

/// What `range` of the text declares, if it does: its name is the word
/// after its keyword — past the space a `var` names between `<` and `>`.
fn declared<'a>(source: &str, words: &[(usize, &'a str)], range: Range<usize>) -> Option<Declaration<'a>> {
    let mut words = words.iter().filter(|(at, _)| range.contains(at));
    let &(at, keyword) =
        words.find(|(_, word)| matches!(*word, "fn" | "const" | "override" | "alias" | "struct" | "var"))?;
    let past = at + keyword.len();
    let named = match next_byte(source, past) {
        Some(b'<') => source[past..range.end].find('>').map(|closing| past + closing)?,
        _ => past,
    };
    let &(_, name) = words.find(|(at, _)| *at >= named)?;
    Some(Declaration { name, keyword: (at, keyword), range: range.clone() })
}

/// The text with each `override` a `const`, the same length and lines: the
/// host sets none, so each is what it says it is by default. The place of
/// one that says none, otherwise.
pub(crate) fn overrides_are_constants(source: &str) -> Result<Cow<'_, str>, usize> {
    let mut text = Cow::Borrowed(source);
    for Declaration { keyword: (at, keyword), range, .. } in declarations(source) {
        if keyword != "override" {
            continue;
        }
        if !source[at..range.end].contains('=') {
            return Err(at);
        }
        // Its `@id(…)` goes with it: a constant has none.
        let before = source[range.start..at].bytes().map(|byte| if byte == b'\n' { '\n' } else { ' ' }).collect::<String>();
        text.to_mut().replace_range(range.start..at + keyword.len(), &format!("{before}const   "));
    }
    Ok(text)
}

/// The offset just past the first `{` at or after `from` that is outside
/// comments and parentheses — the body of the loop or function whose text
/// starts at `from`. WGSL has no strings, and no expression holds a brace.
pub(crate) fn body_open(source: &str, from: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let mut at = from;
    let mut depth = 0i32;
    while at < bytes.len() {
        if let Some(past) = comment_end(bytes, at) {
            at = past;
            continue;
        }
        match bytes[at] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b'{' if depth == 0 => return Some(at + 1),
            _ => {}
        }
        at += 1;
    }
    None
}

/// Where the `fn` that declares `name` begins, outside comments.
pub(crate) fn function_at(source: &str, name: &str) -> Option<usize> {
    let words = words(source);
    words.windows(2).find(|pair| pair[0].1 == "fn" && pair[1].1 == name).map(|pair| pair[0].0)
}

/// Every identifier-like word outside comments, with where it starts.
pub(crate) fn words(source: &str) -> Vec<(usize, &str)> {
    let bytes = source.as_bytes();
    let mut found = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        if let Some(past) = comment_end(bytes, at) {
            at = past;
            continue;
        }
        if is_word(bytes[at]) {
            let start = at;
            while at < bytes.len() && is_word(bytes[at]) {
                at += 1;
            }
            found.push((start, &source[start..at]));
            continue;
        }
        at += 1;
    }
    found
}

/// The first byte at or after `from` that is neither blank nor in a
/// comment — what the text says next.
pub(crate) fn next_byte(source: &str, from: usize) -> Option<u8> {
    let bytes = source.as_bytes();
    let mut at = from;
    while at < bytes.len() {
        if let Some(past) = comment_end(bytes, at) {
            at = past;
        } else if bytes[at].is_ascii_whitespace() {
            at += 1;
        } else {
            return Some(bytes[at]);
        }
    }
    None
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Past the comment that starts at `at`, if one does. WGSL's block
/// comments nest.
fn comment_end(bytes: &[u8], at: usize) -> Option<usize> {
    match (bytes.get(at), bytes.get(at + 1)) {
        (Some(b'/'), Some(b'/')) => {
            let mut past = at + 2;
            while past < bytes.len() && bytes[past] != b'\n' {
                past += 1;
            }
            Some(past)
        }
        (Some(b'/'), Some(b'*')) => {
            let mut past = at + 2;
            let mut open = 1;
            while past < bytes.len() && open > 0 {
                match (bytes[past], bytes.get(past + 1)) {
                    (b'/', Some(b'*')) => {
                        open += 1;
                        past += 2;
                    }
                    (b'*', Some(b'/')) => {
                        open -= 1;
                        past += 2;
                    }
                    _ => past += 1,
                }
            }
            Some(past)
        }
        _ => None,
    }
}

/// Where each float literal outside comments begins: a decimal number with
/// a `.`, an exponent or an `f` · `h` suffix, or a hex one with a `.` or a
/// `p` exponent (WGSL's literal grammar).
pub(crate) fn float_literals(source: &str) -> Vec<usize> {
    let bytes = source.as_bytes();
    let mut found = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        if let Some(past) = comment_end(bytes, at) {
            at = past;
            continue;
        }
        if is_word(bytes[at]) && !bytes[at].is_ascii_digit() {
            while at < bytes.len() && is_word(bytes[at]) {
                at += 1;
            }
            continue;
        }
        let starts_number = bytes[at].is_ascii_digit()
            || (bytes[at] == b'.' && bytes.get(at + 1).is_some_and(u8::is_ascii_digit));
        if !starts_number {
            at += 1;
            continue;
        }
        let start = at;
        let hex = bytes[at] == b'0' && matches!(bytes.get(at + 1), Some(b'x' | b'X'));
        if hex {
            at += 2;
        }
        let mut float = false;
        while at < bytes.len() {
            let byte = bytes[at];
            let exponent = if hex { matches!(byte, b'p' | b'P') } else { matches!(byte, b'e' | b'E') };
            if exponent {
                float = true;
                at += 1;
                if matches!(bytes.get(at), Some(b'+' | b'-')) {
                    at += 1;
                }
            } else if byte == b'.' {
                float = true;
                at += 1;
            } else if is_word(byte) {
                if !hex && matches!(byte, b'f' | b'h') {
                    float = true;
                }
                at += 1;
            } else {
                break;
            }
        }
        if float {
            found.push(start);
        }
    }
    found
}
