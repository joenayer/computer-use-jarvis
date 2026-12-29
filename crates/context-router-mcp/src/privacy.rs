//! Privacy masking & fail-closed first-frame share preview.
//!
//! Redacts password fields, CVV/SSN/OTP inputs, API keys/tokens, `Bearer`/`Basic`
//! auth headers, query-string secrets, standalone Luhn-valid payment card PANs,
//! SSNs, and user-specified custom terms from semantic snapshots before any
//! context is sent to an L2/L3 model or shared externally.

use serde::{Deserialize, Serialize};

/// Category of sensitive content masked in a snapshot or screen frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensitiveKind {
    PasswordField,
    CreditCard,
    ApiKeyOrToken,
    OtpCode,
    PrivateWindow,
    UserMaskedRegion,
}

/// Metadata describing a masked region without leaking the underlying secret value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskedRegion {
    pub kind: SensitiveKind,
    pub label: String,
    pub redacted_in_snapshot: bool,
}

const PASSWORD_WORD_MARKERS: &[&str] = &[
    "password",
    "passphrase",
    "passwd",
    "pwd",
    "pin",
    "secret",
    "private key",
    "seed phrase",
    "recovery code",
    "api key",
    "apikey",
    "access token",
    "refresh token",
    "id token",
    "client secret",
    "session id",
    "jwt",
];

const CARD_WORD_MARKERS: &[&str] = &[
    "cvv",
    "cvc",
    "security code",
    "card number",
    "credit card",
    "ssn",
    "iban",
    "routing number",
];

const OTP_WORD_MARKERS: &[&str] = &[
    "otp",
    "verification code",
    "2fa",
    "authenticator code",
    "one time code",
];

const TOKEN_PREFIXES: &[&str] = &[
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "github_pat_",
    "sk-",
    "sk_live_",
    "sk_test_",
    "pk_live_",
    "rk_live_",
    "AKIA",
    "AIza",
    "eyJ",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "glpat-",
    "npm_",
    "hf_",
    "SG.",
    "sq0atp-",
    "sq0csp-",
];

const SENSITIVE_ATTR_NAMES: &[&str] = &["value", "text", "aria-valuetext"];

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "access_token",
    "refresh_token",
    "id_token",
    "client_secret",
    "api_key",
    "apikey",
    "token",
    "secret",
    "auth",
    "authorization",
    "password",
    "passwd",
    "pwd",
    "session_id",
    "jwt",
];

fn is_invisible_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{FEFF}'
            | '\u{2060}'..='\u{2069}'
            | '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{180E}'
    )
}

fn strip_invisible_format_chars(input: &str) -> String {
    if !input.chars().any(is_invisible_format_char) {
        return input.to_string();
    }
    input
        .chars()
        .filter(|&c| !is_invisible_format_char(c))
        .collect()
}

fn contains_word_phrase(haystack_lower: &str, phrase: &str) -> bool {
    let mut search_from = 0usize;
    while let Some(rel) = haystack_lower[search_from..].find(phrase) {
        let start = search_from + rel;
        let end = start + phrase.len();
        let left_ok = haystack_lower[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack_lower[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
        while search_from < haystack_lower.len() && !haystack_lower.is_char_boundary(search_from) {
            search_from += 1;
        }
    }
    false
}

fn has_password_type_attr(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("type") {
        let start = pos + rel;
        let before_ok =
            start == 0 || (!bytes[start - 1].is_ascii_alphanumeric() && bytes[start - 1] != b'_');
        let mut cursor = start + 4;
        if before_ok {
            // Optional closing quote on JSON key (`"type": "password"`).
            if cursor < bytes.len() && (bytes[cursor] == b'"' || bytes[cursor] == b'\'') {
                cursor += 1;
            }
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if cursor < bytes.len() && (bytes[cursor] == b'=' || bytes[cursor] == b':') {
                cursor += 1;
                while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                    cursor += 1;
                }
                let quote =
                    if cursor < bytes.len() && (bytes[cursor] == b'"' || bytes[cursor] == b'\'') {
                        let q = bytes[cursor];
                        cursor += 1;
                        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                            cursor += 1;
                        }
                        Some(q)
                    } else {
                        None
                    };
                if lower[cursor..].starts_with("password") {
                    let mut after = cursor + "password".len();
                    let end_ok = match quote {
                        Some(q) => {
                            while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                                after += 1;
                            }
                            after < bytes.len() && bytes[after] == q
                        }
                        None => {
                            after == bytes.len()
                                || (!bytes[after].is_ascii_alphanumeric() && bytes[after] != b'_')
                        }
                    };
                    if end_ok {
                        return true;
                    }
                }
            }
        }
        pos = start + 4;
    }
    false
}

/// Returns the sensitive field category if a control label or snapshot line
/// identifies a password, payment/ID, or OTP field using word-boundary matching.
#[must_use]
pub fn classify_sensitive_field(text: &str) -> Option<SensitiveKind> {
    let lower: String = text
        .chars()
        .filter(|&c| !is_invisible_format_char(c))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let words_lower: String = lower
        .chars()
        .map(|c| if c == '_' || c == '-' { ' ' } else { c })
        .collect();
    if has_password_type_attr(&lower)
        || PASSWORD_WORD_MARKERS
            .iter()
            .any(|m| contains_word_phrase(&words_lower, m))
    {
        return Some(SensitiveKind::PasswordField);
    }
    if CARD_WORD_MARKERS
        .iter()
        .any(|m| contains_word_phrase(&words_lower, m))
    {
        return Some(SensitiveKind::CreditCard);
    }
    if OTP_WORD_MARKERS
        .iter()
        .any(|m| contains_word_phrase(&words_lower, m))
    {
        return Some(SensitiveKind::OtpCode);
    }
    None
}

/// Redact `value`, `text`, or `aria-valuetext` attributes (double-quoted with
/// backslash escape handling, single-quoted, whitespace-padded around `=`, or
/// unquoted) safely on any UTF-8 line.
fn redact_sensitive_attrs(line: &str, replacement: &str) -> (String, bool) {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut redacted = false;

    while i < bytes.len() {
        let mut matched_attr: Option<usize> = None;
        for attr in SENSITIVE_ATTR_NAMES {
            let attr_len = attr.len();
            if i + attr_len <= bytes.len()
                && bytes[i..i + attr_len].eq_ignore_ascii_case(attr.as_bytes())
            {
                let left_ok = i == 0
                    || (!bytes[i - 1].is_ascii_alphanumeric()
                        && bytes[i - 1] != b'-'
                        && bytes[i - 1] != b'_');
                if left_ok {
                    // Optional closing quote on JSON keys (`"value": "..."`), then `=` or `:`
                    let mut sep_idx = i + attr_len;
                    if i > 0
                        && (bytes[i - 1] == b'"' || bytes[i - 1] == b'\'')
                        && sep_idx < bytes.len()
                        && bytes[sep_idx] == bytes[i - 1]
                    {
                        sep_idx += 1;
                    }
                    while sep_idx < bytes.len() && bytes[sep_idx].is_ascii_whitespace() {
                        sep_idx += 1;
                    }
                    if sep_idx < bytes.len() && (bytes[sep_idx] == b'=' || bytes[sep_idx] == b':') {
                        matched_attr = Some(sep_idx);
                        break;
                    }
                }
            }
        }

        if let Some(eq_idx) = matched_attr {
            let mut val_start = eq_idx + 1;
            while val_start < bytes.len() && bytes[val_start].is_ascii_whitespace() {
                val_start += 1;
            }
            if val_start < bytes.len() && (bytes[val_start] == b'"' || bytes[val_start] == b'\'') {
                let quote = bytes[val_start];
                let mut pos = val_start + 1;
                let mut escaped = false;
                let mut close_pos: Option<usize> = None;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    if escaped {
                        escaped = false;
                        pos += 1;
                        continue;
                    }
                    if b == b'\\' {
                        escaped = true;
                        pos += 1;
                        continue;
                    }
                    if b == quote {
                        close_pos = Some(pos);
                        pos += 1;
                        break;
                    }
                    pos += 1;
                }
                let inner_end = close_pos.unwrap_or(pos);
                if line[val_start + 1..inner_end].trim().is_empty() {
                    out.push_str(&line[i..pos]);
                    i = pos;
                    continue;
                }
                out.push_str(&line[i..val_start]);
                out.push(quote as char);
                out.push_str(replacement);
                out.push(quote as char);
                i = pos;
                redacted = true;
                continue;
            }
            // Unquoted value up to whitespace or structural delimiter
            let mut pos = val_start;
            while pos < bytes.len()
                && !bytes[pos].is_ascii_whitespace()
                && !matches!(bytes[pos], b'>' | b',' | b'}' | b']')
            {
                pos += 1;
            }
            let colon_is_multiword = if bytes[eq_idx] == b':' {
                let mut next = pos;
                while next < bytes.len() && bytes[next].is_ascii_whitespace() {
                    next += 1;
                }
                next < bytes.len() && !matches!(bytes[next], b'>' | b',' | b'}' | b']')
            } else {
                false
            };
            if pos > val_start && !colon_is_multiword {
                out.push_str(&line[i..val_start]);
                out.push_str(replacement);
                i = pos;
                redacted = true;
                continue;
            }
        }

        // Advance one full UTF-8 char
        if let Some(ch) = line[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    (out, redacted)
}

fn is_already_fully_redacted(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.starts_with("[REDACTED:")
        && trimmed.ends_with(']')
        && trimmed.find(']') == Some(trimmed.len() - 1)
}

/// Fail-closed fallback for sensitive lines that carry inline secret values
/// outside structured `value=`/`text=` attributes (e.g. `Password: mysecret` or `Password = mysecret`).
fn redact_unstructured_sensitive_tail(line: &str, replacement: &str) -> (String, bool) {
    let bytes = line.as_bytes();
    for (colon_pos, ch) in line.char_indices() {
        if ch != ':' {
            continue;
        }
        let after_slice = &line[colon_pos + 1..];
        if after_slice.starts_with("//") {
            continue;
        }
        if classify_sensitive_field(&line[..colon_pos]).is_none() {
            continue;
        }
        let mut val_start = colon_pos + 1;
        while val_start < bytes.len() && bytes[val_start].is_ascii_whitespace() {
            val_start += 1;
        }
        let after = line[val_start..].trim_end();
        if after.is_empty() {
            continue;
        }
        // Preserve valid JSON/object closing quote and trailing structural tokens (`}`, `]`, `,`)
        if val_start < bytes.len() && (bytes[val_start] == b'"' || bytes[val_start] == b'\'') {
            let quote = bytes[val_start];
            let mut pos = val_start + 1;
            let mut escaped = false;
            let mut close_pos: Option<usize> = None;
            while pos < bytes.len() {
                let b = bytes[pos];
                if escaped {
                    escaped = false;
                    pos += 1;
                    continue;
                }
                if b == b'\\' {
                    escaped = true;
                    pos += 1;
                    continue;
                }
                if b == quote {
                    close_pos = Some(pos);
                    pos += 1;
                    break;
                }
                pos += 1;
            }
            if let Some(cpos) = close_pos
                && line[pos..]
                    .bytes()
                    .all(|b| b.is_ascii_whitespace() || matches!(b, b'}' | b']' | b','))
            {
                let inner = &line[val_start + 1..cpos];
                if inner.trim().is_empty() || is_already_fully_redacted(inner) {
                    continue;
                }
                let mut out = String::with_capacity(line.len());
                out.push_str(&line[..val_start]);
                out.push(quote as char);
                out.push_str(replacement);
                out.push(quote as char);
                out.push_str(&line[pos..]);
                return (out, true);
            }
        }
        if !is_already_fully_redacted(after) {
            let mut out = String::with_capacity(line.len());
            out.push_str(&line[..=colon_pos]);
            out.push(' ');
            out.push_str(replacement);
            return (out, true);
        }
    }
    if let Some(eq_pos) = line.find('=') {
        let lhs = &line[..eq_pos];
        let after = line[eq_pos + 1..].trim();
        let plain_key = !lhs.contains('<')
            && !lhs.contains('"')
            && !lhs.contains('\'')
            && !lhs.contains("://")
            && !lhs.contains('?');
        if plain_key
            && !after.is_empty()
            && !is_already_fully_redacted(after)
            && classify_sensitive_field(lhs).is_some()
        {
            let mut out = String::with_capacity(line.len());
            out.push_str(&line[..=eq_pos]);
            out.push(' ');
            out.push_str(replacement);
            return (out, true);
        }
    }
    (line.to_string(), false)
}

fn redact_token_prefixes(line: &str) -> (String, usize) {
    let mut out = line.to_string();
    let mut count = 0usize;

    for prefix in TOKEN_PREFIXES {
        let mut search_from = 0usize;
        let mut last_copied = 0usize;
        let mut next: Option<String> = None;

        while let Some(rel) = out[search_from..].find(prefix) {
            let start = search_from + rel;
            let left_ok = start == 0
                || (!out.as_bytes()[start - 1].is_ascii_alphanumeric()
                    && out.as_bytes()[start - 1] != b'_');
            if !left_ok {
                search_from = start + prefix.len();
                continue;
            }
            let rest = &out[start..];
            let token_len = rest
                .find(|c: char| {
                    c.is_whitespace()
                        || matches!(
                            c,
                            '"' | '\'' | ',' | ')' | ']' | '}' | '&' | '<' | '>' | ';' | '`'
                        )
                })
                .unwrap_or(rest.len());
            if token_len < 12 {
                search_from = start + prefix.len();
                continue;
            }
            let buf = next.get_or_insert_with(|| String::with_capacity(out.len()));
            buf.push_str(&out[last_copied..start]);
            buf.push_str("[REDACTED:secret]");
            last_copied = start + token_len;
            search_from = last_copied;
            count += 1;
        }

        if let Some(mut buf) = next {
            buf.push_str(&out[last_copied..]);
            out = buf;
        }
    }

    (out, count)
}

fn redact_auth_schemes(line: &str) -> (String, usize) {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut last_copied = 0usize;
    let mut pos = 0usize;
    let mut count = 0usize;

    while pos < bytes.len() {
        let left_ok =
            pos == 0 || (!bytes[pos - 1].is_ascii_alphanumeric() && bytes[pos - 1] != b'_');
        let scheme_len = if left_ok && lower[pos..].starts_with("bearer") {
            Some(6usize)
        } else if left_ok && lower[pos..].starts_with("basic") {
            Some(5usize)
        } else {
            None
        };

        if let Some(slen) = scheme_len {
            let mut val_start = pos + slen;
            let mut saw_ws = false;
            while val_start < bytes.len()
                && let Some(ch) = line[val_start..].chars().next()
                && ch.is_whitespace()
                && ch != '\n'
                && ch != '\r'
            {
                saw_ws = true;
                val_start += ch.len_utf8();
            }
            if saw_ws && val_start < bytes.len() {
                let rest = &line[val_start..];
                let token_len = rest
                    .find(|c: char| {
                        c.is_whitespace()
                            || matches!(
                                c,
                                '"' | '\'' | ',' | ')' | ']' | '}' | '<' | '>' | ';' | '`'
                            )
                    })
                    .unwrap_or(rest.len());
                let min_len = if slen == 5 { 4 } else { 6 };
                if token_len >= min_len && !rest.starts_with("[REDACTED:") {
                    out.push_str(&line[last_copied..val_start]);
                    out.push_str("[REDACTED:token]");
                    last_copied = val_start + token_len;
                    pos = last_copied;
                    count += 1;
                    continue;
                }
            }
        }

        if let Some(ch) = line[pos..].chars().next() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }

    if count == 0 {
        return (line.to_string(), 0);
    }
    out.push_str(&line[last_copied..]);
    (out, count)
}

fn redact_query_secrets(line: &str) -> (String, usize) {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut last_copied = 0usize;
    let mut pos = 0usize;
    let mut count = 0usize;

    while pos < bytes.len() {
        let left_ok = pos == 0
            || matches!(
                bytes[pos - 1],
                b'?' | b'&' | b';' | b'#' | b' ' | b'\t' | b'"' | b'\'' | b'(' | b'[' | b'{' | b','
            );
        if left_ok
            && let Some(key) = SENSITIVE_QUERY_KEYS
                .iter()
                .find(|&&k| lower[pos..].starts_with(k))
        {
            let after_key = pos + key.len();
            let sep_len = if lower[after_key..].starts_with('=') {
                Some(1usize)
            } else if lower[after_key..].starts_with("%3d") {
                Some(3usize)
            } else {
                None
            };
            if let Some(slen) = sep_len {
                let val_start = after_key + slen;
                let rest = &line[val_start..];
                let val_len = rest
                    .find(|c: char| {
                        c.is_whitespace()
                            || matches!(
                                c,
                                '&' | '#'
                                    | '"'
                                    | '\''
                                    | ')'
                                    | ']'
                                    | '<'
                                    | '>'
                                    | ';'
                                    | ','
                                    | '}'
                                    | '`'
                            )
                    })
                    .unwrap_or(rest.len());
                if val_len > 0 && !rest.starts_with("[REDACTED:") {
                    out.push_str(&line[last_copied..val_start]);
                    out.push_str("[REDACTED:secret]");
                    last_copied = val_start + val_len;
                    pos = last_copied;
                    count += 1;
                    continue;
                }
            }
        }

        if let Some(ch) = line[pos..].chars().next() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }

    if count == 0 {
        return (line.to_string(), 0);
    }
    out.push_str(&line[last_copied..]);
    (out, count)
}

fn redact_auth_and_query_secrets(line: &str) -> (String, usize) {
    let (after_auth, auth_hits) = redact_auth_schemes(line);
    let (after_query, query_hits) = redact_query_secrets(&after_auth);
    (after_query, auth_hits + query_hits)
}

fn is_pem_private_key_begin(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("-----begin ")
        && (lower.contains("private key-----") || lower.contains("private key block-----"))
}

fn is_pem_private_key_end(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("-----end ")
        && (lower.contains("private key-----") || lower.contains("private key block-----"))
}

fn passes_luhn(digits: &[u8]) -> bool {
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut v = u32::from(d);
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum.is_multiple_of(10)
}

fn redact_pans_and_ssns(line: &str) -> (String, usize) {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut count = 0usize;

    while i < bytes.len() {
        let left_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();

        // Check SSN: NNN-NN-NNNN
        if left_boundary
            && i + 11 <= bytes.len()
            && bytes[i..i + 3].iter().all(u8::is_ascii_digit)
            && bytes[i + 3] == b'-'
            && bytes[i + 4..i + 6].iter().all(u8::is_ascii_digit)
            && bytes[i + 6] == b'-'
            && bytes[i + 7..i + 11].iter().all(u8::is_ascii_digit)
            && (i + 11 == bytes.len() || !bytes[i + 11].is_ascii_alphanumeric())
        {
            out.push_str("[REDACTED:ssn]");
            i += 11;
            count += 1;
            continue;
        }

        // Check standalone Luhn-valid payment card PAN (13..=19 digits, optional '-' or ' ')
        if left_boundary && bytes[i].is_ascii_digit() {
            let mut end = i;
            let mut digits = Vec::with_capacity(19);
            let mut last_was_sep = false;
            while end < bytes.len() && digits.len() <= 19 {
                let b = bytes[end];
                if b.is_ascii_digit() {
                    digits.push(b - b'0');
                    last_was_sep = false;
                    end += 1;
                } else if (b == b'-' || b == b' ') && !last_was_sep {
                    last_was_sep = true;
                    end += 1;
                } else {
                    break;
                }
            }
            while end > i && (bytes[end - 1] == b'-' || bytes[end - 1] == b' ') {
                end -= 1;
            }
            let right_boundary = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if right_boundary && passes_luhn(&digits) {
                out.push_str("[REDACTED:card]");
                i = end;
                count += 1;
                continue;
            }
        }

        if let Some(ch) = line[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    (out, count)
}

fn redact_custom_case_insensitive(line: &str, pattern: &str) -> (String, bool) {
    let pat = pattern.trim();
    if pat.is_empty() {
        return (line.to_string(), false);
    }
    let pat_chars: Vec<char> = pat.chars().flat_map(char::to_lowercase).collect();
    if pat_chars.is_empty() {
        return (line.to_string(), false);
    }

    let line_chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut changed = false;

    while i < line_chars.len() {
        let mut matched_len = 0usize;
        let mut j = i;
        let mut ok = true;
        while matched_len < pat_chars.len() {
            if j >= line_chars.len() {
                ok = false;
                break;
            }
            for fc in line_chars[j].1.to_lowercase() {
                if matched_len >= pat_chars.len() || pat_chars[matched_len] != fc {
                    ok = false;
                    break;
                }
                matched_len += 1;
            }
            if !ok {
                break;
            }
            j += 1;
        }

        if ok {
            out.push_str("[REDACTED:custom]");
            changed = true;
            i = j;
        } else {
            out.push(line_chars[i].1);
            i += 1;
        }
    }

    (out, changed)
}

/// Redact passwords, payment/CVV/OTP fields, secret tokens, `Bearer`/`Basic` auth
/// values, query-string secrets, Luhn-valid PANs, SSNs, and custom user-masked
/// terms from a semantic snapshot. Never leaks raw secret values into [`MaskedRegion`].
#[must_use]
pub fn redact_sensitive_snapshot(
    snapshot: &str,
    custom_patterns: &[&str],
) -> (String, Vec<MaskedRegion>) {
    let mut out_lines = Vec::new();
    let mut regions = Vec::new();
    let mut in_pem_private_key = false;

    for raw_line in snapshot.lines() {
        let mut line = strip_invisible_format_chars(raw_line);

        if is_pem_private_key_begin(&line) {
            if !is_pem_private_key_end(&line) {
                in_pem_private_key = true;
            }
            out_lines.push("[REDACTED:private_key]".to_string());
            regions.push(MaskedRegion {
                kind: SensitiveKind::ApiKeyOrToken,
                label: "PEM private key".to_string(),
                redacted_in_snapshot: true,
            });
            continue;
        }
        if in_pem_private_key {
            if is_pem_private_key_end(&line) {
                in_pem_private_key = false;
            }
            out_lines.push("[REDACTED:private_key]".to_string());
            continue;
        }

        if let Some(kind) = classify_sensitive_field(&line) {
            let (tag, label) = match kind {
                SensitiveKind::PasswordField => ("[REDACTED:password]", "password field"),
                SensitiveKind::CreditCard => ("[REDACTED:card]", "payment or identity field"),
                SensitiveKind::OtpCode => ("[REDACTED:otp]", "one-time verification code"),
                _ => ("[REDACTED:sensitive]", "sensitive field"),
            };
            let (after_attrs, mut did_redact) = redact_sensitive_attrs(&line, tag);
            line = after_attrs;
            if !did_redact {
                let (after_tail, tail_redacted) = redact_unstructured_sensitive_tail(&line, tag);
                line = after_tail;
                did_redact = tail_redacted;
            }
            regions.push(MaskedRegion {
                kind,
                label: label.to_string(),
                redacted_in_snapshot: did_redact,
            });
        }

        let (after_tokens, token_hits) = redact_token_prefixes(&line);
        line = after_tokens;
        let (after_auth, auth_hits) = redact_auth_and_query_secrets(&line);
        line = after_auth;
        for _ in 0..(token_hits + auth_hits) {
            regions.push(MaskedRegion {
                kind: SensitiveKind::ApiKeyOrToken,
                label: "API key or bearer token".to_string(),
                redacted_in_snapshot: true,
            });
        }

        let (after_pans, pan_hits) = redact_pans_and_ssns(&line);
        line = after_pans;
        for _ in 0..pan_hits {
            regions.push(MaskedRegion {
                kind: SensitiveKind::CreditCard,
                label: "payment card or SSN".to_string(),
                redacted_in_snapshot: true,
            });
        }

        for pat in custom_patterns {
            let (after_custom, hit) = redact_custom_case_insensitive(&line, pat);
            if hit {
                line = after_custom;
                regions.push(MaskedRegion {
                    kind: SensitiveKind::UserMaskedRegion,
                    label: "user-masked pattern".to_string(),
                    redacted_in_snapshot: true,
                });
            }
        }

        out_lines.push(line);
    }

    (out_lines.join("\n"), regions)
}

/// Fail-closed first-frame preview shown before sharing screen/snapshot context
/// with an external L2/L3 model. Sharing is blocked until [`Self::approve`] is called.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstFramePreview {
    target_window: String,
    masked_regions: Vec<MaskedRegion>,
    sanitized_snapshot: String,
    approved: bool,
}

impl FirstFramePreview {
    #[must_use]
    pub fn new(
        target_window: impl Into<String>,
        raw_snapshot: &str,
        custom_patterns: &[&str],
    ) -> Self {
        let raw_window = target_window.into();
        let (sanitized_window, mut masked_regions) =
            redact_sensitive_snapshot(&raw_window, custom_patterns);
        let (sanitized_snapshot, snapshot_regions) =
            redact_sensitive_snapshot(raw_snapshot, custom_patterns);
        masked_regions.extend(snapshot_regions);
        Self {
            target_window: sanitized_window,
            masked_regions,
            sanitized_snapshot,
            approved: false,
        }
    }

    #[must_use]
    pub fn target_window(&self) -> &str {
        &self.target_window
    }

    #[must_use]
    pub fn masked_regions(&self) -> &[MaskedRegion] {
        &self.masked_regions
    }

    #[must_use]
    pub fn sanitized_snapshot(&self) -> &str {
        &self.sanitized_snapshot
    }

    #[must_use]
    pub fn is_share_allowed(&self) -> bool {
        self.approved
    }

    pub fn approve(&mut self) {
        self.approved = true;
    }

    pub fn revoke(&mut self) {
        self.approved = false;
    }
}
