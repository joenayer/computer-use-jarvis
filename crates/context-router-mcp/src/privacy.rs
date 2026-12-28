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
    "access token",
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
    "one-time code",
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
    "AKIA",
    "eyJ",
];

const SENSITIVE_ATTR_NAMES: &[&str] = &["value", "text", "aria-valuetext"];

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "access_token=",
    "api_key=",
    "apikey=",
    "token=",
    "secret=",
    "auth=",
];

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
    let lower = text.to_ascii_lowercase();
    if has_password_type_attr(&lower)
        || PASSWORD_WORD_MARKERS
            .iter()
            .any(|m| contains_word_phrase(&lower, m))
    {
        return Some(SensitiveKind::PasswordField);
    }
    if CARD_WORD_MARKERS
        .iter()
        .any(|m| contains_word_phrase(&lower, m))
    {
        return Some(SensitiveKind::CreditCard);
    }
    if OTP_WORD_MARKERS
        .iter()
        .any(|m| contains_word_phrase(&lower, m))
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
                let left_ok =
                    i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'-';
                if left_ok {
                    // Check optional whitespace followed by '='
                    let mut eq_idx = i + attr_len;
                    while eq_idx < bytes.len() && bytes[eq_idx].is_ascii_whitespace() {
                        eq_idx += 1;
                    }
                    if eq_idx < bytes.len() && bytes[eq_idx] == b'=' {
                        matched_attr = Some(eq_idx);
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
            out.push_str(&line[i..val_start]);
            if val_start < bytes.len() && (bytes[val_start] == b'"' || bytes[val_start] == b'\'') {
                let quote = bytes[val_start];
                out.push(quote as char);
                out.push_str(replacement);
                let mut pos = val_start + 1;
                let mut escaped = false;
                let mut found_close = false;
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
                        out.push(quote as char);
                        pos += 1;
                        found_close = true;
                        break;
                    }
                    pos += 1;
                }
                if !found_close {
                    out.push(quote as char);
                }
                i = pos;
                redacted = true;
                continue;
            }
            // Unquoted value up to whitespace or '>'
            let mut pos = val_start;
            while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'>' {
                pos += 1;
            }
            if pos > val_start {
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

/// Fail-closed fallback for sensitive lines that carry inline secret values
/// outside structured `value=`/`text=` attributes (e.g. `Password: mysecret`).
fn redact_unstructured_sensitive_tail(line: &str, replacement: &str) -> (String, bool) {
    if let Some(colon_pos) = line.find(':') {
        let after = &line[colon_pos + 1..];
        if !after.trim().is_empty() {
            let mut out = String::with_capacity(line.len());
            out.push_str(&line[..=colon_pos]);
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
        while let Some(rel) = out[search_from..].find(prefix) {
            let start = search_from + rel;
            let rest = &out[start..];
            let token_len = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ')' | ']' | '}' | '&')
                })
                .unwrap_or(rest.len());
            if token_len < 12 {
                search_from = start + prefix.len();
                continue;
            }
            let replacement = "[REDACTED:secret]";
            let mut replaced = String::with_capacity(out.len());
            replaced.push_str(&out[..start]);
            replaced.push_str(replacement);
            replaced.push_str(&out[start + token_len..]);
            out = replaced;
            search_from = start + replacement.len();
            count += 1;
        }
    }

    (out, count)
}

fn redact_auth_and_query_secrets(line: &str) -> (String, usize) {
    let mut out = line.to_string();
    let mut count = 0usize;

    // 1. Case-insensitive `Bearer <token>` and `Basic <base64>`
    for scheme in ["bearer ", "basic "] {
        let mut search_from = 0usize;
        loop {
            let lower = out.to_ascii_lowercase();
            let Some(rel) = lower[search_from..].find(scheme) else {
                break;
            };
            let start = search_from + rel;
            let left_ok = start == 0 || !out.as_bytes()[start - 1].is_ascii_alphanumeric();
            let val_start = start + scheme.len();
            if !left_ok || val_start >= out.len() {
                search_from = val_start.min(out.len());
                continue;
            }
            let rest = &out[val_start..];
            let token_len = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ')' | ']' | '}')
                })
                .unwrap_or(rest.len());
            if token_len < 6 {
                search_from = val_start + token_len;
                continue;
            }
            let replacement = "[REDACTED:token]";
            let mut replaced = String::with_capacity(out.len());
            replaced.push_str(&out[..val_start]);
            replaced.push_str(replacement);
            replaced.push_str(&out[val_start + token_len..]);
            out = replaced;
            search_from = val_start + replacement.len();
            count += 1;
        }
    }

    // 2. Query-string secret parameters (`?access_token=...`, `&api_key=...`)
    for key in SENSITIVE_QUERY_KEYS {
        let mut search_from = 0usize;
        loop {
            let lower = out.to_ascii_lowercase();
            let Some(rel) = lower[search_from..].find(key) else {
                break;
            };
            let start = search_from + rel;
            let val_start = start + key.len();
            let rest = &out[val_start..];
            let val_len = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '&' | '#' | '"' | '\'' | ')' | ']')
                })
                .unwrap_or(rest.len());
            if val_len == 0 || rest.starts_with("[REDACTED:") {
                search_from = val_start + val_len;
                continue;
            }
            let replacement = "[REDACTED:secret]";
            let mut replaced = String::with_capacity(out.len());
            replaced.push_str(&out[..val_start]);
            replaced.push_str(replacement);
            replaced.push_str(&out[val_start + val_len..]);
            out = replaced;
            search_from = val_start + replacement.len();
            count += 1;
        }
    }

    (out, count)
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
            let folded: Vec<char> = line_chars[j].1.to_lowercase().collect();
            if matched_len + folded.len() > pat_chars.len()
                || pat_chars[matched_len..matched_len + folded.len()] != folded[..]
            {
                ok = false;
                break;
            }
            matched_len += folded.len();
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

    for raw_line in snapshot.lines() {
        let mut line = raw_line.to_string();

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
        let (sanitized_snapshot, masked_regions) =
            redact_sensitive_snapshot(raw_snapshot, custom_patterns);
        Self {
            target_window: target_window.into(),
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
