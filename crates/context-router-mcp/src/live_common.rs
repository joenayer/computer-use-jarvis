//! Shared internal helpers for live DNS-pinned L2 and L3 HTTP clients.

use crate::l2_stream::is_invisible_tag_char;
use crate::privacy::redact_sensitive_snapshot;
use jarvis_hotkey_abort::AbortSignal;
use std::time::Duration;

/// Maximum raw error-body bytes inspected for redaction before truncating to 256 chars.
const MAX_ERROR_SNIPPET_SCAN_BYTES: usize = 2048;

/// Extra bounded scan padding (up to 512 bytes) added when a caller `api_key` is present so
/// a literal key straddling [`MAX_ERROR_SNIPPET_SCAN_BYTES`] is still matched and redacted.
const MAX_API_KEY_STRADDLE_PAD_BYTES: usize = 512;

/// Maximum characters emitted in sanitized HTTP error snippets.
const MAX_ERROR_SNIPPET_CHARS: usize = 256;

/// Upper bound on reading a non-2xx HTTP error response body snippet.
pub(crate) const MAX_ERROR_BODY_READ_TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) fn validate_bearer_api_key(layer: &str, raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{layer} API key must not be empty"));
    }
    if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("bearer "))
    {
        return Err(format!("{layer} API key must omit the `Bearer ` prefix"));
    }
    if !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(format!(
            "{layer} API key contains forbidden whitespace or control characters"
        ));
    }
    Ok(trimmed.to_string())
}

/// Poll `abort_signal` every 20 ms until triggered; paired with `biased;` in `tokio::select!`
/// so an already-triggered signal resolves immediately without sleeping.
pub(crate) async fn wait_for_abort(abort_signal: &AbortSignal) {
    while !abort_signal.is_aborted() {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Compute the remaining time budget for a single network step against an overall wall-clock deadline.
pub(crate) fn remaining_budget(
    deadline: tokio::time::Instant,
    step_timeout: Duration,
) -> Option<Duration> {
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        None
    } else {
        Some(step_timeout.min(remaining))
    }
}

/// Read and sanitize the first chunk of a non-2xx HTTP error body while honoring
/// `abort_signal`, the overall `deadline`, and `read_timeout.min(MAX_ERROR_BODY_READ_TIMEOUT)`.
///
/// Returns `None` if `abort_signal` fired before or while reading the error body.
pub(crate) async fn read_http_error_snippet(
    response: &mut reqwest::Response,
    deadline: tokio::time::Instant,
    read_timeout: Duration,
    custom_mask_patterns: &[&str],
    api_key: Option<&str>,
    abort_signal: &AbortSignal,
) -> Option<String> {
    if abort_signal.is_aborted() {
        return None;
    }
    let mut err_snippet = String::new();
    let max_err_timeout = read_timeout.min(MAX_ERROR_BODY_READ_TIMEOUT);
    if let Some(err_budget) = remaining_budget(deadline, max_err_timeout) {
        let err_chunk = tokio::select! {
            biased;
            () = wait_for_abort(abort_signal) => return None,
            res = tokio::time::timeout(err_budget, response.chunk()) => res.ok(),
        };
        if let Some(Ok(Some(chunk))) = err_chunk {
            err_snippet = sanitize_error_snippet(&chunk, custom_mask_patterns, api_key);
        }
    }
    if abort_signal.is_aborted() {
        return None;
    }
    Some(err_snippet)
}

fn decode_bounded_prefix(raw: &[u8]) -> String {
    let bounded = &raw[..raw.len().min(MAX_ERROR_SNIPPET_SCAN_BYTES)];
    String::from_utf8_lossy(bounded).into_owned()
}

/// Trim a trailing incomplete UTF-8 multi-byte sequence (1–3 bytes) caused by
/// slicing a byte buffer at a fixed byte cap so `String::from_utf8_lossy` does
/// not synthesize a trailing `\u{FFFD}` that would defeat prefix redaction.
fn trim_trailing_incomplete_utf8(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    if len == 0 {
        return bytes;
    }
    let mut lead_idx = len - 1;
    let mut steps = 0usize;
    while lead_idx > 0 && steps < 3 && (bytes[lead_idx] & 0xC0) == 0x80 {
        lead_idx -= 1;
        steps += 1;
    }
    let lead = bytes[lead_idx];
    let expected_len = if lead < 0x80 {
        1
    } else if (lead & 0xE0) == 0xC0 {
        2
    } else if (lead & 0xF0) == 0xE0 {
        3
    } else if (lead & 0xF8) == 0xF0 {
        4
    } else {
        return bytes;
    };
    if len - lead_idx < expected_len {
        &bytes[..lead_idx]
    } else {
        bytes
    }
}

fn floor_utf8_boundary(s: &str, max_bytes: usize) -> usize {
    let mut cut = max_bytes.min(s.len());
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

/// Redact every literal or invisible-char-obfuscated occurrence of `key`
/// starting within the first [`MAX_ERROR_SNIPPET_SCAN_BYTES`] bytes of `raw`,
/// using up to [`MAX_API_KEY_STRADDLE_PAD_BYTES`] extra bytes strictly as
/// lookahead so straddling keys are redacted while bytes originating past the
/// 2048-byte window are never emitted. If `raw` is truncated at `scan_limit`
/// mid-key, any trailing proper prefix of `key` starting before the 2048-byte
/// cutoff is also redacted.
fn scrub_api_key_with_lookahead(raw: &[u8], key: &str) -> String {
    if key.is_empty() {
        return decode_bounded_prefix(raw);
    }
    let scan_limit = MAX_ERROR_SNIPPET_SCAN_BYTES.saturating_add(MAX_API_KEY_STRADDLE_PAD_BYTES);
    let truncated_at_scan_limit = raw.len() >= scan_limit;
    let raw_bounded = &raw[..raw.len().min(scan_limit)];
    let bounded = if truncated_at_scan_limit {
        trim_trailing_incomplete_utf8(raw_bounded)
    } else {
        raw_bounded
    };
    let decoded = String::from_utf8_lossy(bounded);
    let base_cutoff = floor_utf8_boundary(&decoded, MAX_ERROR_SNIPPET_SCAN_BYTES);

    // Strip invisible/tag/filler chars before scanning while preserving the exact
    // 2048-byte origin cutoff so keys obfuscated with invisible chars and straddling
    // byte 2048 are matched and redacted without leaking lookahead bytes.
    let mut stripped = String::with_capacity(decoded.len());
    let mut stripped_base_cutoff = 0usize;
    for (orig_idx, ch) in decoded.char_indices() {
        if !is_invisible_tag_char(ch) {
            stripped.push(ch);
            if orig_idx < base_cutoff {
                stripped_base_cutoff = stripped.len();
            }
        }
    }

    let mut out = String::with_capacity(stripped_base_cutoff);
    let mut pos = 0usize;
    while pos < stripped_base_cutoff {
        if let Some(rel) = stripped[pos..].find(key) {
            let match_start = pos + rel;
            if match_start < stripped_base_cutoff {
                out.push_str(&stripped[pos..match_start]);
                out.push_str("[REDACTED]");
                pos = match_start + key.len();
                continue;
            }
        }

        if truncated_at_scan_limit && key.len() > 1 {
            let raw_min_start = stripped
                .len()
                .saturating_sub(key.len().saturating_sub(1))
                .max(pos);
            if raw_min_start < stripped_base_cutoff {
                let min_start = floor_utf8_boundary(&stripped, raw_min_start).max(pos);
                let mut prefix_start = None;
                for (rel, _) in stripped[min_start..stripped_base_cutoff].char_indices() {
                    let candidate = min_start + rel;
                    let suffix = &stripped[candidate..];
                    if !suffix.is_empty() && suffix.len() < key.len() && key.starts_with(suffix) {
                        prefix_start = Some(candidate);
                        break;
                    }
                }
                if let Some(start) = prefix_start {
                    out.push_str(&stripped[pos..start]);
                    out.push_str("[REDACTED]");
                    break;
                }
            }
        }

        out.push_str(&stripped[pos..stripped_base_cutoff]);
        break;
    }
    out
}

/// Sanitize and redact an upstream HTTP error body snippet.
///
/// Scans at most the first [`MAX_ERROR_SNIPPET_SCAN_BYTES`] (2048) raw bytes—using up to
/// [`MAX_API_KEY_STRADDLE_PAD_BYTES`] (512) extra bytes strictly as lookahead when `api_key`
/// is set so a literal or invisible-char-obfuscated key straddling the 2048-byte boundary
/// (or a trailing proper prefix truncated at `scan_limit`) is still redacted without
/// emitting bytes past 2048—to bound CPU/memory on adversarial error bodies, redacts
/// built-in secret patterns, caller `custom_mask_patterns`, and any literal or obfuscated
/// occurrence of `api_key`, strips invisible/bidi/filler formatting characters and maps
/// remaining control characters to ASCII spaces, then truncates cleanly on a UTF-8
/// character boundary to [`MAX_ERROR_SNIPPET_CHARS`] characters.
pub(crate) fn sanitize_error_snippet(
    raw: &[u8],
    custom_mask_patterns: &[&str],
    api_key: Option<&str>,
) -> String {
    let trimmed_key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let key_scrubbed = match trimmed_key {
        Some(key) => scrub_api_key_with_lookahead(raw, key),
        None => decode_bounded_prefix(raw),
    };
    let (redacted, _) = match trimmed_key {
        Some(key) => {
            let mut effective_patterns = Vec::with_capacity(custom_mask_patterns.len() + 1);
            effective_patterns.extend_from_slice(custom_mask_patterns);
            effective_patterns.push(key);
            redact_sensitive_snapshot(&key_scrubbed, &effective_patterns)
        }
        None => redact_sensitive_snapshot(&key_scrubbed, custom_mask_patterns),
    };
    redacted
        .chars()
        .filter(|&c| !is_invisible_tag_char(c))
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_ERROR_SNIPPET_CHARS)
        .collect::<String>()
        .trim()
        .to_string()
}
