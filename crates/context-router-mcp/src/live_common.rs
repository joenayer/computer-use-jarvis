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

/// Sanitize and redact an upstream HTTP error body snippet.
///
/// Scans at most the first [`MAX_ERROR_SNIPPET_SCAN_BYTES`] (2048) raw bytes—plus up to
/// [`MAX_API_KEY_STRADDLE_PAD_BYTES`] (512) extra bytes when `api_key` is set so a key
/// straddling the 2048-byte boundary is still redacted—to bound CPU/memory on adversarial
/// error bodies, redacts built-in secret patterns, caller `custom_mask_patterns`, and any
/// literal occurrence of `api_key`, strips invisible/bidi formatting characters and maps
/// remaining control characters to ASCII spaces, then truncates cleanly on a UTF-8 character
/// boundary to [`MAX_ERROR_SNIPPET_CHARS`] characters.
pub(crate) fn sanitize_error_snippet(
    raw: &[u8],
    custom_mask_patterns: &[&str],
    api_key: Option<&str>,
) -> String {
    let trimmed_key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let straddle_pad = trimmed_key.map_or(0, |k| k.len().min(MAX_API_KEY_STRADDLE_PAD_BYTES));
    let scan_limit = MAX_ERROR_SNIPPET_SCAN_BYTES.saturating_add(straddle_pad);
    let bounded = &raw[..raw.len().min(scan_limit)];
    let decoded = String::from_utf8_lossy(bounded);
    let key_scrubbed = match trimmed_key {
        Some(key) => decoded.replace(key, "[REDACTED]"),
        None => decoded.into_owned(),
    };
    let (redacted, _) = redact_sensitive_snapshot(&key_scrubbed, custom_mask_patterns);
    redacted
        .chars()
        .filter(|&c| !is_invisible_tag_char(c))
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_ERROR_SNIPPET_CHARS)
        .collect::<String>()
        .trim()
        .to_string()
}
