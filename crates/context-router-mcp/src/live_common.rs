//! Shared internal helpers for live DNS-pinned L2 and L3 HTTP clients.

use crate::privacy::redact_sensitive_snapshot;
use jarvis_hotkey_abort::AbortSignal;
use std::time::Duration;

/// Maximum raw error-body bytes inspected for redaction before truncating to 256 chars.
const MAX_ERROR_SNIPPET_SCAN_BYTES: usize = 2048;

/// Maximum characters emitted in sanitized HTTP error snippets.
const MAX_ERROR_SNIPPET_CHARS: usize = 256;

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

pub(crate) async fn wait_for_abort(abort_signal: &AbortSignal) {
    while !abort_signal.is_aborted() {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Sanitize and redact an upstream HTTP error body snippet.
///
/// Redacts built-in secret patterns, caller `custom_mask_patterns`, and any
/// literal occurrence of the caller's `api_key` before truncating cleanly on a
/// UTF-8 character boundary to [`MAX_ERROR_SNIPPET_CHARS`] characters.
pub(crate) fn sanitize_error_snippet(
    raw: &[u8],
    custom_mask_patterns: &[&str],
    api_key: Option<&str>,
) -> String {
    let bounded = &raw[..raw.len().min(MAX_ERROR_SNIPPET_SCAN_BYTES)];
    let decoded = String::from_utf8_lossy(bounded);
    let key_scrubbed = match api_key.map(str::trim).filter(|k| !k.is_empty()) {
        Some(key) => decoded.replace(key, "[REDACTED]"),
        None => decoded.into_owned(),
    };
    let (redacted, _) = redact_sensitive_snapshot(&key_scrubbed, custom_mask_patterns);
    redacted
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_ERROR_SNIPPET_CHARS)
        .collect::<String>()
        .trim()
        .to_string()
}
