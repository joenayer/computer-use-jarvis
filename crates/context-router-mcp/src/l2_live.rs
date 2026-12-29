//! Live DNS-pinned OpenAI-compatible SSE streaming client for the L2 RIL layer.
//!
//! Bridges any fast non-reasoning `/v1/chat/completions` (`stream: true`) endpoint
//! directly into [`SseRilAccumulator`] while enforcing:
//! - DNS-pinned IP validation at connect time via [`resolve_and_pin_endpoint_with_timeout`]
//!   and [`build_pinned_http_client`] (no redirects, no proxy bypass, SSRF/rebinding blocked).
//! - Automatic privacy redaction and `<untrusted_snapshot>` prompt framing via
//!   [`build_ril_chat_request`].
//! - Redacted `Debug` and `#[serde(skip_serializing)]` on `api_key`, with strict
//!   Bearer token hygiene (no whitespace, control chars, or duplicate `Bearer ` prefix).
//! - Bounded wire consumption (`max_sse_bytes`, default 256 KiB) and lock-free
//!   [`AbortSignal`] cancellation before connect and between every streamed chunk.

use crate::grounding::VisibleControl;
use crate::l2_stream::{L2StreamEvent, SseRilAccumulator, build_ril_chat_request};
use crate::live_common::{
    read_http_error_snippet, record_chunk_progress, remaining_budget, validate_bearer_api_key,
    wait_for_abort,
};
use crate::mcp_client::build_pinned_http_client;
use crate::url_resolver::resolve_and_pin_endpoint_with_timeout;
use jarvis_hotkey_abort::AbortSignal;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;

/// Default connect timeout for live L2 SSE endpoints.
pub const DEFAULT_L2_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Default per-chunk / response read timeout for live L2 SSE streams.
pub const DEFAULT_L2_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Default overall wall-clock duration cap for a single L2 SSE turn.
pub const DEFAULT_MAX_STREAM_DURATION: Duration = Duration::from_secs(60);

/// Default maximum outbound HTTP request bytes allowed per L2 turn (512 KiB).
pub const DEFAULT_MAX_L2_REQUEST_BYTES: usize = 512 * 1024;

/// Default maximum total SSE response bytes accepted per L2 turn (256 KiB).
pub const DEFAULT_MAX_SSE_BYTES: usize = 256 * 1024;

/// Maximum buffered UTF-8 bytes allowed in a single incomplete SSE line before failing closed.
pub const MAX_SSE_LINE_BUFFER_BYTES: usize = 32 * 1024;

const fn default_max_l2_request_bytes() -> usize {
    DEFAULT_MAX_L2_REQUEST_BYTES
}

/// Validated configuration for [`L2LiveClient`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct L2ClientConfig {
    pub endpoint_url: String,
    pub model: String,
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    pub max_stream_duration: Duration,
    #[serde(default = "default_max_l2_request_bytes")]
    pub max_request_bytes: usize,
    pub max_sse_bytes: usize,
}

impl fmt::Debug for L2ClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("L2ClientConfig")
            .field("endpoint_url", &self.endpoint_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("max_stream_duration", &self.max_stream_duration)
            .field("max_request_bytes", &self.max_request_bytes)
            .field("max_sse_bytes", &self.max_sse_bytes)
            .finish()
    }
}

/// Errors produced by [`L2LiveClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum L2LiveError {
    InvalidConfig(String),
    Aborted,
    Transport(String),
    HttpStatus(u16, String),
    RequestTooLarge { size: usize, limit: usize },
    StreamTooLarge { received: usize, limit: usize },
}

impl fmt::Display for L2LiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid L2 client config: {msg}"),
            Self::Aborted => write!(f, "L2 stream aborted by kill switch"),
            Self::Transport(msg) => write!(f, "L2 transport error: {msg}"),
            Self::HttpStatus(code, body) => write!(f, "L2 endpoint returned HTTP {code}: {body}"),
            Self::RequestTooLarge { size, limit } => {
                write!(f, "L2 request exceeded max size ({size} > {limit} bytes)")
            }
            Self::StreamTooLarge { received, limit } => {
                write!(
                    f,
                    "L2 SSE stream exceeded max size ({received} > {limit} bytes)"
                )
            }
        }
    }
}

impl std::error::Error for L2LiveError {}

fn validate_api_key(raw: &str) -> Result<String, L2LiveError> {
    validate_bearer_api_key("L2", raw).map_err(L2LiveError::InvalidConfig)
}

impl L2ClientConfig {
    /// Construct a validated L2 client configuration with safe defaults.
    pub fn new(
        endpoint_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Result<Self, L2LiveError> {
        let endpoint_url = endpoint_url.into().trim().to_string();
        let model = model.into().trim().to_string();
        if endpoint_url.is_empty() {
            return Err(L2LiveError::InvalidConfig(
                "L2 endpoint_url must not be empty".to_string(),
            ));
        }
        if model.is_empty() {
            return Err(L2LiveError::InvalidConfig(
                "L2 model must not be empty".to_string(),
            ));
        }
        Ok(Self {
            endpoint_url,
            model,
            api_key: None,
            connect_timeout: DEFAULT_L2_CONNECT_TIMEOUT,
            read_timeout: DEFAULT_L2_READ_TIMEOUT,
            max_stream_duration: DEFAULT_MAX_STREAM_DURATION,
            max_request_bytes: DEFAULT_MAX_L2_REQUEST_BYTES,
            max_sse_bytes: DEFAULT_MAX_SSE_BYTES,
        })
    }

    /// Attach a validated Bearer API key (omitting the `Bearer ` prefix).
    pub fn with_api_key(mut self, api_key: impl AsRef<str>) -> Result<Self, L2LiveError> {
        self.api_key = Some(validate_api_key(api_key.as_ref())?);
        Ok(self)
    }
}

/// DNS-pinned live HTTP streaming client for L2 RIL compilation.
pub struct L2LiveClient {
    config: L2ClientConfig,
    http: reqwest::Client,
}

impl fmt::Debug for L2LiveClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("L2LiveClient")
            .field("config", &self.config)
            .finish()
    }
}

impl L2LiveClient {
    /// Validate the endpoint URL, resolve and pin its DNS addresses against
    /// SSRF/DNS-rebinding, and construct a redirect-free pinned HTTP client.
    pub async fn connect(mut config: L2ClientConfig) -> Result<Self, L2LiveError> {
        config.endpoint_url = config.endpoint_url.trim().to_string();
        if config.endpoint_url.is_empty() {
            return Err(L2LiveError::InvalidConfig(
                "L2 endpoint_url must not be empty".to_string(),
            ));
        }
        config.model = config.model.trim().to_string();
        if config.model.is_empty() {
            return Err(L2LiveError::InvalidConfig(
                "L2 model must not be empty".to_string(),
            ));
        }
        if config.max_request_bytes == 0 {
            return Err(L2LiveError::InvalidConfig(
                "max_request_bytes must be >= 1".to_string(),
            ));
        }
        if config.max_sse_bytes == 0 {
            return Err(L2LiveError::InvalidConfig(
                "max_sse_bytes must be >= 1".to_string(),
            ));
        }
        if config.connect_timeout.is_zero() {
            return Err(L2LiveError::InvalidConfig(
                "connect_timeout must be > 0".to_string(),
            ));
        }
        if config.read_timeout.is_zero() {
            return Err(L2LiveError::InvalidConfig(
                "read_timeout must be > 0".to_string(),
            ));
        }
        if config.max_stream_duration.is_zero() {
            return Err(L2LiveError::InvalidConfig(
                "max_stream_duration must be > 0".to_string(),
            ));
        }
        if let Some(ref key) = config.api_key {
            config.api_key = Some(validate_api_key(key)?);
        }
        let pinned =
            resolve_and_pin_endpoint_with_timeout(&config.endpoint_url, config.connect_timeout)
                .await
                .map_err(|e| L2LiveError::Transport(format!("DNS pinning failed: {e}")))?;
        let http = build_pinned_http_client(&pinned, config.connect_timeout, config.read_timeout)
            .map_err(|e| L2LiveError::Transport(e.to_string()))?;
        Ok(Self { config, http })
    }

    #[must_use]
    pub const fn config(&self) -> &L2ClientConfig {
        &self.config
    }

    /// Stream an L2 RIL completion and collect all verified [`L2StreamEvent`]s.
    pub async fn stream_ril_events(
        &self,
        utterance: &str,
        raw_snapshot: &str,
        controls: &[VisibleControl],
        custom_mask_patterns: &[&str],
        abort_signal: &AbortSignal,
    ) -> Result<Vec<L2StreamEvent>, L2LiveError> {
        self.stream_ril_with_callback(
            utterance,
            raw_snapshot,
            controls,
            custom_mask_patterns,
            abort_signal,
            |_| {},
        )
        .await
    }

    /// Stream an L2 RIL completion, invoking `on_event` incrementally as SSE
    /// lines arrive and aborting immediately if `abort_signal` fires.
    pub async fn stream_ril_with_callback<F>(
        &self,
        utterance: &str,
        raw_snapshot: &str,
        controls: &[VisibleControl],
        custom_mask_patterns: &[&str],
        abort_signal: &AbortSignal,
        mut on_event: F,
    ) -> Result<Vec<L2StreamEvent>, L2LiveError>
    where
        F: FnMut(&L2StreamEvent),
    {
        if abort_signal.is_aborted() {
            return Err(L2LiveError::Aborted);
        }

        let payload = build_ril_chat_request(
            &self.config.model,
            utterance,
            raw_snapshot,
            custom_mask_patterns,
        );
        let body_bytes = serde_json::to_vec(&payload)
            .map_err(|e| L2LiveError::Transport(format!("failed to serialize request: {e}")))?;
        if body_bytes.len() > self.config.max_request_bytes {
            return Err(L2LiveError::RequestTooLarge {
                size: body_bytes.len(),
                limit: self.config.max_request_bytes,
            });
        }

        let mut req = self
            .http
            .post(&self.config.endpoint_url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .body(body_bytes);
        if let Some(ref key) = self.config.api_key {
            req = req.bearer_auth(key);
        }

        let deadline = tokio::time::Instant::now() + self.config.max_stream_duration;

        let send_budget =
            remaining_budget(deadline, self.config.read_timeout).ok_or_else(|| {
                L2LiveError::Transport("L2 stream exceeded max_stream_duration".to_string())
            })?;
        let mut response = tokio::select! {
            biased;
            () = wait_for_abort(abort_signal) => return Err(L2LiveError::Aborted),
            res = tokio::time::timeout(send_budget, req.send()) => {
                res.map_err(|_| L2LiveError::Transport("L2 request timed out".to_string()))?
                    .map_err(|e| L2LiveError::Transport(format!("L2 request failed: {}", e.without_url())))?
            }
        };

        if abort_signal.is_aborted() {
            return Err(L2LiveError::Aborted);
        }

        let status = response.status();
        if !status.is_success() {
            let err_snippet = read_http_error_snippet(
                &mut response,
                deadline,
                self.config.read_timeout,
                custom_mask_patterns,
                self.config.api_key.as_deref(),
                abort_signal,
            )
            .await
            .ok_or(L2LiveError::Aborted)?;
            return Err(L2LiveError::HttpStatus(status.as_u16(), err_snippet));
        }

        if let Some(content_len) = response.content_length()
            && content_len > self.config.max_sse_bytes as u64
        {
            return Err(L2LiveError::StreamTooLarge {
                received: usize::try_from(content_len).unwrap_or(usize::MAX),
                limit: self.config.max_sse_bytes,
            });
        }

        let mut acc = SseRilAccumulator::with_controls(controls.to_vec());
        let mut collected = Vec::new();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut total_bytes: usize = 0;
        let mut empty_chunks: usize = 0;
        let mut reached_done = false;
        let mut pending_cr = false;

        let mut flush_line = |line_buf: &mut Vec<u8>,
                              acc: &mut SseRilAccumulator,
                              collected: &mut Vec<L2StreamEvent>,
                              reached_done: &mut bool|
         -> Result<(), L2LiveError> {
            if abort_signal.is_aborted() {
                return Err(L2LiveError::Aborted);
            }
            let line = String::from_utf8_lossy(line_buf);
            let events = acc.push_sse_line(&line);
            line_buf.clear();
            for ev in events {
                if abort_signal.is_aborted() {
                    return Err(L2LiveError::Aborted);
                }
                let is_done = matches!(ev, L2StreamEvent::Done);
                on_event(&ev);
                if abort_signal.is_aborted() {
                    return Err(L2LiveError::Aborted);
                }
                collected.push(ev);
                if is_done {
                    *reached_done = true;
                }
            }
            Ok(())
        };

        loop {
            let Some(chunk_budget) = remaining_budget(deadline, self.config.read_timeout) else {
                return Err(L2LiveError::Transport(
                    "L2 stream exceeded max_stream_duration".to_string(),
                ));
            };
            let next_chunk = tokio::select! {
                biased;
                () = wait_for_abort(abort_signal) => return Err(L2LiveError::Aborted),
                res = tokio::time::timeout(chunk_budget, response.chunk()) => {
                    res.map_err(|_| L2LiveError::Transport("L2 SSE stream read timed out".to_string()))?
                        .map_err(|e| L2LiveError::Transport(format!("L2 SSE read error: {}", e.without_url())))?
                }
            };
            let Some(chunk) = next_chunk else {
                break;
            };
            if abort_signal.is_aborted() {
                return Err(L2LiveError::Aborted);
            }
            if !record_chunk_progress(&mut empty_chunks, chunk.len()) {
                return Err(L2LiveError::Transport(
                    "L2 SSE stream yielded too many consecutive empty chunks".to_string(),
                ));
            }
            if chunk.is_empty() {
                continue;
            }
            total_bytes = total_bytes.saturating_add(chunk.len());
            if total_bytes > self.config.max_sse_bytes {
                return Err(L2LiveError::StreamTooLarge {
                    received: total_bytes,
                    limit: self.config.max_sse_bytes,
                });
            }

            for &b in &chunk {
                if pending_cr {
                    pending_cr = false;
                    if b == b'\n' {
                        continue;
                    }
                }
                if b == b'\r' {
                    flush_line(&mut line_buf, &mut acc, &mut collected, &mut reached_done)?;
                    pending_cr = true;
                    if reached_done {
                        break;
                    }
                } else if b == b'\n' {
                    flush_line(&mut line_buf, &mut acc, &mut collected, &mut reached_done)?;
                    if reached_done {
                        break;
                    }
                } else {
                    if line_buf.len() >= MAX_SSE_LINE_BUFFER_BYTES {
                        if abort_signal.is_aborted() {
                            return Err(L2LiveError::Aborted);
                        }
                        return Err(L2LiveError::StreamTooLarge {
                            received: line_buf.len() + 1,
                            limit: MAX_SSE_LINE_BUFFER_BYTES,
                        });
                    }
                    line_buf.push(b);
                }
            }

            if reached_done {
                break;
            }
        }

        if abort_signal.is_aborted() {
            return Err(L2LiveError::Aborted);
        }

        if !reached_done && !line_buf.is_empty() {
            flush_line(&mut line_buf, &mut acc, &mut collected, &mut reached_done)?;
        }

        if !reached_done {
            return Err(L2LiveError::Transport(
                "L2 SSE stream ended before [DONE]".to_string(),
            ));
        }

        Ok(collected)
    }
}
