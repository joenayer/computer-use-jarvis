//! Live voice daemon runtime wiring:
//! - Multi-turn voice confirmation state machine (TTL + focus-shift + DOM content hash TOCTOU + one-shot token)
//! - Live DNS-pinned L2 streaming RIL fallback (`L2RilPlanner` / `LiveL2RilPlanner`)
//! - Zero-vision-token MCP delta-context provider (`McpContextProvider`)
//! - Bounded tick/daemon runner with graceful shutdown and structured telemetry.

use crate::live_session::{LiveVoicePipeline, VoicePollResult};
use crate::orchestrator::{AsyncPostCapture, OrchestratorOutcome, PostCaptureFuture, TurnInput};
use jarvis_audio_stt::SttBackend;
use jarvis_audio_stt::capture::AudioCaptureSource;
use jarvis_context_router_mcp::grounding::{VisibleControl, parse_snapshot_controls};
use jarvis_context_router_mcp::l2_live::L2LiveClient;
use jarvis_context_router_mcp::l2_stream::L2StreamEvent;
use jarvis_context_router_mcp::l3_batch::{L3BatchPlan, L3BatchPreScan, compile_verified_l3_batch};
use jarvis_context_router_mcp::l3_live::L3LiveClient;
use jarvis_context_router_mcp::mcp_client::{McpToolOutput, McpTransport};
use jarvis_context_router_mcp::privacy::{FirstFramePreview, redact_sensitive_snapshot};
use jarvis_context_router_mcp::safety::{
    ConfirmationChallenge, SafetyVerdict, TargetUiContext, evaluate_tool_call,
};
use jarvis_context_router_mcp::streaming::{TranscriptChunk, contains_barge_in};
use jarvis_context_router_mcp::verifier::{FocusExpectation, UiFrameSnapshot};
use jarvis_context_router_mcp::{DeltaContext, McpToolCall};
use jarvis_hotkey_abort::AbortSignal;
use jarvis_hotkey_abort::global_hotkey::OsHotkeyDriver;
use jarvis_hud_overlay::StopReceipt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Default TTL (ms) for a pending voice confirmation challenge.
pub const DEFAULT_CONFIRMATION_TTL_MS: u64 = 15_000;
/// Minimum allowed confirmation TTL (ms).
pub const MIN_CONFIRMATION_TTL_MS: u64 = 1_000;
/// Maximum allowed confirmation TTL (ms).
pub const MAX_CONFIRMATION_TTL_MS: u64 = 60_000;
/// Default cap on L2-planned actions executed in a single turn.
pub const DEFAULT_MAX_L2_ACTIONS_PER_TURN: usize = 8;
/// Hard ceiling on L2-planned actions per turn.
pub const MAX_ALLOWED_L2_ACTIONS_PER_TURN: usize = 16;
/// Hard byte cap on a single live ARIA/text snapshot returned by MCP.
pub const MAX_LIVE_SNAPSHOT_BYTES: usize = 256 * 1024;
/// Maximum number of queued mid-task voice steering utterances.
pub const MAX_STEER_QUEUE: usize = 8;
/// Maximum UTF-8 byte length of a single mid-task voice steer utterance.
pub const MAX_STEER_UTTERANCE_BYTES: usize = 512;
/// Maximum consecutive mid-task voice steers permitted within a single turn.
pub const DEFAULT_MAX_STEERS_PER_TURN: usize = 3;

/// Thread-safe, bounded queue allowing live voice input to steer or barge-in
/// on an active multi-step L2 plan between steps.
#[derive(Debug, Clone, Default)]
pub struct VoiceSteerQueue {
    inner: Arc<Mutex<VecDeque<String>>>,
}

impl VoiceSteerQueue {
    /// Create a new empty [`VoiceSteerQueue`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate, sanitize, and enqueue a mid-task voice steering utterance.
    /// Fails closed on oversized raw input, control characters (before trimming),
    /// blank input, or when the queue has reached [`MAX_STEER_QUEUE`].
    pub fn push(&self, utterance: impl AsRef<str>) -> Result<(), String> {
        let raw = utterance.as_ref();
        if raw.len() > MAX_STEER_UTTERANCE_BYTES {
            return Err(format!(
                "steer utterance ({} bytes) exceeds limit ({MAX_STEER_UTTERANCE_BYTES} bytes)",
                raw.len()
            ));
        }
        if raw.chars().any(char::is_control) {
            return Err("steer utterance must not contain control characters".to_string());
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("steer utterance must not be empty".to_string());
        }
        let mut queue = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if queue.len() >= MAX_STEER_QUEUE {
            return Err(format!(
                "voice steer queue full (max {MAX_STEER_QUEUE} pending utterances)"
            ));
        }
        queue.push_back(trimmed.to_string());
        Ok(())
    }

    /// Pop the next queued mid-task steer utterance in FIFO order.
    #[must_use]
    pub fn pop(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
    }

    /// Number of currently queued mid-task steer utterances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` when no mid-task steer utterances are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Discard all queued mid-task steer utterances.
    pub fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// Deterministic 64-bit FNV-1a content hash for snapshot change and TOCTOU
/// detection (distinguishes same-length DOM mutations unlike `len:N`).
#[must_use]
pub fn snapshot_content_hash(raw_snapshot: &str) -> String {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    for byte in raw_snapshot.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("fnv1a64:{hash:016x}")
}

/// Validated runtime limits for [`JarvisDaemon`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonConfig {
    pub confirmation_ttl_ms: u64,
    pub max_l2_actions_per_turn: usize,
}

impl DaemonConfig {
    /// Construct a validated [`DaemonConfig`] enforcing strict bounds on
    /// confirmation expiry and L2 action fan-out.
    pub fn new(confirmation_ttl_ms: u64, max_l2_actions_per_turn: usize) -> Result<Self, String> {
        if !(MIN_CONFIRMATION_TTL_MS..=MAX_CONFIRMATION_TTL_MS).contains(&confirmation_ttl_ms) {
            return Err(format!(
                "confirmation_ttl_ms must be in {MIN_CONFIRMATION_TTL_MS}..={MAX_CONFIRMATION_TTL_MS}"
            ));
        }
        if !(1..=MAX_ALLOWED_L2_ACTIONS_PER_TURN).contains(&max_l2_actions_per_turn) {
            return Err(format!(
                "max_l2_actions_per_turn must be in 1..={MAX_ALLOWED_L2_ACTIONS_PER_TURN}"
            ));
        }
        Ok(Self {
            confirmation_ttl_ms,
            max_l2_actions_per_turn,
        })
    }
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            confirmation_ttl_ms: DEFAULT_CONFIRMATION_TTL_MS,
            max_l2_actions_per_turn: DEFAULT_MAX_L2_ACTIONS_PER_TURN,
        }
    }
}

/// Cumulative daemon telemetry counters.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonMetrics {
    pub ticks: u64,
    pub l1_executed: u64,
    pub l2_executed: u64,
    /// Unhandled L3 escalations returning `DaemonTurnOutcome::EscalatedL3` (e.g. `NoopL3BatchPlanner`).
    pub l3_escalated: u64,
    /// L3 escalations compiled and executed via a single compound `batch` MCP call.
    pub l3_batch_executed: u64,
    pub aborts: u64,
    pub confirmations_requested: u64,
    pub confirmations_approved: u64,
    pub confirmations_denied: u64,
    pub confirmations_expired: u64,
    pub confirmations_unrelated: u64,
    pub blocked: u64,
    /// L2/L3 planner runtime or transport errors (kept distinct from policy `blocked` counts).
    #[serde(default)]
    pub planner_errors: u64,
    pub captcha_paused: u64,
    pub mid_task_steers: u64,
}

/// Classification of a spoken response while a voice confirmation is pending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceConfirmationIntent {
    Approve,
    Deny,
    Unrelated,
}

fn normalize_voice_phrase(input: &str) -> String {
    let cleaned: String = input
        .chars()
        .map(|c| {
            if c.is_ascii_punctuation() {
                ' '
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Classify a transcript chunk for a pending irreversible-action confirmation.
///
/// Partial STT chunks (`is_final == false`) ALWAYS return `Unrelated` so an
/// irreversible action can never be approved on unstable partial audio.
/// Approval requires an exact normalized match against the challenge's
/// `expected_phrase` (e.g. `"confirm pay"`, `"confirm delete"`).
#[must_use]
pub fn classify_confirmation_intent(
    utterance: &str,
    expected_phrase: &str,
    is_final: bool,
) -> VoiceConfirmationIntent {
    if !is_final {
        return VoiceConfirmationIntent::Unrelated;
    }
    let normalized = normalize_voice_phrase(utterance);
    if normalized.is_empty() {
        return VoiceConfirmationIntent::Unrelated;
    }
    if matches!(
        normalized.as_str(),
        "cancel" | "no" | "stop" | "abort" | "never mind" | "nevermind" | "deny" | "reject"
    ) {
        return VoiceConfirmationIntent::Deny;
    }
    let expected = normalize_voice_phrase(expected_phrase);
    if !expected.is_empty() && normalized == expected {
        return VoiceConfirmationIntent::Approve;
    }
    VoiceConfirmationIntent::Unrelated
}

/// Typed L2-planned step preserving stream-level confirmation requirements so
/// `L2StreamEvent::RequireConfirmation` can never be silently downgraded.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedL2Step {
    pub call: McpToolCall,
    pub force_confirmation: bool,
}

impl PlannedL2Step {
    #[must_use]
    pub const fn compiled(call: McpToolCall) -> Self {
        Self {
            call,
            force_confirmation: false,
        }
    }

    #[must_use]
    pub const fn require_confirmation(call: McpToolCall) -> Self {
        Self {
            call,
            force_confirmation: true,
        }
    }
}

#[derive(Debug, Clone)]
enum PendingActionKind {
    VoiceUtterance(String),
    PlannedL2Plan {
        steps: Vec<PlannedL2Step>,
        ui_ctxs: Vec<Option<TargetUiContext>>,
        confirm_step_idx: usize,
        prompt: String,
    },
    L3Batch {
        batch_call: McpToolCall,
        step_count: usize,
        ui_ctx: Option<TargetUiContext>,
        summary: String,
        prompt: String,
    },
}

#[derive(Debug, Clone)]
struct PendingConfirmation {
    challenge: ConfirmationChallenge,
    kind: PendingActionKind,
    window_title: String,
    url: Option<String>,
    active_tab_id: Option<String>,
    snapshot_hash: String,
    issued_at_ms: u64,
    expires_at_ms: u64,
}

/// Async L2 RIL planner interface used when L1 reflex/grounding escalates.
pub trait L2RilPlanner: Send + Sync {
    fn plan_ril<'a>(
        &'a self,
        utterance: &'a str,
        redacted_snapshot: &'a str,
        abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>>;
}

impl L2RilPlanner for Arc<dyn L2RilPlanner> {
    fn plan_ril<'a>(
        &'a self,
        utterance: &'a str,
        redacted_snapshot: &'a str,
        abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        (**self).plan_ril(utterance, redacted_snapshot, abort_signal)
    }
}

/// Offline / L1-only planner that always returns an empty plan (falls through to L3).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopL2RilPlanner;

impl L2RilPlanner for NoopL2RilPlanner {
    fn plan_ril<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        Box::pin(async { Ok(Vec::new()) })
    }
}

/// Async L3 compound `batch` planner interface invoked when both L1 and L2 escalate.
pub trait L3BatchPlanner: Send + Sync {
    fn plan_batch<'a>(
        &'a self,
        utterance: &'a str,
        redacted_snapshot: &'a str,
        delta: &'a DeltaContext,
        abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Option<L3BatchPlan>, String>> + Send + 'a>>;
}

/// Default L3 planner that returns `Ok(None)`, preserving `DaemonTurnOutcome::EscalatedL3`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopL3BatchPlanner;

impl L3BatchPlanner for NoopL3BatchPlanner {
    fn plan_batch<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _delta: &'a DeltaContext,
        _abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Option<L3BatchPlan>, String>> + Send + 'a>> {
        Box::pin(async { Ok(None) })
    }
}

/// Live DNS-pinned OpenAI-compatible compound `batch` planner backed by [`L3LiveClient`].
#[derive(Debug)]
pub struct LiveL3BatchPlanner {
    client: L3LiveClient,
    custom_mask_patterns: Vec<String>,
}

impl LiveL3BatchPlanner {
    #[must_use]
    pub const fn new(client: L3LiveClient) -> Self {
        Self {
            client,
            custom_mask_patterns: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_mask_patterns(client: L3LiveClient, custom_mask_patterns: Vec<String>) -> Self {
        Self {
            client,
            custom_mask_patterns,
        }
    }
}

impl L3BatchPlanner for LiveL3BatchPlanner {
    fn plan_batch<'a>(
        &'a self,
        utterance: &'a str,
        redacted_snapshot: &'a str,
        delta: &'a DeltaContext,
        abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Option<L3BatchPlan>, String>> + Send + 'a>> {
        Box::pin(async move {
            let mask_refs: Vec<&str> = self
                .custom_mask_patterns
                .iter()
                .map(String::as_str)
                .collect();
            self.client
                .plan_batch(
                    utterance,
                    redacted_snapshot,
                    delta,
                    &mask_refs,
                    abort_signal,
                )
                .await
                .map(Some)
                .map_err(|err| err.to_string())
        })
    }
}

/// Live DNS-pinned OpenAI-compatible SSE RIL planner backed by [`L2LiveClient`].
#[derive(Debug)]
pub struct LiveL2RilPlanner {
    client: L2LiveClient,
    custom_mask_patterns: Vec<String>,
}

impl LiveL2RilPlanner {
    #[must_use]
    pub const fn new(client: L2LiveClient) -> Self {
        Self {
            client,
            custom_mask_patterns: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_mask_patterns(client: L2LiveClient, custom_mask_patterns: Vec<String>) -> Self {
        Self {
            client,
            custom_mask_patterns,
        }
    }
}

impl L2RilPlanner for LiveL2RilPlanner {
    fn plan_ril<'a>(
        &'a self,
        utterance: &'a str,
        redacted_snapshot: &'a str,
        abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        Box::pin(async move {
            let controls = parse_snapshot_controls(redacted_snapshot);
            let mask_refs: Vec<&str> = self
                .custom_mask_patterns
                .iter()
                .map(String::as_str)
                .collect();
            let events = self
                .client
                .stream_ril_events(
                    utterance,
                    redacted_snapshot,
                    &controls,
                    &mask_refs,
                    abort_signal,
                )
                .await
                .map_err(|err| err.to_string())?;
            let mut steps = Vec::new();
            for ev in events {
                match ev {
                    L2StreamEvent::CompiledCall { call, .. } => {
                        steps.push(PlannedL2Step::compiled(call));
                    }
                    L2StreamEvent::RequireConfirmation { call, .. } => {
                        steps.push(PlannedL2Step::require_confirmation(call));
                    }
                    L2StreamEvent::SafetyBlocked { reason, .. } => {
                        return Err(format!("L2 safety blocked: {reason}"));
                    }
                    L2StreamEvent::MalformedRil { error, .. } => {
                        return Err(format!("L2 malformed RIL: {error}"));
                    }
                    L2StreamEvent::TypingDelta { .. } | L2StreamEvent::Done => {}
                }
            }
            Ok(steps)
        })
    }
}

/// Text/ARIA-only live desktop & browser context snapshot (zero vision tokens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveContextSnapshot {
    pub window_title: String,
    pub raw_snapshot: String,
    pub url: Option<String>,
    pub active_tab_id: Option<String>,
    pub captured_at_ms: u64,
    pub vision_tokens_used: u32,
}

/// Provider for live pre-action and post-action desktop/browser snapshots.
pub trait ContextSnapshotProvider: Send {
    fn capture_before<'a>(
        &'a mut self,
        now_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<LiveContextSnapshot, String>> + Send + 'a>>;

    fn capture_after<'a>(
        &'a mut self,
        now_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<UiFrameSnapshot, String>> + Send + 'a>>;

    /// Capture both the post-action [`UiFrameSnapshot`] and optional refreshed DOM
    /// snapshot text so post-action CAPTCHA injections are detected before retry.
    fn capture_after_with_dom(&mut self, now_ms: u64) -> PostCaptureFuture<'_> {
        Box::pin(async move {
            let snap = self.capture_after(now_ms).await?;
            Ok((snap, None))
        })
    }
}

/// MCP-backed delta context provider fetching `browser_snapshot` + `desktop_observe`
/// with strictly zero vision tokens, bounded snapshot size, and fail-closed focus.
#[derive(Debug)]
pub struct McpContextProvider<T: McpTransport> {
    transport: T,
    frame_seq: u64,
}

impl<T: McpTransport> McpContextProvider<T> {
    #[must_use]
    pub const fn new(transport: T) -> Self {
        Self {
            transport,
            frame_seq: 0,
        }
    }

    async fn fetch_live(&mut self, now_ms: u64) -> Result<LiveContextSnapshot, String> {
        let snap_call = McpToolCall {
            tool: "browser_snapshot".to_string(),
            arguments: json!({"mode": "delta"}),
        };
        let snap_out = self
            .transport
            .call_tool_raw(&snap_call)
            .await
            .map_err(|err| format!("browser_snapshot failed: {err}"))?;
        if snap_out.is_error {
            return Err(format!(
                "browser_snapshot returned error: {}",
                snap_out.text
            ));
        }
        if snap_out.text.len() > MAX_LIVE_SNAPSHOT_BYTES {
            return Err(format!(
                "browser_snapshot payload ({} bytes) exceeds limit ({MAX_LIVE_SNAPSHOT_BYTES} bytes)",
                snap_out.text.len()
            ));
        }

        let (raw_snapshot, url, active_tab_id) =
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&snap_out.text) {
                let snap = parsed
                    .get("snapshot")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(&snap_out.text)
                    .to_string();
                let url = parsed
                    .get("url")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                let tab = parsed
                    .get("tab_id")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                (snap, url, tab)
            } else {
                (snap_out.text, None, None)
            };

        if raw_snapshot.len() > MAX_LIVE_SNAPSHOT_BYTES {
            return Err(format!(
                "browser_snapshot text ({} bytes) exceeds limit ({MAX_LIVE_SNAPSHOT_BYTES} bytes)",
                raw_snapshot.len()
            ));
        }

        let win_call = McpToolCall {
            tool: "desktop_observe".to_string(),
            arguments: json!({"mode": "active_window"}),
        };
        let win_out = self
            .transport
            .call_tool_raw(&win_call)
            .await
            .map_err(|err| format!("desktop_observe failed: {err}"))?;
        if win_out.is_error {
            return Err(format!("desktop_observe returned error: {}", win_out.text));
        }
        let window_title = serde_json::from_str::<serde_json::Value>(&win_out.text)
            .map_err(|err| format!("desktop_observe returned invalid JSON: {err}"))?
            .get("active_window")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .ok_or_else(|| "desktop_observe returned empty or missing active_window".to_string())?;

        Ok(LiveContextSnapshot {
            window_title,
            raw_snapshot,
            url,
            active_tab_id,
            captured_at_ms: now_ms,
            vision_tokens_used: 0,
        })
    }
}

impl<T: McpTransport> ContextSnapshotProvider for McpContextProvider<T> {
    fn capture_before<'a>(
        &'a mut self,
        now_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<LiveContextSnapshot, String>> + Send + 'a>> {
        Box::pin(async move { self.fetch_live(now_ms).await })
    }

    fn capture_after<'a>(
        &'a mut self,
        now_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<UiFrameSnapshot, String>> + Send + 'a>> {
        Box::pin(async move {
            let live = self.fetch_live(now_ms).await?;
            self.frame_seq = self.frame_seq.saturating_add(1);
            Ok(UiFrameSnapshot {
                frame_seq: self.frame_seq,
                captured_at_ms: now_ms,
                active_window: live.window_title,
                active_tab_id: live.active_tab_id,
                url: live.url,
                dom_hash: snapshot_content_hash(&live.raw_snapshot),
            })
        })
    }

    fn capture_after_with_dom(&mut self, now_ms: u64) -> PostCaptureFuture<'_> {
        Box::pin(async move {
            let live = self.fetch_live(now_ms).await?;
            self.frame_seq = self.frame_seq.saturating_add(1);
            let dom_hash = snapshot_content_hash(&live.raw_snapshot);
            let snap = UiFrameSnapshot {
                frame_seq: self.frame_seq,
                captured_at_ms: now_ms,
                active_window: live.window_title,
                active_tab_id: live.active_tab_id,
                url: live.url,
                dom_hash,
            };
            Ok((snap, Some(live.raw_snapshot)))
        })
    }
}

struct SyncDaemonPostCapture<F> {
    f: F,
    latest: Option<UiFrameSnapshot>,
}

impl<F> SyncDaemonPostCapture<F> {
    const fn new(f: F) -> Self {
        Self { f, latest: None }
    }
}

impl<F> AsyncPostCapture for SyncDaemonPostCapture<F>
where
    F: FnMut() -> UiFrameSnapshot,
{
    fn capture_post(&mut self, _before_frame_seq: u64) -> PostCaptureFuture<'_> {
        let snap = (self.f)();
        self.latest = Some(snap.clone());
        Box::pin(std::future::ready(Ok((snap, None))))
    }

    fn latest_post_context(&self) -> Option<(UiFrameSnapshot, Option<String>)> {
        self.latest.clone().map(|snap| (snap, None))
    }
}

struct LiveContextPostCapture<'p, C> {
    provider: &'p mut C,
    now_ms: u64,
    highest_seq: u64,
    post_count: u64,
    latest: Option<(UiFrameSnapshot, Option<String>)>,
}

impl<C: ContextSnapshotProvider> AsyncPostCapture for LiveContextPostCapture<'_, C> {
    fn capture_post(&mut self, before_frame_seq: u64) -> PostCaptureFuture<'_> {
        self.highest_seq = self.highest_seq.max(before_frame_seq).saturating_add(1);
        self.post_count = self.post_count.saturating_add(1);
        let target_seq = self.highest_seq;
        let post_now_ms = self
            .now_ms
            .saturating_add(self.post_count.saturating_mul(10));
        Box::pin(async move {
            let (mut snap, dom) = self.provider.capture_after_with_dom(post_now_ms).await?;
            snap.frame_seq = snap.frame_seq.max(target_seq);
            self.latest = Some((snap.clone(), dom.clone()));
            Ok((snap, dom))
        })
    }

    fn latest_post_context(&self) -> Option<(UiFrameSnapshot, Option<String>)> {
        self.latest.clone()
    }
}

fn refresh_context_from_post<PC: AsyncPostCapture + ?Sized>(
    base: &LiveContextSnapshot,
    post_capture: &PC,
) -> LiveContextSnapshot {
    let Some((snap, dom)) = post_capture.latest_post_context() else {
        return base.clone();
    };
    LiveContextSnapshot {
        window_title: snap.active_window,
        raw_snapshot: dom.unwrap_or_else(|| base.raw_snapshot.clone()),
        url: snap.url.or_else(|| base.url.clone()),
        active_tab_id: snap.active_tab_id.or_else(|| base.active_tab_id.clone()),
        captured_at_ms: base.captured_at_ms.max(snap.captured_at_ms),
        vision_tokens_used: base.vision_tokens_used,
    }
}

enum L2PlanOutcome {
    Finished(DaemonTurnOutcome),
    SteerRequested {
        steps_completed: usize,
        utterance: String,
    },
}

struct L2PlanExecution<'a> {
    plan: &'a [PlannedL2Step],
    resolved_ui_ctxs: &'a [Option<TargetUiContext>],
    prompt: &'a str,
    ctx: &'a LiveContextSnapshot,
    controls: &'a [VisibleControl],
    focus: &'a FocusExpectation,
    approved_step: Option<(usize, &'a str)>,
}

struct ApprovedL2Plan<'a> {
    steps: &'a [PlannedL2Step],
    ui_ctxs: &'a [Option<TargetUiContext>],
    confirm_step_idx: usize,
    prompt: &'a str,
    approval_token: &'a str,
    ctx: &'a LiveContextSnapshot,
    controls: &'a [VisibleControl],
    focus: &'a FocusExpectation,
}

/// Auditable per-tick outcome emitted by [`JarvisDaemon::step_tick`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DaemonTurnOutcome {
    Waiting {
        reason: String,
    },
    Aborted {
        receipt: StopReceipt,
    },
    CaptchaPaused {
        challenge: String,
    },
    AwaitingFirstFrameApproval {
        preview: FirstFramePreview,
    },
    AwaitingVoiceConfirmation {
        challenge: ConfirmationChallenge,
    },
    ConfirmationDenied,
    ConfirmationExpired {
        reason: String,
    },
    Blocked {
        reason: String,
    },
    EscalatedL3 {
        prompt: String,
        redacted_snapshot: String,
    },
    Executed {
        layer: String,
        tool: String,
        output: McpToolOutput,
    },
    L2Executed {
        steps: usize,
        last_tool: String,
    },
    L3BatchExecuted {
        steps: usize,
        summary: String,
    },
    Steered {
        steps_completed_before_steer: usize,
        steer_utterance: String,
        outcome: Box<DaemonTurnOutcome>,
    },
}

/// Build a secret-redacted [`DeltaContext`] from the active [`LiveContextSnapshot`]
/// and already-redacted semantic snapshot so L3 planners receive live window, tab,
/// and DOM delta context with zero vision tokens.
fn build_live_delta_context(ctx: &LiveContextSnapshot, redacted_snapshot: &str) -> DeltaContext {
    let tabs_summary = match (ctx.active_tab_id.as_deref(), ctx.url.as_deref()) {
        (Some(tab), Some(url)) => {
            let (redacted_url, _) = redact_sensitive_snapshot(url, &[]);
            Some(format!("tab={tab} url={redacted_url}"))
        }
        (Some(tab), None) => Some(format!("tab={tab}")),
        (None, Some(url)) => {
            let (redacted_url, _) = redact_sensitive_snapshot(url, &[]);
            Some(format!("url={redacted_url}"))
        }
        (None, None) => None,
    };
    let desktop_summary = if ctx.window_title.trim().is_empty() {
        None
    } else {
        let (redacted_title, _) = redact_sensitive_snapshot(ctx.window_title.trim(), &[]);
        Some(format!("window={redacted_title}"))
    };
    let snapshot_diff = if redacted_snapshot.trim().is_empty() {
        None
    } else {
        Some(redacted_snapshot.to_string())
    };
    DeltaContext {
        tabs_summary,
        desktop_summary,
        snapshot_diff,
    }
}

/// Resolve and validate `TargetUiContext` for an L2-planned tool call.
///
/// Fails closed (`Err`) whenever a `browser_act` click or typing action targets
/// a missing, non-integer, or out-of-range control `index` not present in
/// `controls`, preventing ungrounded actions from bypassing label/nearby-text
/// safety classification.
fn resolve_l2_ui_context(
    tool_call: &McpToolCall,
    controls: &[VisibleControl],
) -> Result<Option<TargetUiContext>, String> {
    if tool_call.tool != "browser_act" {
        return Ok(None);
    }
    let action = tool_call
        .arguments
        .get("action")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let requires_grounded_target = matches!(
        action,
        "click" | "double_click" | "right_click" | "type" | "fill"
    );
    let raw_idx = tool_call.arguments.get("index");
    let Some(idx_val) = raw_idx else {
        if requires_grounded_target {
            return Err(format!(
                "ungrounded L2 browser_act `{action}` missing target index"
            ));
        }
        return Ok(None);
    };
    let Some(idx) = idx_val.as_u64().and_then(|v| u32::try_from(v).ok()) else {
        return Err(format!(
            "ungrounded L2 browser_act `{action}` has non-u32 target index"
        ));
    };
    let Some(ctrl) = controls.iter().find(|c| c.index == idx) else {
        return Err(format!(
            "ungrounded L2 browser_act `{action}` index [{idx}] not present in visible controls"
        ));
    };
    Ok(Some(TargetUiContext {
        control_label: Some(ctrl.label.clone()),
        nearby_text: ctrl.nearby_text.clone(),
        control_role: ctrl.role.clone(),
    }))
}

/// Live Jarvis daemon coordinating voice pipeline, multi-turn confirmation
/// challenges, live L2 RIL fallback, L3 compound batch execution, and telemetry.
pub struct JarvisDaemon<
    D: OsHotkeyDriver,
    M: AudioCaptureSource,
    B: SttBackend,
    T: McpTransport,
    P: L2RilPlanner,
> {
    pipeline: LiveVoicePipeline<D, M, B, T>,
    l2_planner: P,
    l3_planner: Arc<dyn L3BatchPlanner>,
    config: DaemonConfig,
    metrics: DaemonMetrics,
    pending_confirmation: Option<PendingConfirmation>,
    steer_queue: VoiceSteerQueue,
}

impl<
    D: OsHotkeyDriver + std::fmt::Debug,
    M: AudioCaptureSource + std::fmt::Debug,
    B: SttBackend + std::fmt::Debug,
    T: McpTransport + std::fmt::Debug,
    P: L2RilPlanner + std::fmt::Debug,
> std::fmt::Debug for JarvisDaemon<D, M, B, T, P>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JarvisDaemon")
            .field("pipeline", &self.pipeline)
            .field("l2_planner", &self.l2_planner)
            .field("config", &self.config)
            .field("metrics", &self.metrics)
            .field("pending_confirmation", &self.pending_confirmation)
            .field("steer_queue", &self.steer_queue)
            .finish_non_exhaustive()
    }
}

impl<D: OsHotkeyDriver, M: AudioCaptureSource, B: SttBackend, T: McpTransport, P: L2RilPlanner>
    JarvisDaemon<D, M, B, T, P>
{
    #[must_use]
    pub fn new(
        pipeline: LiveVoicePipeline<D, M, B, T>,
        l2_planner: P,
        config: DaemonConfig,
    ) -> Self {
        Self {
            pipeline,
            l2_planner,
            l3_planner: Arc::new(NoopL3BatchPlanner),
            config,
            metrics: DaemonMetrics::default(),
            pending_confirmation: None,
            steer_queue: VoiceSteerQueue::new(),
        }
    }

    /// Attach a custom L3 compound `batch` planner for escalations that fall through L1 and L2.
    #[must_use]
    pub fn with_l3_planner(mut self, planner: Arc<dyn L3BatchPlanner>) -> Self {
        self.l3_planner = planner;
        self
    }

    /// Return a cloneable handle to this daemon's live mid-task voice steering queue.
    #[must_use]
    pub fn steer_handle(&self) -> VoiceSteerQueue {
        self.steer_queue.clone()
    }

    #[must_use]
    pub const fn pipeline(&self) -> &LiveVoicePipeline<D, M, B, T> {
        &self.pipeline
    }

    #[must_use]
    pub fn pipeline_mut(&mut self) -> &mut LiveVoicePipeline<D, M, B, T> {
        &mut self.pipeline
    }

    #[must_use]
    pub const fn metrics(&self) -> &DaemonMetrics {
        &self.metrics
    }

    #[must_use]
    pub const fn has_pending_confirmation(&self) -> bool {
        self.pending_confirmation.is_some()
    }

    fn build_before_frame(
        &mut self,
        window_title: &str,
        raw_snapshot: &str,
        url: Option<&str>,
        active_tab_id: Option<&str>,
        now_ms: u64,
    ) -> UiFrameSnapshot {
        let frame_seq = self.pipeline.next_frame_seq();
        UiFrameSnapshot {
            frame_seq,
            captured_at_ms: now_ms,
            active_window: window_title.to_string(),
            active_tab_id: active_tab_id.map(str::to_string),
            url: url.map(str::to_string),
            dom_hash: snapshot_content_hash(raw_snapshot),
        }
    }

    fn check_pending_expiry(
        &mut self,
        window_title: &str,
        raw_snapshot: &str,
        url: Option<&str>,
        active_tab_id: Option<&str>,
        now_ms: u64,
    ) -> Option<String> {
        let pending = self.pending_confirmation.as_ref()?;
        if now_ms < pending.issued_at_ms || now_ms >= pending.expires_at_ms {
            self.pending_confirmation = None;
            self.metrics.confirmations_expired =
                self.metrics.confirmations_expired.saturating_add(1);
            self.pipeline.orchestrator_mut().render_idle_hud();
            return Some("voice confirmation expired".to_string());
        }
        if pending.window_title != window_title {
            self.pending_confirmation = None;
            self.metrics.confirmations_expired =
                self.metrics.confirmations_expired.saturating_add(1);
            self.pipeline.orchestrator_mut().render_idle_hud();
            return Some("active window changed while confirmation was pending".to_string());
        }
        if pending.url.as_deref() != url {
            self.pending_confirmation = None;
            self.metrics.confirmations_expired =
                self.metrics.confirmations_expired.saturating_add(1);
            self.pipeline.orchestrator_mut().render_idle_hud();
            return Some("active URL changed while confirmation was pending".to_string());
        }
        if pending.active_tab_id.as_deref() != active_tab_id {
            self.pending_confirmation = None;
            self.metrics.confirmations_expired =
                self.metrics.confirmations_expired.saturating_add(1);
            self.pipeline.orchestrator_mut().render_idle_hud();
            return Some("active tab changed while confirmation was pending".to_string());
        }
        if pending.snapshot_hash != snapshot_content_hash(raw_snapshot) {
            self.pending_confirmation = None;
            self.metrics.confirmations_expired =
                self.metrics.confirmations_expired.saturating_add(1);
            self.pipeline.orchestrator_mut().render_idle_hud();
            return Some("page snapshot changed while confirmation was pending".to_string());
        }
        None
    }

    fn record_outcome_and_map(
        &mut self,
        outcome: OrchestratorOutcome,
        pending_kind: Option<PendingActionKind>,
        ctx: &LiveContextSnapshot,
    ) -> DaemonTurnOutcome {
        match outcome {
            OrchestratorOutcome::Aborted { receipt } => {
                self.pending_confirmation = None;
                self.steer_queue.clear();
                self.metrics.aborts = self.metrics.aborts.saturating_add(1);
                DaemonTurnOutcome::Aborted { receipt }
            }
            OrchestratorOutcome::CaptchaPaused { challenge } => {
                self.metrics.captcha_paused = self.metrics.captcha_paused.saturating_add(1);
                DaemonTurnOutcome::CaptchaPaused { challenge }
            }
            OrchestratorOutcome::AwaitingFirstFrameApproval { preview } => {
                DaemonTurnOutcome::AwaitingFirstFrameApproval { preview }
            }
            OrchestratorOutcome::Waiting { reason } => DaemonTurnOutcome::Waiting { reason },
            OrchestratorOutcome::ConfirmationRequired { challenge } => {
                let Some(kind) = pending_kind else {
                    self.metrics.confirmations_expired =
                        self.metrics.confirmations_expired.saturating_add(1);
                    self.pipeline.orchestrator_mut().render_idle_hud();
                    return DaemonTurnOutcome::ConfirmationExpired {
                        reason: "confirmation re-prompted after token consumption".to_string(),
                    };
                };
                self.pending_confirmation = Some(PendingConfirmation {
                    challenge: challenge.clone(),
                    kind,
                    window_title: ctx.window_title.clone(),
                    url: ctx.url.clone(),
                    active_tab_id: ctx.active_tab_id.clone(),
                    snapshot_hash: snapshot_content_hash(&ctx.raw_snapshot),
                    issued_at_ms: ctx.captured_at_ms,
                    expires_at_ms: ctx
                        .captured_at_ms
                        .saturating_add(self.config.confirmation_ttl_ms),
                });
                self.metrics.confirmations_requested =
                    self.metrics.confirmations_requested.saturating_add(1);
                DaemonTurnOutcome::AwaitingVoiceConfirmation { challenge }
            }
            OrchestratorOutcome::Blocked { reason } => {
                self.metrics.blocked = self.metrics.blocked.saturating_add(1);
                DaemonTurnOutcome::Blocked { reason }
            }
            OrchestratorOutcome::EscalatedL3 {
                prompt,
                redacted_snapshot,
            } => {
                self.metrics.l3_escalated = self.metrics.l3_escalated.saturating_add(1);
                DaemonTurnOutcome::EscalatedL3 {
                    prompt,
                    redacted_snapshot,
                }
            }
            OrchestratorOutcome::Executed {
                layer,
                tool,
                output,
                ..
            } => {
                if layer == "L2" {
                    self.metrics.l2_executed = self.metrics.l2_executed.saturating_add(1);
                } else {
                    self.metrics.l1_executed = self.metrics.l1_executed.saturating_add(1);
                }
                DaemonTurnOutcome::Executed {
                    layer,
                    tool,
                    output,
                }
            }
        }
    }

    /// Execute one daemon tick:
    /// 1. Poll hotkeys/audio/STT through [`LiveVoicePipeline::poll_voice_chunk`].
    /// 2. Enforce active abort latch (clearing any pending confirmation).
    /// 3. If a voice confirmation is pending, enforce TTL + focus + snapshot
    ///    content hash invariants and handle final spoken confirmation/denial.
    /// 4. Otherwise dispatch through [`JarvisOrchestrator::step_turn`], falling
    ///    back to [`L2RilPlanner`] when L1 escalates.
    ///
    /// Convenience wrapper around [`Self::step_tick_with_context`] when URL and
    /// active tab ID are not available.
    pub async fn step_tick<F>(
        &mut self,
        window_title: &str,
        raw_snapshot: &str,
        now_ms: u64,
        post_capture: F,
    ) -> Result<DaemonTurnOutcome, String>
    where
        F: FnMut() -> UiFrameSnapshot,
    {
        let ctx = LiveContextSnapshot {
            window_title: window_title.to_string(),
            raw_snapshot: raw_snapshot.to_string(),
            url: None,
            active_tab_id: None,
            captured_at_ms: now_ms,
            vision_tokens_used: 0,
        };
        self.step_tick_with_context(&ctx, post_capture).await
    }

    /// Execute a single daemon tick using a full [`LiveContextSnapshot`],
    /// threading `url` and `active_tab_id` into pre-action frames for URL-aware
    /// CAPTCHA detection and tab-aware focus verification.
    pub async fn step_tick_with_context<F>(
        &mut self,
        ctx: &LiveContextSnapshot,
        post_capture: F,
    ) -> Result<DaemonTurnOutcome, String>
    where
        F: FnMut() -> UiFrameSnapshot,
    {
        let mut sync_post = SyncDaemonPostCapture::new(post_capture);
        self.step_tick_with_async_post(ctx, &mut sync_post).await
    }

    /// Execute a single live daemon tick by capturing pre-action context via
    /// `ctx_provider.capture_before` and real post-action frames via
    /// `ctx_provider.capture_after_with_dom` with strictly monotonic `frame_seq`.
    pub async fn step_tick_live<C>(
        &mut self,
        ctx_provider: &mut C,
        now_ms: u64,
    ) -> Result<DaemonTurnOutcome, String>
    where
        C: ContextSnapshotProvider,
    {
        let before_ctx = ctx_provider.capture_before(now_ms).await?;
        self.step_tick_with_live_post(&before_ctx, ctx_provider)
            .await
    }

    /// Execute a single daemon tick using a caller-supplied pre-action context
    /// while capturing real post-action frames (including live DOM/CAPTCHA
    /// changes) via `ctx_provider.capture_after_with_dom`.
    pub async fn step_tick_with_live_post<C>(
        &mut self,
        ctx: &LiveContextSnapshot,
        ctx_provider: &mut C,
    ) -> Result<DaemonTurnOutcome, String>
    where
        C: ContextSnapshotProvider,
    {
        let mut live_post = LiveContextPostCapture {
            provider: ctx_provider,
            now_ms: ctx.captured_at_ms,
            highest_seq: self.pipeline.current_frame_seq(),
            post_count: 0,
            latest: None,
        };
        let outcome = self.step_tick_with_async_post(ctx, &mut live_post).await?;
        self.pipeline.advance_frame_seq_to(live_post.highest_seq);
        Ok(outcome)
    }

    /// Execute a single daemon tick with an async post-action snapshot provider.
    pub async fn step_tick_with_async_post<PC>(
        &mut self,
        ctx: &LiveContextSnapshot,
        post_capture: &mut PC,
    ) -> Result<DaemonTurnOutcome, String>
    where
        PC: AsyncPostCapture + ?Sized,
    {
        let window_title = ctx.window_title.as_str();
        let raw_snapshot = ctx.raw_snapshot.as_str();
        let url = ctx.url.as_deref();
        let active_tab_id = ctx.active_tab_id.as_deref();
        let now_ms = ctx.captured_at_ms;

        self.metrics.ticks = self.metrics.ticks.saturating_add(1);

        let chunk = match self.pipeline.poll_voice_chunk()? {
            VoicePollResult::Aborted => {
                self.pending_confirmation = None;
                self.steer_queue.clear();
                let aborted = self
                    .pipeline
                    .emit_aborted(window_title, raw_snapshot, now_ms)
                    .await;
                return Ok(self.record_outcome_and_map(aborted, None, ctx));
            }
            VoicePollResult::Waiting(reason) => {
                if let Some(expired_reason) = self.check_pending_expiry(
                    window_title,
                    raw_snapshot,
                    url,
                    active_tab_id,
                    now_ms,
                ) {
                    self.steer_queue.clear();
                    return Ok(DaemonTurnOutcome::ConfirmationExpired {
                        reason: expired_reason,
                    });
                }
                return Ok(DaemonTurnOutcome::Waiting { reason });
            }
            VoicePollResult::Chunk(chunk) => chunk,
        };

        // Handle pending voice confirmation before normal routing.
        if self.pending_confirmation.is_some() {
            if let Some(expired_reason) =
                self.check_pending_expiry(window_title, raw_snapshot, url, active_tab_id, now_ms)
            {
                self.steer_queue.clear();
                return Ok(DaemonTurnOutcome::ConfirmationExpired {
                    reason: expired_reason,
                });
            }
            if !chunk.is_final {
                return Ok(DaemonTurnOutcome::Waiting {
                    reason: "awaiting final voice confirmation".to_string(),
                });
            }
            let expected_phrase = self
                .pending_confirmation
                .as_ref()
                .map(|p| p.challenge.expected_phrase.clone())
                .unwrap_or_default();
            match classify_confirmation_intent(&chunk.text, &expected_phrase, chunk.is_final) {
                VoiceConfirmationIntent::Deny => {
                    self.pending_confirmation = None;
                    self.steer_queue.clear();
                    self.metrics.confirmations_denied =
                        self.metrics.confirmations_denied.saturating_add(1);
                    self.pipeline.orchestrator_mut().render_idle_hud();
                    return Ok(DaemonTurnOutcome::ConfirmationDenied);
                }
                VoiceConfirmationIntent::Unrelated => {
                    self.pending_confirmation = None;
                    self.steer_queue.clear();
                    self.metrics.confirmations_unrelated =
                        self.metrics.confirmations_unrelated.saturating_add(1);
                    self.pipeline.orchestrator_mut().render_idle_hud();
                    return Ok(DaemonTurnOutcome::ConfirmationExpired {
                        reason: "unrelated utterance cleared pending confirmation".to_string(),
                    });
                }
                VoiceConfirmationIntent::Approve => {
                    let pending = self
                        .pending_confirmation
                        .take()
                        .expect("pending confirmation checked");
                    let approval_token = match self
                        .pipeline
                        .orchestrator_mut()
                        .confirm_voice_phrase(&pending.challenge.id, &chunk.text)
                    {
                        Ok(tok) => tok,
                        Err(reason) => {
                            self.steer_queue.clear();
                            self.metrics.confirmations_expired =
                                self.metrics.confirmations_expired.saturating_add(1);
                            self.pipeline.orchestrator_mut().render_idle_hud();
                            return Ok(DaemonTurnOutcome::ConfirmationExpired { reason });
                        }
                    };
                    let controls = parse_snapshot_controls(raw_snapshot);
                    let focus = FocusExpectation {
                        window_title: Some(window_title.to_string()),
                        tab_id: active_tab_id.map(str::to_string),
                    };
                    match pending.kind {
                        PendingActionKind::VoiceUtterance(orig_utterance) => {
                            let before = self.build_before_frame(
                                window_title,
                                raw_snapshot,
                                url,
                                active_tab_id,
                                now_ms,
                            );
                            let input = TurnInput {
                                chunk: TranscriptChunk {
                                    text: orig_utterance,
                                    is_final: true,
                                    stability_ms: u32::MAX,
                                },
                                raw_snapshot,
                                controls: &controls,
                                target_rect: None,
                                expected_focus: &focus,
                                before_frame: &before,
                                now_ms,
                                approval_token: Some(approval_token.as_str()),
                            };
                            let outcome = self
                                .pipeline
                                .orchestrator_mut()
                                .step_turn_async_post(&input, post_capture)
                                .await;
                            if matches!(outcome, OrchestratorOutcome::Executed { .. }) {
                                self.metrics.confirmations_approved =
                                    self.metrics.confirmations_approved.saturating_add(1);
                            }
                            self.steer_queue.clear();
                            return Ok(self.record_outcome_and_map(outcome, None, ctx));
                        }
                        PendingActionKind::PlannedL2Plan {
                            steps,
                            ui_ctxs,
                            confirm_step_idx,
                            prompt,
                        } => {
                            return self
                                .handle_approved_l2_plan(
                                    ApprovedL2Plan {
                                        steps: &steps,
                                        ui_ctxs: &ui_ctxs,
                                        confirm_step_idx,
                                        prompt: &prompt,
                                        approval_token: &approval_token,
                                        ctx,
                                        controls: &controls,
                                        focus: &focus,
                                    },
                                    post_capture,
                                )
                                .await;
                        }
                        PendingActionKind::L3Batch {
                            batch_call,
                            step_count,
                            ui_ctx,
                            summary,
                            prompt,
                        } => {
                            let before = self.build_before_frame(
                                window_title,
                                raw_snapshot,
                                url,
                                active_tab_id,
                                now_ms,
                            );
                            let input = TurnInput {
                                chunk: TranscriptChunk {
                                    text: prompt,
                                    is_final: true,
                                    stability_ms: u32::MAX,
                                },
                                raw_snapshot,
                                controls: &controls,
                                target_rect: None,
                                expected_focus: &focus,
                                before_frame: &before,
                                now_ms,
                                approval_token: Some(approval_token.as_str()),
                            };
                            let outcome = self
                                .pipeline
                                .orchestrator_mut()
                                .dispatch_planned_l3_batch_async_post(
                                    &batch_call,
                                    ui_ctx.as_ref(),
                                    &input,
                                    true,
                                    post_capture,
                                )
                                .await;
                            self.steer_queue.clear();
                            if matches!(outcome, OrchestratorOutcome::Executed { .. }) {
                                self.metrics.confirmations_approved =
                                    self.metrics.confirmations_approved.saturating_add(1);
                                self.metrics.l3_batch_executed =
                                    self.metrics.l3_batch_executed.saturating_add(1);
                                return Ok(DaemonTurnOutcome::L3BatchExecuted {
                                    steps: step_count,
                                    summary,
                                });
                            }
                            return Ok(self.record_outcome_and_map(outcome, None, ctx));
                        }
                    }
                }
            }
        }

        self.route_with_steering(chunk, ctx, post_capture, 0, Vec::new())
            .await
    }

    async fn handle_approved_l2_plan<PC>(
        &mut self,
        approved: ApprovedL2Plan<'_>,
        post_capture: &mut PC,
    ) -> Result<DaemonTurnOutcome, String>
    where
        PC: AsyncPostCapture + ?Sized,
    {
        let ApprovedL2Plan {
            steps,
            ui_ctxs,
            confirm_step_idx,
            prompt,
            approval_token,
            ctx,
            controls,
            focus,
        } = approved;

        if steps.len() != ui_ctxs.len() || confirm_step_idx >= steps.len() {
            self.steer_queue.clear();
            self.metrics.confirmations_expired =
                self.metrics.confirmations_expired.saturating_add(1);
            self.pipeline.orchestrator_mut().render_idle_hud();
            return Ok(DaemonTurnOutcome::ConfirmationExpired {
                reason: "pending L2 plan state invalid before approval".to_string(),
            });
        }
        let mut fresh_ui_ctxs = Vec::with_capacity(steps.len());
        for (step, expected_ctx) in steps.iter().zip(ui_ctxs.iter()) {
            let fresh_ctx = match resolve_l2_ui_context(&step.call, controls) {
                Ok(c) => c,
                Err(reason) => {
                    self.steer_queue.clear();
                    self.metrics.confirmations_expired =
                        self.metrics.confirmations_expired.saturating_add(1);
                    self.pipeline.orchestrator_mut().render_idle_hud();
                    return Ok(DaemonTurnOutcome::ConfirmationExpired { reason });
                }
            };
            if &fresh_ctx != expected_ctx {
                self.steer_queue.clear();
                self.metrics.confirmations_expired =
                    self.metrics.confirmations_expired.saturating_add(1);
                self.pipeline.orchestrator_mut().render_idle_hud();
                return Ok(DaemonTurnOutcome::ConfirmationExpired {
                    reason: "L2 target control context changed before approval".to_string(),
                });
            }
            fresh_ui_ctxs.push(fresh_ctx);
        }

        if steps.len() == 1 {
            if let Some(steer_text) = self.steer_queue.pop()
                && let Some(kw) = contains_barge_in(&steer_text)
            {
                let aborted = self.pipeline.orchestrator_mut().abort_with_queued(
                    &format!("mid-task voice barge-in (`{kw}`)"),
                    &[steps[0].call.tool.as_str()],
                );
                return Ok(self.record_outcome_and_map(aborted, None, ctx));
            }
            let before = self.build_before_frame(
                ctx.window_title.as_str(),
                ctx.raw_snapshot.as_str(),
                ctx.url.as_deref(),
                ctx.active_tab_id.as_deref(),
                ctx.captured_at_ms,
            );
            let input = TurnInput {
                chunk: TranscriptChunk {
                    text: steps[0].call.tool.clone(),
                    is_final: true,
                    stability_ms: u32::MAX,
                },
                raw_snapshot: ctx.raw_snapshot.as_str(),
                controls,
                target_rect: None,
                expected_focus: focus,
                before_frame: &before,
                now_ms: ctx.captured_at_ms,
                approval_token: Some(approval_token),
            };
            let outcome = self
                .pipeline
                .orchestrator_mut()
                .dispatch_planned_l2_call_async_post(
                    &steps[0].call,
                    fresh_ui_ctxs[0].as_ref(),
                    &input,
                    steps[0].force_confirmation,
                    &[],
                    post_capture,
                )
                .await;
            if matches!(outcome, OrchestratorOutcome::Executed { .. }) {
                self.metrics.confirmations_approved =
                    self.metrics.confirmations_approved.saturating_add(1);
            }
            self.steer_queue.clear();
            return Ok(self.record_outcome_and_map(outcome, None, ctx));
        }

        let approved_exec = self
            .execute_l2_plan(
                L2PlanExecution {
                    plan: steps,
                    resolved_ui_ctxs: &fresh_ui_ctxs,
                    prompt,
                    ctx,
                    controls,
                    focus,
                    approved_step: Some((confirm_step_idx, approval_token)),
                },
                post_capture,
            )
            .await;
        match approved_exec {
            L2PlanOutcome::Finished(outcome) => {
                self.steer_queue.clear();
                Ok(outcome)
            }
            L2PlanOutcome::SteerRequested {
                steps_completed,
                utterance,
            } => {
                let refreshed_ctx = refresh_context_from_post(ctx, post_capture);
                self.metrics.mid_task_steers = self.metrics.mid_task_steers.saturating_add(1);
                let steer_chunk = TranscriptChunk {
                    text: utterance.clone(),
                    is_final: true,
                    stability_ms: u32::MAX,
                };
                self.route_with_steering(
                    steer_chunk,
                    &refreshed_ctx,
                    post_capture,
                    1,
                    vec![(steps_completed, utterance)],
                )
                .await
            }
        }
    }

    async fn route_with_steering<PC>(
        &mut self,
        initial_chunk: TranscriptChunk,
        ctx: &LiveContextSnapshot,
        post_capture: &mut PC,
        mut steer_depth: usize,
        mut steer_trail: Vec<(usize, String)>,
    ) -> Result<DaemonTurnOutcome, String>
    where
        PC: AsyncPostCapture + ?Sized,
    {
        let mut active_ctx = ctx.clone();
        let mut current_chunk = initial_chunk;

        let final_outcome = loop {
            let window_title = active_ctx.window_title.as_str();
            let raw_snapshot = active_ctx.raw_snapshot.as_str();
            let url = active_ctx.url.as_deref();
            let active_tab_id = active_ctx.active_tab_id.as_deref();
            let now_ms = active_ctx.captured_at_ms;
            let controls = parse_snapshot_controls(raw_snapshot);
            let focus = FocusExpectation {
                window_title: Some(window_title.to_string()),
                tab_id: active_tab_id.map(str::to_string),
            };

            let utterance_text = current_chunk.text.clone();
            let before =
                self.build_before_frame(window_title, raw_snapshot, url, active_tab_id, now_ms);
            let input = TurnInput {
                chunk: current_chunk,
                raw_snapshot,
                controls: &controls,
                target_rect: None,
                expected_focus: &focus,
                before_frame: &before,
                now_ms,
                approval_token: None,
            };
            let outcome = self
                .pipeline
                .orchestrator_mut()
                .step_turn_async_post(&input, post_capture)
                .await;

            let OrchestratorOutcome::EscalatedL3 {
                prompt,
                redacted_snapshot,
            } = outcome
            else {
                break self.record_outcome_and_map(
                    outcome,
                    Some(PendingActionKind::VoiceUtterance(utterance_text)),
                    &active_ctx,
                );
            };

            // L2 streaming RIL fallback using ONLY the already-redacted snapshot.
            let abort_signal = self.pipeline.abort_signal();
            if abort_signal.is_aborted() {
                let aborted = self
                    .pipeline
                    .emit_aborted(window_title, raw_snapshot, now_ms)
                    .await;
                break self.record_outcome_and_map(aborted, None, &active_ctx);
            }

            let plan = match self
                .l2_planner
                .plan_ril(&prompt, &redacted_snapshot, &abort_signal)
                .await
            {
                Ok(plan) => plan,
                Err(err) => {
                    if abort_signal.is_aborted() {
                        let aborted = self
                            .pipeline
                            .emit_aborted(window_title, raw_snapshot, now_ms)
                            .await;
                        break self.record_outcome_and_map(aborted, None, &active_ctx);
                    }
                    self.metrics.planner_errors = self.metrics.planner_errors.saturating_add(1);
                    break DaemonTurnOutcome::Blocked {
                        reason: format!("L2 planner error: {err}"),
                    };
                }
            };

            if plan.is_empty() {
                if abort_signal.is_aborted() {
                    let aborted = self
                        .pipeline
                        .emit_aborted(window_title, raw_snapshot, now_ms)
                        .await;
                    break self.record_outcome_and_map(aborted, None, &active_ctx);
                }

                let live_delta = build_live_delta_context(&active_ctx, &redacted_snapshot);
                let l3_plan = match self
                    .l3_planner
                    .plan_batch(&prompt, &redacted_snapshot, &live_delta, &abort_signal)
                    .await
                {
                    Ok(Some(l3_plan)) => l3_plan,
                    Ok(None) => {
                        self.metrics.l3_escalated = self.metrics.l3_escalated.saturating_add(1);
                        break DaemonTurnOutcome::EscalatedL3 {
                            prompt,
                            redacted_snapshot,
                        };
                    }
                    Err(err) => {
                        if abort_signal.is_aborted() {
                            let aborted = self
                                .pipeline
                                .emit_aborted(window_title, raw_snapshot, now_ms)
                                .await;
                            break self.record_outcome_and_map(aborted, None, &active_ctx);
                        }
                        self.metrics.planner_errors = self.metrics.planner_errors.saturating_add(1);
                        break DaemonTurnOutcome::Blocked {
                            reason: format!("L3 planner error: {err}"),
                        };
                    }
                };

                let (batch_call, step_count, ui_ctx, summary, force_confirmation) =
                    match compile_verified_l3_batch(&l3_plan, &controls) {
                        L3BatchPreScan::Blocked { reason } => {
                            self.metrics.blocked = self.metrics.blocked.saturating_add(1);
                            break DaemonTurnOutcome::Blocked { reason };
                        }
                        L3BatchPreScan::Ready {
                            batch_call,
                            step_count,
                            ui_ctx,
                            summary,
                        } => (batch_call, step_count, ui_ctx, summary, false),
                        L3BatchPreScan::RequireConfirmation {
                            batch_call,
                            step_count,
                            ui_ctx,
                            summary,
                            ..
                        } => (batch_call, step_count, ui_ctx, summary, true),
                    };

                let batch_before =
                    self.build_before_frame(window_title, raw_snapshot, url, active_tab_id, now_ms);
                let batch_input = TurnInput {
                    chunk: TranscriptChunk {
                        text: prompt.clone(),
                        is_final: true,
                        stability_ms: u32::MAX,
                    },
                    raw_snapshot,
                    controls: &controls,
                    target_rect: None,
                    expected_focus: &focus,
                    before_frame: &batch_before,
                    now_ms,
                    approval_token: None,
                };
                let batch_out = self
                    .pipeline
                    .orchestrator_mut()
                    .dispatch_planned_l3_batch_async_post(
                        &batch_call,
                        ui_ctx.as_ref(),
                        &batch_input,
                        force_confirmation,
                        post_capture,
                    )
                    .await;

                if matches!(batch_out, OrchestratorOutcome::Executed { .. }) {
                    self.metrics.l3_batch_executed =
                        self.metrics.l3_batch_executed.saturating_add(1);
                    break DaemonTurnOutcome::L3BatchExecuted {
                        steps: step_count,
                        summary,
                    };
                }

                let pending = matches!(batch_out, OrchestratorOutcome::ConfirmationRequired { .. })
                    .then_some(PendingActionKind::L3Batch {
                        batch_call,
                        step_count,
                        ui_ctx,
                        summary,
                        prompt,
                    });
                break self.record_outcome_and_map(batch_out, pending, &active_ctx);
            }

            if plan.len() > self.config.max_l2_actions_per_turn {
                self.metrics.blocked = self.metrics.blocked.saturating_add(1);
                break DaemonTurnOutcome::Blocked {
                    reason: format!(
                        "L2 plan has {} actions, exceeding cap {}",
                        plan.len(),
                        self.config.max_l2_actions_per_turn
                    ),
                };
            }

            // Atomic pre-dispatch scan across the entire L2 plan: reject any
            // ungrounded/blocked step AND detect any confirmation-requiring step
            // BEFORE executing step 0 so zero partial side effects occur.
            let mut resolved_ui_ctxs: Vec<Option<TargetUiContext>> = Vec::with_capacity(plan.len());
            let mut first_confirm_idx: Option<usize> = None;
            let mut pre_block_reason: Option<String> = None;
            for (idx, step) in plan.iter().enumerate() {
                let ui_ctx = match resolve_l2_ui_context(&step.call, &controls) {
                    Ok(c) => c,
                    Err(reason) => {
                        pre_block_reason = Some(reason);
                        break;
                    }
                };
                match evaluate_tool_call(&step.call, ui_ctx.as_ref()) {
                    SafetyVerdict::Block { reason } => {
                        pre_block_reason = Some(reason);
                        break;
                    }
                    SafetyVerdict::RequireConfirmation { .. } => {
                        if first_confirm_idx.is_none() {
                            first_confirm_idx = Some(idx);
                        }
                    }
                    SafetyVerdict::Allow => {
                        if step.force_confirmation && first_confirm_idx.is_none() {
                            first_confirm_idx = Some(idx);
                        }
                    }
                }
                resolved_ui_ctxs.push(ui_ctx);
            }

            if let Some(reason) = pre_block_reason {
                self.metrics.blocked = self.metrics.blocked.saturating_add(1);
                break DaemonTurnOutcome::Blocked { reason };
            }

            if let Some(confirm_idx) = first_confirm_idx {
                let step = &plan[confirm_idx];
                let step_before =
                    self.build_before_frame(window_title, raw_snapshot, url, active_tab_id, now_ms);
                let step_input = TurnInput {
                    chunk: TranscriptChunk {
                        text: prompt.clone(),
                        is_final: true,
                        stability_ms: u32::MAX,
                    },
                    raw_snapshot,
                    controls: &controls,
                    target_rect: None,
                    expected_focus: &focus,
                    before_frame: &step_before,
                    now_ms,
                    approval_token: None,
                };
                let confirm_out = self
                    .pipeline
                    .orchestrator_mut()
                    .dispatch_planned_l2_call_async_post(
                        &step.call,
                        resolved_ui_ctxs[confirm_idx].as_ref(),
                        &step_input,
                        step.force_confirmation,
                        &[],
                        post_capture,
                    )
                    .await;
                let pending_kind = matches!(
                    confirm_out,
                    OrchestratorOutcome::ConfirmationRequired { .. }
                )
                .then_some(PendingActionKind::PlannedL2Plan {
                    steps: plan,
                    ui_ctxs: resolved_ui_ctxs,
                    confirm_step_idx: confirm_idx,
                    prompt,
                });
                break self.record_outcome_and_map(confirm_out, pending_kind, &active_ctx);
            }

            match self
                .execute_l2_plan(
                    L2PlanExecution {
                        plan: &plan,
                        resolved_ui_ctxs: &resolved_ui_ctxs,
                        prompt: &prompt,
                        ctx: &active_ctx,
                        controls: &controls,
                        focus: &focus,
                        approved_step: None,
                    },
                    post_capture,
                )
                .await
            {
                L2PlanOutcome::Finished(outcome) => break outcome,
                L2PlanOutcome::SteerRequested {
                    steps_completed,
                    utterance,
                } => {
                    if steer_depth >= DEFAULT_MAX_STEERS_PER_TURN {
                        self.metrics.blocked = self.metrics.blocked.saturating_add(1);
                        break DaemonTurnOutcome::Blocked {
                            reason: format!(
                                "mid-task voice steer limit ({DEFAULT_MAX_STEERS_PER_TURN}) exceeded"
                            ),
                        };
                    }
                    active_ctx = refresh_context_from_post(&active_ctx, post_capture);
                    steer_depth = steer_depth.saturating_add(1);
                    self.metrics.mid_task_steers = self.metrics.mid_task_steers.saturating_add(1);
                    steer_trail.push((steps_completed, utterance.clone()));
                    current_chunk = TranscriptChunk {
                        text: utterance,
                        is_final: true,
                        stability_ms: u32::MAX,
                    };
                }
            }
        };

        // Drain any remaining queued utterances at turn completion so stale
        // steers or barge-ins can never leak into a subsequent unrelated turn.
        self.steer_queue.clear();

        if matches!(final_outcome, DaemonTurnOutcome::Aborted { .. }) {
            return Ok(final_outcome);
        }

        let wrapped = steer_trail.into_iter().rev().fold(
            final_outcome,
            |acc, (steps_completed_before_steer, steer_utterance)| DaemonTurnOutcome::Steered {
                steps_completed_before_steer,
                steer_utterance,
                outcome: Box::new(acc),
            },
        );
        Ok(wrapped)
    }

    async fn execute_l2_plan<PC>(
        &mut self,
        exec: L2PlanExecution<'_>,
        post_capture: &mut PC,
    ) -> L2PlanOutcome
    where
        PC: AsyncPostCapture + ?Sized,
    {
        let L2PlanExecution {
            plan,
            resolved_ui_ctxs,
            prompt,
            ctx,
            controls,
            focus,
            approved_step,
        } = exec;
        let mut executed_steps = 0usize;
        let mut last_tool = String::new();

        for (idx, (step, ui_ctx)) in plan.iter().zip(resolved_ui_ctxs.iter()).enumerate() {
            if let Some(steer_text) = self.steer_queue.pop() {
                if let Some(kw) = contains_barge_in(&steer_text) {
                    let remaining_tools: Vec<&str> =
                        plan[idx..].iter().map(|s| s.call.tool.as_str()).collect();
                    let aborted = self.pipeline.orchestrator_mut().abort_with_queued(
                        &format!("mid-task voice barge-in (`{kw}`)"),
                        &remaining_tools,
                    );
                    return L2PlanOutcome::Finished(
                        self.record_outcome_and_map(aborted, None, ctx),
                    );
                }
                return L2PlanOutcome::SteerRequested {
                    steps_completed: executed_steps,
                    utterance: steer_text,
                };
            }

            let refreshed_ctx = if idx > 0 {
                Some(refresh_context_from_post(ctx, post_capture))
            } else {
                None
            };
            let step_ctx = refreshed_ctx.as_ref().unwrap_or(ctx);
            let step_window_title = step_ctx.window_title.as_str();
            let step_raw_snapshot = step_ctx.raw_snapshot.as_str();
            let step_url = step_ctx.url.as_deref();
            let step_active_tab_id = step_ctx.active_tab_id.as_deref();
            let step_now_ms = step_ctx.captured_at_ms;

            let remaining_tools: Vec<&str> = plan[idx.saturating_add(1)..]
                .iter()
                .map(|s| s.call.tool.as_str())
                .collect();
            let step_before = self.build_before_frame(
                step_window_title,
                step_raw_snapshot,
                step_url,
                step_active_tab_id,
                step_now_ms,
            );
            let step_token = approved_step
                .filter(|(approved_idx, _)| *approved_idx == idx)
                .map(|(_, tok)| tok);
            let step_input = TurnInput {
                chunk: TranscriptChunk {
                    text: prompt.to_string(),
                    is_final: true,
                    stability_ms: u32::MAX,
                },
                raw_snapshot: step_raw_snapshot,
                controls,
                target_rect: None,
                expected_focus: focus,
                before_frame: &step_before,
                now_ms: step_now_ms,
                approval_token: step_token,
            };
            let step_out = self
                .pipeline
                .orchestrator_mut()
                .dispatch_planned_l2_call_async_post(
                    &step.call,
                    ui_ctx.as_ref(),
                    &step_input,
                    step.force_confirmation,
                    &remaining_tools,
                    post_capture,
                )
                .await;
            match step_out {
                OrchestratorOutcome::Executed { tool, .. } => {
                    executed_steps = executed_steps.saturating_add(1);
                    self.metrics.l2_executed = self.metrics.l2_executed.saturating_add(1);
                    if step_token.is_some() {
                        self.metrics.confirmations_approved =
                            self.metrics.confirmations_approved.saturating_add(1);
                    }
                    last_tool = tool;
                }
                OrchestratorOutcome::Aborted { receipt } => {
                    self.pending_confirmation = None;
                    self.steer_queue.clear();
                    self.metrics.aborts = self.metrics.aborts.saturating_add(1);
                    return L2PlanOutcome::Finished(DaemonTurnOutcome::Aborted { receipt });
                }
                other => {
                    let pending_kind =
                        matches!(other, OrchestratorOutcome::ConfirmationRequired { .. }).then(
                            || PendingActionKind::PlannedL2Plan {
                                steps: plan[idx..].to_vec(),
                                ui_ctxs: resolved_ui_ctxs[idx..].to_vec(),
                                confirm_step_idx: 0,
                                prompt: prompt.to_string(),
                            },
                        );
                    return L2PlanOutcome::Finished(self.record_outcome_and_map(
                        other,
                        pending_kind,
                        ctx,
                    ));
                }
            }
        }

        L2PlanOutcome::Finished(DaemonTurnOutcome::L2Executed {
            steps: executed_steps,
            last_tool,
        })
    }

    /// Run up to `max_ticks` daemon ticks, stopping immediately when `shutdown`
    /// is set (checked both before and after awaiting context) or when a tick
    /// returns [`DaemonTurnOutcome::Aborted`].
    pub async fn run_bounded<F, Fut>(
        &mut self,
        max_ticks: usize,
        shutdown: Arc<AtomicBool>,
        mut next_context: F,
    ) -> Result<usize, String>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<(String, String, u64, UiFrameSnapshot), String>>,
    {
        let mut executed = 0usize;
        for _ in 0..max_ticks {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let (win, snap, now_ms, post_snap) = next_context().await?;
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let outcome = self
                .step_tick(&win, &snap, now_ms, || post_snap.clone())
                .await?;
            executed = executed.saturating_add(1);
            if matches!(outcome, DaemonTurnOutcome::Aborted { .. }) {
                break;
            }
        }
        Ok(executed)
    }
}
