//! End-to-end live voice/router/MCP orchestrator loop wiring:
//! `audio-stt` -> `AbortLatch` -> `CaptchaHandoff` -> `FirstFramePreview` ->
//! `StreamingPolicy` -> `HudDodgePlanner` -> `GuardedMcpClient` ->
//! `ActionVerifier` -> `StopReceipt`.

use jarvis_audio_stt::{SttBackend, TranscriptEvent};
use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::captcha::CaptchaHandoff;
use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::mcp_client::{
    DispatchError, GuardedMcpClient, McpToolOutput, McpTransport, VerifiedDispatchContext,
};
use jarvis_context_router_mcp::privacy::{FirstFramePreview, redact_sensitive_snapshot};
use jarvis_context_router_mcp::safety::{
    ConfirmationChallenge, SafetyVerdict, TargetUiContext, evaluate_tool_call,
};
use jarvis_context_router_mcp::streaming::{
    DEFAULT_MIN_STABILITY_MS, StreamingDecision, StreamingPolicy, TranscriptChunk,
};
use jarvis_context_router_mcp::verifier::{FocusExpectation, PostActionVerdict, UiFrameSnapshot};
use jarvis_hotkey_abort::{AbortSignal, HotkeyEvent, SharedAbortLatch};
use jarvis_hud_overlay::dodge::{DodgeOutcome, HudAnchor, HudDodgePlanner, HudLayout, ScreenRect};
use jarvis_hud_overlay::{HudSink, HudState, LatencyTelemetry, StopReceipt};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::time::Instant;

/// Refreshed post-action UI frame paired with optional raw DOM snapshot text.
pub type PostCaptureFrame = (UiFrameSnapshot, Option<String>);

/// Boxed async future returning a post-action [`PostCaptureFrame`].
pub type PostCaptureFuture<'a> =
    Pin<Box<dyn Future<Output = Result<PostCaptureFrame, String>> + Send + 'a>>;

/// Async post-action snapshot provider used by [`JarvisOrchestrator`] to capture
/// a live post-action UI frame (and optional refreshed DOM text for CAPTCHA checks)
/// after each dispatch and retry attempt.
pub trait AsyncPostCapture {
    fn capture_post(&mut self, before_frame_seq: u64) -> PostCaptureFuture<'_>;

    /// Return the most recently captured post-action `(UiFrameSnapshot, Option<String>)`
    /// when tracked by the provider, enabling mid-task voice steering to ground
    /// against fresh DOM/window/URL state rather than the pre-turn snapshot.
    fn latest_post_context(&self) -> Option<PostCaptureFrame> {
        None
    }
}

struct SyncPostCapture<F>(F);

impl<F> AsyncPostCapture for SyncPostCapture<F>
where
    F: FnMut() -> PostCaptureFrame,
{
    fn capture_post(&mut self, _before_frame_seq: u64) -> PostCaptureFuture<'_> {
        let res = (self.0)();
        Box::pin(std::future::ready(Ok(res)))
    }
}

/// Default safety padding (px) around target click rects when auto-dodging the HUD pill.
pub const DEFAULT_HUD_DODGE_PADDING_PX: u32 = 12;

/// Maximum entries retained per bucket (`done`, `queued`, `uncertain`) in a [`StopReceipt`].
pub const MAX_RECEIPT_LOG_ENTRIES: usize = 64;

/// Configuration for [`JarvisOrchestrator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrchestratorConfig {
    pub min_stability_ms: u32,
    pub max_idempotent_retries: u8,
    pub require_first_frame_preview: bool,
    pub hud_dodge_padding_px: u32,
    pub hud_layout: HudLayout,
    pub custom_mask_patterns: Vec<String>,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        let viewport = ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        };
        Self {
            min_stability_ms: DEFAULT_MIN_STABILITY_MS,
            max_idempotent_retries: 1,
            require_first_frame_preview: false,
            hud_dodge_padding_px: DEFAULT_HUD_DODGE_PADDING_PX,
            hud_layout: HudLayout::new(viewport, 320, 44, 16, HudAnchor::TopCenter),
            custom_mask_patterns: Vec::new(),
        }
    }
}

/// All inputs required to evaluate and execute one voice turn.
#[derive(Debug, Clone)]
pub struct TurnInput<'a> {
    pub chunk: TranscriptChunk,
    pub raw_snapshot: &'a str,
    pub controls: &'a [VisibleControl],
    pub target_rect: Option<ScreenRect>,
    pub expected_focus: &'a FocusExpectation,
    pub before_frame: &'a UiFrameSnapshot,
    pub now_ms: u64,
    pub approval_token: Option<&'a str>,
}

/// Context supplied to [`JarvisOrchestrator::step_audio_pcm`] alongside raw PCM audio.
#[derive(Debug, Clone)]
pub struct AudioTurnContext<'a> {
    pub raw_snapshot: &'a str,
    pub controls: &'a [VisibleControl],
    pub target_rect: Option<ScreenRect>,
    pub expected_focus: &'a FocusExpectation,
    pub before_frame: &'a UiFrameSnapshot,
    pub now_ms: u64,
    pub approval_token: Option<&'a str>,
}

/// Auditable outcome produced by [`JarvisOrchestrator::step_turn`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OrchestratorOutcome {
    Aborted {
        receipt: StopReceipt,
    },
    CaptchaPaused {
        challenge: String,
    },
    AwaitingFirstFrameApproval {
        preview: FirstFramePreview,
    },
    Waiting {
        reason: String,
    },
    ConfirmationRequired {
        challenge: ConfirmationChallenge,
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
        post_verdict: Option<PostActionVerdict>,
        hud_dodge: Option<DodgeOutcome>,
        retries_used: u8,
    },
}

/// Only strictly reversible, state-preserving view/tab actions are marked idempotent
/// so clicks, typing, navigation, history back/forward, and form submissions never
/// auto-retry on uncertain state.
fn is_idempotent_tool_call(call: &McpToolCall) -> bool {
    match call.tool.as_str() {
        "browser_act" => {
            let action = call
                .arguments
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            match action {
                "scroll" => true,
                "press_key" => call
                    .arguments
                    .get("key")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .is_some_and(|k| matches!(k.as_str(), "ctrl+tab" | "ctrl+shift+tab")),
                _ => false,
            }
        }
        _ => false,
    }
}

fn push_bounded(log: &mut VecDeque<String>, entry: String) {
    if log.len() >= MAX_RECEIPT_LOG_ENTRIES {
        log.pop_front();
    }
    log.push_back(entry);
}

struct DispatchRequest<'a> {
    layer: &'a str,
    tool_call: &'a McpToolCall,
    ui_ctx: Option<&'a TargetUiContext>,
    input: &'a TurnInput<'a>,
    turn_start: Instant,
    strict_confirmation: bool,
}

/// Live voice-to-MCP orchestrator coordinating all 4 `computer-use-jarvis` crates.
#[derive(Debug)]
pub struct JarvisOrchestrator<T: McpTransport, S: HudSink> {
    client: GuardedMcpClient<T>,
    policy: StreamingPolicy,
    abort_latch: SharedAbortLatch,
    captcha: CaptchaHandoff,
    hud_planner: HudDodgePlanner,
    hud_sink: S,
    config: OrchestratorConfig,
    approved_window: Option<String>,
    pending_preview_window: Option<String>,
    done_log: VecDeque<String>,
    queued_log: VecDeque<String>,
    uncertain_log: VecDeque<String>,
}

impl<T: McpTransport, S: HudSink> JarvisOrchestrator<T, S> {
    #[must_use]
    pub fn new(transport: T, hud_sink: S, config: OrchestratorConfig) -> Self {
        Self::with_shared_abort_latch(transport, hud_sink, config, SharedAbortLatch::default())
    }

    #[must_use]
    pub fn with_shared_abort_latch(
        transport: T,
        hud_sink: S,
        config: OrchestratorConfig,
        abort_latch: SharedAbortLatch,
    ) -> Self {
        let policy = StreamingPolicy {
            min_stability_ms: config.min_stability_ms,
        };
        let hud_planner = HudDodgePlanner::new(config.hud_layout);
        Self {
            client: GuardedMcpClient::new(transport),
            policy,
            abort_latch,
            captcha: CaptchaHandoff::new(),
            hud_planner,
            hud_sink,
            config,
            approved_window: None,
            pending_preview_window: None,
            done_log: VecDeque::new(),
            queued_log: VecDeque::new(),
            uncertain_log: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn shared_abort_latch(&self) -> SharedAbortLatch {
        self.abort_latch.clone()
    }

    #[must_use]
    pub fn abort_signal(&self) -> AbortSignal {
        self.abort_latch.signal()
    }

    #[must_use]
    pub const fn hud_sink(&self) -> &S {
        &self.hud_sink
    }

    #[must_use]
    pub fn hud_anchor(&self) -> HudAnchor {
        self.hud_planner.current_anchor()
    }

    #[must_use]
    pub fn approved_window(&self) -> Option<&str> {
        self.approved_window.as_deref()
    }

    /// Approve the most recently previewed window's redacted first-frame snapshot.
    /// Switching to a different foreground window automatically requires fresh approval.
    pub fn approve_first_frame(&mut self) {
        if let Some(win) = self.pending_preview_window.take() {
            self.approved_window = Some(win);
        }
    }

    /// Explicitly approve a specific foreground window title for first-frame sharing.
    pub fn approve_first_frame_for_window(&mut self, window: impl Into<String>) {
        self.pending_preview_window = None;
        self.approved_window = Some(window.into());
    }

    /// Revoke first-frame approval (e.g. when switching to a sensitive window).
    pub fn revoke_first_frame(&mut self) {
        self.approved_window = None;
        self.pending_preview_window = None;
    }

    /// Attempt to resume automation after the user solves a CAPTCHA.
    /// Fails closed on empty snapshots or still-present CAPTCHA markers.
    pub fn try_resume_captcha(&mut self, page_url: Option<&str>, fresh_snapshot: &str) -> bool {
        self.captcha.try_resume(page_url, fresh_snapshot).is_ok()
    }

    /// Confirm an irreversible action challenge using the user's spoken phrase.
    pub fn confirm_voice_phrase(
        &mut self,
        challenge_id: &str,
        spoken_phrase: &str,
    ) -> Result<String, String> {
        self.client
            .confirm_voice_phrase(challenge_id, spoken_phrase)
    }

    /// Apply an already-resolved hotkey transition (used when a [`SharedAbortLatch`]
    /// is driven directly by `GlobalHotkeyRouter` so `EscPressed` is not double-counted).
    pub fn on_hotkey_transition(&mut self, event: HotkeyEvent) -> Option<StopReceipt> {
        match event {
            HotkeyEvent::AbortTriggered => {
                let receipt = self.build_stop_receipt("double-Esc abort");
                self.hud_sink.render(
                    &HudState::Stopped {
                        receipt: receipt.clone(),
                    },
                    None,
                );
                Some(receipt)
            }
            HotkeyEvent::PushToTalkDown => {
                self.done_log.clear();
                self.queued_log.clear();
                self.uncertain_log.clear();
                self.hud_sink.render(&HudState::Listening, None);
                None
            }
            _ => None,
        }
    }

    /// Process a push-to-talk or Esc hotkey event.
    /// Returns `Some(StopReceipt)` immediately when double-Esc triggers an abort.
    /// Clears per-session receipt logs when a fresh `PushToTalkDown` session begins.
    pub fn handle_hotkey(&mut self, event: HotkeyEvent, now: Instant) -> Option<StopReceipt> {
        match self.abort_latch.handle_event(event, now) {
            Some(transition) => self.on_hotkey_transition(transition),
            None => None,
        }
    }

    fn build_stop_receipt(&self, reason: impl Into<String>) -> StopReceipt {
        StopReceipt {
            reason: reason.into(),
            done: self.done_log.iter().cloned().collect(),
            queued: self.queued_log.iter().cloned().collect(),
            uncertain: self.uncertain_log.iter().cloned().collect(),
        }
    }

    fn custom_pattern_refs(&self) -> Vec<&str> {
        self.config
            .custom_mask_patterns
            .iter()
            .map(String::as_str)
            .collect()
    }

    fn record_redacted_queued(&mut self, raw_text: &str) {
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return;
        }
        let patterns = self.custom_pattern_refs();
        let (sanitized, _) = redact_sensitive_snapshot(trimmed, &patterns);
        push_bounded(&mut self.queued_log, sanitized);
    }

    /// Execute one end-to-end turn:
    /// 1. Check double-Esc abort signal
    /// 2. Check CAPTCHA handoff (fail-closed)
    /// 3. Enforce window-bound first-frame privacy preview if enabled
    /// 4. Evaluate `StreamingPolicy` (barge-in, negation, URL, visible-control grounding, reflex, safety)
    /// 5. Auto-dodge HUD pill away from `target_rect` + re-check abort signal
    /// 6. Dispatch via `GuardedMcpClient::dispatch_verified` + post-action verification & bounded idempotent retry
    pub async fn step_turn<F>(
        &mut self,
        input: &TurnInput<'_>,
        mut post_snapshot_fn: F,
    ) -> OrchestratorOutcome
    where
        F: FnMut() -> UiFrameSnapshot,
    {
        self.step_turn_with_post_capture(input, || (post_snapshot_fn(), None))
            .await
    }

    /// Execute one end-to-end turn with a post-action callback that returns both
    /// the refreshed [`UiFrameSnapshot`] and optional refreshed DOM snapshot text
    /// so post-action CAPTCHA injections are detected immediately before any retry.
    pub async fn step_turn_with_post_capture<F>(
        &mut self,
        input: &TurnInput<'_>,
        post_capture_fn: F,
    ) -> OrchestratorOutcome
    where
        F: FnMut() -> (UiFrameSnapshot, Option<String>),
    {
        let mut sync_post = SyncPostCapture(post_capture_fn);
        self.step_turn_async_post(input, &mut sync_post).await
    }

    /// Execute one end-to-end turn with an async post-action snapshot provider
    /// so live daemons can call `browser_snapshot` + `desktop_observe` after dispatch.
    pub async fn step_turn_async_post<P>(
        &mut self,
        input: &TurnInput<'_>,
        post_capture: &mut P,
    ) -> OrchestratorOutcome
    where
        P: AsyncPostCapture + ?Sized,
    {
        let turn_start = Instant::now();

        // 1. Honor active double-Esc abort signal before any routing or dispatch.
        if self.abort_latch.signal().is_aborted() {
            self.record_redacted_queued(&input.chunk.text);
            let receipt = self.build_stop_receipt("double-Esc abort active");
            self.hud_sink.render(
                &HudState::Stopped {
                    receipt: receipt.clone(),
                },
                None,
            );
            return OrchestratorOutcome::Aborted { receipt };
        }

        // 2. Fail-closed CAPTCHA detection & handoff check.
        let page_url = input.before_frame.url.as_deref();
        if let Some(challenge) = self.captcha.inspect(page_url, input.raw_snapshot) {
            self.hud_sink.render(
                &HudState::CaptchaHandoff {
                    challenge: challenge.indicator.clone(),
                },
                None,
            );
            return OrchestratorOutcome::CaptchaPaused {
                challenge: challenge.indicator,
            };
        }
        if let Some(active) = self.captcha.active_challenge() {
            let indicator = active.indicator.clone();
            self.hud_sink.render(
                &HudState::CaptchaHandoff {
                    challenge: indicator.clone(),
                },
                None,
            );
            return OrchestratorOutcome::CaptchaPaused {
                challenge: indicator,
            };
        }

        // 3. Enforce window-bound first-frame privacy preview before sharing or executing.
        if self.config.require_first_frame_preview
            && self.approved_window.as_deref() != Some(input.before_frame.active_window.as_str())
        {
            let patterns = self.custom_pattern_refs();
            let preview = FirstFramePreview::new(
                input.before_frame.active_window.clone(),
                input.raw_snapshot,
                &patterns,
            );
            self.pending_preview_window = Some(input.before_frame.active_window.clone());
            self.hud_sink.render(
                &HudState::FirstFramePreview {
                    target_window: preview.target_window().to_string(),
                    masked_regions: preview.masked_regions().len(),
                },
                None,
            );
            return OrchestratorOutcome::AwaitingFirstFrameApproval { preview };
        }

        // 4. Streaming policy evaluation (zero-LLM grounding, URLs, reflexes, barge-in, safety).
        self.hud_sink.render(
            &HudState::Routing {
                transcript: input.chunk.text.clone(),
            },
            None,
        );

        let decision = self.policy.evaluate(&input.chunk, input.controls);
        match decision {
            StreamingDecision::Abort { reason } => {
                self.abort_latch
                    .handle_event(HotkeyEvent::AbortTriggered, Instant::now());
                let receipt = self.build_stop_receipt(reason);
                self.hud_sink.render(
                    &HudState::Stopped {
                        receipt: receipt.clone(),
                    },
                    None,
                );
                OrchestratorOutcome::Aborted { receipt }
            }
            StreamingDecision::WaitForStability { remaining_ms } => OrchestratorOutcome::Waiting {
                reason: format!("waiting {remaining_ms}ms for transcript stability"),
            },
            StreamingDecision::HoldUntilFinal { reason } => OrchestratorOutcome::Waiting { reason },
            StreamingDecision::Blocked { reason } => {
                self.hud_sink.render(
                    &HudState::Blocked {
                        reason: reason.clone(),
                    },
                    None,
                );
                OrchestratorOutcome::Blocked { reason }
            }
            StreamingDecision::EscalateL3 { prompt } => {
                let patterns = self.custom_pattern_refs();
                let (redacted_snapshot, _) =
                    redact_sensitive_snapshot(input.raw_snapshot, &patterns);
                let elapsed_ms =
                    u32::try_from(turn_start.elapsed().as_millis()).unwrap_or(u32::MAX);
                self.hud_sink.render(
                    &HudState::Executing {
                        layer: "L3".to_string(),
                        summary: prompt.clone(),
                    },
                    Some(&LatencyTelemetry {
                        l3_ms: elapsed_ms,
                        total_ms: elapsed_ms,
                        ..LatencyTelemetry::default()
                    }),
                );
                OrchestratorOutcome::EscalatedL3 {
                    prompt,
                    redacted_snapshot,
                }
            }
            StreamingDecision::DispatchEarly { tool_call, ui_ctx } => {
                self.dispatch_and_verify_async(
                    DispatchRequest {
                        layer: "L1-early",
                        tool_call: &tool_call,
                        ui_ctx: ui_ctx.as_ref(),
                        input,
                        turn_start,
                        strict_confirmation: false,
                    },
                    post_capture,
                )
                .await
            }
            StreamingDecision::DispatchFinal { tool_call, ui_ctx } => {
                self.dispatch_and_verify_async(
                    DispatchRequest {
                        layer: "L1",
                        tool_call: &tool_call,
                        ui_ctx: ui_ctx.as_ref(),
                        input,
                        turn_start,
                        strict_confirmation: false,
                    },
                    post_capture,
                )
                .await
            }
            StreamingDecision::RequireConfirmation {
                tool_call, ui_ctx, ..
            } => {
                self.dispatch_and_verify_async(
                    DispatchRequest {
                        layer: "L1",
                        tool_call: &tool_call,
                        ui_ctx: ui_ctx.as_ref(),
                        input,
                        turn_start,
                        strict_confirmation: true,
                    },
                    post_capture,
                )
                .await
            }
        }
    }

    async fn dispatch_and_verify_async<P>(
        &mut self,
        req: DispatchRequest<'_>,
        post_capture: &mut P,
    ) -> OrchestratorOutcome
    where
        P: AsyncPostCapture + ?Sized,
    {
        let DispatchRequest {
            layer,
            tool_call,
            ui_ctx,
            input,
            turn_start,
            strict_confirmation,
        } = req;

        // Re-check abort signal BEFORE touching HUD dodge or dispatching.
        if self.abort_latch.signal().is_aborted() {
            self.record_redacted_queued(&input.chunk.text);
            let receipt = self.build_stop_receipt("aborted before dispatch");
            self.hud_sink.render(
                &HudState::Stopped {
                    receipt: receipt.clone(),
                },
                None,
            );
            return OrchestratorOutcome::Aborted { receipt };
        }

        // Defense-in-depth confirmation guard: sanitize blank tokens to `None` and verify
        // that a `RequireConfirmation` decision from `StreamingPolicy` can NEVER silently
        // execute without a valid consumed approval token — even if a caller passes a dummy
        // token and downstream `evaluate_tool_call` ever drifted to `Allow`.
        let effective_token = input
            .approval_token
            .map(str::trim)
            .filter(|tok| !tok.is_empty());
        if strict_confirmation {
            match evaluate_tool_call(tool_call, ui_ctx) {
                SafetyVerdict::RequireConfirmation { .. } => {}
                SafetyVerdict::Block { reason } => {
                    self.hud_sink.render(
                        &HudState::Blocked {
                            reason: reason.clone(),
                        },
                        None,
                    );
                    return OrchestratorOutcome::Blocked { reason };
                }
                SafetyVerdict::Allow => {
                    let reason =
                        "confirmation required: downstream safety policy mismatch".to_string();
                    self.hud_sink.render(
                        &HudState::Blocked {
                            reason: reason.clone(),
                        },
                        None,
                    );
                    return OrchestratorOutcome::Blocked { reason };
                }
            }
        }

        // Auto-dodge the HUD pill BEFORE dispatching any click so the pill never intercepts it.
        let hud_dodge = input.target_rect.map(|rect| {
            self.hud_planner
                .dodge_for_target(rect, self.config.hud_dodge_padding_px)
        });
        let mut hud_temporarily_hidden = false;
        match hud_dodge {
            Some(DodgeOutcome::Moved { to, .. }) => {
                self.hud_sink.render(&HudState::Dodged { anchor: to }, None);
            }
            Some(DodgeOutcome::TemporarilyHidden { .. }) => {
                hud_temporarily_hidden = true;
                self.hud_sink.render(&HudState::TemporarilyHidden, None);
            }
            Some(DodgeOutcome::Clear { .. }) | None => {}
        }

        let idempotent = is_idempotent_tool_call(tool_call);
        let initial_ctx = VerifiedDispatchContext {
            ui_ctx,
            expected_focus: input.expected_focus,
            current_snapshot: input.before_frame,
            now_ms: input.now_ms,
            idempotent,
            approval_token: effective_token,
        };

        let mut retries_used: u8 = 0;
        let mut last_output = match self.client.dispatch_verified(tool_call, &initial_ctx).await {
            Ok(out) => out,
            Err(DispatchError::ConfirmationRequired(challenge)) => {
                // Restore HUD visibility so a temporarily hidden pill never stays stuck hidden.
                if hud_temporarily_hidden {
                    self.hud_sink.render(&HudState::Idle, None);
                }
                return OrchestratorOutcome::ConfirmationRequired { challenge };
            }
            Err(DispatchError::Blocked(reason)) => {
                self.hud_sink.render(
                    &HudState::Blocked {
                        reason: reason.clone(),
                    },
                    None,
                );
                return OrchestratorOutcome::Blocked { reason };
            }
            Err(DispatchError::PreActionFailed(err)) => {
                let reason = format!("pre-action check failed: {err:?}");
                self.hud_sink.render(
                    &HudState::Blocked {
                        reason: reason.clone(),
                    },
                    None,
                );
                return OrchestratorOutcome::Blocked { reason };
            }
            Err(DispatchError::Transport(err)) => {
                let reason = format!("MCP transport error: {err}");
                push_bounded(&mut self.uncertain_log, tool_call.tool.clone());
                self.hud_sink.render(
                    &HudState::Blocked {
                        reason: reason.clone(),
                    },
                    None,
                );
                return OrchestratorOutcome::Blocked { reason };
            }
        };

        // Post-action verification + bounded retry ONLY for idempotent no-change actions,
        // advancing `current_snapshot` and refreshed DOM text on retry.
        let (mut latest_snapshot, mut latest_dom, mut post_verdict) = match post_capture
            .capture_post(input.before_frame.frame_seq)
            .await
        {
            Ok((snap, dom)) => {
                let verdict = self.client.verifier().verify_post_action(
                    input.before_frame,
                    &snap,
                    idempotent,
                );
                (Some(snap), dom, verdict)
            }
            Err(_) => (None, None, PostActionVerdict::UncertainNoRetry),
        };

        while post_verdict == PostActionVerdict::NoChangeRetryAllowed
            && retries_used < self.config.max_idempotent_retries
            && !self.abort_latch.signal().is_aborted()
        {
            let Some(ref current_snap) = latest_snapshot else {
                post_verdict = PostActionVerdict::UncertainNoRetry;
                break;
            };
            let retry_dom = latest_dom
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(input.raw_snapshot);
            if let Some(challenge) = self.captcha.inspect(current_snap.url.as_deref(), retry_dom) {
                self.hud_sink.render(
                    &HudState::CaptchaHandoff {
                        challenge: challenge.indicator.clone(),
                    },
                    None,
                );
                return OrchestratorOutcome::CaptchaPaused {
                    challenge: challenge.indicator,
                };
            }

            retries_used = retries_used.saturating_add(1);
            let retry_now_ms = input.now_ms.max(current_snap.captured_at_ms);
            let retry_ctx = VerifiedDispatchContext {
                ui_ctx,
                expected_focus: input.expected_focus,
                current_snapshot: current_snap,
                now_ms: retry_now_ms,
                idempotent,
                approval_token: None,
            };
            let prev_seq = current_snap.frame_seq;
            match self.client.dispatch_verified(tool_call, &retry_ctx).await {
                Ok(out) => {
                    last_output = out;
                    match post_capture.capture_post(prev_seq).await {
                        Ok((after, after_dom)) => {
                            post_verdict = self.client.verifier().verify_post_action(
                                current_snap,
                                &after,
                                idempotent,
                            );
                            latest_snapshot = Some(after);
                            latest_dom = after_dom;
                        }
                        Err(_) => {
                            post_verdict = PostActionVerdict::UncertainNoRetry;
                            break;
                        }
                    }
                }
                Err(_) => {
                    post_verdict = PostActionVerdict::UncertainNoRetry;
                    break;
                }
            }
        }

        match post_verdict {
            PostActionVerdict::VerifiedChanged => {
                push_bounded(&mut self.done_log, tool_call.tool.clone());
            }
            PostActionVerdict::NoChangeRetryAllowed | PostActionVerdict::UncertainNoRetry => {
                push_bounded(&mut self.uncertain_log, tool_call.tool.clone());
            }
        }

        let elapsed_ms = u32::try_from(turn_start.elapsed().as_millis()).unwrap_or(u32::MAX);
        self.hud_sink.render(
            &HudState::Executing {
                layer: layer.to_string(),
                summary: tool_call.tool.clone(),
            },
            Some(&LatencyTelemetry {
                l1_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            }),
        );

        OrchestratorOutcome::Executed {
            layer: layer.to_string(),
            tool: tool_call.tool.clone(),
            output: last_output,
            post_verdict: Some(post_verdict),
            hud_dodge,
            retries_used,
        }
    }

    /// Record a queued action (redacted) into the stop-receipt log.
    pub fn record_queued_action(&mut self, summary: &str) {
        self.record_redacted_queued(summary);
    }

    /// Trigger an immediate abort, record all remaining unexecuted queued
    /// actions (redacted) into the stop-receipt log, render `HudState::Stopped`,
    /// and return `OrchestratorOutcome::Aborted`.
    pub fn abort_with_queued(
        &mut self,
        reason: &str,
        remaining_queued: &[&str],
    ) -> OrchestratorOutcome {
        self.abort_latch
            .handle_event(HotkeyEvent::AbortTriggered, Instant::now());
        for queued in remaining_queued {
            self.record_redacted_queued(queued);
        }
        let receipt = self.build_stop_receipt(reason);
        self.hud_sink.render(
            &HudState::Stopped {
                receipt: receipt.clone(),
            },
            None,
        );
        OrchestratorOutcome::Aborted { receipt }
    }

    /// Reset the HUD sink to `HudState::Idle` (e.g., after a pending voice
    /// confirmation is denied, expired, or cleared).
    pub fn render_idle_hud(&mut self) {
        self.hud_sink.render(&HudState::Idle, None);
    }

    /// Execute a single L2-planned [`McpToolCall`] through the exact same abort,
    /// CAPTCHA, safety/confirmation, HUD auto-dodge, and post-action verification
    /// pipeline used for L1 actions.
    ///
    /// When `abort_latch` is already active, `remaining_queued` entries are
    /// recorded into the queued log *before* building and rendering the
    /// [`StopReceipt`] so every skipped step appears on the receipt.
    pub async fn dispatch_planned_l2_call<F>(
        &mut self,
        tool_call: &McpToolCall,
        ui_ctx: Option<&TargetUiContext>,
        input: &TurnInput<'_>,
        force_confirmation: bool,
        remaining_queued: &[&str],
        mut post_capture_fn: F,
    ) -> OrchestratorOutcome
    where
        F: FnMut() -> UiFrameSnapshot,
    {
        let mut sync_post = SyncPostCapture(|| (post_capture_fn(), None));
        self.dispatch_planned_l2_call_async_post(
            tool_call,
            ui_ctx,
            input,
            force_confirmation,
            remaining_queued,
            &mut sync_post,
        )
        .await
    }

    /// Execute a single L2-planned [`McpToolCall`] with an async post-action
    /// snapshot provider.
    pub async fn dispatch_planned_l2_call_async_post<P>(
        &mut self,
        tool_call: &McpToolCall,
        ui_ctx: Option<&TargetUiContext>,
        input: &TurnInput<'_>,
        force_confirmation: bool,
        remaining_queued: &[&str],
        post_capture: &mut P,
    ) -> OrchestratorOutcome
    where
        P: AsyncPostCapture + ?Sized,
    {
        let turn_start = Instant::now();
        if self.abort_latch.signal().is_aborted() {
            self.record_redacted_queued(&tool_call.tool);
            for queued in remaining_queued {
                self.record_redacted_queued(queued);
            }
            let receipt = self.build_stop_receipt("aborted before L2 dispatch");
            self.hud_sink.render(
                &HudState::Stopped {
                    receipt: receipt.clone(),
                },
                None,
            );
            return OrchestratorOutcome::Aborted { receipt };
        }

        if let Some(challenge) = self
            .captcha
            .inspect(input.before_frame.url.as_deref(), input.raw_snapshot)
        {
            self.hud_sink.render(
                &HudState::CaptchaHandoff {
                    challenge: challenge.indicator.clone(),
                },
                None,
            );
            return OrchestratorOutcome::CaptchaPaused {
                challenge: challenge.indicator,
            };
        }

        let strict_confirmation = match evaluate_tool_call(tool_call, ui_ctx) {
            SafetyVerdict::Block { reason } => {
                self.hud_sink.render(
                    &HudState::Blocked {
                        reason: reason.clone(),
                    },
                    None,
                );
                return OrchestratorOutcome::Blocked { reason };
            }
            SafetyVerdict::RequireConfirmation { .. } => true,
            SafetyVerdict::Allow => force_confirmation,
        };

        self.dispatch_and_verify_async(
            DispatchRequest {
                layer: "L2",
                tool_call,
                ui_ctx,
                input,
                turn_start,
                strict_confirmation,
            },
            post_capture,
        )
        .await
    }

    /// Execute a pre-scanned L3 compound `batch` [`McpToolCall`] through the exact
    /// same abort, CAPTCHA, safety/confirmation, HUD auto-dodge, and post-action
    /// verification pipeline used for L1 and L2 actions.
    pub async fn dispatch_planned_l3_batch_async_post<P>(
        &mut self,
        batch_call: &McpToolCall,
        ui_ctx: Option<&TargetUiContext>,
        input: &TurnInput<'_>,
        force_confirmation: bool,
        post_capture: &mut P,
    ) -> OrchestratorOutcome
    where
        P: AsyncPostCapture + ?Sized,
    {
        let turn_start = Instant::now();
        if self.abort_latch.signal().is_aborted() {
            self.record_redacted_queued(&batch_call.tool);
            let receipt = self.build_stop_receipt("aborted before L3 batch dispatch");
            self.hud_sink.render(
                &HudState::Stopped {
                    receipt: receipt.clone(),
                },
                None,
            );
            return OrchestratorOutcome::Aborted { receipt };
        }

        if let Some(challenge) = self
            .captcha
            .inspect(input.before_frame.url.as_deref(), input.raw_snapshot)
        {
            self.hud_sink.render(
                &HudState::CaptchaHandoff {
                    challenge: challenge.indicator.clone(),
                },
                None,
            );
            return OrchestratorOutcome::CaptchaPaused {
                challenge: challenge.indicator,
            };
        }

        let strict_confirmation = match evaluate_tool_call(batch_call, ui_ctx) {
            SafetyVerdict::Block { reason } => {
                self.hud_sink.render(
                    &HudState::Blocked {
                        reason: reason.clone(),
                    },
                    None,
                );
                return OrchestratorOutcome::Blocked { reason };
            }
            SafetyVerdict::RequireConfirmation { .. } => true,
            SafetyVerdict::Allow => force_confirmation,
        };

        self.dispatch_and_verify_async(
            DispatchRequest {
                layer: "L3",
                tool_call: batch_call,
                ui_ctx,
                input,
                turn_start,
                strict_confirmation,
            },
            post_capture,
        )
        .await
    }

    /// Transcribe raw PCM audio via `audio-stt` and immediately run [`Self::step_turn`].
    pub async fn step_audio_pcm<B, F>(
        &mut self,
        stt: &mut B,
        pcm_i16: &[i16],
        ctx: &AudioTurnContext<'_>,
        post_snapshot_fn: F,
    ) -> OrchestratorOutcome
    where
        B: SttBackend,
        F: FnMut() -> UiFrameSnapshot,
    {
        if self.abort_latch.signal().is_aborted() {
            let receipt = self.build_stop_receipt("double-Esc abort active");
            self.hud_sink.render(
                &HudState::Stopped {
                    receipt: receipt.clone(),
                },
                None,
            );
            return OrchestratorOutcome::Aborted { receipt };
        }

        match stt.transcribe_pcm(pcm_i16) {
            Ok(TranscriptEvent::Final(text)) => {
                let input = TurnInput {
                    chunk: TranscriptChunk {
                        text,
                        is_final: true,
                        stability_ms: self.config.min_stability_ms,
                    },
                    raw_snapshot: ctx.raw_snapshot,
                    controls: ctx.controls,
                    target_rect: ctx.target_rect,
                    expected_focus: ctx.expected_focus,
                    before_frame: ctx.before_frame,
                    now_ms: ctx.now_ms,
                    approval_token: ctx.approval_token,
                };
                self.step_turn(&input, post_snapshot_fn).await
            }
            Ok(TranscriptEvent::Partial(text)) => {
                let input = TurnInput {
                    chunk: TranscriptChunk {
                        text,
                        is_final: false,
                        stability_ms: 0,
                    },
                    raw_snapshot: ctx.raw_snapshot,
                    controls: ctx.controls,
                    target_rect: ctx.target_rect,
                    expected_focus: ctx.expected_focus,
                    before_frame: ctx.before_frame,
                    now_ms: ctx.now_ms,
                    approval_token: ctx.approval_token,
                };
                self.step_turn(&input, post_snapshot_fn).await
            }
            Ok(TranscriptEvent::Cancelled) => OrchestratorOutcome::Waiting {
                reason: "empty or cancelled audio utterance".to_string(),
            },
            Err(err) => OrchestratorOutcome::Blocked {
                reason: format!("STT error: {err}"),
            },
        }
    }
}
