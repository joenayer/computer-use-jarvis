//! End-to-end live voice session runner wiring:
//! `OsHotkeyDriver` -> `GlobalHotkeyRouter` (`AbortLatch`) ->
//! `AudioCaptureSource` -> `StreamingSttSession` ->
//! `JarvisOrchestrator<T, ManagedHudOverlay>` -> `GuardedMcpClient`.

use crate::orchestrator::{JarvisOrchestrator, OrchestratorOutcome, TurnInput};
use jarvis_audio_stt::SttBackend;
use jarvis_audio_stt::capture::AudioCaptureSource;
use jarvis_audio_stt::streaming_stt::StreamingSttSession;
use jarvis_context_router_mcp::grounding::parse_snapshot_controls;
use jarvis_context_router_mcp::mcp_client::McpTransport;
use jarvis_context_router_mcp::streaming::TranscriptChunk;
use jarvis_context_router_mcp::verifier::{FocusExpectation, UiFrameSnapshot};
use jarvis_hotkey_abort::HotkeyEvent;
use jarvis_hotkey_abort::global_hotkey::{GlobalHotkeyRouter, OsHotkeyDriver};
use jarvis_hud_overlay::surface::ManagedHudOverlay;
use serde::{Deserialize, Serialize};

/// Hard upper bound for per-turn event/frame loop limits.
pub const MAX_TURN_LOOP_LIMIT: usize = 4096;

/// Bounded loop controls for [`LiveVoicePipeline::step_turn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSessionConfig {
    /// Maximum raw hotkey events drained per turn (`1..=MAX_TURN_LOOP_LIMIT`).
    pub max_hotkey_events_per_turn: usize,
    /// Maximum PCM frames read from the audio capture source per turn (`1..=MAX_TURN_LOOP_LIMIT`).
    pub max_audio_frames_per_turn: usize,
}

impl LiveSessionConfig {
    /// Construct a validated session configuration ensuring hotkey/abort polling
    /// and audio framing limits are strictly positive and bounded.
    pub fn new(
        max_hotkey_events_per_turn: usize,
        max_audio_frames_per_turn: usize,
    ) -> Result<Self, String> {
        if !(1..=MAX_TURN_LOOP_LIMIT).contains(&max_hotkey_events_per_turn) {
            return Err(format!(
                "max_hotkey_events_per_turn must be in 1..={MAX_TURN_LOOP_LIMIT}"
            ));
        }
        if !(1..=MAX_TURN_LOOP_LIMIT).contains(&max_audio_frames_per_turn) {
            return Err(format!(
                "max_audio_frames_per_turn must be in 1..={MAX_TURN_LOOP_LIMIT}"
            ));
        }
        Ok(Self {
            max_hotkey_events_per_turn,
            max_audio_frames_per_turn,
        })
    }
}

impl Default for LiveSessionConfig {
    fn default() -> Self {
        Self {
            max_hotkey_events_per_turn: 64,
            max_audio_frames_per_turn: 256,
        }
    }
}

/// Outcome of draining hotkeys, audio frames, and streaming STT for one turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoicePollResult {
    Aborted,
    Waiting(String),
    Chunk(TranscriptChunk),
}

/// Complete end-to-end live voice pipeline coordinating OS hotkeys, PCM audio
/// capture, streaming STT, safety/routing orchestrator, and managed HUD overlay.
#[derive(Debug)]
pub struct LiveVoicePipeline<
    D: OsHotkeyDriver,
    M: AudioCaptureSource,
    B: SttBackend,
    T: McpTransport,
> {
    hotkey_driver: D,
    hotkey_router: GlobalHotkeyRouter,
    mic: M,
    stt: StreamingSttSession<B>,
    orchestrator: JarvisOrchestrator<T, ManagedHudOverlay>,
    config: LiveSessionConfig,
    frame_seq: u64,
}

impl<D: OsHotkeyDriver, M: AudioCaptureSource, B: SttBackend, T: McpTransport>
    LiveVoicePipeline<D, M, B, T>
{
    #[must_use]
    pub fn new(
        hotkey_driver: D,
        hotkey_router: GlobalHotkeyRouter,
        mic: M,
        stt: StreamingSttSession<B>,
        orchestrator: JarvisOrchestrator<T, ManagedHudOverlay>,
        config: LiveSessionConfig,
    ) -> Self {
        Self {
            hotkey_driver,
            hotkey_router,
            mic,
            stt,
            orchestrator,
            config,
            frame_seq: 0,
        }
    }

    #[must_use]
    pub fn hotkey_driver_mut(&mut self) -> &mut D {
        &mut self.hotkey_driver
    }

    #[must_use]
    pub fn mic_mut(&mut self) -> &mut M {
        &mut self.mic
    }

    #[must_use]
    pub const fn hud(&self) -> &ManagedHudOverlay {
        self.orchestrator.hud_sink()
    }

    #[must_use]
    pub const fn orchestrator(&self) -> &JarvisOrchestrator<T, ManagedHudOverlay> {
        &self.orchestrator
    }

    #[must_use]
    pub fn orchestrator_mut(&mut self) -> &mut JarvisOrchestrator<T, ManagedHudOverlay> {
        &mut self.orchestrator
    }

    #[must_use]
    pub fn next_frame_seq(&mut self) -> u64 {
        self.frame_seq = self.frame_seq.saturating_add(1);
        self.frame_seq
    }

    #[must_use]
    pub const fn current_frame_seq(&self) -> u64 {
        self.frame_seq
    }

    pub fn advance_frame_seq_to(&mut self, min_seq: u64) {
        if self.frame_seq < min_seq {
            self.frame_seq = min_seq;
        }
    }

    #[must_use]
    pub fn abort_signal(&self) -> jarvis_hotkey_abort::AbortSignal {
        self.orchestrator.abort_signal()
    }

    /// Discard any trailing queued hotkey events after an abort fires so a
    /// buffered `PushToTalkDown` cannot silently reset the abort latch.
    fn discard_remaining_hotkeys(&mut self, max_drain: usize) {
        for _ in 0..max_drain {
            if self.hotkey_driver.poll_event().is_none() {
                break;
            }
        }
    }

    /// Poll pending OS hotkey events, mirroring transitions into the orchestrator.
    /// When `hotkey_router` and `orchestrator` share a [`jarvis_hotkey_abort::SharedAbortLatch`],
    /// transitions are applied directly without double-counting `EscPressed`.
    /// Returns `(saw_ptt_down, saw_ptt_up, aborted_now)`.
    fn drain_hotkeys(&mut self, max_events: usize) -> (bool, bool, bool) {
        let mut saw_ptt_down = false;
        let mut saw_ptt_up = false;
        let shared = self
            .hotkey_router
            .shared_latch()
            .same_instance(&self.orchestrator.shared_abort_latch());
        for drained in 0..max_events {
            let Some(raw_ev) = self.hotkey_driver.poll_event() else {
                break;
            };
            let ev_time = raw_ev.at;
            if let Some(hk) = self.hotkey_router.process_raw(raw_ev) {
                if shared {
                    self.orchestrator.on_hotkey_transition(hk);
                } else {
                    self.orchestrator.handle_hotkey(hk, ev_time);
                }
                match hk {
                    HotkeyEvent::PushToTalkDown => saw_ptt_down = true,
                    HotkeyEvent::PushToTalkUp => saw_ptt_up = true,
                    HotkeyEvent::AbortTriggered => {
                        self.discard_remaining_hotkeys(max_events.saturating_sub(drained + 1));
                        return (saw_ptt_down, saw_ptt_up, true);
                    }
                    HotkeyEvent::EscPressed => {}
                }
            }
        }
        (saw_ptt_down, saw_ptt_up, false)
    }

    /// Emit a fail-closed `OrchestratorOutcome::Aborted` with a flushed STT session
    /// and a populated `StopReceipt`.
    pub async fn emit_aborted(
        &mut self,
        window_title: &str,
        raw_snapshot: &str,
        now_ms: u64,
    ) -> OrchestratorOutcome {
        let _ = self.stt.flush(true);
        let controls = parse_snapshot_controls(raw_snapshot);
        let focus = FocusExpectation {
            window_title: Some(window_title.to_string()),
            tab_id: None,
        };
        self.frame_seq = self.frame_seq.saturating_add(1);
        let before = UiFrameSnapshot {
            frame_seq: self.frame_seq,
            captured_at_ms: now_ms,
            active_window: window_title.to_string(),
            active_tab_id: None,
            url: None,
            dom_hash: crate::daemon::snapshot_content_hash(raw_snapshot),
        };
        let after = before.clone();
        let input = TurnInput {
            chunk: TranscriptChunk {
                text: String::new(),
                is_final: true,
                stability_ms: 0,
            },
            raw_snapshot,
            controls: &controls,
            target_rect: None,
            expected_focus: &focus,
            before_frame: &before,
            now_ms,
            approval_token: None,
        };
        self.orchestrator.step_turn(&input, || after.clone()).await
    }

    /// Poll hotkeys, audio frames, and streaming STT to produce the next
    /// [`VoicePollResult`] without yet dispatching to the orchestrator.
    pub fn poll_voice_chunk(&mut self) -> Result<VoicePollResult, String> {
        let max_hotkeys = self
            .config
            .max_hotkey_events_per_turn
            .clamp(1, MAX_TURN_LOOP_LIMIT);
        let max_frames = self
            .config
            .max_audio_frames_per_turn
            .clamp(1, MAX_TURN_LOOP_LIMIT);

        let (saw_ptt_down, mut saw_ptt_up, aborted_now) = self.drain_hotkeys(max_hotkeys);

        let is_aborted = aborted_now
            || self.hotkey_router.abort_signal().is_aborted()
            || self.orchestrator.abort_signal().is_aborted();
        if is_aborted {
            return Ok(VoicePollResult::Aborted);
        }

        if !saw_ptt_down && !self.hotkey_router.is_ptt_held() && self.stt.buffered_samples() == 0 {
            return Ok(VoicePollResult::Waiting(
                "awaiting push-to-talk".to_string(),
            ));
        }

        let mut latest_chunk = None;
        for _ in 0..max_frames {
            let (_, mid_ptt_up, mid_abort) = self.drain_hotkeys(max_hotkeys);
            if mid_ptt_up {
                saw_ptt_up = true;
            }
            if mid_abort
                || self.hotkey_router.abort_signal().is_aborted()
                || self.orchestrator.abort_signal().is_aborted()
            {
                return Ok(VoicePollResult::Aborted);
            }

            let frame = self.mic.read_frame().map_err(|err| err.to_string())?;
            let Some(frame) = frame else {
                break;
            };
            if let Some(chunk) = self.stt.push_frame(&frame, false)? {
                let is_final = chunk.is_final;
                latest_chunk = Some(chunk);
                if is_final {
                    break;
                }
            }
        }

        if latest_chunk.as_ref().is_none_or(|c| !c.is_final)
            && saw_ptt_up
            && let Some(flushed) = self.stt.flush(false)?
        {
            latest_chunk = Some(flushed);
        }

        let Some(stt_chunk) = latest_chunk else {
            return Ok(VoicePollResult::Waiting(
                "no transcript chunk emitted".to_string(),
            ));
        };

        Ok(VoicePollResult::Chunk(TranscriptChunk {
            text: stt_chunk.text,
            is_final: stt_chunk.is_final,
            stability_ms: stt_chunk.stability_ms,
        }))
    }

    /// Execute one live voice turn:
    /// 1. Drain pending OS hotkey events through [`GlobalHotkeyRouter`] and
    ///    mirror them into [`JarvisOrchestrator::handle_hotkey`].
    /// 2. If double-Esc abort fired, discard trailing queued hotkeys, flush STT
    ///    with `aborted = true`, and return `OrchestratorOutcome::Aborted` with zero MCP calls.
    /// 3. Read bounded PCM frames from `mic` into [`StreamingSttSession`],
    ///    re-polling `hotkey_driver` on every frame for immediate mid-turn abort.
    /// 4. Dispatch the resulting transcript chunk through [`JarvisOrchestrator::step_turn`]
    ///    using the caller-supplied `post_capture` live snapshot provider.
    pub async fn step_turn<F>(
        &mut self,
        window_title: &str,
        raw_snapshot: &str,
        now_ms: u64,
        post_capture: F,
    ) -> Result<OrchestratorOutcome, String>
    where
        F: FnMut() -> UiFrameSnapshot,
    {
        let chunk = match self.poll_voice_chunk()? {
            VoicePollResult::Aborted => {
                return Ok(self.emit_aborted(window_title, raw_snapshot, now_ms).await);
            }
            VoicePollResult::Waiting(reason) => {
                return Ok(OrchestratorOutcome::Waiting { reason });
            }
            VoicePollResult::Chunk(chunk) => chunk,
        };

        let controls = parse_snapshot_controls(raw_snapshot);
        let focus = FocusExpectation {
            window_title: Some(window_title.to_string()),
            tab_id: None,
        };
        self.frame_seq = self.frame_seq.saturating_add(1);
        let before = UiFrameSnapshot {
            frame_seq: self.frame_seq,
            captured_at_ms: now_ms,
            active_window: window_title.to_string(),
            active_tab_id: None,
            url: None,
            dom_hash: crate::daemon::snapshot_content_hash(raw_snapshot),
        };
        let input = TurnInput {
            chunk,
            raw_snapshot,
            controls: &controls,
            target_rect: None,
            expected_focus: &focus,
            before_frame: &before,
            now_ms,
            approval_token: None,
        };

        Ok(self.orchestrator.step_turn(&input, post_capture).await)
    }
}
