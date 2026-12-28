//! Native OS HUD overlay driver:
//! - Structured versioned JSONL IPC envelope (`HudIpcEnvelope`) for native
//!   desktop overlay helpers (Wayland layer-shell, Windows layered window, macOS NSPanel)
//! - Full ANSI/C1/BiDi sanitization of both `rendered_line` and structured `HudState` fields
//! - Suppression of redundant no-op dodge/restore emissions
//! - Non-invasive display/overlay capability probe.

use crate::dodge::{DodgeOutcome, HudAnchor, HudLayout, ScreenRect};
use crate::surface::{
    DpiScale, HudOverlayFrame, HudOverlaySurface, ManagedHudOverlay, OverlayPlatform,
    detect_overlay_platform, sanitize_hud_text,
};
use crate::{HudSink, HudState, LatencyTelemetry, StopReceipt};
use serde::{Deserialize, Serialize};
use std::io::Write;

/// Current schema version for [`HudIpcEnvelope`] frames.
pub const HUD_IPC_SCHEMA_VERSION: u32 = 1;

/// Output transport mode for [`NativeHudDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HudOutputMode {
    /// Emit one serialized [`HudIpcEnvelope`] JSON object per line for native
    /// desktop overlay helpers or machine-readable logs.
    JsonlIpc,
    /// Emit an ANSI-sanitized single-line status update for terminal sessions.
    TerminalStatusBar,
}

/// Versioned JSONL IPC envelope emitted for every HUD state or dodge update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudIpcEnvelope {
    pub schema_version: u32,
    pub frame_seq: u64,
    pub platform: OverlayPlatform,
    pub anchor: HudAnchor,
    pub rect: ScreenRect,
    pub visible: bool,
    pub click_through: bool,
    pub state: HudState,
    pub telemetry: Option<LatencyTelemetry>,
    pub rendered_line: String,
}

/// Sanitize every string field inside [`HudState`] through [`sanitize_hud_text`]
/// so JSONL IPC consumers never receive unsanitized ANSI/C1/BiDi escapes or
/// unbounded strings.
#[must_use]
pub fn sanitize_hud_state(state: &HudState) -> HudState {
    match state {
        HudState::Idle => HudState::Idle,
        HudState::Listening => HudState::Listening,
        HudState::Routing { transcript } => HudState::Routing {
            transcript: sanitize_hud_text(transcript),
        },
        HudState::Executing { layer, summary } => HudState::Executing {
            layer: sanitize_hud_text(layer),
            summary: sanitize_hud_text(summary),
        },
        HudState::Aborted => HudState::Aborted,
        HudState::Stopped { receipt } => HudState::Stopped {
            receipt: StopReceipt {
                reason: sanitize_hud_text(&receipt.reason),
                done: receipt.done.iter().map(|s| sanitize_hud_text(s)).collect(),
                queued: receipt
                    .queued
                    .iter()
                    .map(|s| sanitize_hud_text(s))
                    .collect(),
                uncertain: receipt
                    .uncertain
                    .iter()
                    .map(|s| sanitize_hud_text(s))
                    .collect(),
            },
        },
        HudState::CaptchaHandoff { challenge } => HudState::CaptchaHandoff {
            challenge: sanitize_hud_text(challenge),
        },
        HudState::FirstFramePreview {
            target_window,
            masked_regions,
        } => HudState::FirstFramePreview {
            target_window: sanitize_hud_text(target_window),
            masked_regions: *masked_regions,
        },
        HudState::Dodged { anchor } => HudState::Dodged { anchor: *anchor },
        HudState::TemporarilyHidden => HudState::TemporarilyHidden,
        HudState::Blocked { reason } => HudState::Blocked {
            reason: sanitize_hud_text(reason),
        },
    }
}

/// Non-invasive snapshot of host OS HUD overlay capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeHudCapabilities {
    pub platform: OverlayPlatform,
    pub display_available: bool,
    pub supports_click_through: bool,
    pub supports_auto_dodge: bool,
}

/// Probe host HUD overlay capabilities without opening a display connection.
#[must_use]
pub fn probe_native_hud_capabilities() -> NativeHudCapabilities {
    let platform = detect_overlay_platform();
    let display_available = !matches!(platform, OverlayPlatform::HeadlessTerminal);
    NativeHudCapabilities {
        platform,
        display_available,
        supports_click_through: display_available,
        supports_auto_dodge: true,
    }
}

/// Native HUD overlay driver wrapping [`ManagedHudOverlay`] and streaming
/// sanitized, monotonic-sequence frames to an IPC or terminal writer.
pub struct NativeHudDriver<W: Write> {
    overlay: ManagedHudOverlay,
    writer: W,
    mode: HudOutputMode,
    emitted_seq: u64,
    write_errors: u64,
}

impl<W: Write> NativeHudDriver<W> {
    #[must_use]
    pub fn new(layout: HudLayout, dpi: DpiScale, writer: W, mode: HudOutputMode) -> Self {
        Self {
            overlay: ManagedHudOverlay::new(layout, dpi),
            writer,
            mode,
            emitted_seq: 0,
            write_errors: 0,
        }
    }

    /// Monotonic sequence number of emitted HUD frames.
    #[must_use]
    pub const fn frame_seq(&self) -> u64 {
        self.emitted_seq
    }

    /// Count of non-fatal I/O write errors encountered while emitting frames.
    #[must_use]
    pub const fn write_errors(&self) -> u64 {
        self.write_errors
    }

    #[must_use]
    pub fn current_envelope(&self) -> HudIpcEnvelope {
        let frame = self.overlay.current_frame();
        HudIpcEnvelope {
            schema_version: HUD_IPC_SCHEMA_VERSION,
            frame_seq: self.emitted_seq,
            platform: self.overlay.platform(),
            anchor: frame.anchor,
            rect: frame.rect,
            visible: frame.visible,
            click_through: frame.click_through,
            state: sanitize_hud_state(&frame.state),
            telemetry: frame.telemetry,
            rendered_line: frame.rendered_line.clone(),
        }
    }

    fn emit_current(&mut self) {
        self.emitted_seq = self.emitted_seq.saturating_add(1);
        let res = match self.mode {
            HudOutputMode::JsonlIpc => {
                let env = self.current_envelope();
                match serde_json::to_string(&env) {
                    Ok(line) => writeln!(self.writer, "{line}").and_then(|()| self.writer.flush()),
                    Err(_) => {
                        self.write_errors = self.write_errors.saturating_add(1);
                        return;
                    }
                }
            }
            HudOutputMode::TerminalStatusBar => {
                let line = &self.overlay.current_frame().rendered_line;
                writeln!(self.writer, "{line}").and_then(|()| self.writer.flush())
            }
        };
        if res.is_err() {
            self.write_errors = self.write_errors.saturating_add(1);
        }
    }
}

impl<W: Write> HudSink for NativeHudDriver<W> {
    fn render(&mut self, state: &HudState, telemetry: Option<&LatencyTelemetry>) {
        self.overlay.render(state, telemetry);
        self.emit_current();
    }
}

impl<W: Write> HudOverlaySurface for NativeHudDriver<W> {
    fn platform(&self) -> OverlayPlatform {
        self.overlay.platform()
    }

    fn current_frame(&self) -> &HudOverlayFrame {
        self.overlay.current_frame()
    }

    fn apply_dodge(&mut self, outcome: DodgeOutcome) {
        let before = {
            let f = self.overlay.current_frame();
            (f.anchor, f.rect, f.visible, f.state.clone())
        };
        self.overlay.apply_dodge(outcome);
        let after = self.overlay.current_frame();
        if (after.anchor, after.rect, after.visible, &after.state)
            != (before.0, before.1, before.2, &before.3)
        {
            self.emit_current();
        }
    }

    fn restore_anchor(&mut self) {
        let before = {
            let f = self.overlay.current_frame();
            (f.anchor, f.rect, f.visible, f.state.clone())
        };
        self.overlay.restore_anchor();
        let after = self.overlay.current_frame();
        if (after.anchor, after.rect, after.visible, &after.state)
            != (before.0, before.1, before.2, &before.3)
        {
            self.emit_current();
        }
    }
}
