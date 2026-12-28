//! Native OS HUD overlay driver:
//! - Structured versioned JSONL IPC envelope (`HudIpcEnvelope`) for native
//!   desktop overlay helpers (Wayland layer-shell, Windows layered window, macOS NSPanel)
//! - ANSI-safe single-line terminal status-bar renderer
//! - Non-invasive display/overlay capability probe.

use crate::dodge::{DodgeOutcome, HudAnchor, HudLayout, ScreenRect};
use crate::surface::{
    DpiScale, HudOverlayFrame, HudOverlaySurface, ManagedHudOverlay, OverlayPlatform,
    detect_overlay_platform,
};
use crate::{HudSink, HudState, LatencyTelemetry};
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
    write_errors: u64,
}

impl<W: Write> NativeHudDriver<W> {
    #[must_use]
    pub fn new(layout: HudLayout, dpi: DpiScale, writer: W, mode: HudOutputMode) -> Self {
        Self {
            overlay: ManagedHudOverlay::new(layout, dpi),
            writer,
            mode,
            write_errors: 0,
        }
    }

    /// Monotonic count of rendered/emitted HUD frames.
    #[must_use]
    pub const fn frame_seq(&self) -> u64 {
        self.overlay.total_recorded()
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
            frame_seq: self.overlay.total_recorded(),
            platform: self.overlay.platform(),
            anchor: frame.anchor,
            rect: frame.rect,
            visible: frame.visible,
            click_through: frame.click_through,
            state: frame.state.clone(),
            telemetry: frame.telemetry,
            rendered_line: frame.rendered_line.clone(),
        }
    }

    fn emit_current(&mut self) {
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
        self.overlay.apply_dodge(outcome);
        self.emit_current();
    }

    fn restore_anchor(&mut self) {
        self.overlay.restore_anchor();
        self.emit_current();
    }
}
