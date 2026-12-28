//! Cross-platform HUD state machine, auto-dodge planner, visible stop-state receipts, and latency telemetry renderer.

pub mod dodge;
pub mod native_hud;
pub mod surface;

use serde::{Deserialize, Serialize};

/// Auditable receipt shown on double-Esc abort or voice barge-in.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopReceipt {
    pub reason: String,
    pub done: Vec<String>,
    pub queued: Vec<String>,
    pub uncertain: Vec<String>,
}

impl StopReceipt {
    /// Returns `true` when at least one in-flight action may have partially executed
    /// and requires user inspection.
    #[must_use]
    pub fn has_uncertain(&self) -> bool {
        !self.uncertain.is_empty()
    }
}

/// Visual state of the thin-client HUD overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HudState {
    Idle,
    Listening,
    Routing {
        transcript: String,
    },
    Executing {
        layer: String,
        summary: String,
    },
    Aborted,
    Stopped {
        receipt: StopReceipt,
    },
    CaptchaHandoff {
        challenge: String,
    },
    FirstFramePreview {
        target_window: String,
        masked_regions: usize,
    },
    Dodged {
        anchor: dodge::HudAnchor,
    },
    TemporarilyHidden,
    Blocked {
        reason: String,
    },
}

/// Per-command latency breakdown (milliseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyTelemetry {
    pub stt_ms: u32,
    pub l1_ms: u32,
    pub l2_ms: u32,
    pub l3_ms: u32,
    pub total_ms: u32,
}

impl LatencyTelemetry {
    /// Format a compact single-line telemetry summary.
    #[must_use]
    pub fn format_compact(&self) -> String {
        format!(
            "stt={}ms l1={}ms l2={}ms l3={}ms total={}ms",
            self.stt_ms, self.l1_ms, self.l2_ms, self.l3_ms, self.total_ms
        )
    }
}

/// Sink trait implemented by CLI console output and future native overlays.
pub trait HudSink {
    fn render(&mut self, state: &HudState, telemetry: Option<&LatencyTelemetry>);
}

fn format_bucket(items: &[String]) -> String {
    if items.is_empty() {
        "none".to_string()
    } else {
        items.join(", ")
    }
}

/// Renders HUD state as a single status line to a buffer or stdout.
#[derive(Debug, Default)]
pub struct ConsoleHudSink {
    pub last_line: Option<String>,
}

impl ConsoleHudSink {
    #[must_use]
    pub fn format_line(state: &HudState, telemetry: Option<&LatencyTelemetry>) -> String {
        let base = match state {
            HudState::Idle => "[jarvis] idle".to_string(),
            HudState::Listening => "[jarvis] listening...".to_string(),
            HudState::Routing { transcript } => format!("[jarvis] routing: {transcript}"),
            HudState::Executing { layer, summary } => {
                format!("[jarvis] {layer} -> {summary}")
            }
            HudState::Aborted => "[jarvis] ABORTED (double-Esc)".to_string(),
            HudState::Stopped { receipt } => format!(
                "[jarvis] STOPPED ({}) | done=[{}] | queued=[{}] | uncertain=[{}]",
                receipt.reason,
                format_bucket(&receipt.done),
                format_bucket(&receipt.queued),
                format_bucket(&receipt.uncertain),
            ),
            HudState::CaptchaHandoff { challenge } => {
                format!("[jarvis] CAPTCHA HANDOFF: paused for human ({challenge})")
            }
            HudState::FirstFramePreview {
                target_window,
                masked_regions,
            } => format!(
                "[jarvis] PREVIEW ({target_window}) | masked={masked_regions} | awaiting approval"
            ),
            HudState::Dodged { anchor } => format!("[jarvis] DODGED -> {anchor:?}"),
            HudState::TemporarilyHidden => "[jarvis] HUD temporarily hidden for click".to_string(),
            HudState::Blocked { reason } => format!("[jarvis] BLOCKED: {reason}"),
        };
        match telemetry {
            Some(t) => format!("{base} ({})", t.format_compact()),
            None => base,
        }
    }
}

impl HudSink for ConsoleHudSink {
    fn render(&mut self, state: &HudState, telemetry: Option<&LatencyTelemetry>) {
        let line = Self::format_line(state, telemetry);
        self.last_line = Some(line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_executing_and_telemetry() {
        let mut sink = ConsoleHudSink::default();
        let state = HudState::Executing {
            layer: "L1".to_string(),
            summary: "browser_tabs(close)".to_string(),
        };
        let tel = LatencyTelemetry {
            stt_ms: 90,
            l1_ms: 2,
            l2_ms: 0,
            l3_ms: 0,
            total_ms: 92,
        };
        sink.render(&state, Some(&tel));
        assert_eq!(
            sink.last_line.as_deref(),
            Some("[jarvis] L1 -> browser_tabs(close) (stt=90ms l1=2ms l2=0ms l3=0ms total=92ms)")
        );
    }

    #[test]
    fn renders_aborted_and_blocked_states() {
        assert_eq!(
            ConsoleHudSink::format_line(&HudState::Aborted, None),
            "[jarvis] ABORTED (double-Esc)"
        );
        assert_eq!(
            ConsoleHudSink::format_line(
                &HudState::Blocked {
                    reason: "destructive shell".to_string()
                },
                None
            ),
            "[jarvis] BLOCKED: destructive shell"
        );
    }
}
