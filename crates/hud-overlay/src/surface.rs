//! Managed cross-platform HUD overlay surface with DPI scaling, ANSI/C1/BiDi
//! escape sanitization, click-through auto-dodge, anchor restoration, and
//! bounded frame history.

use crate::dodge::{DodgeOutcome, HudAnchor, HudLayout, ScreenRect};
use crate::{ConsoleHudSink, HudSink, HudState, LatencyTelemetry};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Maximum number of rendered HUD frames retained in overlay history.
pub const MAX_HUD_HISTORY: usize = 32;

/// Maximum Unicode scalar values retained in a rendered HUD status line.
pub const MAX_HUD_LINE_CHARS: usize = 512;

/// Native windowing surface detected for the current host OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OverlayPlatform {
    WindowsLayeredWindow,
    LinuxWaylandLayerShell,
    LinuxX11OverrideRedirect,
    MacOsNsPanel,
    HeadlessTerminal,
}

impl OverlayPlatform {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WindowsLayeredWindow => "windows-layered-window",
            Self::LinuxWaylandLayerShell => "linux-wayland-layer-shell",
            Self::LinuxX11OverrideRedirect => "linux-x11-override-redirect",
            Self::MacOsNsPanel => "macos-ns-panel",
            Self::HeadlessTerminal => "headless-terminal",
        }
    }
}

/// Detect the preferred native HUD overlay surface without opening a display.
#[must_use]
pub fn detect_overlay_platform() -> OverlayPlatform {
    #[cfg(target_os = "windows")]
    {
        OverlayPlatform::WindowsLayeredWindow
    }
    #[cfg(target_os = "macos")]
    {
        OverlayPlatform::MacOsNsPanel
    }
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            OverlayPlatform::LinuxWaylandLayerShell
        } else if std::env::var_os("DISPLAY").is_some() {
            OverlayPlatform::LinuxX11OverrideRedirect
        } else {
            OverlayPlatform::HeadlessTerminal
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        OverlayPlatform::HeadlessTerminal
    }
}

/// Validated display DPI scale factor in `[0.5, 4.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DpiScale(f32);

impl DpiScale {
    pub fn new(factor: f32) -> Result<Self, String> {
        if !factor.is_finite() || !(0.5..=4.0).contains(&factor) {
            return Err("DPI scale factor must be finite and in 0.5..=4.0".to_string());
        }
        Ok(Self(factor))
    }

    #[must_use]
    pub const fn factor(self) -> f32 {
        self.0
    }

    /// Scale a logical [`ScreenRect`] into physical pixels with saturating bounds.
    #[must_use]
    pub fn scale_rect(self, rect: ScreenRect) -> ScreenRect {
        let f = f64::from(self.0);
        let x = (f64::from(rect.x) * f)
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let y = (f64::from(rect.y) * f)
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let width = (f64::from(rect.width) * f)
            .round()
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        let height = (f64::from(rect.height) * f)
            .round()
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        ScreenRect {
            x,
            y,
            width,
            height,
        }
    }
}

impl Default for DpiScale {
    fn default() -> Self {
        Self(1.0)
    }
}

fn consume_csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for next in chars.by_ref() {
        if ('@'..='~').contains(&next) {
            break;
        }
    }
}

fn consume_string_control(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(next) = chars.next() {
        if next == '\x07' || next == '\u{009C}' {
            break;
        }
        if next == '\x1b' && chars.peek() == Some(&'\\') {
            chars.next();
            break;
        }
    }
}

fn is_bidi_or_zero_width(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{115F}'
            | '\u{1160}'
            | '\u{17B4}'
            | '\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{2800}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{E0000}'..='\u{E007F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

/// Strip 7-bit & 8-bit ANSI/C1 escape sequences (CSI, OSC, DCS, SOS, PM, APC,
/// intermediate/charset ESC), control characters, BiDi overrides/isolates, and
/// zero-width format characters, and bound output length to [`MAX_HUD_LINE_CHARS`].
#[must_use]
pub fn sanitize_hud_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(MAX_HUD_LINE_CHARS));
    let mut char_count = 0usize;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\x1b' => match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    consume_csi(&mut chars);
                }
                Some(']' | 'P' | 'X' | '^' | '_') => {
                    chars.next();
                    consume_string_control(&mut chars);
                }
                Some(next) if (' '..='/').contains(&next) => {
                    chars.next();
                    for esc_next in chars.by_ref() {
                        if ('0'..='~').contains(&esc_next) {
                            break;
                        }
                    }
                }
                Some(next) if ('0'..='~').contains(&next) => {
                    chars.next();
                }
                _ => {}
            },
            '\u{009B}' => consume_csi(&mut chars),
            '\u{009D}' | '\u{0090}' | '\u{0098}' | '\u{009E}' | '\u{009F}' => {
                consume_string_control(&mut chars);
            }
            c if c.is_control() => {
                if matches!(c, '\r' | '\n' | '\t') && char_count < MAX_HUD_LINE_CHARS {
                    out.push(' ');
                    char_count += 1;
                }
            }
            c if is_bidi_or_zero_width(c) => {}
            c => {
                if char_count >= MAX_HUD_LINE_CHARS {
                    break;
                }
                out.push(c);
                char_count += 1;
            }
        }
    }
    out
}

/// Snapshot of the currently rendered HUD overlay pill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudOverlayFrame {
    pub state: HudState,
    pub telemetry: Option<LatencyTelemetry>,
    pub anchor: HudAnchor,
    pub rect: ScreenRect,
    pub visible: bool,
    pub click_through: bool,
    pub rendered_line: String,
}

/// Trait implemented by native or terminal HUD overlay surfaces.
pub trait HudOverlaySurface: HudSink {
    fn platform(&self) -> OverlayPlatform;
    fn current_frame(&self) -> &HudOverlayFrame;
    fn apply_dodge(&mut self, outcome: DodgeOutcome);
    fn restore_anchor(&mut self);
}

/// Cross-platform managed HUD overlay implementing both [`HudSink`] and
/// [`HudOverlaySurface`].
#[derive(Debug, Clone)]
pub struct ManagedHudOverlay {
    platform: OverlayPlatform,
    layout: HudLayout,
    home_anchor: HudAnchor,
    dpi: DpiScale,
    frame: HudOverlayFrame,
    history: VecDeque<HudOverlayFrame>,
    total_recorded: u64,
}

impl ManagedHudOverlay {
    #[must_use]
    pub fn new(layout: HudLayout, dpi: DpiScale) -> Self {
        let anchor = layout.current_anchor;
        let rect = dpi.scale_rect(layout.pill_rect(anchor));
        let rendered_line = sanitize_hud_text(&ConsoleHudSink::format_line(&HudState::Idle, None));
        let frame = HudOverlayFrame {
            state: HudState::Idle,
            telemetry: None,
            anchor,
            rect,
            visible: true,
            click_through: true,
            rendered_line,
        };
        Self {
            platform: detect_overlay_platform(),
            layout,
            home_anchor: anchor,
            dpi,
            frame,
            history: VecDeque::new(),
            total_recorded: 0,
        }
    }

    #[must_use]
    pub fn history(&self) -> &VecDeque<HudOverlayFrame> {
        &self.history
    }

    /// Total number of HUD frames recorded since creation (monotonic, never capped
    /// by `MAX_HUD_HISTORY`).
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Return all retained HUD frames recorded after `since_total` (up to
    /// `MAX_HUD_HISTORY` most recent frames).
    #[must_use]
    pub fn frames_since(&self, since_total: u64) -> Vec<HudOverlayFrame> {
        let delta = self.total_recorded.saturating_sub(since_total);
        let take = usize::try_from(delta)
            .unwrap_or(self.history.len())
            .min(self.history.len());
        let skip = self.history.len().saturating_sub(take);
        self.history.iter().skip(skip).cloned().collect()
    }

    fn record_frame(&mut self) {
        if self.history.len() >= MAX_HUD_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(self.frame.clone());
        self.total_recorded = self.total_recorded.saturating_add(1);
    }
}

impl HudSink for ManagedHudOverlay {
    fn render(&mut self, state: &HudState, telemetry: Option<&LatencyTelemetry>) {
        match state {
            HudState::Dodged { anchor } => {
                self.layout.current_anchor = *anchor;
                self.frame.anchor = *anchor;
                self.frame.rect = self.dpi.scale_rect(self.layout.pill_rect(*anchor));
                self.frame.visible = true;
            }
            HudState::TemporarilyHidden => {
                self.frame.visible = false;
            }
            HudState::Idle | HudState::Listening => {
                self.layout.current_anchor = self.home_anchor;
                self.frame.anchor = self.home_anchor;
                self.frame.rect = self.dpi.scale_rect(self.layout.pill_rect(self.home_anchor));
                self.frame.visible = true;
            }
            _ => {
                self.frame.visible = true;
            }
        }
        self.frame.state = state.clone();
        self.frame.telemetry = telemetry.copied();
        self.frame.rendered_line =
            sanitize_hud_text(&ConsoleHudSink::format_line(state, telemetry));
        self.record_frame();
    }
}

impl HudOverlaySurface for ManagedHudOverlay {
    fn platform(&self) -> OverlayPlatform {
        self.platform
    }

    fn current_frame(&self) -> &HudOverlayFrame {
        &self.frame
    }

    fn apply_dodge(&mut self, outcome: DodgeOutcome) {
        match outcome {
            DodgeOutcome::Clear { anchor, rect } => {
                self.layout.current_anchor = anchor;
                self.frame.anchor = anchor;
                self.frame.rect = self.dpi.scale_rect(rect);
                self.frame.visible = true;
            }
            DodgeOutcome::Moved { to, new_rect, .. } => {
                self.layout.current_anchor = to;
                self.frame.anchor = to;
                self.frame.rect = self.dpi.scale_rect(new_rect);
                self.frame.visible = true;
                self.frame.state = HudState::Dodged { anchor: to };
                self.frame.rendered_line = sanitize_hud_text(&ConsoleHudSink::format_line(
                    &self.frame.state,
                    self.frame.telemetry.as_ref(),
                ));
            }
            DodgeOutcome::TemporarilyHidden { .. } => {
                self.frame.visible = false;
                self.frame.state = HudState::TemporarilyHidden;
                self.frame.rendered_line = sanitize_hud_text(&ConsoleHudSink::format_line(
                    &self.frame.state,
                    self.frame.telemetry.as_ref(),
                ));
            }
        }
        self.record_frame();
    }

    fn restore_anchor(&mut self) {
        self.layout.current_anchor = self.home_anchor;
        self.frame.anchor = self.home_anchor;
        self.frame.rect = self.dpi.scale_rect(self.layout.pill_rect(self.home_anchor));
        self.frame.visible = true;
        if matches!(
            self.frame.state,
            HudState::Dodged { .. } | HudState::TemporarilyHidden
        ) {
            self.frame.state = HudState::Idle;
            self.frame.rendered_line = sanitize_hud_text(&ConsoleHudSink::format_line(
                &self.frame.state,
                self.frame.telemetry.as_ref(),
            ));
        }
        self.record_frame();
    }
}
