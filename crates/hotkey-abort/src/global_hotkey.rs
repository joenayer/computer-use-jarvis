//! Native OS global hotkey chord parser, key-repeat debounced router,
//! platform backend detection, and virtual driver for headless CI/tests.

use crate::{AbortLatch, AbortSignal, HotkeyEvent, SharedAbortLatch};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;
use std::time::Instant;

/// Supported keyboard modifiers for global push-to-talk chords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Modifier {
    Ctrl,
    Alt,
    Shift,
    Super,
}

/// Supported primary keys for global hotkeys and the Esc abort kill switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    Space,
    Escape,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    Char(char),
}

/// Errors produced when parsing or registering a global hotkey binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotkeyError {
    EmptySpec,
    InvalidToken(String),
    MissingPrimaryKey,
    MultiplePrimaryKeys,
    ReservedAbortKey,
    BackendUnavailable(String),
}

impl fmt::Display for HotkeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySpec => write!(f, "hotkey specification cannot be empty"),
            Self::InvalidToken(tok) => write!(f, "unrecognized hotkey token: {tok}"),
            Self::MissingPrimaryKey => write!(f, "hotkey specification requires a primary key"),
            Self::MultiplePrimaryKeys => {
                write!(
                    f,
                    "hotkey specification cannot contain multiple primary keys"
                )
            }
            Self::ReservedAbortKey => {
                write!(f, "Escape is reserved for double-Esc instant abort")
            }
            Self::BackendUnavailable(msg) => write!(f, "global hotkey backend unavailable: {msg}"),
        }
    }
}

impl std::error::Error for HotkeyError {}

/// Validated global hotkey chord (sorted, deduplicated modifiers + primary key).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotkeyBinding {
    pub modifiers: Vec<Modifier>,
    pub key: KeyCode,
}

impl HotkeyBinding {
    /// Parse a chord like `"Ctrl+Space"`, `"Alt+Shift+J"`, or `"F9"`.
    /// Rejects bare `"Escape"` because Escape is reserved for double-Esc abort.
    pub fn parse(spec: &str) -> Result<Self, HotkeyError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(HotkeyError::EmptySpec);
        }

        let mut modifiers = Vec::new();
        let mut primary: Option<KeyCode> = None;

        for raw_token in trimmed.split('+') {
            let tok = raw_token.trim();
            if tok.is_empty() {
                return Err(HotkeyError::InvalidToken(raw_token.to_string()));
            }
            let lower = tok.to_ascii_lowercase();
            let parsed_mod = match lower.as_str() {
                "ctrl" | "control" => Some(Modifier::Ctrl),
                "alt" | "option" => Some(Modifier::Alt),
                "shift" => Some(Modifier::Shift),
                "super" | "meta" | "win" | "cmd" | "command" => Some(Modifier::Super),
                _ => None,
            };
            if let Some(m) = parsed_mod {
                if !modifiers.contains(&m) {
                    modifiers.push(m);
                }
                continue;
            }

            let parsed_key = match lower.as_str() {
                "space" => KeyCode::Space,
                "esc" | "escape" => KeyCode::Escape,
                "f1" => KeyCode::F1,
                "f2" => KeyCode::F2,
                "f3" => KeyCode::F3,
                "f4" => KeyCode::F4,
                "f5" => KeyCode::F5,
                "f6" => KeyCode::F6,
                "f7" => KeyCode::F7,
                "f8" => KeyCode::F8,
                "f9" => KeyCode::F9,
                "f10" => KeyCode::F10,
                "f11" => KeyCode::F11,
                "f12" => KeyCode::F12,
                _ => {
                    let mut chars = tok.chars();
                    match (chars.next(), chars.next()) {
                        (Some(ch), None) if ch.is_ascii_alphanumeric() => {
                            KeyCode::Char(ch.to_ascii_uppercase())
                        }
                        _ => return Err(HotkeyError::InvalidToken(tok.to_string())),
                    }
                }
            };

            if primary.is_some() {
                return Err(HotkeyError::MultiplePrimaryKeys);
            }
            primary = Some(parsed_key);
        }

        let key = primary.ok_or(HotkeyError::MissingPrimaryKey)?;
        if key == KeyCode::Escape {
            return Err(HotkeyError::ReservedAbortKey);
        }
        modifiers.sort_unstable();
        Ok(Self { modifiers, key })
    }

    /// Returns `true` if `key` matches and every required modifier is currently held.
    #[must_use]
    pub fn matches_press(&self, key: KeyCode, held_modifiers: &[Modifier]) -> bool {
        self.key == key && self.modifiers.iter().all(|m| held_modifiers.contains(m))
    }
}

/// Raw OS key transition emitted by an [`OsHotkeyDriver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawKeyEvent {
    pub key: KeyCode,
    pub modifiers: Vec<Modifier>,
    pub pressed: bool,
    pub is_repeat: bool,
    pub at: Instant,
}

/// Native global hotkey backend detected for the current host OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HotkeyBackendKind {
    WindowsRegisterHotKey,
    LinuxWaylandPortal,
    LinuxX11OrEvdev,
    MacOsCgEventTap,
    Virtual,
}

impl HotkeyBackendKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WindowsRegisterHotKey => "windows-register-hotkey",
            Self::LinuxWaylandPortal => "linux-wayland-portal",
            Self::LinuxX11OrEvdev => "linux-x11-or-evdev",
            Self::MacOsCgEventTap => "macos-cg-event-tap",
            Self::Virtual => "virtual",
        }
    }
}

/// Detect the preferred OS global hotkey backend without opening display hooks.
#[must_use]
pub fn detect_hotkey_backend() -> HotkeyBackendKind {
    #[cfg(target_os = "windows")]
    {
        HotkeyBackendKind::WindowsRegisterHotKey
    }
    #[cfg(target_os = "macos")]
    {
        HotkeyBackendKind::MacOsCgEventTap
    }
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            HotkeyBackendKind::LinuxWaylandPortal
        } else {
            HotkeyBackendKind::LinuxX11OrEvdev
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        HotkeyBackendKind::Virtual
    }
}

/// Trait implemented by native OS global hotkey listeners and virtual test drivers.
pub trait OsHotkeyDriver {
    fn backend_name(&self) -> &'static str;
    fn register(&mut self, ptt: &HotkeyBinding) -> Result<(), HotkeyError>;
    fn poll_event(&mut self) -> Option<RawKeyEvent>;
}

/// Deterministic queue-backed driver for headless CI and integration tests.
#[derive(Debug, Default)]
pub struct VirtualHotkeyDriver {
    registered_ptt: Option<HotkeyBinding>,
    queue: VecDeque<RawKeyEvent>,
}

impl VirtualHotkeyDriver {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_raw(&mut self, event: RawKeyEvent) {
        self.queue.push_back(event);
    }

    #[must_use]
    pub fn registered_ptt(&self) -> Option<&HotkeyBinding> {
        self.registered_ptt.as_ref()
    }
}

impl OsHotkeyDriver for VirtualHotkeyDriver {
    fn backend_name(&self) -> &'static str {
        HotkeyBackendKind::Virtual.as_str()
    }

    fn register(&mut self, ptt: &HotkeyBinding) -> Result<(), HotkeyError> {
        self.registered_ptt = Some(ptt.clone());
        Ok(())
    }

    fn poll_event(&mut self) -> Option<RawKeyEvent> {
        self.queue.pop_front()
    }
}

/// Translates raw OS key events into debounced [`HotkeyEvent`] transitions
/// wired directly to [`AbortLatch`].
#[derive(Debug)]
pub struct GlobalHotkeyRouter {
    ptt_binding: HotkeyBinding,
    latch: SharedAbortLatch,
    ptt_held: bool,
}

impl GlobalHotkeyRouter {
    #[must_use]
    pub fn new(ptt_binding: HotkeyBinding, latch: AbortLatch) -> Self {
        Self::with_shared_latch(ptt_binding, SharedAbortLatch::from_latch(latch))
    }

    #[must_use]
    pub fn with_shared_latch(ptt_binding: HotkeyBinding, latch: SharedAbortLatch) -> Self {
        Self {
            ptt_binding,
            latch,
            ptt_held: false,
        }
    }

    #[must_use]
    pub fn shared_latch(&self) -> SharedAbortLatch {
        self.latch.clone()
    }

    #[must_use]
    pub fn abort_signal(&self) -> AbortSignal {
        self.latch.signal()
    }

    #[must_use]
    pub const fn is_ptt_held(&self) -> bool {
        self.ptt_held
    }

    /// Process a single [`RawKeyEvent`].
    /// - Ignores OS key-repeat events (`is_repeat == true`) so held Escape never
    ///   falsely triggers double-Esc and held PTT never resets `AbortSignal`.
    /// - Always routes `Escape` press (regardless of held modifiers) to `AbortLatch`.
    /// - Releases PTT on primary key-up even if modifiers were released first.
    pub fn process_raw(&mut self, event: RawKeyEvent) -> Option<HotkeyEvent> {
        if event.is_repeat {
            return None;
        }

        if event.key == KeyCode::Escape {
            if !event.pressed {
                return None;
            }
            let out = self.latch.handle_event(HotkeyEvent::EscPressed, event.at);
            if matches!(out, Some(HotkeyEvent::AbortTriggered)) {
                self.ptt_held = false;
            }
            return out;
        }

        if event.pressed {
            if !self.ptt_held && self.ptt_binding.matches_press(event.key, &event.modifiers) {
                self.ptt_held = true;
                return self
                    .latch
                    .handle_event(HotkeyEvent::PushToTalkDown, event.at);
            }
            None
        } else if self.ptt_held && event.key == self.ptt_binding.key {
            self.ptt_held = false;
            self.latch.handle_event(HotkeyEvent::PushToTalkUp, event.at)
        } else {
            None
        }
    }
}
