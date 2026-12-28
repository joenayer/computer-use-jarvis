//! Native OS global hotkey and double-Esc abort drivers:
//! - Safe 100% zero-`unsafe` Linux `evdev` (`struct input_event`, 24-byte 64-bit layout) decoder
//! - Per-scancode modifier tracking + `SYN_DROPPED` / `reset()` stuck-modifier recovery
//! - Cross-platform line-protocol key-event parser (`DOWN Ctrl+Space`, `UP Escape`, etc.)
//! - Non-invasive host capability probe safe for headless CI environments.

use crate::HotkeyEvent;
use crate::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBackendKind, HotkeyBinding, HotkeyError, KeyCode, Modifier,
    RawKeyEvent, detect_hotkey_backend,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::time::Instant;

/// Size in bytes of a 64-bit Linux `struct input_event` (`tv_sec: i64`, `tv_usec: i64`,
/// `type: u16`, `code: u16`, `value: i32`).
pub const LINUX_INPUT_EVENT_SIZE_64: usize = 24;

/// Linux `EV_SYN` synchronization event type constant.
pub const LINUX_EV_SYN: u16 = 0;

/// Linux `SYN_DROPPED` event code indicating kernel ring-buffer overrun.
pub const LINUX_SYN_DROPPED: u16 = 3;

/// Linux `EV_KEY` event type constant.
pub const LINUX_EV_KEY: u16 = 1;

/// Standard Linux `input-event-codes.h` scancode for `KEY_ESC`.
pub const LINUX_KEY_ESC: u16 = 1;

/// Standard Linux `input-event-codes.h` scancode for `KEY_LEFTCTRL`.
pub const LINUX_KEY_LEFTCTRL: u16 = 29;

/// Standard Linux `input-event-codes.h` scancode for `KEY_LEFTSHIFT`.
pub const LINUX_KEY_LEFTSHIFT: u16 = 42;

/// Standard Linux `input-event-codes.h` scancode for `KEY_LEFTALT`.
pub const LINUX_KEY_LEFTALT: u16 = 56;

/// Standard Linux `input-event-codes.h` scancode for `KEY_SPACE`.
pub const LINUX_KEY_SPACE: u16 = 57;

/// Maximum accepted byte length for a cross-platform key-event token line.
pub const MAX_KEY_EVENT_LINE_BYTES: usize = 256;

/// Decoded Linux `evdev` `struct input_event`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinuxInputEvent {
    pub tv_sec: i64,
    pub tv_usec: i64,
    pub event_type: u16,
    pub code: u16,
    pub value: i32,
}

/// Decode a 24-byte little-endian 64-bit Linux `struct input_event` without `unsafe`.
#[must_use]
pub fn decode_linux_input_event_64(bytes: &[u8; LINUX_INPUT_EVENT_SIZE_64]) -> LinuxInputEvent {
    let tv_sec = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let tv_usec = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let event_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let code = u16::from_le_bytes([bytes[18], bytes[19]]);
    let value = i32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    LinuxInputEvent {
        tv_sec,
        tv_usec,
        event_type,
        code,
        value,
    }
}

/// Target produced by mapping a Linux `EV_KEY` scancode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxKeyTarget {
    Modifier(Modifier),
    Key(KeyCode),
}

/// Map standard Linux `input-event-codes.h` keycodes to [`LinuxKeyTarget`].
#[must_use]
pub const fn linux_keycode_to_hotkey(code: u16) -> Option<LinuxKeyTarget> {
    match code {
        1 => Some(LinuxKeyTarget::Key(KeyCode::Escape)),
        29 | 97 => Some(LinuxKeyTarget::Modifier(Modifier::Ctrl)),
        42 | 54 => Some(LinuxKeyTarget::Modifier(Modifier::Shift)),
        56 | 100 => Some(LinuxKeyTarget::Modifier(Modifier::Alt)),
        125 | 126 => Some(LinuxKeyTarget::Modifier(Modifier::Super)),
        57 => Some(LinuxKeyTarget::Key(KeyCode::Space)),
        59 => Some(LinuxKeyTarget::Key(KeyCode::F1)),
        60 => Some(LinuxKeyTarget::Key(KeyCode::F2)),
        61 => Some(LinuxKeyTarget::Key(KeyCode::F3)),
        62 => Some(LinuxKeyTarget::Key(KeyCode::F4)),
        63 => Some(LinuxKeyTarget::Key(KeyCode::F5)),
        64 => Some(LinuxKeyTarget::Key(KeyCode::F6)),
        65 => Some(LinuxKeyTarget::Key(KeyCode::F7)),
        66 => Some(LinuxKeyTarget::Key(KeyCode::F8)),
        67 => Some(LinuxKeyTarget::Key(KeyCode::F9)),
        68 => Some(LinuxKeyTarget::Key(KeyCode::F10)),
        87 => Some(LinuxKeyTarget::Key(KeyCode::F11)),
        88 => Some(LinuxKeyTarget::Key(KeyCode::F12)),
        16 => Some(LinuxKeyTarget::Key(KeyCode::Char('Q'))),
        17 => Some(LinuxKeyTarget::Key(KeyCode::Char('W'))),
        18 => Some(LinuxKeyTarget::Key(KeyCode::Char('E'))),
        19 => Some(LinuxKeyTarget::Key(KeyCode::Char('R'))),
        20 => Some(LinuxKeyTarget::Key(KeyCode::Char('T'))),
        21 => Some(LinuxKeyTarget::Key(KeyCode::Char('Y'))),
        22 => Some(LinuxKeyTarget::Key(KeyCode::Char('U'))),
        23 => Some(LinuxKeyTarget::Key(KeyCode::Char('I'))),
        24 => Some(LinuxKeyTarget::Key(KeyCode::Char('O'))),
        25 => Some(LinuxKeyTarget::Key(KeyCode::Char('P'))),
        30 => Some(LinuxKeyTarget::Key(KeyCode::Char('A'))),
        31 => Some(LinuxKeyTarget::Key(KeyCode::Char('S'))),
        32 => Some(LinuxKeyTarget::Key(KeyCode::Char('D'))),
        33 => Some(LinuxKeyTarget::Key(KeyCode::Char('F'))),
        34 => Some(LinuxKeyTarget::Key(KeyCode::Char('G'))),
        35 => Some(LinuxKeyTarget::Key(KeyCode::Char('H'))),
        36 => Some(LinuxKeyTarget::Key(KeyCode::Char('J'))),
        37 => Some(LinuxKeyTarget::Key(KeyCode::Char('K'))),
        38 => Some(LinuxKeyTarget::Key(KeyCode::Char('L'))),
        44 => Some(LinuxKeyTarget::Key(KeyCode::Char('Z'))),
        45 => Some(LinuxKeyTarget::Key(KeyCode::Char('X'))),
        46 => Some(LinuxKeyTarget::Key(KeyCode::Char('C'))),
        47 => Some(LinuxKeyTarget::Key(KeyCode::Char('V'))),
        48 => Some(LinuxKeyTarget::Key(KeyCode::Char('B'))),
        49 => Some(LinuxKeyTarget::Key(KeyCode::Char('N'))),
        50 => Some(LinuxKeyTarget::Key(KeyCode::Char('M'))),
        _ => None,
    }
}

/// Stateful Linux `evdev` key-event decoder tracking individual physical
/// modifier scancodes (so releasing Left-Ctrl while holding Right-Ctrl keeps
/// `Modifier::Ctrl` active), recovering from `SYN_DROPPED`, and forwarding
/// primary key transitions directly into [`GlobalHotkeyRouter`].
#[derive(Debug, Default, Clone)]
pub struct LinuxEvdevKeyDecoder {
    held_modifier_codes: BTreeSet<u16>,
}

impl LinuxEvdevKeyDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all held modifier state (invoked automatically on `SYN_DROPPED`
    /// or manually on focus/device recovery).
    pub fn reset(&mut self) {
        self.held_modifier_codes.clear();
    }

    #[must_use]
    pub fn active_modifiers(&self) -> Vec<Modifier> {
        let mut mods = BTreeSet::new();
        for &code in &self.held_modifier_codes {
            if let Some(LinuxKeyTarget::Modifier(modifier)) = linux_keycode_to_hotkey(code) {
                mods.insert(modifier);
            }
        }
        mods.into_iter().collect()
    }

    /// Decode a [`LinuxInputEvent`] into a [`RawKeyEvent`], updating tracked
    /// modifier scancodes and automatically resetting on `SYN_DROPPED`.
    pub fn decode_raw_event(&mut self, ev: &LinuxInputEvent, now: Instant) -> Option<RawKeyEvent> {
        if ev.event_type == LINUX_EV_SYN && ev.code == LINUX_SYN_DROPPED {
            self.reset();
            return None;
        }
        if ev.event_type != LINUX_EV_KEY {
            return None;
        }
        let target = linux_keycode_to_hotkey(ev.code)?;
        match target {
            LinuxKeyTarget::Modifier(_) => {
                match ev.value {
                    1 | 2 => {
                        self.held_modifier_codes.insert(ev.code);
                    }
                    0 => {
                        self.held_modifier_codes.remove(&ev.code);
                    }
                    _ => {}
                }
                None
            }
            LinuxKeyTarget::Key(key) => {
                let (pressed, is_repeat) = match ev.value {
                    0 => (false, false),
                    1 => (true, false),
                    2 => (true, true),
                    _ => return None,
                };
                Some(RawKeyEvent {
                    key,
                    modifiers: self.active_modifiers(),
                    pressed,
                    is_repeat,
                    at: now,
                })
            }
        }
    }

    /// Process a decoded [`LinuxInputEvent`] and feed any resulting
    /// [`RawKeyEvent`] into `router`.
    pub fn process_event(
        &mut self,
        ev: &LinuxInputEvent,
        now: Instant,
        router: &mut GlobalHotkeyRouter,
    ) -> Option<HotkeyEvent> {
        let raw = self.decode_raw_event(ev, now)?;
        router.process_raw(raw)
    }
}

/// Parse a cross-platform hotkey bridge line of the form
/// `"DOWN Ctrl+Space"`, `"UP Ctrl+Space"`, `"DOWN Escape"`, or `"REPEAT Alt+Space"`.
///
/// Empty/comment lines (`# ...`) return `Ok(None)`. Control characters or
/// lines exceeding [`MAX_KEY_EVENT_LINE_BYTES`] are rejected.
pub fn parse_key_event_token_line(line: &str) -> Result<Option<RawKeyEvent>, HotkeyError> {
    if line.len() > MAX_KEY_EVENT_LINE_BYTES {
        return Err(HotkeyError::InvalidToken(
            "key event line exceeds 256-byte limit".to_string(),
        ));
    }
    if line
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\r' | '\n'))
    {
        return Err(HotkeyError::InvalidToken(
            "key event line contains control characters".to_string(),
        ));
    }
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(None);
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let action = parts.next().unwrap_or("");
    let spec = parts.next().map(str::trim).unwrap_or("");
    if spec.is_empty() {
        return Err(HotkeyError::MissingPrimaryKey);
    }

    let (pressed, is_repeat) = match action.to_ascii_uppercase().as_str() {
        "DOWN" => (true, false),
        "UP" => (false, false),
        "REPEAT" => (true, true),
        _ => return Err(HotkeyError::InvalidToken(action.to_string())),
    };

    let now = Instant::now();
    if spec.eq_ignore_ascii_case("escape") || spec.eq_ignore_ascii_case("esc") {
        return Ok(Some(RawKeyEvent {
            key: KeyCode::Escape,
            modifiers: Vec::new(),
            pressed,
            is_repeat,
            at: now,
        }));
    }

    let binding = HotkeyBinding::parse(spec)?;
    Ok(Some(RawKeyEvent {
        key: binding.key,
        modifiers: binding.modifiers,
        pressed,
        is_repeat,
        at: now,
    }))
}

/// Non-invasive snapshot of host OS global hotkey capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeHotkeyProbe {
    pub backend: HotkeyBackendKind,
    pub evdev_dir_present: bool,
    pub display_session_present: bool,
}

/// Probe host global hotkey capabilities without grabbing any keyboard device.
#[must_use]
pub fn probe_native_hotkey_capabilities() -> NativeHotkeyProbe {
    let backend = detect_hotkey_backend();
    #[cfg(target_os = "linux")]
    let evdev_dir_present = std::path::Path::new("/dev/input").is_dir();
    #[cfg(not(target_os = "linux"))]
    let evdev_dir_present = false;

    #[cfg(target_os = "linux")]
    let display_session_present =
        std::env::var_os("WAYLAND_DISPLAY").is_some() || std::env::var_os("DISPLAY").is_some();
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let display_session_present = true;
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let display_session_present = false;

    NativeHotkeyProbe {
        backend,
        evdev_dir_present,
        display_session_present,
    }
}
