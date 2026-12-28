//! Push-to-talk lifecycle and double-Esc instant abort kill switch.

pub mod global_hotkey;
pub mod native_driver;

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Default window for detecting a double-Esc abort gesture.
pub const DEFAULT_DOUBLE_ESC_WINDOW: Duration = Duration::from_millis(450);

/// High-level input events handled by the thin client hotkey layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HotkeyEvent {
    PushToTalkDown,
    PushToTalkUp,
    EscPressed,
    AbortTriggered,
}

/// Shared lock-free abort flag checked by STT, streaming RIL typing, and MCP calls.
#[derive(Debug, Clone, Default)]
pub struct AbortSignal {
    flag: Arc<AtomicBool>,
}

impl AbortSignal {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }

    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

/// Stateful push-to-talk + double-Esc abort latch.
#[derive(Debug)]
pub struct AbortLatch {
    window: Duration,
    last_esc: Option<Instant>,
    ptt_active: bool,
    signal: AbortSignal,
}

impl Default for AbortLatch {
    fn default() -> Self {
        Self::new(DEFAULT_DOUBLE_ESC_WINDOW)
    }
}

impl AbortLatch {
    #[must_use]
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            last_esc: None,
            ptt_active: false,
            signal: AbortSignal::new(),
        }
    }

    #[must_use]
    pub fn signal(&self) -> AbortSignal {
        self.signal.clone()
    }

    #[must_use]
    pub const fn is_ptt_active(&self) -> bool {
        self.ptt_active
    }

    /// Process a hotkey event at timestamp `now`.
    /// Returns `Some(HotkeyEvent::AbortTriggered)` when double-Esc fires.
    pub fn handle_event(&mut self, event: HotkeyEvent, now: Instant) -> Option<HotkeyEvent> {
        match event {
            HotkeyEvent::PushToTalkDown => {
                self.signal.reset();
                self.ptt_active = true;
                Some(HotkeyEvent::PushToTalkDown)
            }
            HotkeyEvent::PushToTalkUp => {
                self.ptt_active = false;
                Some(HotkeyEvent::PushToTalkUp)
            }
            HotkeyEvent::EscPressed => {
                if let Some(prev) = self.last_esc
                    && now.saturating_duration_since(prev) <= self.window
                {
                    self.last_esc = None;
                    self.ptt_active = false;
                    self.signal.trigger();
                    return Some(HotkeyEvent::AbortTriggered);
                }
                self.last_esc = Some(now);
                Some(HotkeyEvent::EscPressed)
            }
            HotkeyEvent::AbortTriggered => {
                self.last_esc = None;
                self.ptt_active = false;
                self.signal.trigger();
                Some(HotkeyEvent::AbortTriggered)
            }
        }
    }

    pub fn clear(&mut self) {
        self.last_esc = None;
        self.ptt_active = false;
        self.signal.reset();
    }
}

/// Thread-safe shared [`AbortLatch`] handle so `GlobalHotkeyRouter` and
/// `JarvisOrchestrator` share a single authoritative abort/PTT state machine
/// without dual-latch drift.
#[derive(Debug, Clone)]
pub struct SharedAbortLatch {
    inner: Arc<Mutex<AbortLatch>>,
    signal: AbortSignal,
}

impl Default for SharedAbortLatch {
    fn default() -> Self {
        Self::new(DEFAULT_DOUBLE_ESC_WINDOW)
    }
}

impl SharedAbortLatch {
    #[must_use]
    pub fn new(window: Duration) -> Self {
        Self::from_latch(AbortLatch::new(window))
    }

    #[must_use]
    pub fn from_latch(latch: AbortLatch) -> Self {
        let signal = latch.signal();
        Self {
            inner: Arc::new(Mutex::new(latch)),
            signal,
        }
    }

    #[must_use]
    pub fn signal(&self) -> AbortSignal {
        self.signal.clone()
    }

    #[must_use]
    pub fn same_instance(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    #[must_use]
    pub fn is_ptt_active(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_ptt_active()
    }

    pub fn handle_event(&self, event: HotkeyEvent, now: Instant) -> Option<HotkeyEvent> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handle_event(event, now)
    }

    pub fn clear(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_esc_within_window_triggers_abort() {
        let mut latch = AbortLatch::new(Duration::from_millis(450));
        let signal = latch.signal();
        let t0 = Instant::now();

        assert_eq!(
            latch.handle_event(HotkeyEvent::PushToTalkDown, t0),
            Some(HotkeyEvent::PushToTalkDown)
        );
        assert!(latch.is_ptt_active());

        assert_eq!(
            latch.handle_event(HotkeyEvent::EscPressed, t0 + Duration::from_millis(50)),
            Some(HotkeyEvent::EscPressed)
        );
        assert!(!signal.is_aborted());

        assert_eq!(
            latch.handle_event(HotkeyEvent::EscPressed, t0 + Duration::from_millis(250)),
            Some(HotkeyEvent::AbortTriggered)
        );
        assert!(signal.is_aborted());
        assert!(!latch.is_ptt_active());
    }

    #[test]
    fn single_esc_after_window_does_not_abort() {
        let mut latch = AbortLatch::new(Duration::from_millis(450));
        let signal = latch.signal();
        let t0 = Instant::now();

        latch.handle_event(HotkeyEvent::EscPressed, t0);
        let result = latch.handle_event(HotkeyEvent::EscPressed, t0 + Duration::from_millis(600));
        assert_eq!(result, Some(HotkeyEvent::EscPressed));
        assert!(!signal.is_aborted());
    }

    #[test]
    fn new_ptt_press_resets_abort_signal() {
        let mut latch = AbortLatch::default();
        let signal = latch.signal();
        let t0 = Instant::now();

        latch.handle_event(HotkeyEvent::AbortTriggered, t0);
        assert!(signal.is_aborted());

        latch.handle_event(HotkeyEvent::PushToTalkDown, t0 + Duration::from_millis(10));
        assert!(!signal.is_aborted());
        assert!(latch.is_ptt_active());
    }
}
