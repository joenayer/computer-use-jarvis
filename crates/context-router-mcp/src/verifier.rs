//! Pre-click freshness, foreground focus-ownership, monotonic frame sequence,
//! idempotency ledger, and post-click change verification.
//!
//! Prevents premature/stale-frame clicks, cross-tab focus drift, clock-skew
//! spoofing, payment double-presses, and silent no-op clicks.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Snapshot of foreground UI state used for pre-click and post-click checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiFrameSnapshot {
    pub frame_seq: u64,
    pub active_window: String,
    pub active_tab_id: Option<String>,
    pub url: Option<String>,
    pub dom_hash: String,
    pub captured_at_ms: u64,
}

/// Expected foreground window and/or browser tab before dispatching a click/input.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusExpectation {
    pub window_title: Option<String>,
    pub tab_id: Option<String>,
}

/// Reason a pre-action check rejected dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreActionFailure {
    StaleFrame {
        age_ms: u64,
        max_age_ms: u64,
    },
    FutureFrameTimestamp {
        captured_at_ms: u64,
        now_ms: u64,
    },
    StaleFrameSequence {
        frame_seq: u64,
        last_seen_seq: u64,
    },
    InvalidFocusExpectation {
        reason: String,
    },
    WindowMismatch {
        expected: String,
        actual: String,
    },
    TabMismatch {
        expected: String,
        actual: Option<String>,
    },
    DuplicateNonIdempotent {
        action_key: String,
    },
}

/// Outcome of comparing pre-action and post-action UI snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostActionVerdict {
    /// Observable UI state (DOM hash, URL, tab, or active window) changed.
    VerifiedChanged,
    /// No observable change; action is idempotent so a bounded retry is safe.
    NoChangeRetryAllowed,
    /// No observable change on a non-idempotent action (or regressed frame); do NOT auto-retry.
    UncertainNoRetry,
}

/// Stateful verifier enforcing freshness, focus ownership, and idempotency.
#[derive(Debug, Clone)]
pub struct ActionVerifier {
    max_frame_age_ms: u64,
    last_frame_seq: Option<u64>,
    dispatched_non_idempotent: HashSet<String>,
}

impl ActionVerifier {
    #[must_use]
    pub fn new(max_frame_age_ms: u64) -> Self {
        Self {
            max_frame_age_ms,
            last_frame_seq: None,
            dispatched_non_idempotent: HashSet::new(),
        }
    }

    /// Verify frame freshness, monotonic sequence, focus ownership, and non-idempotent deduplication.
    pub fn check_pre_action(
        &self,
        expected: &FocusExpectation,
        current: &UiFrameSnapshot,
        now_ms: u64,
        action_key: &str,
        idempotent: bool,
    ) -> Result<(), PreActionFailure> {
        if current.captured_at_ms > now_ms {
            return Err(PreActionFailure::FutureFrameTimestamp {
                captured_at_ms: current.captured_at_ms,
                now_ms,
            });
        }

        let age_ms = now_ms - current.captured_at_ms;
        if age_ms > self.max_frame_age_ms {
            return Err(PreActionFailure::StaleFrame {
                age_ms,
                max_age_ms: self.max_frame_age_ms,
            });
        }

        if let Some(last_seq) = self.last_frame_seq
            && current.frame_seq < last_seq
        {
            return Err(PreActionFailure::StaleFrameSequence {
                frame_seq: current.frame_seq,
                last_seen_seq: last_seq,
            });
        }

        if let Some(expected_win) = &expected.window_title {
            let trimmed = expected_win.trim();
            if trimmed.is_empty() {
                return Err(PreActionFailure::InvalidFocusExpectation {
                    reason: "window_title expectation cannot be empty".to_string(),
                });
            }
            let exp_lower = trimmed.to_ascii_lowercase();
            let act_lower = current.active_window.to_ascii_lowercase();
            if !act_lower.contains(&exp_lower) {
                return Err(PreActionFailure::WindowMismatch {
                    expected: expected_win.clone(),
                    actual: current.active_window.clone(),
                });
            }
        }

        if let Some(expected_tab) = &expected.tab_id {
            let trimmed = expected_tab.trim();
            if trimmed.is_empty() {
                return Err(PreActionFailure::InvalidFocusExpectation {
                    reason: "tab_id expectation cannot be empty".to_string(),
                });
            }
            if current.active_tab_id.as_deref().map(str::trim) != Some(trimmed) {
                return Err(PreActionFailure::TabMismatch {
                    expected: expected_tab.clone(),
                    actual: current.active_tab_id.clone(),
                });
            }
        }

        let normalized_key = action_key.trim();
        if !idempotent && self.dispatched_non_idempotent.contains(normalized_key) {
            return Err(PreActionFailure::DuplicateNonIdempotent {
                action_key: normalized_key.to_string(),
            });
        }

        Ok(())
    }

    /// Observe a verified frame sequence number for monotonic tracking.
    pub fn observe_frame_seq(&mut self, frame_seq: u64) {
        self.last_frame_seq = Some(
            self.last_frame_seq
                .map_or(frame_seq, |prev| prev.max(frame_seq)),
        );
    }

    /// Record a non-idempotent action key as dispatched so it cannot double-fire.
    pub fn record_non_idempotent_dispatch(&mut self, action_key: impl Into<String>) {
        let key = action_key.into();
        self.dispatched_non_idempotent
            .insert(key.trim().to_string());
    }

    /// Verify whether the UI changed after dispatching an action.
    #[must_use]
    pub fn verify_post_action(
        &self,
        before: &UiFrameSnapshot,
        after: &UiFrameSnapshot,
        idempotent: bool,
    ) -> PostActionVerdict {
        if after.frame_seq < before.frame_seq || after.captured_at_ms < before.captured_at_ms {
            return PostActionVerdict::UncertainNoRetry;
        }
        fn norm_opt(val: Option<&str>) -> Option<&str> {
            val.map(str::trim).filter(|s| !s.is_empty())
        }
        let changed = before.dom_hash.trim() != after.dom_hash.trim()
            || norm_opt(before.url.as_deref()) != norm_opt(after.url.as_deref())
            || before.active_window.trim() != after.active_window.trim()
            || norm_opt(before.active_tab_id.as_deref())
                != norm_opt(after.active_tab_id.as_deref());
        if changed {
            if after.frame_seq == before.frame_seq {
                return PostActionVerdict::UncertainNoRetry;
            }
            PostActionVerdict::VerifiedChanged
        } else if idempotent {
            PostActionVerdict::NoChangeRetryAllowed
        } else {
            PostActionVerdict::UncertainNoRetry
        }
    }
}
