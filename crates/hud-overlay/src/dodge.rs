//! HUD auto-dodge planner: relocates or temporarily hides the floating HUD pill
//! before a click executes underneath it so the overlay never intercepts clicks.

use serde::{Deserialize, Serialize};

/// Axis-aligned screen rectangle in desktop coordinates (supports negative
/// multi-monitor origins via signed `x`/`y` and overflow-safe `i64` bounds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl ScreenRect {
    #[must_use]
    pub fn right(&self) -> i64 {
        i64::from(self.x) + i64::from(self.width)
    }

    #[must_use]
    pub fn bottom(&self) -> i64 {
        i64::from(self.y) + i64::from(self.height)
    }

    /// Returns `true` if `self` and `other` have non-zero overlapping area.
    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        if self.width == 0 || self.height == 0 || other.width == 0 || other.height == 0 {
            return false;
        }
        i64::from(self.x) < other.right()
            && self.right() > i64::from(other.x)
            && i64::from(self.y) < other.bottom()
            && self.bottom() > i64::from(other.y)
    }

    /// Expand the rectangle symmetrically by `padding` pixels on every side.
    #[must_use]
    pub fn expanded(&self, padding: u32) -> Self {
        let pad_i32 = i32::try_from(padding).unwrap_or(i32::MAX);
        Self {
            x: self.x.saturating_sub(pad_i32),
            y: self.y.saturating_sub(pad_i32),
            width: self.width.saturating_add(padding.saturating_mul(2)),
            height: self.height.saturating_add(padding.saturating_mul(2)),
        }
    }

    /// Normalize degenerate zero-width or zero-height click targets into a
    /// minimum `1x1` point rect so collapsed/unmeasured AX nodes still trigger dodge.
    #[must_use]
    fn as_dodge_target(&self) -> Self {
        Self {
            x: self.x,
            y: self.y,
            width: self.width.max(1),
            height: self.height.max(1),
        }
    }
}

/// Docked anchor position for the floating HUD pill within a monitor viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HudAnchor {
    TopCenter,
    BottomCenter,
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

impl HudAnchor {
    /// Deterministic fallback preference order starting from the opposite vertical edge.
    #[must_use]
    pub fn fallback_order(self) -> [Self; 6] {
        match self {
            Self::TopCenter => [
                Self::TopCenter,
                Self::BottomCenter,
                Self::TopRight,
                Self::TopLeft,
                Self::BottomRight,
                Self::BottomLeft,
            ],
            Self::BottomCenter => [
                Self::BottomCenter,
                Self::TopCenter,
                Self::BottomRight,
                Self::BottomLeft,
                Self::TopRight,
                Self::TopLeft,
            ],
            Self::TopRight => [
                Self::TopRight,
                Self::BottomRight,
                Self::TopLeft,
                Self::BottomCenter,
                Self::TopCenter,
                Self::BottomLeft,
            ],
            Self::TopLeft => [
                Self::TopLeft,
                Self::BottomLeft,
                Self::TopRight,
                Self::BottomCenter,
                Self::TopCenter,
                Self::BottomRight,
            ],
            Self::BottomRight => [
                Self::BottomRight,
                Self::TopRight,
                Self::BottomLeft,
                Self::TopCenter,
                Self::BottomCenter,
                Self::TopLeft,
            ],
            Self::BottomLeft => [
                Self::BottomLeft,
                Self::TopLeft,
                Self::BottomRight,
                Self::TopCenter,
                Self::BottomCenter,
                Self::TopRight,
            ],
        }
    }
}

/// Geometry and current anchor of the floating HUD pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudLayout {
    pub viewport: ScreenRect,
    pub pill_width: u32,
    pub pill_height: u32,
    pub margin: u32,
    pub current_anchor: HudAnchor,
}

impl HudLayout {
    #[must_use]
    pub fn new(
        viewport: ScreenRect,
        pill_width: u32,
        pill_height: u32,
        margin: u32,
        current_anchor: HudAnchor,
    ) -> Self {
        Self {
            viewport,
            pill_width,
            pill_height,
            margin,
            current_anchor,
        }
    }

    /// Compute the screen rectangle of the pill for a given anchor inside `viewport`.
    #[must_use]
    pub fn pill_rect(&self, anchor: HudAnchor) -> ScreenRect {
        let margin_i64 = i64::from(self.margin);
        let pill_w_i64 = i64::from(self.pill_width);
        let pill_h_i64 = i64::from(self.pill_height);
        let vp_x = i64::from(self.viewport.x);
        let vp_y = i64::from(self.viewport.y);
        let vp_w = i64::from(self.viewport.width);
        let vp_h = i64::from(self.viewport.height);

        let left_x = vp_x + margin_i64;
        let center_x = vp_x + (vp_w - pill_w_i64) / 2;
        let right_x = (vp_x + vp_w - pill_w_i64 - margin_i64).max(vp_x);

        let top_y = vp_y + margin_i64;
        let bottom_y = (vp_y + vp_h - pill_h_i64 - margin_i64).max(vp_y);

        let (x64, y64) = match anchor {
            HudAnchor::TopCenter => (center_x.max(vp_x), top_y),
            HudAnchor::BottomCenter => (center_x.max(vp_x), bottom_y),
            HudAnchor::TopRight => (right_x, top_y),
            HudAnchor::TopLeft => (left_x, top_y),
            HudAnchor::BottomRight => (right_x, bottom_y),
            HudAnchor::BottomLeft => (left_x, bottom_y),
        };

        ScreenRect {
            x: i32::try_from(x64.clamp(i64::from(i32::MIN), i64::from(i32::MAX))).unwrap_or(0),
            y: i32::try_from(y64.clamp(i64::from(i32::MIN), i64::from(i32::MAX))).unwrap_or(0),
            width: self.pill_width,
            height: self.pill_height,
        }
    }
}

/// Decision returned by [`HudDodgePlanner::dodge_for_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DodgeOutcome {
    /// Current anchor is already clear of the click target.
    Clear { anchor: HudAnchor, rect: ScreenRect },
    /// Pill relocated to a non-overlapping anchor before the click executes.
    Moved {
        from: HudAnchor,
        to: HudAnchor,
        new_rect: ScreenRect,
    },
    /// Every anchor overlaps the target; hide the pill temporarily and restore afterward.
    TemporarilyHidden { restore_anchor: HudAnchor },
}

/// Stateful HUD auto-dodge planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HudDodgePlanner {
    layout: HudLayout,
}

impl HudDodgePlanner {
    #[must_use]
    pub fn new(layout: HudLayout) -> Self {
        Self { layout }
    }

    #[must_use]
    pub fn current_anchor(&self) -> HudAnchor {
        self.layout.current_anchor
    }

    /// Ensure the HUD pill will not occlude `target` (plus `safety_padding` px).
    /// Zero-area target rects are normalized to `1x1` point targets fail-closed.
    pub fn dodge_for_target(&mut self, target: ScreenRect, safety_padding: u32) -> DodgeOutcome {
        let effective_target = target.as_dodge_target();
        let current = self.layout.current_anchor;
        let current_rect = self.layout.pill_rect(current);
        if !current_rect
            .expanded(safety_padding)
            .intersects(&effective_target)
        {
            return DodgeOutcome::Clear {
                anchor: current,
                rect: current_rect,
            };
        }

        for candidate in current.fallback_order() {
            if candidate == current {
                continue;
            }
            let rect = self.layout.pill_rect(candidate);
            if !rect.expanded(safety_padding).intersects(&effective_target) {
                self.layout.current_anchor = candidate;
                return DodgeOutcome::Moved {
                    from: current,
                    to: candidate,
                    new_rect: rect,
                };
            }
        }

        DodgeOutcome::TemporarilyHidden {
            restore_anchor: current,
        }
    }
}
