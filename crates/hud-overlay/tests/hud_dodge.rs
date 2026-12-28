use jarvis_hud_overlay::dodge::{DodgeOutcome, HudAnchor, HudDodgePlanner, HudLayout, ScreenRect};
use jarvis_hud_overlay::{ConsoleHudSink, HudState};

#[test]
fn hud_auto_dodges_when_click_target_overlaps_pill() {
    let viewport = ScreenRect {
        x: 0,
        y: 0,
        width: 1920,
        height: 1080,
    };
    let layout = HudLayout::new(viewport, 320, 48, 16, HudAnchor::TopCenter);
    let mut planner = HudDodgePlanner::new(layout);

    // Target far away in bottom-left -> stays Clear at TopCenter
    let far_target = ScreenRect {
        x: 100,
        y: 800,
        width: 120,
        height: 40,
    };
    assert!(matches!(
        planner.dodge_for_target(far_target, 12),
        DodgeOutcome::Clear {
            anchor: HudAnchor::TopCenter,
            ..
        }
    ));

    // Target directly under TopCenter pill -> moves cleanly to non-overlapping anchor
    let overlapping_target = ScreenRect {
        x: 880,
        y: 20,
        width: 160,
        height: 40,
    };
    match planner.dodge_for_target(overlapping_target, 12) {
        DodgeOutcome::Moved { from, to, new_rect } => {
            assert_eq!(from, HudAnchor::TopCenter);
            assert_ne!(to, HudAnchor::TopCenter);
            assert!(!new_rect.expanded(12).intersects(&overlapping_target));
        }
        other => panic!("expected Moved, got {other:?}"),
    }

    // Full-screen target overlapping all anchors -> TemporarilyHidden fail-closed
    assert!(matches!(
        planner.dodge_for_target(viewport, 0),
        DodgeOutcome::TemporarilyHidden { .. }
    ));
}

#[test]
fn hud_dodge_handles_negative_multimonitor_zero_area_and_tiny_viewport() {
    // Secondary display to the left of primary (-1920..0)
    let left_monitor = ScreenRect {
        x: -1920,
        y: 0,
        width: 1920,
        height: 1080,
    };
    let layout = HudLayout::new(left_monitor, 320, 48, 16, HudAnchor::TopCenter);
    let mut planner = HudDodgePlanner::new(layout);

    // Zero-area point target directly under TopCenter pill (-960, 32) MUST trigger dodge
    let point_target = ScreenRect {
        x: -960,
        y: 32,
        width: 0,
        height: 0,
    };
    assert!(matches!(
        planner.dodge_for_target(point_target, 8),
        DodgeOutcome::Moved {
            from: HudAnchor::TopCenter,
            to: HudAnchor::BottomCenter,
            ..
        }
    ));

    // Pill larger than tiny viewport must not panic and hides fail-closed on overlap
    let tiny_vp = ScreenRect {
        x: 0,
        y: 0,
        width: 100,
        height: 40,
    };
    let mut tiny_planner =
        HudDodgePlanner::new(HudLayout::new(tiny_vp, 320, 48, 16, HudAnchor::TopCenter));
    assert!(matches!(
        tiny_planner.dodge_for_target(
            ScreenRect {
                x: 50,
                y: 20,
                width: 10,
                height: 10,
            },
            0
        ),
        DodgeOutcome::TemporarilyHidden { .. }
    ));
}

#[test]
fn renders_captcha_handoff_and_first_frame_preview_hud_states() {
    let captcha_line = ConsoleHudSink::format_line(
        &HudState::CaptchaHandoff {
            challenge: "Cloudflare Turnstile".to_string(),
        },
        None,
    );
    assert!(captcha_line.contains("CAPTCHA"));
    assert!(captcha_line.contains("Cloudflare Turnstile"));

    let preview_line = ConsoleHudSink::format_line(
        &HudState::FirstFramePreview {
            target_window: "Chrome - Billing".to_string(),
            masked_regions: 2,
        },
        None,
    );
    assert!(preview_line.contains("PREVIEW"));
    assert!(preview_line.contains("masked=2"));
}
