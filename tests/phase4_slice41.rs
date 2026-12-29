//! Phase 4 Slice 41 — Zero-LLM hover, clear-field, scroll-to-control grounding,
//! expanded mechanical reflexes, and Slice 40 Round 2 P2 polish tests.

use jarvis_context_router_mcp::grounding::{GroundingResult, VisibleControl, ground_voice_command};
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::safety::{SafetyVerdict, evaluate_tool_call};
use jarvis_context_router_mcp::streaming::{
    StreamingDecision, StreamingPolicy, TranscriptChunk, contains_barge_in,
};

fn ctrl(index: u32, role: Option<&str>, label: &str, nearby: Option<&str>) -> VisibleControl {
    VisibleControl {
        index,
        role: role.map(ToString::to_string),
        label: label.to_string(),
        nearby_text: nearby.map(ToString::to_string),
    }
}

#[test]
fn grounds_hover_commands_with_literal_first_and_ordinal_disambiguation() {
    let controls = vec![
        ctrl(1, Some("button"), "Account", Some("Header")),
        ctrl(2, Some("button"), "Account", Some("Sidebar")),
        ctrl(3, Some("link"), "First Help", None),
        ctrl(4, Some("link"), "Help", None),
        ctrl(5, Some("menuitem"), "Settings", None),
    ];

    for cmd in [
        "hover Settings",
        "hover over the Settings menu",
        "mouse over Settings",
        "point at Settings",
        "point to Settings",
    ] {
        match ground_voice_command(cmd, &controls) {
            GroundingResult::Grounded(action) => {
                assert_eq!(action.tool_call.tool, "browser_act");
                assert_eq!(action.tool_call.arguments["action"], "hover");
                assert_eq!(action.tool_call.arguments["index"], 5);
                assert_eq!(action.ui_ctx.control_label.as_deref(), Some("Settings"));
            }
            other => panic!("expected Grounded hover for {cmd:?}, got {other:?}"),
        }
    }

    // Literal ordinal-prefixed label is never hijacked by ordinal stripping.
    match ground_voice_command("hover over First Help", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "hover");
            assert_eq!(action.tool_call.arguments["index"], 3);
        }
        other => panic!("expected literal [3] First Help, got {other:?}"),
    }

    // Ordinal disambiguation selects the 2nd Account control.
    match ground_voice_command("hover over the second Account", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "hover");
            assert_eq!(action.tool_call.arguments["index"], 2);
        }
        other => panic!("expected Grounded [2] second Account, got {other:?}"),
    }

    // Without ordinal, duplicate Account fails closed as Ambiguous.
    assert!(matches!(
        ground_voice_command("hover Account", &controls),
        GroundingResult::Ambiguous { candidates } if candidates.len() == 2
    ));
}

#[test]
fn grounds_clear_field_commands_filtering_fillable_roles_and_blocking_sensitive_fields() {
    let controls = vec![
        ctrl(1, Some("button"), "Email", None),
        ctrl(2, Some("textbox"), "Email", Some("Primary")),
        ctrl(3, Some("textbox"), "Email", Some("Secondary")),
        ctrl(4, Some("password"), "Password", None),
        ctrl(5, Some("textbox"), "One-time token", None),
        ctrl(6, Some("searchbox"), "Search", None),
    ];

    for cmd in [
        "clear Search",
        "clear out the Search box",
        "empty Search field",
        "empty out Search",
    ] {
        match ground_voice_command(cmd, &controls) {
            GroundingResult::Grounded(action) => {
                assert_eq!(action.tool_call.tool, "browser_act");
                assert_eq!(action.tool_call.arguments["action"], "fill");
                assert_eq!(action.tool_call.arguments["index"], 6);
                assert_eq!(action.tool_call.arguments["text"], "");
                assert_eq!(
                    evaluate_tool_call(&action.tool_call, Some(&action.ui_ctx)),
                    SafetyVerdict::Allow
                );
            }
            other => panic!("expected Grounded clear for {cmd:?}, got {other:?}"),
        }
    }

    // Non-fillable button [1] Email is filtered out; ordinal selects 2nd textbox [3].
    match ground_voice_command("clear the second Email field", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["text"], "");
        }
        other => panic!("expected Grounded [3] second Email, got {other:?}"),
    }

    // Sensitive fields (password role and hyphenated "One-time token") remain blocked fail-closed.
    for sensitive_cmd in ["clear Password", "clear One-time token"] {
        match ground_voice_command(sensitive_cmd, &controls) {
            GroundingResult::Grounded(action) => {
                assert!(
                    matches!(
                        evaluate_tool_call(&action.tool_call, Some(&action.ui_ctx)),
                        SafetyVerdict::Block { .. }
                    ),
                    "{sensitive_cmd:?} must be blocked fail-closed by safety gate"
                );
            }
            other => {
                panic!("expected Grounded before safety block for {sensitive_cmd:?}, got {other:?}")
            }
        }
    }
}

#[test]
fn grounds_scroll_to_control_while_preserving_top_and_bottom_page_reflexes() {
    let controls = vec![
        ctrl(1, Some("region"), "Pricing", None),
        ctrl(2, Some("button"), "Reviews", Some("Section 1")),
        ctrl(3, Some("button"), "Reviews", Some("Section 2")),
        ctrl(4, Some("button"), "Top", None),
        ctrl(5, Some("button"), "Bottom", None),
    ];

    for cmd in [
        "scroll to Pricing",
        "scroll down to the Pricing section",
        "scroll up to Pricing",
    ] {
        match ground_voice_command(cmd, &controls) {
            GroundingResult::Grounded(action) => {
                assert_eq!(action.tool_call.tool, "browser_act");
                assert_eq!(action.tool_call.arguments["action"], "scroll_into_view");
                assert_eq!(action.tool_call.arguments["index"], 1);
            }
            other => panic!("expected Grounded scroll_into_view for {cmd:?}, got {other:?}"),
        }
    }

    match ground_voice_command("scroll to the last Reviews", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "scroll_into_view");
            assert_eq!(action.tool_call.arguments["index"], 3);
        }
        other => panic!("expected Grounded [3] last Reviews, got {other:?}"),
    }

    // Page-level "scroll to top" / "scroll to bottom" (including up/down variants) bypass control grounding so reflexes win.
    let policy = StreamingPolicy::default();
    for (cmd, expected_key) in [
        ("scroll to top", "home"),
        ("scroll to the top of the page", "home"),
        ("scroll up to top", "home"),
        ("scroll up to the top of the page", "home"),
        ("scroll to bottom", "end"),
        ("scroll to the bottom of the page", "end"),
        ("scroll down to bottom", "end"),
        ("scroll down to the bottom of the page", "end"),
    ] {
        assert_eq!(
            ground_voice_command(cmd, &controls),
            GroundingResult::NoMatch
        );
        let decision = policy.evaluate(
            &TranscriptChunk {
                text: cmd.to_string(),
                is_final: true,
                stability_ms: 300,
            },
            &controls,
        );
        match decision {
            StreamingDecision::DispatchFinal { tool_call, .. } => {
                assert_eq!(tool_call.tool, "browser_act");
                assert_eq!(tool_call.arguments["action"], "press_key");
                assert_eq!(tool_call.arguments["key"], expected_key);
            }
            other => panic!("expected DispatchFinal reflex for {cmd:?}, got {other:?}"),
        }
    }
}

#[test]
fn expanded_mechanical_reflexes_cover_page_navigation_zoom_edit_and_scroll_variants() {
    let key_cases = [
        ("top of page", "home"),
        ("go to top", "home"),
        ("bottom of page", "end"),
        ("go to bottom", "end"),
        ("zoom in", "ctrl+equal"),
        ("zoom out", "ctrl+minus"),
        ("reset zoom", "ctrl+0"),
        ("redo", "ctrl+shift+z"),
        ("select all", "ctrl+a"),
        ("reopen tab", "ctrl+shift+t"),
        ("reopen closed tab", "ctrl+shift+t"),
    ];
    for (cmd, expected_key) in key_cases {
        let call = match_reflex(cmd).unwrap_or_else(|| panic!("expected reflex for {cmd:?}"));
        assert_eq!(call.tool, "browser_act");
        assert_eq!(call.arguments["action"], "press_key");
        assert_eq!(call.arguments["key"], expected_key);
    }

    let dup = match_reflex("duplicate tab").expect("duplicate tab reflex");
    assert_eq!(dup.tool, "browser_tabs");
    assert_eq!(dup.arguments["action"], "duplicate");

    let scroll_cases = [
        ("scroll left", "left", 500),
        ("scroll right", "right", 500),
        ("scroll down a lot", "down", 1200),
        ("scroll up a lot", "up", 1200),
        ("scroll down a little", "down", 200),
        ("scroll up a little", "up", 200),
    ];
    for (cmd, dir, amt) in scroll_cases {
        let call =
            match_reflex(cmd).unwrap_or_else(|| panic!("expected scroll reflex for {cmd:?}"));
        assert_eq!(call.tool, "browser_act");
        assert_eq!(call.arguments["action"], "scroll");
        assert_eq!(call.arguments["direction"], dir);
        assert_eq!(call.arguments["amount"], amt);
    }
}

#[test]
fn compound_steps_negations_and_streaming_barge_in_gates_for_hover_clear_and_scroll() {
    let controls = vec![
        ctrl(1, Some("button"), "Stop Recording", None),
        ctrl(2, Some("textbox"), "Cancel Reason", None),
        ctrl(3, Some("region"), "Pricing", None),
    ];

    // Compound steps and negations fail closed (NoMatch).
    for rejected in [
        "hover Stop Recording and click Pricing",
        "click Pricing and mouse over Stop Recording",
        "click Pricing then point at Stop Recording",
        "clear Cancel Reason and point to Pricing",
        "clear Cancel Reason then hover Pricing",
        "scroll to Pricing and clear Cancel Reason",
        "don't hover Stop Recording",
        "do not clear Cancel Reason",
        "never scroll to Pricing",
    ] {
        assert_eq!(
            ground_voice_command(rejected, &controls),
            GroundingResult::NoMatch,
            "{rejected:?} must return NoMatch"
        );
    }

    // UI-targeted hover/clear/scroll prefixes must not false-trigger barge-in on control labels.
    assert!(contains_barge_in("hover Stop Recording").is_none());
    assert!(contains_barge_in("clear Cancel Reason").is_none());
    assert!(contains_barge_in("scroll to Stop Recording").is_none());
    // Trailing interrupt clause still triggers barge-in immediately.
    assert_eq!(
        contains_barge_in("hover Stop Recording, stop"),
        Some("stop")
    );
    assert_eq!(
        contains_barge_in("clear Cancel Reason - abort"),
        Some("abort")
    );

    // Partial hover/clear/scroll commands hold until final (never premature dispatch).
    let policy = StreamingPolicy::default();
    for partial in [
        "hover over",
        "point at",
        "hover Stop Recording",
        "clear Cancel Reason",
        "scroll to Pricing",
    ] {
        let decision = policy.evaluate(
            &TranscriptChunk {
                text: partial.to_string(),
                is_final: false,
                stability_ms: 500,
            },
            &controls,
        );
        assert!(
            matches!(decision, StreamingDecision::HoldUntilFinal { .. }),
            "partial {partial:?} must HoldUntilFinal, got {decision:?}"
        );
    }
}

#[test]
fn slice40_round2_p2_polish_quoted_inner_apostrophe_duplicate_literal_ordinals_and_multibyte_utf8()
{
    let controls = vec![
        ctrl(1, Some("textbox"), "Notes", None),
        ctrl(2, Some("textbox"), "First Name", Some("Passenger 1")),
        ctrl(3, Some("textbox"), "First Name", Some("Passenger 2")),
    ];

    // Single-quoted value containing an inner apostrophe must preserve full value.
    match ground_voice_command("type 'don't stop' into Notes", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "don't stop");
        }
        other => panic!("expected Grounded for single-quoted inner apostrophe, got {other:?}"),
    }

    // Duplicate literal ordinal-prefixed labels disambiguated by leading ordinal.
    match ground_voice_command("fill the second First Name with Ada", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["text"], "Ada");
        }
        other => panic!("expected Grounded [3] second First Name, got {other:?}"),
    }

    // Multi-byte UTF-8 curly apostrophe and single-quoted UTF-8 inner apostrophe never panic.
    match ground_voice_command("type café’s latte into Notes", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "café’s latte");
        }
        other => panic!("expected Grounded for UTF-8 curly apostrophe, got {other:?}"),
    }
    match ground_voice_command("type 'café's latte' into Notes", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "café's latte");
        }
        other => {
            panic!("expected Grounded for single-quoted UTF-8 inner apostrophe, got {other:?}")
        }
    }

    // Reserved "select all" reflex must NEVER be hijacked by visible controls labeled "All" / "All Mail".
    let all_controls = vec![
        ctrl(1, Some("tab"), "All", None),
        ctrl(2, Some("link"), "All Mail", None),
    ];
    assert_eq!(
        ground_voice_command("select all", &all_controls),
        GroundingResult::NoMatch
    );
    let policy = StreamingPolicy::default();
    match policy.evaluate(
        &TranscriptChunk {
            text: "select all".to_string(),
            is_final: true,
            stability_ms: 300,
        },
        &all_controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.tool, "browser_act");
            assert_eq!(tool_call.arguments["action"], "press_key");
            assert_eq!(tool_call.arguments["key"], "ctrl+a");
        }
        other => panic!("expected DispatchFinal ctrl+a for 'select all', got {other:?}"),
    }
}
