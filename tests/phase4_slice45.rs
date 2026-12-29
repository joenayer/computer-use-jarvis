use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::grounding::{
    GroundingResult, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::ril::compile_ril;
use jarvis_context_router_mcp::safety::{IrreversibleCategory, SafetyVerdict, evaluate_tool_call};
use jarvis_context_router_mcp::streaming::{StreamingDecision, StreamingPolicy, TranscriptChunk};
use jarvis_context_router_mcp::url_resolver::resolve_voice_url;
use serde_json::json;

#[test]
fn escape_variants_and_reserved_reflex_precedence() {
    for phrase in ["escape", "esc", "press escape", "press esc"] {
        let call =
            match_reflex(phrase).unwrap_or_else(|| panic!("expected escape reflex for {phrase:?}"));
        assert_eq!(call.tool, "browser_act", "phrase={phrase:?}");
        assert_eq!(call.arguments["action"], "press_key", "phrase={phrase:?}");
        assert_eq!(call.arguments["key"], "escape", "phrase={phrase:?}");
    }

    // Reserved "press escape" / "press esc" must NOT be hijacked by visible "Escape"/"Esc" buttons.
    let controls = parse_snapshot_controls(
        "[1] button \"Escape\"\n\
         [2] button \"Esc\"",
    );
    let policy = StreamingPolicy::default();
    for phrase in ["press escape", "press esc", "hey jarvis, press esc!"] {
        assert_eq!(
            ground_voice_command(phrase, &controls),
            GroundingResult::NoMatch,
            "phrase={phrase:?}"
        );
        match policy.evaluate(
            &TranscriptChunk {
                text: phrase.to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ) {
            StreamingDecision::DispatchFinal { tool_call, .. } => {
                assert_eq!(tool_call.arguments["action"], "press_key");
                assert_eq!(tool_call.arguments["key"], "escape");
            }
            other => panic!("expected DispatchFinal(escape) for {phrase:?}, got {other:?}"),
        }
    }
}

#[test]
fn horizontal_scroll_magnitude_and_early_partial_dispatch() {
    let cases = [
        ("scroll left a lot", "left", 1200),
        ("scroll right a lot", "right", 1200),
        ("scroll left a little", "left", 200),
        ("scroll right a little", "right", 200),
    ];

    for (utterance, direction, amount) in cases {
        let call = match_reflex(utterance)
            .unwrap_or_else(|| panic!("expected scroll reflex for {utterance:?}"));
        assert_eq!(call.tool, "browser_act", "utterance={utterance:?}");
        assert_eq!(
            call.arguments["action"], "scroll",
            "utterance={utterance:?}"
        );
        assert_eq!(
            call.arguments["direction"], direction,
            "utterance={utterance:?}"
        );
        assert_eq!(call.arguments["amount"], amount, "utterance={utterance:?}");
    }

    let controls = parse_snapshot_controls("[1] button \"Save\"");
    let policy = StreamingPolicy::default();

    // Unstable partial waits for stability.
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "scroll right a lot".to_string(),
                is_final: false,
                stability_ms: 50,
            },
            &controls,
        ),
        StreamingDecision::WaitForStability { remaining_ms: 100 }
    ));

    // Stable partial dispatches early because scroll is strictly reversible.
    match policy.evaluate(
        &TranscriptChunk {
            text: "scroll right a lot".to_string(),
            is_final: false,
            stability_ms: 200,
        },
        &controls,
    ) {
        StreamingDecision::DispatchEarly { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "scroll");
            assert_eq!(tool_call.arguments["direction"], "right");
            assert_eq!(tool_call.arguments["amount"], 1200);
        }
        other => panic!("expected DispatchEarly for stable horizontal scroll, got {other:?}"),
    }
}

#[test]
fn find_navigation_window_devtools_and_focus_window_reflexes() {
    let key_cases = [
        ("find next", "f3"),
        ("next match", "f3"),
        ("find previous", "shift+f3"),
        ("previous match", "shift+f3"),
        ("prev match", "shift+f3"),
        ("new window", "ctrl+n"),
        ("open new window", "ctrl+n"),
        ("new incognito window", "ctrl+shift+n"),
        ("open incognito window", "ctrl+shift+n"),
        ("new private window", "ctrl+shift+n"),
        ("open private window", "ctrl+shift+n"),
        ("open devtools", "f12"),
        ("open dev tools", "f12"),
        ("developer tools", "f12"),
    ];

    for (utterance, expected_key) in key_cases {
        let call =
            match_reflex(utterance).unwrap_or_else(|| panic!("expected reflex for {utterance:?}"));
        assert_eq!(call.tool, "browser_act", "utterance={utterance:?}");
        assert_eq!(
            call.arguments["action"], "press_key",
            "utterance={utterance:?}"
        );
        assert_eq!(
            call.arguments["key"], expected_key,
            "utterance={utterance:?}"
        );
    }

    // Window-focus phrasing parity.
    for (utterance, expected_title) in [
        ("focus window Chrome", "chrome"),
        ("switch window to Firefox", "firefox"),
    ] {
        let call = match_reflex(utterance)
            .unwrap_or_else(|| panic!("expected focus_window reflex for {utterance:?}"));
        assert_eq!(call.tool, "desktop_act", "utterance={utterance:?}");
        assert_eq!(
            call.arguments["action"], "focus_window",
            "utterance={utterance:?}"
        );
        assert_eq!(
            call.arguments["title"], expected_title,
            "utterance={utterance:?}"
        );
    }

    // Fail-closed on empty or tab-targeted window-focus commands.
    for rejected in [
        "focus window",
        "focus window tab",
        "focus window tab 2",
        "switch window to",
        "switch window to tab",
        "switch window to tab 3",
    ] {
        assert!(
            match_reflex(rejected).is_none(),
            "expected None for {rejected:?}"
        );
    }

    // URL resolver does not hijack new browser-shortcut phrases.
    assert_eq!(resolve_voice_url("open new window", None), Ok(None));
    assert_eq!(resolve_voice_url("open devtools", None), Ok(None));
    assert_eq!(resolve_voice_url("open incognito window", None), Ok(None));

    // Colliding visible controls win over non-reserved reflexes.
    let colliding = parse_snapshot_controls(
        "[1] button \"New Window\"\n\
         [2] button \"DevTools\"",
    );
    let policy = StreamingPolicy::default();
    match policy.evaluate(
        &TranscriptChunk {
            text: "open devtools".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &colliding,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "click");
            assert_eq!(tool_call.arguments["index"], 2);
        }
        other => panic!("expected visible control click for 'open devtools', got {other:?}"),
    }

    // Reflex fires as fallback when no matching visible control exists.
    let unrelated = parse_snapshot_controls("[1] button \"Save\"");
    match policy.evaluate(
        &TranscriptChunk {
            text: "open devtools".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &unrelated,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "press_key");
            assert_eq!(tool_call.arguments["key"], "f12");
        }
        other => panic!("expected reflex fallback f12 for 'open devtools', got {other:?}"),
    }
}

#[test]
fn del_shorthand_alias_requires_delete_confirmation_in_browser_desktop_and_batch() {
    for tool in ["browser_act", "desktop_act"] {
        for chord in ["del", "DEL", "shift+del", "ctrl+shift+del"] {
            let call = McpToolCall::new(tool, json!({ "action": "press_key", "key": chord }));
            assert!(
                matches!(
                    evaluate_tool_call(&call, None),
                    SafetyVerdict::RequireConfirmation {
                        category: IrreversibleCategory::Delete,
                        ..
                    }
                ),
                "expected Delete confirmation for {tool} key={chord:?}"
            );
        }
    }

    // RIL `k del` compiles and is confirmation-gated by evaluate_tool_call.
    let ril_del = compile_ril("k del").expect("k del compiles");
    assert!(matches!(
        evaluate_tool_call(&ril_del, None),
        SafetyVerdict::RequireConfirmation {
            category: IrreversibleCategory::Delete,
            ..
        }
    ));

    // Wrapped inside a batch, `press_key("shift+del")` still requires Delete confirmation.
    let batch = McpToolCall::new(
        "batch",
        json!({
            "steps": [
                { "tool": "browser_act", "arguments": { "action": "press_key", "key": "shift+del" } }
            ]
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&batch, None),
        SafetyVerdict::RequireConfirmation {
            category: IrreversibleCategory::Delete,
            ..
        }
    ));
}
