use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::grounding::{
    GroundingResult, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::ril::{compile_ril, compile_ril_stream_chunk};
use jarvis_context_router_mcp::safety::{IrreversibleCategory, SafetyVerdict, evaluate_tool_call};
use jarvis_context_router_mcp::streaming::{
    StreamingDecision, StreamingPolicy, TranscriptChunk, strip_voice_lead_in,
};
use jarvis_context_router_mcp::url_resolver::resolve_voice_url;
use serde_json::json;

#[test]
fn arrow_navigation_and_explicit_key_reflexes_match_without_ui_collision() {
    let cases = [
        ("arrow up", "arrowup"),
        ("up arrow", "arrowup"),
        ("press up arrow", "arrowup"),
        ("arrow down", "arrowdown"),
        ("down arrow", "arrowdown"),
        ("press down arrow", "arrowdown"),
        ("arrow left", "arrowleft"),
        ("left arrow", "arrowleft"),
        ("press left arrow", "arrowleft"),
        ("arrow right", "arrowright"),
        ("right arrow", "arrowright"),
        ("press right arrow", "arrowright"),
        ("delete key", "delete"),
        ("press delete key", "delete"),
        ("home key", "home"),
        ("press home key", "home"),
        ("end key", "end"),
        ("press end key", "end"),
    ];

    for (utterance, expected_key) in cases {
        let call = match_reflex(utterance)
            .unwrap_or_else(|| panic!("expected reflex match for {utterance:?}"));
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

    // Bare "press delete" must NOT silently map to the Delete key reflex (fail-closed).
    assert!(match_reflex("press delete").is_none());
    assert!(match_reflex("press home").is_none());
    assert!(match_reflex("press end").is_none());
}

#[test]
fn browser_shortcut_reflexes_cover_address_bar_hard_reload_history_downloads_bookmark_fullscreen() {
    let cases = [
        ("focus address bar", "ctrl+l"),
        ("address bar", "ctrl+l"),
        ("url bar", "ctrl+l"),
        ("hard refresh", "ctrl+shift+r"),
        ("hard reload", "ctrl+shift+r"),
        ("open history", "ctrl+h"),
        ("show history", "ctrl+h"),
        ("open downloads", "ctrl+j"),
        ("show downloads", "ctrl+j"),
        ("bookmark page", "ctrl+d"),
        ("bookmark this page", "ctrl+d"),
        ("add bookmark", "ctrl+d"),
        ("fullscreen", "f11"),
        ("full screen", "f11"),
        ("toggle fullscreen", "f11"),
        ("toggle full screen", "f11"),
    ];

    for (utterance, expected_key) in cases {
        let call = match_reflex(utterance)
            .unwrap_or_else(|| panic!("expected reflex match for {utterance:?}"));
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

    // Lead-ins compose seamlessly with new reflexes and hold on partial transcripts.
    let controls = parse_snapshot_controls("[1] button \"Save\"");
    let policy = StreamingPolicy::default();

    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "hey jarvis, focus address bar".to_string(),
                is_final: false,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::HoldUntilFinal { .. }
    ));

    match policy.evaluate(
        &TranscriptChunk {
            text: "hey jarvis, please focus address bar!".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "press_key");
            assert_eq!(tool_call.arguments["key"], "ctrl+l");
        }
        other => panic!("expected DispatchFinal ctrl+l, got {other:?}"),
    }

    // Concatenated wake-word boundary check (no false stripping).
    assert_eq!(
        strip_voice_lead_in("heyjarvis scroll down"),
        "heyjarvis scroll down"
    );
}

#[test]
fn ril_parser_hardening_rejects_tab_and_trailing_tokens_and_streams_tab_deltas() {
    // `k` and `b` must reject tab-delimited trailing tokens.
    assert!(compile_ril("k enter\textra").is_err());
    assert!(compile_ril("k\tctrl+l\textra").is_err());
    assert!(compile_ril("b tab-1\ttab-2").is_err());
    assert!(compile_ril("b\ttab-1\textra").is_err());

    // Valid tab-delimited single-arg `k` and `b` still compile cleanly.
    let k = compile_ril("k\tctrl+l").expect("tab k compiles");
    assert_eq!(k.tool, "browser_act");
    assert_eq!(k.arguments["action"], "press_key");
    assert_eq!(k.arguments["key"], "ctrl+l");

    let b = compile_ril("b\ttab-42").expect("tab b compiles");
    assert_eq!(b.tool, "browser_tabs");
    assert_eq!(b.arguments["action"], "switch");
    assert_eq!(b.arguments["tab_id"], "tab-42");

    // `s` must reject trailing tokens after amount.
    assert!(compile_ril("s down 600 extra").is_err());
    assert!(compile_ril("s down 600\textra").is_err());
    let s = compile_ril("s\tdown\t600").expect("tab s compiles");
    assert_eq!(s.arguments["direction"], "down");
    assert_eq!(s.arguments["amount"], 600);

    // `compile_ril_stream_chunk` must handle tab-delimited partial `t` streams cleanly.
    assert_eq!(
        compile_ril_stream_chunk("t\t7\t\"hel"),
        Some((7, "hel".to_string()))
    );
    assert_eq!(
        compile_ril_stream_chunk("t 7\t\"hello\""),
        Some((7, "hello".to_string()))
    );
    assert_eq!(
        compile_ril_stream_chunk("t\t7 \"hi"),
        Some((7, "hi".to_string()))
    );
    assert_eq!(compile_ril_stream_chunk("t\t7\t\""), None);
    assert_eq!(compile_ril_stream_chunk("tab 7 \"hi"), None);

    // `compile_ril_stream_chunk` escape, trailing-quote, trailing-space, and malformed-ref edge cases.
    assert_eq!(compile_ril_stream_chunk("t 7 \"hello\" extra"), None);
    assert_eq!(
        compile_ril_stream_chunk("t 7 \"say \\\""),
        Some((7, "say \"".to_string()))
    );
    assert_eq!(
        compile_ril_stream_chunk("t 7 \"hello\"   "),
        Some((7, "hello".to_string()))
    );
    assert_eq!(
        compile_ril_stream_chunk("t 7 \"hello\\"),
        Some((7, "hello".to_string()))
    );
    assert_eq!(compile_ril_stream_chunk("t 7 \"\\"), None);
    assert_eq!(
        compile_ril_stream_chunk("t 7 \"a\\nb\\tc\\\\d\\\"e"),
        Some((7, "a\nb\tc\\d\"e".to_string()))
    );
    assert_eq!(compile_ril_stream_chunk("t nope \"hello\""), None);

    // `k` and `b` reject control chars, Unicode whitespace, quotes in `k`, and bare opcodes.
    assert!(compile_ril("k").is_err());
    assert!(compile_ril("b").is_err());
    assert!(compile_ril("s").is_err());
    assert!(compile_ril("k enter\x00").is_err());
    assert!(compile_ril("k ctrl+l\x07").is_err());
    assert!(compile_ril("k \"enter\"").is_err());
    assert!(compile_ril("k 'enter'").is_err());
    assert!(compile_ril("k enter\u{00A0}extra").is_err());
    assert!(compile_ril("b tab-1\x00").is_err());
    assert!(compile_ril("b tab-1\x1b").is_err());
    assert!(compile_ril("b tab-1\u{2003}extra").is_err());
    assert!(compile_ril("s down nope").is_err());
    assert!(compile_ril("s down 999999999999").is_err());
}

#[test]
fn delete_key_reflex_requires_delete_confirmation_even_without_ui_context() {
    for phrase in ["delete key", "press delete key"] {
        let call = match_reflex(phrase).expect("delete key reflex");
        assert!(
            matches!(
                evaluate_tool_call(&call, None),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::Delete,
                    ..
                }
            ),
            "expected Delete confirmation for {phrase:?}"
        );
    }

    for chord in ["delete", "DELETE", "shift+delete", "ctrl+shift+delete"] {
        let call = McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": chord }),
        );
        assert!(
            matches!(
                evaluate_tool_call(&call, None),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::Delete,
                    ..
                }
            ),
            "expected Delete confirmation for chord {chord:?}"
        );
    }

    // Benign key presses remain allowed without confirmation.
    for safe_key in ["arrowup", "home", "end", "ctrl+l", "ctrl+h", "f11"] {
        let call = McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": safe_key }),
        );
        assert_eq!(evaluate_tool_call(&call, None), SafetyVerdict::Allow);
    }

    // StreamingPolicy holds partial and requires Delete confirmation on final.
    let controls = parse_snapshot_controls("[1] button \"Save\"");
    let policy = StreamingPolicy::default();
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "press delete key".to_string(),
                is_final: false,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::HoldUntilFinal { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "press delete key".to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::RequireConfirmation {
            category: IrreversibleCategory::Delete,
            ..
        }
    ));
}

#[test]
fn colliding_visible_controls_win_over_reflexes_and_url_resolver_does_not_hijack() {
    assert_eq!(resolve_voice_url("open history", None), Ok(None));
    assert_eq!(resolve_voice_url("open downloads", None), Ok(None));

    let colliding_controls = parse_snapshot_controls(
        "[1] textbox \"Address Bar\"\n\
         [2] link \"History\"\n\
         [3] link \"Downloads\"\n\
         [4] button \"Up Arrow\"\n\
         [5] button \"Delete Key\"",
    );

    let grounding_cases = [
        ("focus address bar", 1u64),
        ("open history", 2u64),
        ("open downloads", 3u64),
        ("press up arrow", 4u64),
        ("press delete key", 5u64),
    ];

    for (utterance, expected_index) in grounding_cases {
        match ground_voice_command(utterance, &colliding_controls) {
            GroundingResult::Grounded(action) => {
                assert_eq!(
                    action.tool_call.arguments["index"], expected_index,
                    "utterance={utterance:?}"
                );
            }
            other => panic!("expected Grounded({expected_index}) for {utterance:?}, got {other:?}"),
        }
    }

    // StreamingPolicy dispatches visible control when present, and falls back to reflex when absent.
    let policy = StreamingPolicy::default();
    match policy.evaluate(
        &TranscriptChunk {
            text: "open history".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &colliding_controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "click");
            assert_eq!(tool_call.arguments["index"], 2);
        }
        other => panic!("expected visible control click for 'open history', got {other:?}"),
    }

    let unrelated = parse_snapshot_controls("[1] button \"Save\"");
    match policy.evaluate(
        &TranscriptChunk {
            text: "open history".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &unrelated,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "press_key");
            assert_eq!(tool_call.arguments["key"], "ctrl+h");
        }
        other => panic!("expected reflex fallback ctrl+h for 'open history', got {other:?}"),
    }
}
