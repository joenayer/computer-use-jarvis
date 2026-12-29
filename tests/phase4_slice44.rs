use jarvis_context_router_mcp::grounding::parse_snapshot_controls;
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::ril::{compile_ril, compile_ril_stream_chunk};
use jarvis_context_router_mcp::streaming::{
    StreamingDecision, StreamingPolicy, TranscriptChunk, strip_voice_lead_in,
};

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
}
