use jarvis_context_router_mcp::grounding::{
    GroundingResult, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::safety::IrreversibleCategory;
use jarvis_context_router_mcp::streaming::{
    StreamingDecision, StreamingPolicy, TranscriptChunk, contains_barge_in,
};

#[test]
fn double_click_grounding_supports_variants_ordinals_and_safety() {
    let snapshot = r#"
[10] button "Invoice.pdf"
[11] row "Row"
[12] row "Row"
[13] button "Delete All"
[14] button "Stop Recording"
"#;
    let controls = parse_snapshot_controls(snapshot);

    match ground_voice_command("double click Invoice.pdf", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.tool, "browser_act");
            assert_eq!(action.tool_call.arguments["action"], "double_click");
            assert_eq!(action.tool_call.arguments["index"], 10);
        }
        other => panic!("expected Grounded double_click on Invoice.pdf, got {other:?}"),
    }

    match ground_voice_command("double-click on the second Row", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "double_click");
            assert_eq!(action.tool_call.arguments["index"], 12);
        }
        other => panic!("expected Grounded ordinal double_click on Row #12, got {other:?}"),
    }

    assert_eq!(
        ground_voice_command("don't double click Invoice.pdf", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("double click Invoice.pdf and click Delete All", &controls),
        GroundingResult::NoMatch
    );

    let policy = StreamingPolicy::default();
    let confirm = policy.evaluate(
        &TranscriptChunk {
            text: "double click Delete All".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    );
    match confirm {
        StreamingDecision::RequireConfirmation {
            tool_call,
            category,
            ..
        } => {
            assert_eq!(tool_call.arguments["action"], "double_click");
            assert_eq!(tool_call.arguments["index"], 13);
            assert_eq!(category, IrreversibleCategory::Delete);
        }
        other => panic!("expected RequireConfirmation for double click Delete All, got {other:?}"),
    }
}

#[test]
fn right_click_and_context_menu_grounding_work_with_safety() {
    let snapshot = r#"
[20] button "Settings"
[21] link "Invoice.pdf"
[22] row "Item"
[23] row "Item"
[24] button "Pay Now"
"#;
    let controls = parse_snapshot_controls(snapshot);

    for cmd in [
        "right click Settings",
        "right-click Settings",
        "right click on Settings button",
        "open context menu on Settings",
        "context menu on the Settings button",
    ] {
        match ground_voice_command(cmd, &controls) {
            GroundingResult::Grounded(action) => {
                assert_eq!(action.tool_call.tool, "browser_act", "cmd: {cmd}");
                assert_eq!(
                    action.tool_call.arguments["action"], "right_click",
                    "cmd: {cmd}"
                );
                assert_eq!(action.tool_call.arguments["index"], 20, "cmd: {cmd}");
            }
            other => panic!("expected Grounded right_click for `{cmd}`, got {other:?}"),
        }
    }

    match ground_voice_command("right-click on the first Item", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "right_click");
            assert_eq!(action.tool_call.arguments["index"], 22);
        }
        other => panic!("expected Grounded ordinal right_click on Item #22, got {other:?}"),
    }

    assert_eq!(
        ground_voice_command("do not right click Settings", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("right click Settings then click Pay Now", &controls),
        GroundingResult::NoMatch
    );

    let policy = StreamingPolicy::default();
    let confirm = policy.evaluate(
        &TranscriptChunk {
            text: "right click Pay Now".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    );
    match confirm {
        StreamingDecision::RequireConfirmation {
            tool_call,
            category,
            ..
        } => {
            assert_eq!(tool_call.arguments["action"], "right_click");
            assert_eq!(tool_call.arguments["index"], 24);
            assert_eq!(category, IrreversibleCategory::Pay);
        }
        other => panic!("expected RequireConfirmation for right click Pay Now, got {other:?}"),
    }
}

#[test]
fn expanded_keyboard_and_tab_index_reflexes_match_cleanly() {
    let cases = [
        ("find on page", "ctrl+f"),
        ("find in page", "ctrl+f"),
        ("open find", "ctrl+f"),
        ("cut", "ctrl+x"),
        ("save page", "ctrl+s"),
        ("print page", "ctrl+p"),
        ("next field", "tab"),
        ("press tab", "tab"),
        ("tab", "tab"),
        ("previous field", "shift+tab"),
        ("prev field", "shift+tab"),
        ("shift tab", "shift+tab"),
        ("press space", "space"),
        ("spacebar", "space"),
        ("press backspace", "backspace"),
        ("backspace", "backspace"),
        ("switch to tab 1", "ctrl+1"),
        ("tab 1", "ctrl+1"),
        ("first tab", "ctrl+1"),
        ("switch to tab 2", "ctrl+2"),
        ("second tab", "ctrl+2"),
        ("switch to tab 3", "ctrl+3"),
        ("third tab", "ctrl+3"),
        ("switch to tab 4", "ctrl+4"),
        ("fourth tab", "ctrl+4"),
        ("switch to tab 5", "ctrl+5"),
        ("fifth tab", "ctrl+5"),
        ("switch to tab 6", "ctrl+6"),
        ("sixth tab", "ctrl+6"),
        ("switch to tab 7", "ctrl+7"),
        ("seventh tab", "ctrl+7"),
        ("switch to tab 8", "ctrl+8"),
        ("eighth tab", "ctrl+8"),
        ("switch to tab 9", "ctrl+9"),
        ("tab 9", "ctrl+9"),
        ("last tab", "ctrl+9"),
    ];
    for (phrase, expected_key) in cases {
        let call =
            match_reflex(phrase).unwrap_or_else(|| panic!("expected reflex match for `{phrase}`"));
        assert_eq!(call.tool, "browser_act", "phrase: {phrase}");
        assert_eq!(call.arguments["action"], "press_key", "phrase: {phrase}");
        assert_eq!(call.arguments["key"], expected_key, "phrase: {phrase}");
    }

    // Window focus reflex must remain intact for non-tab targets.
    let focus = match_reflex("switch to Chrome").expect("switch to Chrome matches");
    assert_eq!(focus.tool, "desktop_act");
    assert_eq!(focus.arguments["action"], "focus_window");
    assert_eq!(focus.arguments["title"], "chrome");
}

#[test]
fn whitespace_collapsed_and_centralized_reserved_reflexes_never_hijacked() {
    let snapshot = r#"
[1] button "All"
[2] button "All Mail"
[3] button "New Tab"
[4] button "Enter"
[5] button "Find"
[6] button "Save"
[7] button "Close"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let policy = StreamingPolicy::default();

    // Multi-space "select  all" must still route to ctrl+a, never clicking "All".
    match policy.evaluate(
        &TranscriptChunk {
            text: "select  all".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.tool, "browser_act");
            assert_eq!(tool_call.arguments["key"], "ctrl+a");
        }
        other => panic!("expected DispatchFinal(ctrl+a) for `select  all`, got {other:?}"),
    }

    // "open new tab" / "open  new  tab" must route to browser_tabs(new), never clicking "New Tab".
    for phrase in ["open new tab", "open  new  tab"] {
        match policy.evaluate(
            &TranscriptChunk {
                text: phrase.to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ) {
            StreamingDecision::DispatchFinal { tool_call, .. } => {
                assert_eq!(tool_call.tool, "browser_tabs", "phrase: {phrase}");
                assert_eq!(tool_call.arguments["action"], "new", "phrase: {phrase}");
            }
            other => panic!("expected browser_tabs(new) for `{phrase}`, got {other:?}"),
        }
    }

    // "press enter" and "open find" must route to reflexes, not click "Enter" / "Find".
    match policy.evaluate(
        &TranscriptChunk {
            text: "press  enter".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "press_key");
            assert_eq!(tool_call.arguments["key"], "enter");
        }
        other => panic!("expected press_key(enter), got {other:?}"),
    }

    match policy.evaluate(
        &TranscriptChunk {
            text: "open find".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "press_key");
            assert_eq!(tool_call.arguments["key"], "ctrl+f");
        }
        other => panic!("expected press_key(ctrl+f) for `open find`, got {other:?}"),
    }

    // Compound click utterances must not ground to a single button; escalate to L3.
    assert_eq!(
        ground_voice_command("click Save and then click Close", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("click Save and double click Close", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("click Save then right click Close", &controls),
        GroundingResult::NoMatch
    );
}

#[test]
fn streaming_barge_in_and_fail_closed_partial_policy_for_slice42() {
    let snapshot = r#"
[30] button "Stop Recording"
[31] button "Cancel Order"
[32] button "Settings"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let policy = StreamingPolicy::default();

    // UI-targeted double-click / right-click on Stop / Cancel must NOT false-abort.
    assert!(contains_barge_in("double click Stop Recording").is_none());
    assert!(contains_barge_in("double-click Stop Recording").is_none());
    assert!(contains_barge_in("right click Cancel Order").is_none());
    assert!(contains_barge_in("open context menu on Cancel Order").is_none());
    // Trailing interrupt clause MUST still abort.
    assert_eq!(
        contains_barge_in("double click Stop Recording, stop"),
        Some("stop")
    );
    assert_eq!(
        contains_barge_in("right click Settings, cancel"),
        Some("cancel")
    );

    // Partial transcripts for double_click, right_click, and new reflexes must hold until final.
    for phrase in [
        "double click Settings",
        "right click Settings",
        "find on page",
        "cut",
        "save page",
        "switch to tab 1",
    ] {
        let decision = policy.evaluate(
            &TranscriptChunk {
                text: phrase.to_string(),
                is_final: false,
                stability_ms: 400,
            },
            &controls,
        );
        assert!(
            matches!(decision, StreamingDecision::HoldUntilFinal { .. }),
            "expected HoldUntilFinal on partial `{phrase}`, got {decision:?}"
        );
    }
}

#[test]
fn slice42_round2_p1_multispace_barge_in_and_p2_edge_cases() {
    let snapshot = r#"
[40] button "Invoice.pdf"
[41] button "Settings"
[42] row "Row"
[43] row "Row"
[44] button "github"
[45] button "Space"
[46] button "Backspace"
[47] button "Tab"
[48] button "Cut"
[49] button "Save Page"
[50] button "Print Page"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let policy = StreamingPolicy::default();

    // P1 #1: Multi-space pointer commands must ground cleanly and never fall through to click.
    match ground_voice_command("double  click  Invoice.pdf", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "double_click");
            assert_eq!(action.tool_call.arguments["index"], 40);
        }
        other => panic!("expected Grounded double_click for multi-space input, got {other:?}"),
    }
    match ground_voice_command("right  click  Settings", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "right_click");
            assert_eq!(action.tool_call.arguments["index"], 41);
        }
        other => panic!("expected Grounded right_click for multi-space input, got {other:?}"),
    }
    match ground_voice_command("open  context  menu  on  Settings", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "right_click");
            assert_eq!(action.tool_call.arguments["index"], 41);
        }
        other => {
            panic!("expected Grounded right_click for multi-space context menu, got {other:?}")
        }
    }
    assert_eq!(
        ground_voice_command("don't  double  click Invoice.pdf", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command(
            "double  click Settings and  then click Invoice.pdf",
            &controls
        ),
        GroundingResult::NoMatch
    );

    // P1 #2: Multi-space UI-targeted commands must not false-abort in contains_barge_in.
    assert!(contains_barge_in("double  click Stop Recording").is_none());
    assert!(contains_barge_in("right  click Cancel Order").is_none());
    assert!(contains_barge_in("open  context  menu  on Cancel Order").is_none());
    assert_eq!(
        contains_barge_in("open  context  menu  on Settings, stop"),
        Some("stop")
    );

    // P2: Compound utterances with "context menu on" must return NoMatch.
    assert_eq!(
        ground_voice_command("click Settings and context menu on Row", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("hover Settings then context menu on Row", &controls),
        GroundingResult::NoMatch
    );

    // P2: StreamingPolicy precedence for "open context menu on Settings" / "github" (no URL hijack).
    for (phrase, expected_idx) in [
        ("open context menu on Settings", 41),
        ("open context menu on github", 44),
    ] {
        match policy.evaluate(
            &TranscriptChunk {
                text: phrase.to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ) {
            StreamingDecision::DispatchFinal { tool_call, .. } => {
                assert_eq!(tool_call.tool, "browser_act", "phrase: {phrase}");
                assert_eq!(
                    tool_call.arguments["action"], "right_click",
                    "phrase: {phrase}"
                );
                assert_eq!(
                    tool_call.arguments["index"], expected_idx,
                    "phrase: {phrase}"
                );
            }
            other => panic!("expected DispatchFinal right_click for `{phrase}`, got {other:?}"),
        }
    }

    // P2: Mixed-case standalone ordinal suffix stripping.
    match ground_voice_command("double-click on the Second Row", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "double_click");
            assert_eq!(action.tool_call.arguments["index"], 43);
        }
        other => panic!("expected Grounded double_click on Row #43, got {other:?}"),
    }

    // P2: Non-matching double/right click returns NoMatch (no left-click fallback).
    assert_eq!(
        ground_voice_command("double click NonExistentControl", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("right click NonExistentControl", &controls),
        GroundingResult::NoMatch
    );

    // P2: Keyboard reflex collisions with visible buttons still route to press_key reflexes.
    for (phrase, expected_key) in [
        ("press space", "space"),
        ("press backspace", "backspace"),
        ("tab", "tab"),
        ("cut", "ctrl+x"),
        ("save page", "ctrl+s"),
        ("print page", "ctrl+p"),
    ] {
        match policy.evaluate(
            &TranscriptChunk {
                text: phrase.to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ) {
            StreamingDecision::DispatchFinal { tool_call, .. } => {
                assert_eq!(
                    tool_call.arguments["action"], "press_key",
                    "phrase: {phrase}"
                );
                assert_eq!(tool_call.arguments["key"], expected_key, "phrase: {phrase}");
            }
            other => panic!("expected DispatchFinal({expected_key}) for `{phrase}`, got {other:?}"),
        }
    }

    // P2: "tab 2".."tab 8", "ninth tab", and out-of-range "switch to tab 10" / "switch to tab 0".
    for (phrase, expected_key) in [
        ("tab 2", "ctrl+2"),
        ("tab 3", "ctrl+3"),
        ("tab 4", "ctrl+4"),
        ("tab 5", "ctrl+5"),
        ("tab 6", "ctrl+6"),
        ("tab 7", "ctrl+7"),
        ("tab 8", "ctrl+8"),
        ("ninth tab", "ctrl+9"),
    ] {
        let call =
            match_reflex(phrase).unwrap_or_else(|| panic!("expected reflex match for `{phrase}`"));
        assert_eq!(call.arguments["key"], expected_key, "phrase: {phrase}");
    }
    assert!(match_reflex("switch to tab 10").is_none());
    assert!(match_reflex("switch to tab 0").is_none());
    assert!(match_reflex("tab 10").is_none());
}
