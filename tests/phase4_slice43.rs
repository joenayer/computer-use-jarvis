use jarvis_context_router_mcp::grounding::{
    GroundingResult, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::l2_stream::{
    L2_RIL_SYSTEM_PROMPT, L2StreamEvent, SseRilAccumulator,
};
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::ril::compile_ril;
use jarvis_context_router_mcp::safety::IrreversibleCategory;
use jarvis_context_router_mcp::streaming::{
    StreamingDecision, StreamingPolicy, TranscriptChunk, contains_barge_in, strip_voice_lead_in,
};
use jarvis_context_router_mcp::url_resolver::resolve_voice_url;

#[test]
fn strip_voice_lead_in_handles_wake_words_politeness_nesting_and_boundaries() {
    assert_eq!(
        strip_voice_lead_in("hey jarvis, scroll down"),
        "scroll down"
    );
    assert_eq!(strip_voice_lead_in("OK Jarvis: open github"), "open github");
    assert_eq!(strip_voice_lead_in("okay jarvis, click Save"), "click Save");
    assert_eq!(
        strip_voice_lead_in("Jarvis, please click Save"),
        "click Save"
    );
    assert_eq!(
        strip_voice_lead_in("hey  jarvis,  please  can  you  scroll down"),
        "scroll down"
    );
    assert_eq!(
        strip_voice_lead_in("could you please open github?"),
        "open github?"
    );
    assert_eq!(
        strip_voice_lead_in("would you double click Invoice.pdf?"),
        "double click Invoice.pdf?"
    );
    assert_eq!(
        strip_voice_lead_in("go ahead and right click Settings"),
        "right click Settings"
    );
    assert_eq!(
        strip_voice_lead_in("please don't click Delete"),
        "don't click Delete"
    );

    // Word-boundary protection: must NOT strip prefixes inside longer words.
    assert_eq!(strip_voice_lead_in("pleasant day"), "pleasant day");
    assert_eq!(strip_voice_lead_in("jarvis2 status"), "jarvis2 status");

    // Bare wake word / filler with no following command strips to empty.
    assert_eq!(strip_voice_lead_in("hey jarvis"), "");
    assert_eq!(strip_voice_lead_in("please,"), "");
    assert_eq!(strip_voice_lead_in("can you?"), "");
}

#[test]
fn voice_lead_ins_route_end_to_end_across_reflex_url_grounding_and_streaming() {
    let snapshot = r#"
[1] button "Save"
[2] button "Delete"
[3] button "Stop Recording"
[4] button "Invoice.pdf"
[5] button "Settings"
[6] combobox "Country"
[7] textbox "Email"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let policy = StreamingPolicy::default();

    // Direct module calls with lead-ins.
    let scroll = match_reflex("Hey Jarvis, scroll down!").expect("reflex matches");
    assert_eq!(scroll.arguments["action"], "scroll");
    assert_eq!(scroll.arguments["direction"], "down");

    let url = resolve_voice_url("could you open github?", None)
        .expect("url valid")
        .expect("url matched");
    assert_eq!(url.arguments["action"], "navigate");
    assert_eq!(url.arguments["url"], "https://github.com");

    assert!(resolve_voice_url("please open javascript:alert(1)", None).is_err());

    match ground_voice_command("can you select Canada from Country?", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "select");
            assert_eq!(action.tool_call.arguments["index"], 6);
            assert_eq!(action.tool_call.arguments["value"], "Canada");
        }
        other => panic!("expected Grounded select, got {other:?}"),
    }

    match ground_voice_command("please fill Email with ada@example.com", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 7);
            assert_eq!(action.tool_call.arguments["text"], "ada@example.com");
        }
        other => panic!("expected Grounded fill, got {other:?}"),
    }

    // StreamingPolicy early dispatch for reversible lead-in reflex.
    match policy.evaluate(
        &TranscriptChunk {
            text: "hey jarvis, scroll down".to_string(),
            is_final: false,
            stability_ms: 250,
        },
        &controls,
    ) {
        StreamingDecision::DispatchEarly { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "scroll");
            assert_eq!(tool_call.arguments["direction"], "down");
        }
        other => panic!("expected DispatchEarly for `hey jarvis, scroll down`, got {other:?}"),
    }

    // StreamingPolicy final dispatch for double/right click with lead-in.
    match policy.evaluate(
        &TranscriptChunk {
            text: "would you double click Invoice.pdf?".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "double_click");
            assert_eq!(tool_call.arguments["index"], 4);
        }
        other => panic!("expected DispatchFinal double_click, got {other:?}"),
    }

    match policy.evaluate(
        &TranscriptChunk {
            text: "go ahead and right click Settings".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "right_click");
            assert_eq!(tool_call.arguments["index"], 5);
        }
        other => panic!("expected DispatchFinal right_click, got {other:?}"),
    }

    // Fail-closed negation, barge-in suppression, and trailing interrupt with lead-ins.
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "please don't click Delete".to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::Abort { .. }
    ));

    assert!(contains_barge_in("hey jarvis, click Stop Recording").is_none());
    assert_eq!(contains_barge_in("hey jarvis, stop"), Some("stop"));
    assert_eq!(contains_barge_in("please click Save, stop"), Some("stop"));

    match policy.evaluate(
        &TranscriptChunk {
            text: "hey jarvis, click Stop Recording".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "click");
            assert_eq!(tool_call.arguments["index"], 3);
        }
        other => panic!("expected DispatchFinal on Stop Recording, got {other:?}"),
    }

    // Bare wake word holds on partial and escalates cleanly on final.
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "hey jarvis".to_string(),
                is_final: false,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::HoldUntilFinal { .. }
    ));
    match policy.evaluate(
        &TranscriptChunk {
            text: "hey jarvis".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        &controls,
    ) {
        StreamingDecision::EscalateL3 { prompt } => assert_eq!(prompt, "hey jarvis"),
        other => panic!("expected EscalateL3 for bare final wake word, got {other:?}"),
    }
}

#[test]
fn l2_ril_opcodes_cover_hover_scroll_into_view_clear_and_select() {
    let hover = compile_ril("h 12").expect("hover compiles");
    assert_eq!(hover.tool, "browser_act");
    assert_eq!(hover.arguments["action"], "hover");
    assert_eq!(hover.arguments["index"], 12);

    let scroll_iv = compile_ril("sv 15").expect("scroll_into_view compiles");
    assert_eq!(scroll_iv.tool, "browser_act");
    assert_eq!(scroll_iv.arguments["action"], "scroll_into_view");
    assert_eq!(scroll_iv.arguments["index"], 15);

    let clear = compile_ril("clr 7").expect("clear compiles");
    assert_eq!(clear.tool, "browser_act");
    assert_eq!(clear.arguments["action"], "fill");
    assert_eq!(clear.arguments["index"], 7);
    assert_eq!(clear.arguments["text"], "");
    assert!(clear.arguments.get("value").is_none());

    let fill = compile_ril("t 7 \"ada@example.com\"").expect("fill compiles");
    assert_eq!(fill.tool, "browser_act");
    assert_eq!(fill.arguments["action"], "fill");
    assert_eq!(fill.arguments["index"], 7);
    assert_eq!(fill.arguments["text"], "ada@example.com");
    assert!(fill.arguments.get("value").is_none());

    let select = compile_ril("sel 9 \"Canada\"").expect("select compiles");
    assert_eq!(select.tool, "browser_act");
    assert_eq!(select.arguments["action"], "select");
    assert_eq!(select.arguments["index"], 9);
    assert_eq!(select.arguments["value"], "Canada");

    // Tab and multi-space delimiters must compile identically.
    assert_eq!(compile_ril("h\t12").expect("tab hover"), hover);
    assert_eq!(compile_ril("h   12").expect("multi-space hover"), hover);
    assert_eq!(compile_ril("sv\t15").expect("tab sv"), scroll_iv);
    assert_eq!(compile_ril("clr\t7").expect("tab clr"), clear);
    assert_eq!(
        compile_ril("t\t7\t\"ada@example.com\"").expect("tab t"),
        fill
    );
    assert_eq!(
        compile_ril("t 7\t\"ada@example.com\"").expect("mixed tab t"),
        fill
    );
    assert_eq!(compile_ril("sel\t9\t\"Canada\"").expect("tab sel"), select);
    assert_eq!(
        compile_ril("sel 9\t\"Canada\"").expect("mixed tab sel"),
        select
    );

    // Escaped quotes inside `sel` value compile cleanly.
    let escaped = compile_ril(r#"sel 9 "Say \"hi\"""#).expect("escaped sel compiles");
    assert_eq!(escaped.arguments["value"], r#"Say "hi""#);

    // Malformed opcodes must fail closed.
    assert!(compile_ril("h nope").is_err());
    assert!(compile_ril("h 12 extra").is_err());
    assert!(compile_ril("h 4294967296").is_err());
    assert!(compile_ril("sv -1").is_err());
    assert!(compile_ril("clr").is_err());
    assert!(compile_ril("clr 7 extra").is_err());
    assert!(compile_ril("sel 9 \"\"").is_err());
    assert!(compile_ril("sel 9 \"   \"").is_err());
    assert!(compile_ril("sel 9 \"\\t\\n\"").is_err());
    assert!(compile_ril("sel 9 unterminated").is_err());
    assert!(compile_ril("sel 9 \"Canada\" extra").is_err());

    // System prompt must advertise all 4 new RIL opcodes.
    assert!(L2_RIL_SYSTEM_PROMPT.contains("h <ref>"));
    assert!(L2_RIL_SYSTEM_PROMPT.contains("sv <ref>"));
    assert!(L2_RIL_SYSTEM_PROMPT.contains("clr <ref>"));
    assert!(L2_RIL_SYSTEM_PROMPT.contains("sel <ref> \"<value>\""));
}

#[test]
fn l2_stream_accumulator_gates_new_ril_opcodes_with_ui_context_and_safety() {
    let snapshot = r#"
[10] button "Settings"
[11] textbox "Notes"
[12] password "Password"
[13] combobox "Transfer Method"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let mut acc = SseRilAccumulator::with_controls(controls);

    let events =
        acc.push_content_delta("h 10\nsv 10\nclr 11\nclr 12\nsel 13 \"Wire\"\nsel 99 \"Canada\"\n");
    assert_eq!(events.len(), 6);

    match &events[0] {
        L2StreamEvent::CompiledCall { call, ui_ctx, .. } => {
            assert_eq!(call.arguments["action"], "hover");
            assert_eq!(
                ui_ctx.as_ref().and_then(|c| c.control_label.as_deref()),
                Some("Settings")
            );
        }
        other => panic!("expected CompiledCall for h 10, got {other:?}"),
    }

    match &events[1] {
        L2StreamEvent::CompiledCall { call, .. } => {
            assert_eq!(call.arguments["action"], "scroll_into_view");
            assert_eq!(call.arguments["index"], 10);
        }
        other => panic!("expected CompiledCall for sv 10, got {other:?}"),
    }

    match &events[2] {
        L2StreamEvent::CompiledCall { call, .. } => {
            assert_eq!(call.arguments["action"], "fill");
            assert_eq!(call.arguments["index"], 11);
            assert_eq!(call.arguments["text"], "");
            assert!(call.arguments.get("value").is_none());
        }
        other => panic!("expected CompiledCall for clr 11, got {other:?}"),
    }

    assert!(
        matches!(&events[3], L2StreamEvent::SafetyBlocked { .. }),
        "expected SafetyBlocked for clr 12 (password), got {:?}",
        events[3]
    );

    match &events[4] {
        L2StreamEvent::RequireConfirmation { category, call, .. } => {
            assert_eq!(*category, IrreversibleCategory::Transfer);
            assert_eq!(call.arguments["action"], "select");
            assert_eq!(call.arguments["value"], "Wire");
        }
        other => panic!("expected RequireConfirmation(Transfer) for sel 13, got {other:?}"),
    }

    match &events[5] {
        L2StreamEvent::RequireConfirmation { category, .. } => {
            assert_eq!(*category, IrreversibleCategory::UnverifiedTarget);
        }
        other => panic!("expected RequireConfirmation(UnverifiedTarget) for sel 99, got {other:?}"),
    }
}

#[test]
fn round2_edge_cases_leadin_fixed_point_unicode_punctuation_and_l1_l2_fill_parity() {
    let snapshot = r#"
[1] button "Save"
[2] button "Delete"
[5] button "Settings"
[6] combobox "Country"
[7] textbox "Email"
[8] checkbox "Dark Mode"
[11] textbox "Notes"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let policy = StreamingPolicy::default();

    // Mid-phrase punctuation, tabs, em-dash, semicolon, and Unicode right after lead-ins.
    assert_eq!(
        strip_voice_lead_in("hey, jarvis, scroll down"),
        "scroll down"
    );
    assert_eq!(
        strip_voice_lead_in("ok, jarvis: open github"),
        "open github"
    );
    assert_eq!(
        strip_voice_lead_in("can you, please, open github?"),
        "open github?"
    );
    assert_eq!(
        strip_voice_lead_in("hey\tjarvis,\tscroll down"),
        "scroll down"
    );
    assert_eq!(strip_voice_lead_in("jarvis—click Save"), "click Save");
    assert_eq!(strip_voice_lead_in("ok jarvis; click Save"), "click Save");
    assert_eq!(strip_voice_lead_in("jarvis, café"), "café");
    assert_eq!(contains_barge_in("hey jarvis, 停止"), Some("停止"));
    assert_eq!(contains_barge_in("please стоп"), Some("стоп"));

    // Fixed-point lead-in stripping (>6 chained fillers cannot bypass negation or routing).
    let long_negated = "please please please please please please please don't click Delete";
    assert_eq!(strip_voice_lead_in(long_negated), "don't click Delete");
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: long_negated.to_string(),
                is_final: true,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::Abort { .. }
    ));

    // Dangling partial with lead-in holds until final.
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "hey jarvis, click on".to_string(),
                is_final: false,
                stability_ms: 400,
            },
            &controls,
        ),
        StreamingDecision::HoldUntilFinal { .. }
    ));

    // Bare lead-ins fail cleanly across all entry points.
    assert_eq!(contains_barge_in("hey jarvis"), None);
    assert_eq!(match_reflex("hey jarvis"), None);
    assert_eq!(resolve_voice_url("hey jarvis", None), Ok(None));
    assert_eq!(
        ground_voice_command("hey jarvis", &controls),
        GroundingResult::NoMatch
    );

    // Trailing `!` on select and `?` on hover/clear/scroll_to/toggle.
    match ground_voice_command("please select Canada from Country!", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "select");
            assert_eq!(action.tool_call.arguments["index"], 6);
            assert_eq!(action.tool_call.arguments["value"], "Canada");
        }
        other => panic!("expected Grounded select with trailing `!`, got {other:?}"),
    }
    assert!(matches!(
        ground_voice_command("could you hover Settings?", &controls),
        GroundingResult::Grounded(a) if a.tool_call.arguments["action"] == "hover"
    ));
    assert!(matches!(
        ground_voice_command("could you clear Notes?", &controls),
        GroundingResult::Grounded(a) if a.tool_call.arguments["action"] == "fill" && a.tool_call.arguments["text"] == ""
    ));
    assert!(matches!(
        ground_voice_command("could you scroll to Settings?", &controls),
        GroundingResult::Grounded(a) if a.tool_call.arguments["action"] == "scroll_into_view"
    ));
    assert!(matches!(
        ground_voice_command("could you check Dark Mode?", &controls),
        GroundingResult::Grounded(a) if a.tool_call.arguments["action"] == "click" && a.tool_call.arguments["index"] == 8
    ));

    // L1 grounding and L2 RIL emit identical canonical `browser_act(fill)` payloads (`"text"`).
    let l1_fill = match ground_voice_command("fill Email with ada@example.com", &controls) {
        GroundingResult::Grounded(a) => a.tool_call,
        other => panic!("expected L1 fill, got {other:?}"),
    };
    let l2_fill = compile_ril("t 7 \"ada@example.com\"").expect("L2 fill compiles");
    assert_eq!(l1_fill, l2_fill);

    let l1_clear = match ground_voice_command("clear Notes", &controls) {
        GroundingResult::Grounded(a) => a.tool_call,
        other => panic!("expected L1 clear, got {other:?}"),
    };
    let l2_clear = compile_ril("clr 11").expect("L2 clear compiles");
    assert_eq!(l1_clear, l2_clear);
}
