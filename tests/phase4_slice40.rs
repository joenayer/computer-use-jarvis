use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::grounding::{
    GroundingResult, VisibleControl, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::safety::{
    IrreversibleCategory, SafetyVerdict, TargetUiContext, evaluate_tool_call,
};
use jarvis_context_router_mcp::streaming::{StreamingDecision, StreamingPolicy, TranscriptChunk};
use serde_json::json;

fn ctrl(index: u32, role: Option<&str>, label: &str, nearby: Option<&str>) -> VisibleControl {
    VisibleControl {
        index,
        role: role.map(str::to_string),
        label: label.to_string(),
        nearby_text: nearby.map(str::to_string),
    }
}

#[test]
fn grounds_checkbox_switch_and_radio_toggles_ignoring_non_toggle_controls() {
    let controls = parse_snapshot_controls(
        r#"
[1] link "Notifications"
[2] checkbox "Email Notifications"
[3] switch "Dark Mode"
[4] radio "Express Shipping"
[5] button "Archive"
"#,
    );

    // check <toggle> matches [2] checkbox and ignores [1] link
    match ground_voice_command("check Email Notifications", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.tool, "browser_act");
            assert_eq!(action.tool_call.arguments["action"], "click");
            assert_eq!(action.tool_call.arguments["index"], 2);
            assert_eq!(action.ui_ctx.control_role.as_deref(), Some("checkbox"));
        }
        other => panic!("expected Grounded for checkbox, got {other:?}"),
    }

    // toggle / enable / disable work on switch controls
    match ground_voice_command("toggle the Dark Mode switch", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "click");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.ui_ctx.control_role.as_deref(), Some("switch"));
        }
        other => panic!("expected Grounded for switch, got {other:?}"),
    }

    // enable works on radio controls
    match ground_voice_command("enable Express Shipping", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "click");
            assert_eq!(action.tool_call.arguments["index"], 4);
            assert_eq!(action.ui_ctx.control_role.as_deref(), Some("radio"));
        }
        other => panic!("expected Grounded for radio, got {other:?}"),
    }

    // Non-toggle button "Archive" must NOT be matched by "check Archive"
    assert_eq!(
        ground_voice_command("check Archive", &controls),
        GroundingResult::NoMatch
    );
    // Negated toggle must fail closed
    assert_eq!(
        ground_voice_command("don't uncheck Email Notifications", &controls),
        GroundingResult::NoMatch
    );
}

#[test]
fn grounds_dropdown_select_commands_preserving_option_case_and_filtering_roles() {
    let controls = parse_snapshot_controls(
        r#"
[1] button "Country"
[2] combobox "Country"
[3] listbox "Priority"
[4] select "Timezone"
"#,
    );

    // select <option> from <dropdown> ignores [1] button and matches [2] combobox
    match ground_voice_command("select United States from the Country dropdown", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.tool, "browser_act");
            assert_eq!(action.tool_call.arguments["action"], "select");
            assert_eq!(action.tool_call.arguments["index"], 2);
            assert_eq!(action.tool_call.arguments["value"], "United States");
            assert_eq!(action.ui_ctx.control_role.as_deref(), Some("combobox"));
        }
        other => panic!("expected Grounded for combobox select, got {other:?}"),
    }

    // choose <quoted option> in <field> preserves inner delimiters
    match ground_voice_command(r#"choose "High in Q4" in Priority"#, &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "select");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["value"], "High in Q4");
        }
        other => panic!("expected Grounded for listbox choose, got {other:?}"),
    }

    // pick <option> from <select>
    match ground_voice_command("pick America/New_York from Timezone menu", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "select");
            assert_eq!(action.tool_call.arguments["index"], 4);
            assert_eq!(action.tool_call.arguments["value"], "America/New_York");
        }
        other => panic!("expected Grounded for select pick, got {other:?}"),
    }

    // Bare "select Country" without option/delimiter still falls back to click grounding
    match ground_voice_command("select Priority", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "click");
            assert_eq!(action.tool_call.arguments["index"], 3);
        }
        other => panic!("expected bare 'select Priority' to still click, got {other:?}"),
    }

    // Compound select command must return NoMatch
    assert_eq!(
        ground_voice_command("select High in Priority and click Submit", &controls),
        GroundingResult::NoMatch
    );
}

#[test]
fn ordinal_disambiguation_resolves_duplicate_controls_deterministically_and_fails_closed_oob() {
    let controls = vec![
        ctrl(10, Some("button"), "Edit", Some("Row 1")),
        ctrl(11, Some("button"), "Edit", Some("Row 2")),
        ctrl(12, Some("button"), "Edit", Some("Row 3")),
        ctrl(20, Some("checkbox"), "Select", Some("Item A")),
        ctrl(21, Some("checkbox"), "Select", Some("Item B")),
    ];

    // Without ordinal -> Ambiguous
    match ground_voice_command("click Edit", &controls) {
        GroundingResult::Ambiguous { candidates } => assert_eq!(candidates.len(), 3),
        other => panic!("expected Ambiguous for bare 'click Edit', got {other:?}"),
    }

    // first / 1st
    match ground_voice_command("click the first Edit button", &controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 10),
        other => panic!("expected index 10 for first Edit, got {other:?}"),
    }

    // second / 2nd
    match ground_voice_command("click 2nd Edit", &controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 11),
        other => panic!("expected index 11 for 2nd Edit, got {other:?}"),
    }

    // last
    match ground_voice_command("click the last Edit button", &controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 12),
        other => panic!("expected index 12 for last Edit, got {other:?}"),
    }

    // Ordinal also works on toggle commands
    match ground_voice_command("check the second Select checkbox", &controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 21),
        other => panic!("expected index 21 for second Select checkbox, got {other:?}"),
    }

    // Out-of-bounds ordinal fails closed to NoMatch (never guesses)
    assert_eq!(
        ground_voice_command("click the fifth Edit button", &controls),
        GroundingResult::NoMatch
    );
}

#[test]
fn safety_gates_select_actions_and_refines_one_time_phrase_and_reason_wording() {
    let select_call = McpToolCall::new(
        "browser_act",
        json!({ "action": "select", "index": 1, "value": "Checking" }),
    );
    let desktop_select = McpToolCall::new(
        "desktop_act",
        json!({ "action": "select", "target": "dropdown", "value": "Checking" }),
    );

    // Missing/unnamed ui_ctx on select must require UnverifiedTarget confirmation with generalized reason
    for call in [&select_call, &desktop_select] {
        match evaluate_tool_call(call, None) {
            SafetyVerdict::RequireConfirmation {
                category: IrreversibleCategory::UnverifiedTarget,
                reason,
            } => {
                assert!(
                    !reason.contains("before clicking"),
                    "reason should be generalized for non-click actions, got: {reason}"
                );
            }
            other => panic!("expected UnverifiedTarget confirmation for {call:?}, got {other:?}"),
        }
    }

    // Sensitive dropdown (e.g. Account Number / Credit Card) must be blocked fail-closed
    let sensitive_ctx = TargetUiContext {
        control_label: Some("Account Number".to_string()),
        control_role: Some("combobox".to_string()),
        ..Default::default()
    };
    assert!(matches!(
        evaluate_tool_call(&select_call, Some(&sensitive_ctx)),
        SafetyVerdict::Block { .. }
    ));

    // Benign dropdown is allowed
    let benign_ctx = TargetUiContext {
        control_label: Some("Country".to_string()),
        control_role: Some("combobox".to_string()),
        ..Default::default()
    };
    assert_eq!(
        evaluate_tool_call(&select_call, Some(&benign_ctx)),
        SafetyVerdict::Allow
    );

    // Narrowed "one time" phrase: benign "One time delivery note" is allowed while "One-time code" / "One time password" stay blocked
    let fill_call = McpToolCall::new(
        "browser_act",
        json!({ "action": "fill", "index": 1, "text": "Leave at front door" }),
    );
    let delivery_note_ctx = TargetUiContext {
        control_label: Some("Notes".to_string()),
        nearby_text: Some("One time delivery note".to_string()),
        control_role: Some("textarea".to_string()),
    };
    assert_eq!(
        evaluate_tool_call(&fill_call, Some(&delivery_note_ctx)),
        SafetyVerdict::Allow
    );
    for otp_label in [
        "One-time code",
        "One time password",
        "One time passcode",
        "One time token",
    ] {
        let otp_ctx = TargetUiContext {
            control_label: Some(otp_label.to_string()),
            control_role: Some("textbox".to_string()),
            ..Default::default()
        };
        assert!(
            matches!(
                evaluate_tool_call(&fill_call, Some(&otp_ctx)),
                SafetyVerdict::Block { .. }
            ),
            "{otp_label} must still be blocked"
        );
    }
}

#[test]
fn slice39_p2_polish_contractions_multi_quoted_compound_and_unbalanced_quotes() {
    let controls = vec![
        ctrl(1, Some("textbox"), "Notes", None),
        ctrl(2, Some("textbox"), "John's Email", None),
    ];

    // Unquoted English contractions & possessives must not break delimiter scanning
    match ground_voice_command("type it's fine into Notes", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "it's fine");
        }
        other => panic!("expected Grounded for contraction 'it's fine', got {other:?}"),
    }
    match ground_voice_command("fill John's Email with ada@example.com", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 2);
            assert_eq!(action.tool_call.arguments["text"], "ada@example.com");
        }
        other => panic!("expected Grounded for possessive 'John's Email', got {other:?}"),
    }

    // Two separate quoted segments joined by a compound verb must be rejected (NoMatch)
    assert_eq!(
        ground_voice_command(r#"fill Notes with "a" and type "b""#, &controls),
        GroundingResult::NoMatch
    );
    // "then tap" compound marker must be rejected
    assert_eq!(
        ground_voice_command("fill Notes with hello then tap Submit", &controls),
        GroundingResult::NoMatch
    );
    // Unbalanced quote fails closed to NoMatch without panicking
    assert_eq!(
        ground_voice_command(r#"type "unclosed into Notes"#, &controls),
        GroundingResult::NoMatch
    );
}

#[test]
fn streaming_policy_holds_partial_selects_and_dispatches_final_selects_and_toggles() {
    let policy = StreamingPolicy::default();
    let controls = vec![
        ctrl(1, Some("combobox"), "Country", None),
        ctrl(2, Some("checkbox"), "Dark Mode", None),
        ctrl(3, Some("combobox"), "Account Number", None),
    ];

    // Partial select must hold until final
    let partial = policy.evaluate(
        &TranscriptChunk {
            text: "select Canada from Country".to_string(),
            is_final: false,
            stability_ms: 500,
        },
        &controls,
    );
    assert!(matches!(partial, StreamingDecision::HoldUntilFinal { .. }));

    // Partial ending in dangling "from" holds
    let dangling = policy.evaluate(
        &TranscriptChunk {
            text: "select Canada from".to_string(),
            is_final: false,
            stability_ms: 500,
        },
        &controls,
    );
    assert!(matches!(dangling, StreamingDecision::HoldUntilFinal { .. }));

    // Final benign select dispatches zero-LLM
    match policy.evaluate(
        &TranscriptChunk {
            text: "select Canada from Country".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.tool, "browser_act");
            assert_eq!(tool_call.arguments["action"], "select");
            assert_eq!(tool_call.arguments["index"], 1);
            assert_eq!(tool_call.arguments["value"], "Canada");
        }
        other => panic!("expected DispatchFinal for select, got {other:?}"),
    }

    // Final sensitive select is Blocked fail-closed
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "select 1234 from Account Number".to_string(),
                is_final: true,
                stability_ms: 500,
            },
            &controls,
        ),
        StreamingDecision::Blocked { .. }
    ));

    // Final benign toggle dispatches zero-LLM
    match policy.evaluate(
        &TranscriptChunk {
            text: "check Dark Mode".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "click");
            assert_eq!(tool_call.arguments["index"], 2);
        }
        other => panic!("expected DispatchFinal for toggle, got {other:?}"),
    }
}

#[test]
fn literal_ordinal_labels_plural_possessives_enable_disable_compounds_and_select_ordinals() {
    // Literal ordinal-prefixed labels must never be hijacked by ordinal stripping.
    let literal_controls = vec![
        ctrl(1, Some("button"), "Option", None),
        ctrl(2, Some("button"), "First Option", None),
        ctrl(3, Some("textbox"), "Name", None),
        ctrl(4, Some("textbox"), "First Name", None),
        ctrl(5, Some("textbox"), "Last Name", None),
    ];
    match ground_voice_command("click First Option", &literal_controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 2),
        other => panic!("expected literal [2] First Option, got {other:?}"),
    }
    match ground_voice_command("fill First Name with Ada", &literal_controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 4);
            assert_eq!(action.tool_call.arguments["text"], "Ada");
        }
        other => panic!("expected literal [4] First Name, got {other:?}"),
    }
    match ground_voice_command("fill Last Name with Lovelace", &literal_controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 5);
            assert_eq!(action.tool_call.arguments["text"], "Lovelace");
        }
        other => panic!("expected literal [5] Last Name, got {other:?}"),
    }

    // Trailing plural possessives (users' email) must not open a single-quoted span.
    let possessive_controls = vec![ctrl(1, Some("textbox"), "Users' Email", None)];
    match ground_voice_command(
        "fill users' email with ada@example.com",
        &possessive_controls,
    ) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "ada@example.com");
        }
        other => panic!("expected Grounded for plural possessive, got {other:?}"),
    }

    // enable / disable compound steps must be rejected fail-closed.
    let toggle_controls = vec![
        ctrl(1, Some("menuitemcheckbox"), "Auto Sync", None),
        ctrl(2, Some("menuitemradio"), "Compact View", None),
        ctrl(3, Some("combobox"), "Priority", Some("Task A")),
        ctrl(4, Some("combobox"), "Priority", Some("Task B")),
    ];
    for compound in [
        "check Auto Sync and enable Compact View",
        "uncheck Auto Sync then disable Compact View",
    ] {
        assert_eq!(
            ground_voice_command(compound, &toggle_controls),
            GroundingResult::NoMatch,
            "compound toggle {compound:?} must return NoMatch"
        );
    }

    // Positive uncheck / disable on menuitemcheckbox / menuitemradio.
    match ground_voice_command("uncheck Auto Sync", &toggle_controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 1),
        other => panic!("expected Grounded for menuitemcheckbox uncheck, got {other:?}"),
    }
    match ground_voice_command("disable Compact View", &toggle_controls) {
        GroundingResult::Grounded(action) => assert_eq!(action.tool_call.arguments["index"], 2),
        other => panic!("expected Grounded for menuitemradio disable, got {other:?}"),
    }

    // Ordinal disambiguation on select commands.
    match ground_voice_command(
        "select High from the second Priority dropdown",
        &toggle_controls,
    ) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "select");
            assert_eq!(action.tool_call.arguments["index"], 4);
            assert_eq!(action.tool_call.arguments["value"], "High");
        }
        other => panic!("expected Grounded for second Priority select, got {other:?}"),
    }
}
