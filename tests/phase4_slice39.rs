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
fn grounds_explicit_type_enter_put_fill_and_set_patterns_preserving_value_case() {
    let controls = vec![
        ctrl(1, Some("textbox"), "Email", None),
        ctrl(2, Some("textbox"), "Display Name", None),
        ctrl(3, Some("textarea"), "Notes", None),
        ctrl(4, Some("combobox"), "City", None),
    ];

    // type <quoted> into <field>
    match ground_voice_command(r#"type "Alice.Smith+1@Example.com" into Email"#, &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.tool, "browser_act");
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(
                action.tool_call.arguments["text"],
                "Alice.Smith+1@Example.com"
            );
            assert_eq!(action.ui_ctx.control_label.as_deref(), Some("Email"));
        }
        other => panic!("expected Grounded for type-into, got {other:?}"),
    }

    // fill <field> with <unquoted>
    match ground_voice_command("fill the Display Name field with Ada Lovelace", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 2);
            assert_eq!(action.tool_call.arguments["text"], "Ada Lovelace");
        }
        other => panic!("expected Grounded for fill-with, got {other:?}"),
    }

    // enter <text> in <field>
    match ground_voice_command("enter Q4 Review in Notes textbox", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["text"], "Q4 Review");
        }
        other => panic!("expected Grounded for enter-in, got {other:?}"),
    }

    // put <text> into <field>
    match ground_voice_command("put 'Urgent follow-up' into the Notes box", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["text"], "Urgent follow-up");
        }
        other => panic!("expected Grounded for put-into, got {other:?}"),
    }

    // set <field> to <text>
    match ground_voice_command("set City input to New York", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 4);
            assert_eq!(action.tool_call.arguments["text"], "New York");
        }
        other => panic!("expected Grounded for set-to, got {other:?}"),
    }
}

#[test]
fn form_fill_filters_out_non_fillable_roles_like_buttons_and_links() {
    let controls = parse_snapshot_controls(
        r#"
[1] button "Search"
[2] link "Search"
[3] textbox "Search"
[4] button "Email"
"#,
    );

    // Must uniquely match [3] textbox "Search", ignoring [1] button and [2] link.
    match ground_voice_command("type rust async into Search", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["text"], "rust async");
        }
        other => panic!("expected unique textbox match, got {other:?}"),
    }

    // Page only has a button "Email" -> must NOT ground a fill onto a button.
    assert_eq!(
        ground_voice_command("type ada@example.com into Email", &controls),
        GroundingResult::NoMatch
    );
}

#[test]
fn search_shorthand_prefers_searchbox_and_fails_closed_when_missing_or_ambiguous() {
    let with_searchbox = vec![
        ctrl(1, Some("textbox"), "Email", None),
        ctrl(2, Some("searchbox"), "Filter items", None),
    ];
    match ground_voice_command("search for Rust 2024 edition", &with_searchbox) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 2);
            assert_eq!(action.tool_call.arguments["text"], "Rust 2024 edition");
        }
        other => panic!("expected searchbox match, got {other:?}"),
    }

    let labeled_textbox = vec![
        ctrl(1, Some("textbox"), "Email", None),
        ctrl(2, Some("textbox"), "Search documentation", None),
    ];
    match ground_voice_command("search serde_json", &labeled_textbox) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["action"], "fill");
            assert_eq!(action.tool_call.arguments["index"], 2);
            assert_eq!(action.tool_call.arguments["text"], "serde_json");
        }
        other => panic!("expected search-labeled textbox match, got {other:?}"),
    }

    // No search input on page -> NoMatch (must not hijack Email textbox)
    let no_search = vec![ctrl(1, Some("textbox"), "Email", None)];
    assert_eq!(
        ground_voice_command("search for invoices", &no_search),
        GroundingResult::NoMatch
    );

    // Two searchboxes tie -> Ambiguous
    let two_searchboxes = vec![
        ctrl(1, Some("searchbox"), "Global Search", None),
        ctrl(2, Some("searchbox"), "Local Search", None),
    ];
    match ground_voice_command("search for invoices", &two_searchboxes) {
        GroundingResult::Ambiguous { candidates } => assert_eq!(candidates.len(), 2),
        other => panic!("expected Ambiguous for two searchboxes, got {other:?}"),
    }
}

#[test]
fn form_fill_rejects_negation_empty_text_and_ambiguous_fields() {
    let controls = vec![
        ctrl(1, Some("textbox"), "First Name", None),
        ctrl(2, Some("textbox"), "Last Name", None),
        ctrl(3, Some("textbox"), "Search", None),
    ];

    assert_eq!(
        ground_voice_command("don't type hello into Search", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("do not fill First Name with Ada", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("never search for secrets", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command(r#"type "" into Search"#, &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("fill First Name with   ", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("search for   ", &controls),
        GroundingResult::NoMatch
    );
    // Multi-step compound utterances must not be hijacked as literal fill text
    assert_eq!(
        ground_voice_command("search and click desktop button", &controls),
        GroundingResult::NoMatch
    );
    assert_eq!(
        ground_voice_command("search for invoices and then click Export", &controls),
        GroundingResult::NoMatch
    );

    match ground_voice_command("fill Name with Ada", &controls) {
        GroundingResult::Ambiguous { candidates } => assert_eq!(candidates.len(), 2),
        other => panic!("expected Ambiguous for First/Last Name tie, got {other:?}"),
    }
}

#[test]
fn safety_blocks_voice_fill_into_sensitive_credential_and_payment_fields() {
    let fill_call = McpToolCall::new(
        "browser_act",
        json!({ "action": "fill", "index": 1, "text": "test-value" }),
    );
    let type_call = McpToolCall::new(
        "browser_act",
        json!({ "action": "type", "index": 1, "text": "1234" }),
    );

    for sensitive_label in [
        "Password",
        "Confirm Password",
        "CVV",
        "Card Number",
        "Social Security Number",
        "API Key",
        "Recovery Phrase",
    ] {
        let ctx = TargetUiContext {
            control_label: Some(sensitive_label.to_string()),
            ..Default::default()
        };
        assert!(
            matches!(
                evaluate_tool_call(&fill_call, Some(&ctx)),
                SafetyVerdict::Block { .. }
            ),
            "fill into {sensitive_label} must be blocked"
        );
        assert!(
            matches!(
                evaluate_tool_call(&type_call, Some(&ctx)),
                SafetyVerdict::Block { .. }
            ),
            "type into {sensitive_label} must be blocked"
        );
    }

    // Also blocks when sensitivity appears only in nearby_text (e.g. unnamed input)
    let nearby_ctx = TargetUiContext {
        control_label: Some("Input".to_string()),
        nearby_text: Some("Enter your 3-digit CVC code".to_string()),
        ..Default::default()
    };
    assert!(matches!(
        evaluate_tool_call(&fill_call, Some(&nearby_ctx)),
        SafetyVerdict::Block { .. }
    ));

    // Also blocks inside compound batch calls
    let batch_call = McpToolCall::new(
        "batch",
        json!({
            "steps": [
                { "tool": "browser_act", "arguments": { "action": "fill", "index": 1, "text": "x" } }
            ]
        }),
    );
    let pw_ctx = TargetUiContext {
        control_label: Some("Password".to_string()),
        ..Default::default()
    };
    assert!(matches!(
        evaluate_tool_call(&batch_call, Some(&pw_ctx)),
        SafetyVerdict::Block { .. }
    ));

    // Benign form fields are allowed
    let benign_ctx = TargetUiContext {
        control_label: Some("Email".to_string()),
        nearby_text: Some("Work email address".to_string()),
        ..Default::default()
    };
    assert_eq!(
        evaluate_tool_call(&fill_call, Some(&benign_ctx)),
        SafetyVerdict::Allow
    );
}

#[test]
fn streaming_policy_holds_partial_fills_blocks_passwords_and_respects_trailing_barge_in() {
    let policy = StreamingPolicy::default();
    let controls = vec![
        ctrl(1, Some("searchbox"), "Search", None),
        ctrl(2, Some("textbox"), "Password", None),
        ctrl(3, Some("textbox"), "Reason", None),
    ];

    // Partial fill must hold until final even at high stability
    let partial = policy.evaluate(
        &TranscriptChunk {
            text: "type rust into Search".to_string(),
            is_final: false,
            stability_ms: 500,
        },
        &controls,
    );
    assert!(matches!(partial, StreamingDecision::HoldUntilFinal { .. }));

    // Partial ending in dangling "into" / "with" / "for" holds
    for dangling in ["type hello into", "fill Reason with", "search for"] {
        let d = policy.evaluate(
            &TranscriptChunk {
                text: dangling.to_string(),
                is_final: false,
                stability_ms: 500,
            },
            &controls,
        );
        assert!(
            matches!(d, StreamingDecision::HoldUntilFinal { .. }),
            "expected HoldUntilFinal for {dangling}, got {d:?}"
        );
    }

    // Final benign fill dispatches zero-LLM
    let final_fill = policy.evaluate(
        &TranscriptChunk {
            text: "search for stop sign".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    );
    match final_fill {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.tool, "browser_act");
            assert_eq!(tool_call.arguments["action"], "fill");
            assert_eq!(tool_call.arguments["index"], 1);
            assert_eq!(tool_call.arguments["text"], "stop sign");
        }
        other => panic!("expected DispatchFinal for 'search for stop sign', got {other:?}"),
    }

    // Trailing barge-in clause still aborts immediately
    let barge = policy.evaluate(
        &TranscriptChunk {
            text: "search for stop sign, abort".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    );
    assert!(matches!(barge, StreamingDecision::Abort { .. }));

    // Voice fill into Password is Blocked fail-closed (never DispatchFinal, never EscalateL3)
    let pw = policy.evaluate(
        &TranscriptChunk {
            text: "type hunter2 into Password".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    );
    assert!(
        matches!(pw, StreamingDecision::Blocked { .. }),
        "expected Blocked for password fill, got {pw:?}"
    );
}

#[test]
fn safety_blocks_password_role_and_gates_unnamed_or_missing_fill_targets() {
    let controls = parse_snapshot_controls(
        r#"
[1] textbox "Email"
[2] password "Code"
"#,
    );

    // Grounding must propagate control_role == Some("password") onto TargetUiContext.
    let grounded = match ground_voice_command("type hunter2 into Code", &controls) {
        GroundingResult::Grounded(action) => action,
        other => panic!("expected Grounded for password control, got {other:?}"),
    };
    assert_eq!(grounded.ui_ctx.control_role.as_deref(), Some("password"));
    assert!(matches!(
        evaluate_tool_call(&grounded.tool_call, Some(&grounded.ui_ctx)),
        SafetyVerdict::Block { .. }
    ));

    // StreamingPolicy must also block voice fill into a role="password" control with neutral label.
    let policy = StreamingPolicy::default();
    let streamed = policy.evaluate(
        &TranscriptChunk {
            text: "type hunter2 into Code".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    );
    assert!(
        matches!(streamed, StreamingDecision::Blocked { .. }),
        "expected Blocked for role=password control, got {streamed:?}"
    );

    // Missing or unnamed ui_ctx on browser_act/desktop_act fill/type must require UnverifiedTarget confirmation.
    let unnamed_ctx = TargetUiContext::default();
    for call in [
        McpToolCall::new(
            "browser_act",
            json!({ "action": "fill", "index": 1, "text": "hello" }),
        ),
        McpToolCall::new(
            "browser_act",
            json!({ "action": "type", "index": 1, "text": "hello" }),
        ),
        McpToolCall::new(
            "desktop_act",
            json!({ "action": "fill", "target": "field", "text": "hello" }),
        ),
        McpToolCall::new("desktop_act", json!({ "action": "type", "text": "hello" })),
    ] {
        assert!(
            matches!(
                evaluate_tool_call(&call, None),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::UnverifiedTarget,
                    ..
                }
            ),
            "missing ui_ctx must require UnverifiedTarget confirmation for {call:?}"
        );
        assert!(
            matches!(
                evaluate_tool_call(&call, Some(&unnamed_ctx)),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::UnverifiedTarget,
                    ..
                }
            ),
            "unnamed ui_ctx must require UnverifiedTarget confirmation for {call:?}"
        );
    }
}

#[test]
fn safety_detects_separator_camelcase_and_expanded_sensitive_field_names_without_false_positives() {
    let fill_call = McpToolCall::new(
        "browser_act",
        json!({ "action": "fill", "index": 1, "text": "test-value" }),
    );

    for sensitive_label in [
        "api_key",
        "apiKey",
        "credit-card",
        "newPassword",
        "pass-code",
        "CVV2",
        "IBAN",
        "one-time code",
        "auth token",
        "Bearer Token",
        "SWIFT Code",
        "Routing Number",
        "Account Number",
    ] {
        let ctx = TargetUiContext {
            control_label: Some(sensitive_label.to_string()),
            ..Default::default()
        };
        assert!(
            matches!(
                evaluate_tool_call(&fill_call, Some(&ctx)),
                SafetyVerdict::Block { .. }
            ),
            "sensitive field {sensitive_label:?} must be blocked"
        );
    }

    // Benign fields that contain substrings like "pin" (Shipping) or "otp" (Laptop) must remain allowed.
    for benign_label in ["Shipping Address", "Laptop Model", "Display Name", "Email"] {
        let ctx = TargetUiContext {
            control_label: Some(benign_label.to_string()),
            ..Default::default()
        };
        assert_eq!(
            evaluate_tool_call(&fill_call, Some(&ctx)),
            SafetyVerdict::Allow,
            "benign field {benign_label:?} must be allowed"
        );
    }
}

#[test]
fn grounding_handles_quoted_delimiters_compound_fill_verbs_utf8_case_roles_and_hyphen_barge_in() {
    let controls = vec![
        ctrl(1, Some("TextBox"), "Notes", None),
        ctrl(2, Some("SearchBox"), "Search", None),
        ctrl(3, None, "Email", None),
        ctrl(4, Some("textbox"), "Café", None),
        ctrl(5, Some("textbox"), "First Name", None),
        ctrl(6, Some("textbox"), "Last Name", None),
    ];

    // Quote-aware delimiter scanning preserves inner delimiters ("into", "with", "in").
    match ground_voice_command(r#"type "hello into world" in Notes"#, &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "hello into world");
        }
        other => panic!("expected Grounded for quoted inner 'into', got {other:?}"),
    }
    match ground_voice_command(r#"fill Notes with "meet with Bob""#, &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.tool_call.arguments["text"], "meet with Bob");
        }
        other => panic!("expected Grounded for quoted inner 'with', got {other:?}"),
    }

    // Compound form-fill steps must not be hijacked as literal fill text.
    for compound in [
        "fill Email with a@b.com and type secret into Notes",
        "type Ada into First Name and fill Last Name with Lovelace",
        "set Notes to hi then enter bye into Search",
    ] {
        assert_eq!(
            ground_voice_command(compound, &controls),
            GroundingResult::NoMatch,
            "compound form-fill utterance {compound:?} must return NoMatch"
        );
    }

    // Multi-byte UTF-8, role: None, fill in / fill out, multi-suffix, unquoted trailing `!`, and control-char stripping.
    match ground_voice_command("fill in the Café input box with Crème brûlée!", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 4);
            assert_eq!(action.tool_call.arguments["text"], "Crème brûlée!");
        }
        other => panic!("expected Grounded for UTF-8 + multi-suffix + '!', got {other:?}"),
    }
    match ground_voice_command("fill out Email with ada\n\t@example.com", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert_eq!(action.tool_call.arguments["text"], "ada@example.com");
        }
        other => panic!("expected Grounded for role:None + control-char strip, got {other:?}"),
    }

    // Hyphenated values containing "stop" must dispatch; spaced " - stop" must still abort.
    let policy = StreamingPolicy::default();
    match policy.evaluate(
        &TranscriptChunk {
            text: "search for non-stop".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["index"], 2);
            assert_eq!(tool_call.arguments["text"], "non-stop");
        }
        other => panic!("expected DispatchFinal for 'search for non-stop', got {other:?}"),
    }
    match policy.evaluate(
        &TranscriptChunk {
            text: "type foo-stop into Notes".to_string(),
            is_final: true,
            stability_ms: 500,
        },
        &controls,
    ) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["index"], 1);
            assert_eq!(tool_call.arguments["text"], "foo-stop");
        }
        other => panic!("expected DispatchFinal for 'type foo-stop into Notes', got {other:?}"),
    }
    assert!(matches!(
        policy.evaluate(
            &TranscriptChunk {
                text: "type hello into Notes - stop".to_string(),
                is_final: true,
                stability_ms: 500,
            },
            &controls,
        ),
        StreamingDecision::Abort { .. }
    ));
}
