use jarvis_context_router_mcp::grounding::{
    GroundingResult, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::safety::{IrreversibleCategory, SafetyVerdict, evaluate_tool_call};
use jarvis_context_router_mcp::streaming::{StreamingDecision, StreamingPolicy, TranscriptChunk};
use jarvis_context_router_mcp::url_resolver::{UrlResolveError, resolve_voice_url};
use std::collections::HashMap;

const SAMPLE_SNAPSHOT: &str = r#"
[1] button "Save"
[2] link "Settings"
[3] button "Pay $49.00"
[4] button "Edit"
[5] button "Edit"
[6] textbox "Search repositories"
[7] button "Stop Recording"
[8] button "Don't Save"
"#;

#[test]
fn parses_snapshot_controls_and_grounds_unique_visible_control() {
    let controls = parse_snapshot_controls(SAMPLE_SNAPSHOT);
    assert_eq!(controls.len(), 8);
    assert_eq!(controls[0].index, 1);
    assert_eq!(controls[0].role.as_deref(), Some("button"));
    assert_eq!(controls[0].label, "Save");

    // Unique benign control -> Grounded & Allow
    match ground_voice_command("click Save", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.tool, "browser_act");
            assert_eq!(action.tool_call.arguments["action"], "click");
            assert_eq!(action.tool_call.arguments["index"], 1);
            assert_eq!(action.match_score, 100);
            assert_eq!(action.ui_ctx.control_label.as_deref(), Some("Save"));
            assert_eq!(
                evaluate_tool_call(&action.tool_call, Some(&action.ui_ctx)),
                SafetyVerdict::Allow
            );
        }
        other => panic!("expected Grounded(Save), got {other:?}"),
    }

    // Irreversible control still grounds to index 3, AND safety gate demands confirmation!
    match ground_voice_command("click Pay $49.00", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.tool_call.arguments["index"], 3);
            assert!(matches!(
                evaluate_tool_call(&action.tool_call, Some(&action.ui_ctx)),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::Pay,
                    ..
                }
            ));
        }
        other => panic!("expected Grounded(Pay), got {other:?}"),
    }

    // Ambiguous duplicate controls must fail closed (Ambiguous, never guess!)
    match ground_voice_command("click Edit", &controls) {
        GroundingResult::Ambiguous { candidates } => {
            assert_eq!(candidates.len(), 2);
            assert_eq!(candidates[0].index, 4);
            assert_eq!(candidates[1].index, 5);
        }
        other => panic!("expected Ambiguous(Edit), got {other:?}"),
    }

    // Non-matching utterance returns NoMatch
    assert!(matches!(
        ground_voice_command("click Nonexistent", &controls),
        GroundingResult::NoMatch
    ));

    // Negated utterances MUST NOT ground
    assert!(matches!(
        ground_voice_command("don't click Save", &controls),
        GroundingResult::NoMatch
    ));
}

#[test]
fn snapshot_parser_rejects_unterminated_quotes_and_duplicate_indices() {
    let malformed = r#"
[1] button "Save
[2] button "Valid"
[2] button "Spoofed Duplicate"
[3] button "Don't Save"
"#;
    let controls = parse_snapshot_controls(malformed);
    assert_eq!(controls.len(), 2);
    assert_eq!(controls[0].index, 2);
    assert_eq!(controls[0].label, "Valid");
    assert_eq!(controls[1].index, 3);

    // "click save" must NEVER match "Don't Save" when "Save" is absent
    assert!(matches!(
        ground_voice_command("click save", &controls),
        GroundingResult::NoMatch
    ));
}

#[test]
fn local_url_resolver_handles_aliases_domains_localhost_and_blocks_ssrf_and_schemes() {
    let gh = resolve_voice_url("go to github", None)
        .expect("valid")
        .expect("matched");
    assert_eq!(gh.tool, "browser_act");
    assert_eq!(gh.arguments["action"], "navigate");
    assert_eq!(gh.arguments["url"], "https://github.com");

    let domain = resolve_voice_url("open docs.rs/rmcp", None)
        .expect("valid")
        .expect("matched");
    assert_eq!(domain.arguments["url"], "https://docs.rs/rmcp");

    let local = resolve_voice_url("visit localhost:3000/health", None)
        .expect("valid")
        .expect("matched");
    assert_eq!(local.arguments["url"], "http://localhost:3000/health");

    let ipv6_local = resolve_voice_url("visit [::1]:8080/status", None)
        .expect("valid")
        .expect("matched");
    assert_eq!(ipv6_local.arguments["url"], "http://[::1]:8080/status");

    // Custom aliases work for safe URLs and reject malicious schemes
    let mut custom = HashMap::new();
    custom.insert("dash".to_string(), "https://example.org/dash".to_string());
    custom.insert("evil".to_string(), "javascript:alert(1)".to_string());
    let custom_ok = resolve_voice_url("open dash", Some(&custom))
        .expect("valid")
        .expect("matched");
    assert_eq!(custom_ok.arguments["url"], "https://example.org/dash");
    assert!(matches!(
        resolve_voice_url("open evil", Some(&custom)),
        Err(UrlResolveError::ForbiddenScheme(_))
    ));

    // Dangerous schemes MUST be rejected fail-closed
    for bad_scheme in [
        "open javascript:alert(1)",
        "go to file:///etc/passwd",
        "navigate to data:text/html,<h1>hi</h1>",
        "go to http://example.com",
        "go to http://localhost.evil.com",
        "go to http://127.0.0.1.evil.com",
    ] {
        assert!(
            matches!(
                resolve_voice_url(bad_scheme, None),
                Err(UrlResolveError::ForbiddenScheme(_))
            ),
            "expected ForbiddenScheme for `{bad_scheme}`"
        );
    }

    // Authority/userinfo/backslash/empty-host/port/punycode tricks MUST be rejected
    for malformed in [
        "go to http://localhost:80@evil.com",
        "go to http://127.0.0.1:80@evil.com",
        "go to http://[::1]@evil.com",
        "go to https://user:pass@evil.com",
        "go to http://localhost\\@evil.com",
        "go to https:///path",
        "go to https://?q=1",
        "go to https://xn--pple-43d.com",
        "go to example.com:99999",
        "go to example.com:abc",
        "visit localhost:9222/json",
    ] {
        assert!(
            matches!(
                resolve_voice_url(malformed, None),
                Err(UrlResolveError::InvalidUrl(_))
            ),
            "expected InvalidUrl for `{malformed}`"
        );
    }

    // Local filenames & non-navigation utterances return Ok(None) (fall through cleanly)
    assert_eq!(resolve_voice_url("open settings.json", None), Ok(None));
    assert_eq!(resolve_voice_url("open Settings", None), Ok(None));
    assert_eq!(resolve_voice_url("summarize my inbox", None), Ok(None));
}

#[test]
fn streaming_early_action_dispatches_reversible_holds_clicks_and_aborts_multilingually() {
    let controls = parse_snapshot_controls(SAMPLE_SNAPSHOT);
    let policy = StreamingPolicy::default();

    // 1. Multilingual barge-in (including uppercase Unicode & CJK) fires at 0ms
    for phrase in ["wait stop", "ARRÊTE", "СТОП", "停止", "click Save, stop"] {
        let abort_chunk = TranscriptChunk {
            text: phrase.to_string(),
            is_final: false,
            stability_ms: 0,
        };
        assert!(
            matches!(
                policy.evaluate(&abort_chunk, &controls),
                StreamingDecision::Abort { .. }
            ),
            "expected Abort for `{phrase}`"
        );
    }

    // 1b. Targeted control label containing "Stop" does NOT falsely trigger barge-in
    let stop_btn = TranscriptChunk {
        text: "click Stop Recording".to_string(),
        is_final: true,
        stability_ms: 0,
    };
    assert!(matches!(
        policy.evaluate(&stop_btn, &controls),
        StreamingDecision::DispatchFinal { .. }
    ));

    // 1c. Negated command aborts fail-closed
    let negated = TranscriptChunk {
        text: "don't click Save".to_string(),
        is_final: true,
        stability_ms: 0,
    };
    assert!(matches!(
        policy.evaluate(&negated, &controls),
        StreamingDecision::Abort { .. }
    ));

    // 2. Unstable partial (<150ms) waits before acting
    let unstable_scroll = TranscriptChunk {
        text: "scroll down".to_string(),
        is_final: false,
        stability_ms: 50,
    };
    assert!(matches!(
        policy.evaluate(&unstable_scroll, &controls),
        StreamingDecision::WaitForStability { .. }
    ));

    // 3. Stable strictly-reversible partial (>=150ms) dispatches early!
    let stable_scroll = TranscriptChunk {
        text: "scroll down".to_string(),
        is_final: false,
        stability_ms: 200,
    };
    assert!(matches!(
        policy.evaluate(&stable_scroll, &controls),
        StreamingDecision::DispatchEarly { .. }
    ));

    // 4. Dangling conjunction never fires early
    let dangling = TranscriptChunk {
        text: "scroll down and".to_string(),
        is_final: false,
        stability_ms: 300,
    };
    assert!(matches!(
        policy.evaluate(&dangling, &controls),
        StreamingDecision::HoldUntilFinal { .. }
    ));

    // 5. Partial clicks (even "click Save") and reload ("refresh") hold until final
    for held in [
        "click Save",
        "click Edit",
        "click Pay $49.00",
        "close tab",
        "refresh",
    ] {
        let chunk = TranscriptChunk {
            text: held.to_string(),
            is_final: false,
            stability_ms: 500,
        };
        assert!(
            matches!(
                policy.evaluate(&chunk, &controls),
                StreamingDecision::HoldUntilFinal { .. }
            ),
            "expected HoldUntilFinal for partial `{held}`"
        );
    }

    // 6. Final "click Pay $49.00" returns RequireConfirmation (NEVER silently DispatchFinal!)
    let final_pay = TranscriptChunk {
        text: "click Pay $49.00".to_string(),
        is_final: true,
        stability_ms: 0,
    };
    assert!(matches!(
        policy.evaluate(&final_pay, &controls),
        StreamingDecision::RequireConfirmation {
            category: IrreversibleCategory::Pay,
            ..
        }
    ));

    // 7. Final "open Settings" falls through URL resolver to visible-control grounding!
    let final_open_settings = TranscriptChunk {
        text: "open Settings".to_string(),
        is_final: true,
        stability_ms: 0,
    };
    match policy.evaluate(&final_open_settings, &controls) {
        StreamingDecision::DispatchFinal { tool_call, .. } => {
            assert_eq!(tool_call.arguments["action"], "click");
            assert_eq!(tool_call.arguments["index"], 2);
        }
        other => panic!("expected DispatchFinal(Settings click), got {other:?}"),
    }
}
