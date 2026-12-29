use jarvis_context_router_mcp::grounding::{
    GroundingResult, ground_voice_command, parse_snapshot_controls,
};
use jarvis_context_router_mcp::reflex::match_reflex;
use jarvis_context_router_mcp::streaming::{StreamingDecision, StreamingPolicy, TranscriptChunk};
use jarvis_context_router_mcp::url_resolver::{UrlResolveError, resolve_voice_url};

fn final_chunk(text: &str) -> TranscriptChunk {
    TranscriptChunk {
        text: text.to_string(),
        is_final: true,
        stability_ms: 400,
    }
}

#[test]
fn compound_window_and_tab_verbs_escalate_to_l3() {
    let policy = StreamingPolicy::default();
    let compound_utterances = [
        "focus window Chrome and close tab",
        "focus window Slack then switch to Terminal",
        "switch to Chrome and focus address bar",
        "focus window Editor and save",
        "focus window Browser and refresh",
        "focus window Browser then reload",
        "focus window App and quit",
        "focus window App and exit",
        "focus window Chrome  and   close tab",
        "focus window Chrome, then refresh",
        "switch window to Notes and paste",
        "switch to Terminal and copy",
    ];

    for utterance in compound_utterances {
        assert!(
            match_reflex(utterance).is_none(),
            "compound window command `{utterance}` must not match single-step reflex"
        );
        let decision = policy.evaluate(&final_chunk(utterance), &[]);
        assert!(
            matches!(decision, StreamingDecision::EscalateL3 { .. }),
            "compound window command `{utterance}` must escalate to L3, got {decision:?}"
        );
    }
}

#[test]
fn compound_grounding_follow_on_verbs_escalate_while_safe_labels_ground() {
    let snapshot = r#"
[1] button "Settings"
[2] button "Email"
[3] button "Terms and Conditions"
[4] button "Save and Continue"
[5] textbox "Note"
"#;
    let controls = parse_snapshot_controls(snapshot);
    let policy = StreamingPolicy::default();

    for utterance in [
        "click Settings and refresh",
        "click Email then paste",
        "click Settings and delete",
        "click Settings and copy",
        "click Settings, then undo",
        "click Settings  then  reload",
        "click Settings and close",
        "click Settings and go back",
        "click Terms and Conditions and refresh",
        "fill Note with hello and save",
        "type hello into Note and close",
    ] {
        assert_eq!(
            ground_voice_command(utterance, &controls),
            GroundingResult::NoMatch,
            "compound command `{utterance}` must not ground as single click"
        );
        assert!(
            matches!(
                policy.evaluate(&final_chunk(utterance), &controls),
                StreamingDecision::EscalateL3 { .. }
            ),
            "compound command `{utterance}` must escalate to L3"
        );
    }

    // Legitimate non-verb conjunctions in control labels still ground cleanly.
    for (utterance, expected_idx) in [
        ("click Terms and Conditions", 3u32),
        ("click Save and Continue", 4u32),
    ] {
        match ground_voice_command(utterance, &controls) {
            GroundingResult::Grounded(action) => {
                assert_eq!(action.control.index, expected_idx, "for `{utterance}`");
            }
            other => panic!("expected `{utterance}` to ground to [{expected_idx}], got {other:?}"),
        }
    }

    // Quoted fill values containing follow-on verbs must NOT be rejected as compound steps.
    match ground_voice_command("type \"save and close\" into Note", &controls) {
        GroundingResult::Grounded(action) => {
            assert_eq!(action.control.index, 5);
            assert_eq!(action.tool_call.arguments["text"], "save and close");
        }
        other => panic!("expected quoted fill value to ground cleanly, got {other:?}"),
    }
}

#[test]
fn resolve_voice_url_escalates_safe_compound_url_commands_to_l3() {
    let policy = StreamingPolicy::default();

    for utterance in [
        "go to https://github.com and click Issues",
        "open https://example.com/Docs?Key=Val then scroll down",
        "visit https://docs.rs/rmcp, and refresh",
        "navigate to localhost:3000/health and click Login",
        "open https://example.com and copy",
    ] {
        let res = resolve_voice_url(utterance, None);
        assert_eq!(
            res,
            Ok(None),
            "safe compound URL command `{utterance}` should defer to L3 (Ok(None)), got {res:?}"
        );
        let decision = policy.evaluate(&final_chunk(utterance), &[]);
        assert!(
            matches!(decision, StreamingDecision::EscalateL3 { .. }),
            "safe compound URL command `{utterance}` must escalate to L3 instead of blocking, got {decision:?}"
        );
    }
}

#[test]
fn resolve_voice_url_still_blocks_unsafe_schemes_and_non_compound_spaces() {
    let policy = StreamingPolicy::default();

    // Forbidden schemes MUST still fail closed even when followed by compound clauses.
    for (utterance, expected_scheme) in [
        ("open javascript:alert(1) and click ok", "javascript"),
        ("open file:///etc/passwd and copy", "file"),
        ("open ftp://example.com and click ok", "ftp"),
        (
            "open http://example.com and click ok",
            "http (non-loopback)",
        ),
    ] {
        let res = resolve_voice_url(utterance, None);
        assert_eq!(
            res,
            Err(UrlResolveError::ForbiddenScheme(
                expected_scheme.to_string()
            )),
            "unsafe compound URL `{utterance}` must fail closed with ForbiddenScheme"
        );
        assert!(
            matches!(
                policy.evaluate(&final_chunk(utterance), &[]),
                StreamingDecision::Blocked { .. }
            ),
            "unsafe compound URL `{utterance}` must be Blocked"
        );
    }

    // Disallowed IP literals, blocked loopback debug ports, and non-compound whitespace
    // must still fail closed with InvalidUrl / Blocked.
    for utterance in [
        "open https://192.0.2.1/admin and click ok",
        "open localhost:9222/json and click ok",
        "open http://localhost:9229/ws then refresh",
        "open https://example.com /evil",
    ] {
        let res = resolve_voice_url(utterance, None);
        assert!(
            matches!(res, Err(UrlResolveError::InvalidUrl(_))),
            "malformed/blocked URL `{utterance}` must fail closed with InvalidUrl, got {res:?}"
        );
        assert!(
            matches!(
                policy.evaluate(&final_chunk(utterance), &[]),
                StreamingDecision::Blocked { .. }
            ),
            "malformed/blocked URL `{utterance}` must be Blocked"
        );
    }
}

#[test]
fn resolve_voice_url_collapses_prefix_whitespace_preserving_case() {
    let gh = resolve_voice_url("go   to   github", None)
        .expect("ok")
        .expect("matched github");
    assert_eq!(gh.arguments["url"], "https://github.com");

    let gcal = resolve_voice_url("go   to   google   calendar", None)
        .expect("ok")
        .expect("matched google calendar");
    assert_eq!(gcal.arguments["url"], "https://calendar.google.com");

    let case_url = resolve_voice_url("navigate   to   https://example.com/CasePath?Key=Val", None)
        .expect("ok")
        .expect("matched https url");
    assert_eq!(
        case_url.arguments["url"],
        "https://example.com/CasePath?Key=Val"
    );

    let bare_case = resolve_voice_url("browse   to   docs.rs/Rmcp", None)
        .expect("ok")
        .expect("matched bare domain");
    assert_eq!(bare_case.arguments["url"], "https://docs.rs/Rmcp");
}
