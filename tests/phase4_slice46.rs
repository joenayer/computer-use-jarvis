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

#[test]
fn slice46_round2_compound_url_token_validation_and_trailing_verb_hardening() {
    let policy = StreamingPolicy::default();

    // 1. Bare loopback with non-comma trailing punctuation must fail closed (InvalidUrl / Blocked).
    for utterance in [
        "open localhost:9222; and click ok",
        "open 127.0.0.1:9229; and refresh",
        "open [::1]:9222; and click ok",
    ] {
        let res = resolve_voice_url(utterance, None);
        assert!(
            matches!(res, Err(UrlResolveError::InvalidUrl(_))),
            "loopback with semicolon `{utterance}` must fail closed with InvalidUrl, got {res:?}"
        );
        assert!(matches!(
            policy.evaluate(&final_chunk(utterance), &[]),
            StreamingDecision::Blocked { .. }
        ));
    }

    // 2. Bare domain invalid ports, bare IP literals, userinfo, and backslashes in compound commands
    //    must fail closed with InvalidUrl / Blocked.
    for utterance in [
        "go to example.com:99999 and click ok",
        "go to example.com:abc and click ok",
        "go to example.com:0 and click ok",
        "open 192.0.2.1 and click ok",
        "open 192.0.2.1:8080 and click ok",
        "open 169.254.169.254 and click ok",
        "open user@evil.com and click ok",
        "open user@localhost:9222 and click ok",
        "open example.com\\evil and click ok",
        "open localhost:9222\\x and click ok",
    ] {
        let res = resolve_voice_url(utterance, None);
        assert!(
            matches!(res, Err(UrlResolveError::InvalidUrl(_))),
            "malformed/unsafe compound target `{utterance}` must fail closed, got {res:?}"
        );
        assert!(matches!(
            policy.evaluate(&final_chunk(utterance), &[]),
            StreamingDecision::Blocked { .. }
        ));
    }

    // Safe bare domain in compound command still escalates to L3.
    assert_eq!(
        resolve_voice_url("go to docs.rs/rmcp and click Search", None),
        Ok(None)
    );
    assert!(matches!(
        policy.evaluate(&final_chunk("go to docs.rs/rmcp and click Search"), &[]),
        StreamingDecision::EscalateL3 { .. }
    ));

    // 3. Unsafe URLs and forbidden schemes in second/subsequent clauses must still fail closed.
    for (utterance, expected_scheme) in [
        (
            "open Settings and visit http://evil.com",
            "http (non-loopback)",
        ),
        (
            "open Settings and navigate to javascript:alert(1)",
            "javascript",
        ),
        ("open Settings and open file:///etc/passwd", "file"),
        (
            "open https://github.com and visit http://evil.com",
            "http (non-loopback)",
        ),
        (
            "open https://github.com and go to javascript:alert(1)",
            "javascript",
        ),
    ] {
        let res = resolve_voice_url(utterance, None);
        assert_eq!(
            res,
            Err(UrlResolveError::ForbiddenScheme(
                expected_scheme.to_string()
            )),
            "second-clause forbidden scheme `{utterance}` must fail closed"
        );
        assert!(matches!(
            policy.evaluate(&final_chunk(utterance), &[]),
            StreamingDecision::Blocked { .. }
        ));
    }

    for utterance in [
        "open Settings and open localhost:9222/json",
        "open https://github.com and open 192.0.2.1",
    ] {
        let res = resolve_voice_url(utterance, None);
        assert!(
            matches!(res, Err(UrlResolveError::InvalidUrl(_))),
            "second-clause unsafe URL `{utterance}` must fail closed, got {res:?}"
        );
        assert!(matches!(
            policy.evaluate(&final_chunk(utterance), &[]),
            StreamingDecision::Blocked { .. }
        ));
    }

    // 4. Trailing `,`/`;`/`.` and whitespace-only targets + mixed-case/multi-space custom_aliases.
    for utterance in ["go to github,", "go to github;", "go to github."] {
        let call = resolve_voice_url(utterance, None)
            .expect("ok")
            .expect("matched github");
        assert_eq!(call.arguments["url"], "https://github.com");
    }
    assert_eq!(resolve_voice_url("go to   ", None), Ok(None));

    let mut aliases = std::collections::HashMap::new();
    aliases.insert("My  App".to_string(), "https://example.com/app".to_string());
    let custom = resolve_voice_url("open my app", Some(&aliases))
        .expect("ok")
        .expect("matched custom alias");
    assert_eq!(custom.arguments["url"], "https://example.com/app");

    // 5. Trailing verbs delete/remove/clear/cancel and trailing punctuation in compound commands.
    for utterance in [
        "focus window Chrome and delete",
        "focus window Chrome and remove",
        "focus window Chrome and clear",
        "focus window Chrome and cancel",
    ] {
        assert!(
            match_reflex(utterance).is_none(),
            "compound window command `{utterance}` must not match focus_window"
        );
        assert!(
            matches!(
                policy.evaluate(&final_chunk(utterance), &[]),
                StreamingDecision::EscalateL3 { .. }
            ),
            "`{utterance}` must escalate to L3"
        );
    }

    assert_eq!(
        resolve_voice_url("go to https://github.com and delete", None),
        Ok(None)
    );

    let snapshot = r#"
[1] button "Settings"
[2] button "Settings and Delete"
[3] textbox "Note"
"#;
    let controls = parse_snapshot_controls(snapshot);
    assert_eq!(
        ground_voice_command("click Settings and delete", &controls),
        GroundingResult::NoMatch,
        "compound delete must be rejected even when a matching label exists"
    );
    assert_eq!(
        ground_voice_command("fill Note with hello and save!", &controls),
        GroundingResult::NoMatch,
        "trailing exclamation mark on compound verb must still be rejected"
    );
    assert_eq!(
        ground_voice_command("click Settings, and close,", &controls),
        GroundingResult::NoMatch
    );

    // 6. Partial chunks (is_final: false) hold safe compounds and block unsafe compounds.
    let partial_safe = TranscriptChunk {
        text: "go to https://github.com and click Issues".to_string(),
        is_final: false,
        stability_ms: 400,
    };
    assert!(matches!(
        policy.evaluate(&partial_safe, &controls),
        StreamingDecision::HoldUntilFinal { .. }
    ));

    let partial_unsafe = TranscriptChunk {
        text: "open Settings and visit http://evil.com".to_string(),
        is_final: false,
        stability_ms: 400,
    };
    assert!(matches!(
        policy.evaluate(&partial_unsafe, &controls),
        StreamingDecision::Blocked { .. }
    ));

    // 7. Multibyte UTF-8 boundaries never panic.
    assert!(match_reflex("focus window 日本語 and refresh").is_none());
    assert_eq!(resolve_voice_url("open 日本語.example.com", None), Ok(None));
}
