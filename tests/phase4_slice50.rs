use jarvis_context_router_mcp::captcha::{CaptchaHandoff, CaptchaKind, detect_captcha};
use jarvis_context_router_mcp::verifier::{
    ActionVerifier, FocusExpectation, PostActionVerdict, PreActionFailure, UiFrameSnapshot,
};

#[test]
fn captcha_detects_perimeterx_modern_turnstile_curly_apostrophes_and_multiline_ax_nodes() {
    // Curly apostrophe and expanded phrasing on reCAPTCHA
    let curly = detect_captcha(
        Some("https://example.com/login"),
        "checkbox \"I\u{2019}m not a robot\"",
    )
    .expect("curly-apostrophe reCAPTCHA must be detected");
    assert_eq!(curly.kind, CaptchaKind::ReCaptcha);

    let expanded = detect_captcha(
        Some("https://example.com/login"),
        "checkbox \"I am\n  not a robot\"",
    )
    .expect("multiline 'I am not a robot' must be detected");
    assert_eq!(expanded.kind, CaptchaKind::ReCaptcha);

    let g_recaptcha = detect_captcha(None, "<div class=\"g-recaptcha\"></div>")
        .expect("g-recaptcha marker must be detected");
    assert_eq!(g_recaptcha.kind, CaptchaKind::ReCaptcha);

    // Modern Cloudflare Turnstile markers (snapshot + URL)
    let cf_widget = detect_captcha(None, "<div class=\"cf-turnstile\"></div>")
        .expect("cf-turnstile widget must be detected");
    assert_eq!(cf_widget.kind, CaptchaKind::CloudflareTurnstile);

    let cf_url = detect_captcha(
        Some("https://example.com/cdn-cgi/challenge-platform/h/b/orchestrate"),
        "loading...",
    )
    .expect("cdn-cgi/challenge-platform URL must be detected");
    assert_eq!(cf_url.kind, CaptchaKind::CloudflareTurnstile);

    let cf_multiline = detect_captcha(None, "heading \"Verify\n   you are human\"")
        .expect("multiline Cloudflare human verification must be detected");
    assert_eq!(cf_multiline.kind, CaptchaKind::CloudflareTurnstile);

    // hCaptcha hyphenated class
    let h_cap = detect_captcha(None, "<div class=\"h-captcha\"></div>")
        .expect("h-captcha widget must be detected");
    assert_eq!(h_cap.kind, CaptchaKind::HCaptcha);

    // PerimeterX / DataDome / GeeTest (snapshot + URL)
    for (url, snap) in [
        (None, "button \"Press & Hold\" to confirm"),
        (None, "button \"Press   &   Hold\""),
        (None, "<div id=\"px-captcha\"></div>"),
        (
            Some("https://geo.captcha-delivery.com/datadome/interstitial"),
            "loading",
        ),
        (Some("https://example.com/perimeterx/challenge"), "loading"),
        (Some("https://example.com/px-captcha/verify"), "loading"),
        (Some("https://static.geetest.com/v4/gt4.js"), "loading"),
    ] {
        let detected = detect_captcha(url, snap)
            .unwrap_or_else(|| panic!("must detect challenge for `{snap}`"));
        assert_eq!(
            detected.kind,
            CaptchaKind::GenericHumanVerification,
            "unexpected kind for `{snap}`"
        );
    }

    // Fail-closed handoff pauses on PerimeterX and refuses to resume while still present
    let mut handoff = CaptchaHandoff::new();
    assert!(handoff.is_automation_allowed());
    assert!(handoff.inspect(None, "button \"Press & Hold\"").is_some());
    assert!(!handoff.is_automation_allowed());
    assert!(
        handoff
            .try_resume(None, "button \"Press\n& Hold\"")
            .is_err()
    );
    assert!(!handoff.is_automation_allowed());
    assert!(
        handoff
            .try_resume(
                Some("https://example.com/dashboard"),
                "heading \"Dashboard\""
            )
            .is_ok()
    );
    assert!(handoff.is_automation_allowed());

    // Benign pages must NOT false-positive
    for (url, snap) in [
        (
            Some("https://example.com/account"),
            "button \"Hold your reservation\" link \"Press and media\"",
        ),
        (
            Some("https://example.com/login"),
            "textbox \"Email\" button \"Sign in\"",
        ),
    ] {
        assert!(
            detect_captcha(url, snap).is_none(),
            "benign page must not trigger CAPTCHA: `{snap}`"
        );
    }
}

#[test]
fn verifier_rejects_timestamp_regression_and_same_seq_mutation_and_trims_tab_id() {
    let verifier = ActionVerifier::new(500);
    let before = UiFrameSnapshot {
        frame_seq: 10,
        active_window: "Chrome - Checkout".to_string(),
        active_tab_id: Some("  tab-42  ".to_string()),
        url: Some("https://example.com/checkout".to_string()),
        dom_hash: "hash-a".to_string(),
        captured_at_ms: 10_000,
    };

    // Padded active_tab_id from MCP matches trimmed expectation
    let expected = FocusExpectation {
        window_title: Some("Checkout".to_string()),
        tab_id: Some("tab-42".to_string()),
    };
    assert_eq!(
        verifier.check_pre_action(&expected, &before, 10_100, "click:1", true),
        Ok(())
    );

    // Whitespace-only active_tab_id still fails closed
    let blank_tab_snap = UiFrameSnapshot {
        active_tab_id: Some("   ".to_string()),
        ..before.clone()
    };
    assert!(matches!(
        verifier.check_pre_action(&expected, &blank_tab_snap, 10_100, "click:1", true),
        Err(PreActionFailure::TabMismatch { .. })
    ));

    // Timestamp regression in post-action snapshot -> UncertainNoRetry even when frame_seq advanced and DOM changed
    let regressed_ts = UiFrameSnapshot {
        frame_seq: 11,
        dom_hash: "hash-b".to_string(),
        captured_at_ms: 9_999,
        ..before.clone()
    };
    assert_eq!(
        verifier.verify_post_action(&before, &regressed_ts, true),
        PostActionVerdict::UncertainNoRetry
    );
    assert_eq!(
        verifier.verify_post_action(&before, &regressed_ts, false),
        PostActionVerdict::UncertainNoRetry
    );

    // Contradictory mutation with identical frame_seq -> UncertainNoRetry (cannot trust unadvanced sequence)
    let same_seq_mutated = UiFrameSnapshot {
        frame_seq: 10,
        dom_hash: "hash-b".to_string(),
        captured_at_ms: 10_050,
        ..before.clone()
    };
    assert_eq!(
        verifier.verify_post_action(&before, &same_seq_mutated, true),
        PostActionVerdict::UncertainNoRetry
    );
    assert_eq!(
        verifier.verify_post_action(&before, &same_seq_mutated, false),
        PostActionVerdict::UncertainNoRetry
    );

    // Normal monotonic advance with changed DOM -> VerifiedChanged
    let normal_after = UiFrameSnapshot {
        frame_seq: 11,
        dom_hash: "hash-b".to_string(),
        captured_at_ms: 10_050,
        ..before.clone()
    };
    assert_eq!(
        verifier.verify_post_action(&before, &normal_after, false),
        PostActionVerdict::VerifiedChanged
    );
}
