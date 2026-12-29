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

#[test]
fn round2_captcha_blocks_invisible_char_evasion_percent_encoded_urls_and_fixes_precedence_and_false_positives()
 {
    // P0: invisible/zero-width-only snapshot MUST fail closed on try_resume
    let mut handoff = CaptchaHandoff::new();
    assert!(
        handoff
            .inspect(
                Some("https://challenges.cloudflare.com/turnstile"),
                "loading"
            )
            .is_some()
    );
    assert!(!handoff.is_automation_allowed());
    for invisible in [
        "\u{200B}",
        "\u{FEFF}\u{200C}\u{200D}\u{2060}\u{00AD}",
        "  \u{200B}\n  ",
    ] {
        assert!(
            handoff
                .try_resume(Some("https://example.com/ok"), invisible)
                .is_err(),
            "invisible-only snapshot must not resume automation: {invisible:?}"
        );
        assert!(!handoff.is_automation_allowed());
    }

    // P1: embedded zero-width chars inside challenge text MUST still be detected
    let zw_cf = detect_captcha(None, "heading \"Verify\u{200B} you are human\"")
        .expect("zero-width inside Cloudflare prompt must be detected");
    assert_eq!(zw_cf.kind, CaptchaKind::CloudflareTurnstile);

    let zw_recap = detect_captcha(None, "checkbox \"I\u{2018}m not\u{200D} a robot\"")
        .expect("zero-width + left single quote reCAPTCHA must be detected");
    assert_eq!(zw_recap.kind, CaptchaKind::ReCaptcha);

    let mod_letter_recap = detect_captcha(None, "checkbox \"I\u{02BC}m not a robot\"")
        .expect("U+02BC modifier letter apostrophe reCAPTCHA must be detected");
    assert_eq!(mod_letter_recap.kind, CaptchaKind::ReCaptcha);

    let zw_px = detect_captcha(
        None,
        "button \"Press\u{200B} & Hold\" to verify you are human",
    )
    .expect("zero-width PerimeterX prompt must be detected");
    assert_eq!(zw_px.kind, CaptchaKind::GenericHumanVerification);

    // P1: percent-encoded & tab/newline-embedded URLs detected; benign query strings do NOT false-positive
    let pct_cf = detect_captcha(
        Some("https://example.com/cdn-cgi%2Fchallenge-platform/h/b"),
        "loading",
    )
    .expect("percent-encoded Cloudflare challenge URL must be detected");
    assert_eq!(pct_cf.kind, CaptchaKind::CloudflareTurnstile);

    let tab_recap = detect_captcha(
        Some("https://www.google.com/re\tcaptcha/api2/anchor"),
        "loading",
    )
    .expect("tab-embedded reCAPTCHA URL must be detected");
    assert_eq!(tab_recap.kind, CaptchaKind::ReCaptcha);

    let pct_arkose = detect_captcha(Some("https://client-api.arkoselabs.com/fc/gc/"), "loading")
        .expect("arkoselabs URL must be detected");
    assert_eq!(pct_arkose.kind, CaptchaKind::ArkoseFunCaptcha);

    assert!(
        detect_captcha(
            Some("https://example.com/search?q=arkoselabs+recaptcha"),
            "heading \"Search results\""
        )
        .is_none(),
        "benign search query mentioning providers must not false-positive"
    );

    // P1: provider-specific markers take precedence over generic "Verify you are human"
    let recap_with_verify = detect_captcha(
        Some("https://example.com/login"),
        "heading \"Verify you are human\" <div class=\"g-recaptcha\"></div>",
    )
    .expect("reCAPTCHA with generic heading must be detected");
    assert_eq!(recap_with_verify.kind, CaptchaKind::ReCaptcha);

    let hcap_with_verify = detect_captcha(
        Some("https://example.com/login"),
        "heading \"Verify you are human\" <div class=\"h-captcha\"></div>",
    )
    .expect("hCaptcha with generic heading must be detected");
    assert_eq!(hcap_with_verify.kind, CaptchaKind::HCaptcha);

    let px_with_verify = detect_captcha(
        Some("https://example.com/checkout"),
        "heading \"Verify you are human\" <div id=\"px-captcha\"></div>",
    )
    .expect("PerimeterX with generic heading must be detected");
    assert_eq!(px_with_verify.kind, CaptchaKind::GenericHumanVerification);

    // P1: tightened snapshot heuristics reject benign everyday web text
    for (url, snap) in [
        (
            Some("https://example.com/voice"),
            "button \"Press and hold to record a voice message\"",
        ),
        (
            Some("https://example.com/settings"),
            "button \"Press & hold to delete item\"",
        ),
        (
            Some("https://example.com/support"),
            "text \"Just a moment while we connect you to a human agent\"",
        ),
        (
            Some("https://example.com/geology"),
            "paragraph \"Arkose is a detrital sedimentary rock rich in feldspar.\"",
        ),
        (
            Some("https://example.com/docs"),
            "paragraph \"Pass the data-sitekey attribute when embedding widgets.\"",
        ),
        (
            Some("https://example.com/signup"),
            "footer \"This site is protected by reCAPTCHA and the Google Privacy Policy applies.\"",
        ),
    ] {
        assert!(
            detect_captcha(url, snap).is_none(),
            "benign page must not false-positive: `{snap}`"
        );
    }

    // Active HTML attribute data-sitekey="..." still triggers
    let sitekey_attr = detect_captcha(None, "<div data-sitekey=\"abc123\"></div>")
        .expect("active data-sitekey= attribute must still trigger");
    assert_eq!(sitekey_attr.kind, CaptchaKind::GenericHumanVerification);
}

#[test]
fn round2_verifier_normalizes_empty_and_padded_fields_and_trims_action_key() {
    let mut verifier = ActionVerifier::new(500);
    let base = UiFrameSnapshot {
        frame_seq: 20,
        active_window: "Chrome - Checkout".to_string(),
        active_tab_id: None,
        url: Some("https://example.com/checkout".to_string()),
        dom_hash: "hash-1".to_string(),
        captured_at_ms: 20_000,
    };

    // P1: active_tab_id None vs Some("   ") is NOT a UI change
    let blank_tab_after = UiFrameSnapshot {
        frame_seq: 21,
        active_tab_id: Some("   ".to_string()),
        captured_at_ms: 20_050,
        ..base.clone()
    };
    assert_eq!(
        verifier.verify_post_action(&base, &blank_tab_after, true),
        PostActionVerdict::NoChangeRetryAllowed
    );
    assert_eq!(
        verifier.verify_post_action(&base, &blank_tab_after, false),
        PostActionVerdict::UncertainNoRetry
    );

    // P1: whitespace padding drift on url, active_window, and dom_hash is NOT a UI change
    let padded_noop_after = UiFrameSnapshot {
        frame_seq: 21,
        active_window: "  Chrome - Checkout  ".to_string(),
        active_tab_id: Some("".to_string()),
        url: Some("  https://example.com/checkout  ".to_string()),
        dom_hash: "  hash-1  ".to_string(),
        captured_at_ms: 20_050,
    };
    assert_eq!(
        verifier.verify_post_action(&base, &padded_noop_after, true),
        PostActionVerdict::NoChangeRetryAllowed
    );

    // P1: url None vs Some("   ") is NOT a UI change
    let no_url_before = UiFrameSnapshot {
        url: None,
        ..base.clone()
    };
    let blank_url_after = UiFrameSnapshot {
        frame_seq: 21,
        url: Some("   ".to_string()),
        captured_at_ms: 20_050,
        ..base.clone()
    };
    assert_eq!(
        verifier.verify_post_action(&no_url_before, &blank_url_after, false),
        PostActionVerdict::UncertainNoRetry
    );

    // P1: trimmed action_key deduplication blocks padded non-idempotent replays
    let expected = FocusExpectation {
        window_title: Some("Checkout".to_string()),
        tab_id: None,
    };
    assert_eq!(
        verifier.check_pre_action(&expected, &base, 20_100, "  pay:order-7  ", false),
        Ok(())
    );
    verifier.record_non_idempotent_dispatch("  pay:order-7  ");
    assert!(matches!(
        verifier.check_pre_action(&expected, &base, 20_150, "pay:order-7", false),
        Err(PreActionFailure::DuplicateNonIdempotent { .. })
    ));
    assert!(matches!(
        verifier.check_pre_action(&expected, &base, 20_150, "\tpay:order-7\n", false),
        Err(PreActionFailure::DuplicateNonIdempotent { .. })
    ));
}

#[test]
fn round3_captcha_fixes_privacy_policy_fail_open_word_bounded_bot_bidi_chars_and_url_edge_cases() {
    // P1: bare "Privacy Policy" footer link MUST NOT suppress real reCAPTCHA/hCaptcha detection
    let recap_with_privacy = detect_captcha(
        Some("https://example.com/login"),
        "heading \"Sign in\" widget \"reCAPTCHA\" link \"Privacy Policy\"",
    )
    .expect("reCAPTCHA alongside a Privacy Policy link must still be detected");
    assert_eq!(recap_with_privacy.kind, CaptchaKind::ReCaptcha);

    let hcap_with_privacy = detect_captcha(
        Some("https://example.com/login"),
        "heading \"Sign in\" widget \"hCaptcha\" link \"Privacy Policy\"",
    )
    .expect("hCaptcha alongside a Privacy Policy link must still be detected");
    assert_eq!(hcap_with_privacy.kind, CaptchaKind::HCaptcha);

    // Passive "protected by hCaptcha" footer still stays suppressed
    assert!(
        detect_captcha(
            Some("https://example.com/signup"),
            "footer \"This site is protected by hCaptcha and its Privacy Policy applies.\""
        )
        .is_none()
    );

    // P1: word-bounded "bot" prevents "both"/"bottom"/"about" false positives on press-and-hold
    for benign in [
        "instruction \"Press and hold both buttons at the bottom of the toolbar to rearrange\"",
        "instruction \"Press & hold about 3 seconds to open quick layout controls\"",
    ] {
        assert!(
            detect_captcha(Some("https://example.com/editor"), benign).is_none(),
            "benign press-and-hold copy must not false-positive: `{benign}`"
        );
    }

    let real_bot_prompt = detect_captcha(
        Some("https://example.com/checkout"),
        "dialog \"Press and hold the button below to prove you are not a bot\"",
    )
    .expect("word-bounded 'bot' press-and-hold challenge must still trigger");
    assert_eq!(real_bot_prompt.kind, CaptchaKind::GenericHumanVerification);

    // P2: expanded bidi/format invisible characters fail closed on try_resume
    let mut handoff = CaptchaHandoff::new();
    assert!(
        handoff
            .inspect(None, "<div class=\"cf-turnstile\"></div>")
            .is_some()
    );
    for bidi_only in [
        "\u{200E}\u{200F}",
        "\u{034F}\u{061C}\u{180E}",
        "\u{2066}\u{2069}",
    ] {
        assert!(
            handoff
                .try_resume(Some("https://example.com/ok"), bidi_only)
                .is_err(),
            "bidi/format-only snapshot must fail closed: {bidi_only:?}"
        );
    }

    // P2: #fragment exclusion, malformed %ZZ / trailing %, and non-ASCII UTF-8 URLs
    assert!(
        detect_captcha(
            Some("https://example.com/docs#recaptcha-section"),
            "heading \"Docs\""
        )
        .is_none(),
        "fragment mentioning provider must not false-positive"
    );
    assert!(
        detect_captcha(
            Some("https://example.com/caf\u{00E9}/%ZZ/trailing%"),
            "heading \"Menu\""
        )
        .is_none(),
        "non-ASCII UTF-8 and malformed percent escapes must not panic or false-positive"
    );
    let pct_arkose = detect_captcha(
        Some("https://client-api.arkose%6Cabs.com/fc/gc/"),
        "loading",
    )
    .expect("percent-encoded arkoselabs URL must be detected");
    assert_eq!(pct_arkose.kind, CaptchaKind::ArkoseFunCaptcha);
}
