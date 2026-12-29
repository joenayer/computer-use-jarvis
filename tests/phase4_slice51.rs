use jarvis_context_router_mcp::privacy::{
    FirstFramePreview, SensitiveKind, classify_sensitive_field, redact_sensitive_snapshot,
};

#[test]
fn privacy_blocks_invisible_char_evasion_and_equals_or_colon_structured_secrets() {
    // Invisible/zero-width/bidi chars inside field labels must NOT evade classification
    for disguised in [
        "Pass\u{200B}word",
        "P\u{200C}a\u{200D}ssword",
        "C\u{FEFF}VV",
        "O\u{200E}T\u{200F}P",
        "API \u{2060}Key",
        "S\u{00AD}SN",
    ] {
        assert!(
            classify_sensitive_field(disguised).is_some(),
            "disguised sensitive field must still be classified: {disguised:?}"
        );
    }

    // Disguised label + value= attribute and `Password = secret` unstructured tail must redact
    let raw = [
        "[1] textbox \"Pass\u{200B}word\" value=\"TopSecret#99\"",
        "Password = PlainEqualsSecret42",
        "API Key = my_equals_api_secret_77",
        r#"{"label": "Password", "value": "JsonColonSecret88"}"#,
        r#"<input type="password" placeholder="Enter password">"#,
    ]
    .join("\n");

    let (sanitized, regions) = redact_sensitive_snapshot(&raw, &[]);
    assert!(!sanitized.contains("TopSecret#99"));
    assert!(!sanitized.contains("PlainEqualsSecret42"));
    assert!(!sanitized.contains("my_equals_api_secret_77"));
    assert!(!sanitized.contains("JsonColonSecret88"));
    // HTML input without a value= attribute must NOT have its structural attributes clobbered
    assert!(sanitized.contains(r#"type="password""#));
    assert!(sanitized.contains(r#"placeholder="Enter password""#));
    assert!(
        regions
            .iter()
            .any(|r| r.kind == SensitiveKind::PasswordField && r.redacted_in_snapshot)
    );
}

#[test]
fn privacy_redacts_multi_space_bearer_modern_tokens_pem_blocks_and_avoids_substring_false_positives()
 {
    let google_key = format!("{}{}", "AIza", "SyAbCdEfGhIjKlMnOpQrStUvWxYz0123456");
    let slack_tok = format!("{}-{}", "xoxb", "111111111111-222222222222-AbCdEfGhIjKlMn");
    let gitlab_tok = format!("{}-{}", "glpat", "AbCdEfGhIjKlMnOpQrSt");
    let hf_tok = format!("{}_{}", "hf", "AbCdEfGhIjKlMnOpQrStUvWxYz12345678");
    let stripe_rk = format!("{}_{}", "rk_live", "51AbCdEfGhIjKlMnOpQrStUvWxYz");
    let pem_begin = format!("-----{} {}-----", "BEGIN", "PRIVATE KEY");
    let pem_end = format!("-----{} {}-----", "END", "PRIVATE KEY");

    let raw = format!(
        "Authorization: Bearer   multi_space_token_9988\n\
         Authorization: Basic\ttab_basic_secret_7766\n\
         <span>{google_key}</span>; {slack_tok}\n\
         {gitlab_tok} {hf_tok} {stripe_rk}\n\
         link \"https://example.com/cb#id_token=frag_jwt_secret_123&password=url_pw_456&client_secret=cs_789\"\n\
         {pem_begin}\n\
         MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7\n\
         {pem_end}\n\
         order desk-123456789012 task-987654321098 author=alice\n"
    );

    let (sanitized, regions) = redact_sensitive_snapshot(&raw, &[]);
    assert!(!sanitized.contains("multi_space_token_9988"));
    assert!(!sanitized.contains("tab_basic_secret_7766"));
    assert!(!sanitized.contains(&google_key));
    assert!(!sanitized.contains(&slack_tok));
    assert!(!sanitized.contains(&gitlab_tok));
    assert!(!sanitized.contains(&hf_tok));
    assert!(!sanitized.contains(&stripe_rk));
    assert!(!sanitized.contains("frag_jwt_secret_123"));
    assert!(!sanitized.contains("url_pw_456"));
    assert!(!sanitized.contains("cs_789"));
    assert!(!sanitized.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"));

    // HTML closing tag after token must NOT be swallowed
    assert!(sanitized.contains("<span>[REDACTED:secret]</span>;"));

    // Benign words containing `sk-` (`desk-...`, `task-...`) or `auth` (`author=alice`) must NOT false-positive
    assert!(sanitized.contains("desk-123456789012"));
    assert!(sanitized.contains("task-987654321098"));
    assert!(sanitized.contains("author=alice"));

    assert!(
        regions
            .iter()
            .any(|r| r.kind == SensitiveKind::ApiKeyOrToken && r.redacted_in_snapshot)
    );
}

#[test]
fn first_frame_preview_redacts_secrets_and_custom_terms_in_target_window_title() {
    let raw_title =
        "Chrome - https://example.com/auth?access_token=win_secret_999 - Project Phoenix";
    let preview =
        FirstFramePreview::new(raw_title, "[1] heading \"Dashboard\"", &["Project Phoenix"]);

    assert!(!preview.is_share_allowed());
    assert!(!preview.target_window().contains("win_secret_999"));
    assert!(!preview.target_window().contains("Project Phoenix"));
    assert!(preview.target_window().contains("Chrome"));
    assert!(
        preview
            .masked_regions()
            .iter()
            .any(|r| r.kind == SensitiveKind::ApiKeyOrToken)
    );
    assert!(
        preview
            .masked_regions()
            .iter()
            .any(|r| r.kind == SensitiveKind::UserMaskedRegion)
    );

    // Benign window title remains completely intact
    let clean = FirstFramePreview::new("Chrome - Login", "[1] heading \"Login\"", &[]);
    assert_eq!(clean.target_window(), "Chrome - Login");
}
