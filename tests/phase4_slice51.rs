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

#[test]
fn privacy_round2_p1_underscore_keys_invisible_evasion_json_and_pgp() {
    // P1 #1: Underscore-separated sensitive keys in classify_sensitive_field & snapshots
    for key in [
        "api_key",
        "access_token",
        "refresh_token",
        "id_token",
        "private_key",
        "session_id",
        "jwt",
    ] {
        assert!(
            classify_sensitive_field(key).is_some(),
            "underscore/alias sensitive key must be classified: {key}"
        );
    }

    let pgp_begin = format!("-----{} {}-----", "BEGIN", "PGP PRIVATE KEY BLOCK");
    let pgp_end = format!("-----{} {}-----", "END", "PGP PRIVATE KEY BLOCK");
    let pem_begin_zw = format!("-----{}\u{200B} {}-----", "BEGIN", "PRIVATE KEY");
    let pem_end_zw = format!("-----{}\u{200B} {}-----", "END", "PRIVATE KEY");
    let tok_zw = format!("{}\u{200B}_{}", "ghp", "1234567890abcdef1234");

    let raw = format!(
        "api_key: my_opaque_key_1234\n\
         {{\"access_token\": \"tok_opaque_1234\"}}\n\
         {{\"refresh_token\": \"rt_opaque_1234\"}}\n\
         private_key: abcdef123456\n\
         session_id: sess_123456\n\
         Authorization: Bea\u{200B}rer super_secret_token_99\n\
         https://example.com/?access\u{200B}_token=win_secret_999\n\
         {tok_zw}\n\
         {pem_begin_zw}\n\
         ZW_PEM_SECRET_BODY\n\
         {pem_end_zw}\n\
         AFTER_ZW_PEM_SAFE\n\
         {{\"password\": \"json_pw_secret\"}}\n\
         Password: [REDACTED:x] real_secret_after_fake\n\
         [1] textbox \"Password\" value=\"\" note: ActualSecretAfterEmpty\n\
         Recovery code text: alpha beta gamma\n\
         Password value: correct horse battery\n\
         {pgp_begin}\n\
         lQOYBG_secret_pgp_body_12345\n\
         {pgp_end}\n\
         AFTER_PGP_SAFE\n"
    );

    let (sanitized, _regions) = redact_sensitive_snapshot(&raw, &[]);
    for leaked in [
        "my_opaque_key_1234",
        "tok_opaque_1234",
        "rt_opaque_1234",
        "abcdef123456",
        "sess_123456",
        "super_secret_token_99",
        "win_secret_999",
        "1234567890abcdef1234",
        "ZW_PEM_SECRET_BODY",
        "json_pw_secret",
        "real_secret_after_fake",
        "ActualSecretAfterEmpty",
        "alpha",
        "beta",
        "gamma",
        "correct",
        "horse",
        "battery",
        "lQOYBG_secret_pgp_body_12345",
    ] {
        assert!(
            !sanitized.contains(leaked),
            "secret leaked in sanitized output: {leaked}\n---\n{sanitized}"
        );
    }

    // Valid JSON preserved for {"password": "..."} and {"access_token": "..."}
    assert!(sanitized.contains(r#"{"password": "[REDACTED:password]"}"#));
    assert!(sanitized.contains(r#"{"access_token": "[REDACTED:password]"}"#));
    // Lines after invisible-char PEM end and PGP end must NOT be swallowed
    assert!(sanitized.contains("AFTER_ZW_PEM_SAFE"));
    assert!(sanitized.contains("AFTER_PGP_SAFE"));
}

#[test]
fn privacy_round2_p2_delimiters_encoded_query_short_basic_and_nbsp() {
    let raw = [
        "{token=curly_secret_123} foo,token=comma_secret_456",
        "https://example.com/?token%3Dencoded_eq_secret_789&ok=1",
        "Authorization: Basic YTox",
        "Authorization: Bearer\u{00A0}nbsp_secret_999",
        r#"[1] textbox "Password" max_value: 10 value="RealPass99""#,
        r#"<input type="password" value=unquoted_pw_55>"#,
    ]
    .join("\n");

    let (sanitized, _regions) = redact_sensitive_snapshot(&raw, &[]);
    for leaked in [
        "curly_secret_123",
        "comma_secret_456",
        "encoded_eq_secret_789",
        "YTox",
        "nbsp_secret_999",
        "RealPass99",
        "unquoted_pw_55",
    ] {
        assert!(
            !sanitized.contains(leaked),
            "secret leaked in sanitized output: {leaked}\n---\n{sanitized}"
        );
    }

    assert!(sanitized.contains("max_value: 10"));
    assert!(sanitized.contains(r#"<input type="password" value=[REDACTED:password]>"#));
    assert!(sanitized.contains("&ok=1"));
}
