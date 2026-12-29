use jarvis_context_router_mcp::captcha::{CaptchaKind, detect_captcha};
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient, L2LiveError};
use jarvis_context_router_mcp::privacy::{
    SensitiveKind, classify_sensitive_field, redact_sensitive_snapshot,
};
use jarvis_hotkey_abort::AbortSignal;
use jarvis_hud_overlay::surface::sanitize_hud_text;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_single_http_server(raw_response: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf).await;
            let _ = stream.write_all(&raw_response).await;
            let _ = stream.flush().await;
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn error_snippet_lookahead_clamps_to_2048_bytes_after_straddle_redaction() {
    let api_key = "custom-lookahead-token-abc123456";

    // Case 1: 2048 bytes (682 * 3-byte ZWSP + "OK") followed by text inside the lookahead
    // window must NOT leak text originating at or past byte 2048.
    let body_lookahead_only = format!("{}OKLOOKAHEAD_SECRET_TAIL", "\u{200B}".repeat(682));
    assert_eq!("\u{200B}".repeat(682).len() + 2, 2048);
    let resp1 = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body_lookahead_only.len(),
        body_lookahead_only
    );
    let url1 = spawn_single_http_server(resp1.into_bytes()).await;
    let cfg1 = L2ClientConfig::new(url1, "gpt-fast")
        .expect("cfg1")
        .with_api_key(api_key)
        .expect("key1");
    let client1 = L2LiveClient::connect(cfg1).await.expect("connect1");
    let signal = AbortSignal::new();
    let err1 = client1
        .stream_ril_with_callback("click", "snapshot", &[], &[], &signal, |_| {})
        .await
        .expect_err("HTTP 500 must fail");
    match err1 {
        L2LiveError::HttpStatus(500, snippet) => {
            assert!(
                !snippet.contains("LOOKAHEAD_SECRET_TAIL"),
                "lookahead bytes past 2048 leaked into snippet: {snippet:?}"
            );
            assert_eq!(
                snippet, "OK",
                "expected only content before byte 2048, got: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }

    // Case 2: api_key straddles byte 2048 (starts at 2038), followed by trailing text past 2048.
    // The straddling key must be redacted to [REDACTED] and bytes after it past 2048 must NOT leak.
    let body_straddle = format!("{}err={api_key}AFTER_KEY_TAIL", "\u{200B}".repeat(678));
    assert_eq!("\u{200B}".repeat(678).len() + "err=".len(), 2038);
    let resp2 = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body_straddle.len(),
        body_straddle
    );
    let url2 = spawn_single_http_server(resp2.into_bytes()).await;
    let cfg2 = L2ClientConfig::new(url2, "gpt-fast")
        .expect("cfg2")
        .with_api_key(api_key)
        .expect("key2");
    let client2 = L2LiveClient::connect(cfg2).await.expect("connect2");
    let err2 = client2
        .stream_ril_with_callback("click", "snapshot", &[], &[], &signal, |_| {})
        .await
        .expect_err("HTTP 500 must fail");
    match err2 {
        L2LiveError::HttpStatus(500, snippet) => {
            assert_eq!(
                snippet, "err=[REDACTED]",
                "straddling key must be redacted and trailing lookahead clamped: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[tokio::test]
async fn error_snippet_redacts_trailing_proper_prefix_of_long_api_key_at_scan_limit() {
    // 600-byte key exceeds MAX_API_KEY_STRADDLE_PAD_BYTES (512), so starting at byte 2038
    // causes scan_limit (2560) to truncate the key mid-value.
    let long_key = format!("tok-longprefix-{}", "x".repeat(585));
    let body = format!(
        "{}err={}TAIL_BEYOND_SCAN_LIMIT",
        "\u{200B}".repeat(678),
        long_key
    );
    let resp = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = spawn_single_http_server(resp.into_bytes()).await;
    let cfg = L2ClientConfig::new(url, "gpt-fast")
        .expect("cfg")
        .with_api_key(&long_key)
        .expect("key");
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let err = client
        .stream_ril_with_callback("click", "snapshot", &[], &[], &signal, |_| {})
        .await
        .expect_err("HTTP 500 must fail");
    match err {
        L2LiveError::HttpStatus(500, snippet) => {
            assert_eq!(
                snippet, "err=[REDACTED]",
                "truncated long key prefix must be redacted cleanly: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[tokio::test]
async fn error_snippet_redacts_invisible_char_obfuscated_api_key_and_handles_invalid_utf8() {
    let api_key = "custom-lookahead-token-abc123456";
    // Adversarial body splits a non-pattern-matched api_key with ZWSP, Unicode tag, and VS16.
    // After invisible-char stripping, the key must NOT reassemble intact.
    let body = "err=custom-\u{200B}lookahead-\u{E0001}token-\u{FE0F}abc123456";
    let resp = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = spawn_single_http_server(resp.into_bytes()).await;
    let cfg = L2ClientConfig::new(url, "gpt-fast")
        .expect("cfg")
        .with_api_key(api_key)
        .expect("key");
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let err = client
        .stream_ril_with_callback("click", "snapshot", &[], &[], &signal, |_| {})
        .await
        .expect_err("HTTP 500 must fail");
    match err {
        L2LiveError::HttpStatus(500, snippet) => {
            assert!(
                !snippet.contains("custom-lookahead"),
                "invisible-char obfuscated api_key reassembled and leaked: {snippet:?}"
            );
            assert!(
                snippet.contains("[REDACTED"),
                "expected redaction marker for obfuscated api_key: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }

    // Invalid UTF-8 bytes before offset 2048 must never panic or leak lookahead bytes.
    let mut raw_body = vec![0xFFu8; 700];
    raw_body.extend_from_slice(b"BEFORE");
    raw_body.extend_from_slice(api_key.as_bytes());
    let mut raw_resp = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw_body.len()
    )
    .into_bytes();
    raw_resp.extend_from_slice(&raw_body);
    let url2 = spawn_single_http_server(raw_resp).await;
    let cfg2 = L2ClientConfig::new(url2, "gpt-fast")
        .expect("cfg2")
        .with_api_key(api_key)
        .expect("key2");
    let client2 = L2LiveClient::connect(cfg2).await.expect("connect2");
    let err2 = client2
        .stream_ril_with_callback("click", "snapshot", &[], &[], &signal, |_| {})
        .await
        .expect_err("HTTP 500 must fail");
    match err2 {
        L2LiveError::HttpStatus(500, snippet) => {
            assert!(
                !snippet.contains("custom-lookahead"),
                "api_key leaked after invalid UTF-8 prefix: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[test]
fn privacy_strips_variation_selectors_unicode_tags_and_c0_controls() {
    assert_eq!(
        classify_sensitive_field("pass\u{E0001}word"),
        Some(SensitiveKind::PasswordField)
    );
    assert_eq!(
        classify_sensitive_field("pass\u{FE0F}word"),
        Some(SensitiveKind::PasswordField)
    );
    assert_eq!(
        classify_sensitive_field("pass\x00word"),
        Some(SensitiveKind::PasswordField)
    );

    let snapshot =
        "input label=\"pass\u{E0001}word\" value=\"hunter2\"\ntoken: sk-\u{FE0F}live9999999999";
    let (redacted, regions) = redact_sensitive_snapshot(snapshot, &[]);
    assert!(
        !redacted.contains("hunter2"),
        "password value leaked through Unicode tag obfuscation: {redacted:?}"
    );
    assert!(
        !redacted.contains("live9999999999"),
        "token leaked through variation-selector obfuscation: {redacted:?}"
    );
    assert!(
        !redacted.contains('\u{E0001}') && !redacted.contains('\u{FE0F}'),
        "invisible tag/variation chars leaked into redacted snapshot: {redacted:?}"
    );
    assert!(
        regions.len() >= 2,
        "expected both password and token regions masked, got {regions:?}"
    );
}

#[test]
fn captcha_detection_strips_bidi_overrides_variation_selectors_and_unicode_tags() {
    let bidi = detect_captcha(None, "Verify you are \u{202E}human")
        .expect("BiDi-obfuscated human verification must be detected");
    assert_eq!(bidi.kind, CaptchaKind::CloudflareTurnstile);

    let tagged = detect_captcha(None, "Cloud\u{E0001}flare \u{FE0F}Turnstile")
        .expect("Unicode-tag/VS-obfuscated Turnstile must be detected");
    assert_eq!(tagged.kind, CaptchaKind::CloudflareTurnstile);

    let url_bidi = detect_captcha(
        Some("https://challenges.\u{202E}cloudflare.com/turnstile"),
        "",
    )
    .expect("BiDi-obfuscated CAPTCHA URL must be detected");
    assert_eq!(url_bidi.kind, CaptchaKind::CloudflareTurnstile);
}

#[test]
fn hud_sanitizer_strips_unicode_tags_variation_selectors_and_format_chars() {
    assert_eq!(
        sanitize_hud_text("Click\u{E0001} Submit\u{FE0F}\u{2060}\u{00AD}"),
        "Click Submit"
    );
    assert_eq!(sanitize_hud_text("A\u{E0100}B\u{034F}C\u{180E}D"), "ABCD");
}
