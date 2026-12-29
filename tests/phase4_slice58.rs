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
async fn error_snippet_redacts_obfuscated_api_key_straddling_2048_byte_boundary() {
    let api_key = "custom-lookahead-token-abc123456";
    // Start `err=` at byte 2034 (678 * 3-byte ZWSP = 2034), so the invisible-char-obfuscated
    // api_key starts at byte 2038 (< 2048) and straddles past byte 2048 into the lookahead window.
    let obfuscated_key = "custom-\u{200B}lookahead-\u{E0001}token-\u{FE0F}abc123456";
    let body = format!(
        "{}err={}AFTER_OBFUSCATED_STRADDLE_TAIL",
        "\u{200B}".repeat(678),
        obfuscated_key
    );
    assert_eq!("\u{200B}".repeat(678).len() + "err=".len(), 2038);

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
            assert_eq!(
                snippet, "err=[REDACTED]",
                "obfuscated straddling api_key must redact cleanly without leaking prefix or tail: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[tokio::test]
async fn error_snippet_redacts_obfuscated_long_api_key_truncated_at_scan_limit() {
    // 600-byte key obfuscated with invisible chars starting at byte 2038 gets truncated at
    // scan_limit (2560); the pre-2048 visible prefix must still be redacted cleanly.
    let long_key = format!("tok-obfprefix-{}", "z".repeat(586));
    let obfuscated_long_key = format!("tok-\u{200B}obf\u{E0001}prefix-{}", "z".repeat(586));
    let body = format!(
        "{}err={}TAIL_PAST_LIMIT",
        "\u{200B}".repeat(678),
        obfuscated_long_key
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
                "truncated obfuscated long api_key must redact cleanly: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[tokio::test]
async fn error_snippet_redacts_obfuscated_long_api_key_when_multibyte_char_splits_at_scan_limit() {
    // Place a 3-byte ZWSP (`E2 80 8B`) so byte 2560 (`scan_limit`) splits it mid-sequence
    // inside a truncated obfuscated api_key starting before byte 2048. Without trimming the
    // incomplete trailing UTF-8 sequence, `from_utf8_lossy` would append `\u{FFFD}` and break
    // `key.starts_with(suffix)`, leaking the pre-2048 prefix of `long_key`.
    let long_key = format!("tok-splitutf8-{}", "q".repeat(586));
    let prefix_before_key = format!("{}err=", "\u{200B}".repeat(678));
    assert_eq!(prefix_before_key.len(), 2038);
    // 2559 - 2038 = 521 bytes of key prefix, then `\u{200B}` starts at byte 2559 so byte 2560
    // cuts right after the first byte `0xE2` of `\u{200B}`.
    let key_part1 = &long_key[..521];
    let key_part2 = &long_key[521..];
    let body = format!("{prefix_before_key}{key_part1}\u{200B}{key_part2}TAIL");
    assert_eq!(prefix_before_key.len() + key_part1.len(), 2559);
    assert_eq!(body.as_bytes()[2559], 0xE2);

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
                "split multi-byte UTF-8 char at scan_limit must not bypass prefix redaction: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[tokio::test]
async fn error_snippet_redacts_api_key_after_short_invalid_utf8_prefix() {
    let api_key = "custom-lookahead-token-abc123456";
    // Short invalid UTF-8 prefix (10 bytes -> 30 bytes after lossy decode) leaves `err=<key>`
    // well inside the 2048-byte window, exercising in-window redaction after invalid UTF-8.
    let mut raw_body = vec![0xFFu8; 10];
    raw_body.extend_from_slice(b"err=");
    raw_body.extend_from_slice(api_key.as_bytes());
    let mut raw_resp = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw_body.len()
    )
    .into_bytes();
    raw_resp.extend_from_slice(&raw_body);

    let url = spawn_single_http_server(raw_resp).await;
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
                snippet.ends_with("err=[REDACTED]"),
                "expected in-window api_key after invalid UTF-8 prefix to redact to err=[REDACTED], got: {snippet:?}"
            );
            assert!(
                !snippet.contains("custom-lookahead"),
                "api_key leaked after short invalid UTF-8 prefix: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}

#[test]
fn privacy_captcha_and_hud_strip_hangul_braille_fillers_and_khmer_inherent_vowels() {
    let fillers = [
        '\u{115F}', '\u{1160}', '\u{17B4}', '\u{17B5}', '\u{2800}', '\u{3164}', '\u{FFA0}',
    ];

    for ch in fillers {
        let field = format!("pass{ch}word");
        assert_eq!(
            classify_sensitive_field(&field),
            Some(SensitiveKind::PasswordField),
            "privacy classifier missed filler U+{:04X}",
            ch as u32
        );

        let hud = sanitize_hud_text(&format!("OK{ch}GO"));
        assert_eq!(
            hud, "OKGO",
            "HUD sanitizer leaked filler U+{:04X}: {hud:?}",
            ch as u32
        );
    }

    let snapshot =
        "input label=\"pass\u{3164}word\" value=\"hunter2\"\ntoken: sk-\u{2800}live8888888888";
    let (redacted, regions) = redact_sensitive_snapshot(snapshot, &[]);
    assert!(
        !redacted.contains("hunter2") && !redacted.contains("live8888888888"),
        "secret leaked through Hangul/Braille filler obfuscation: {redacted:?}"
    );
    assert!(
        !redacted.contains('\u{3164}') && !redacted.contains('\u{2800}'),
        "Hangul/Braille filler leaked into redacted snapshot: {redacted:?}"
    );
    assert!(
        regions.len() >= 2,
        "expected both password and token regions masked, got {regions:?}"
    );

    let captcha = detect_captcha(None, "Cloud\u{3164}flare \u{17B4}Turnstile")
        .expect("Hangul/Khmer-obfuscated Turnstile must be detected");
    assert_eq!(captcha.kind, CaptchaKind::CloudflareTurnstile);
}

#[test]
fn bench_task_filter_rejects_hangul_braille_fillers_and_khmer_inherent_vowels() {
    let fillers = [
        '\u{115F}', '\u{1160}', '\u{17B4}', '\u{17B5}', '\u{2800}', '\u{3164}', '\u{FFA0}',
    ];
    for ch in fillers {
        let filter = computer_use_jarvis::bench_live::BenchTaskFilter {
            category: None,
            task_id_prefix: Some(format!("task{ch}1")),
        };
        assert!(
            filter.validate().is_err(),
            "BenchTaskFilter accepted invisible filler U+{:04X}",
            ch as u32
        );
    }
}
