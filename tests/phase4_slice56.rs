//! Phase 4 Slice 56 — Abort Short-Circuit, RMCP Whitespace Auth Parity, Error Snippet Hardening & L3 Deadline Symmetry
//!
//! Covers:
//! 1. `RmcpStreamableClient::connect_with_options` rejects explicit empty or whitespace-only
//!    `auth_token: Some("   ")` fail-closed with `McpError::InvalidArguments` (parity with
//!    `L2LiveClient` and `L3LiveClient`).
//! 2. Upstream non-2xx HTTP error snippets strip Unicode bidi overrides/isolates and invisible
//!    formatting characters (`\u{200B}`, `\u{202E}`, `\u{2066}`..=`\u{2069}`, `\u{FEFF}`) while
//!    preserving word separation for ASCII newline/tab controls.
//! 3. Upstream non-2xx HTTP error snippets still redact the caller's literal `api_key` even when
//!    the key straddles the 2048-byte scan boundary.
//! 4. `L3LiveClient` clamps stalled non-2xx error-body reads to overall `max_request_duration`
//!    even when `read_timeout` is much larger (symmetric with `L2LiveClient`).
//! 5. `L2LiveClient` short-circuits immediately with `L2LiveError::Aborted` when `on_event`
//!    triggers `AbortSignal` on the first of multiple events in one SSE line or on `[DONE]`.

use jarvis_context_router_mcp::DeltaContext;
use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient, L2LiveError};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient, L3LiveError};
use jarvis_context_router_mcp::mcp_client::{McpError, RmcpConnectOptions, RmcpStreamableClient};
use jarvis_hotkey_abort::AbortSignal;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_chunked_http_server(chunks: Vec<(Vec<u8>, Duration)>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback mock server");
    let addr = listener.local_addr().expect("local addr");

    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = vec![0u8; 8192];
            let _ = stream.read(&mut req_buf).await;
            for (chunk, delay) in chunks {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if stream.write_all(&chunk).await.is_err() {
                    break;
                }
                let _ = stream.flush().await;
            }
            let _ = stream.shutdown().await;
        }
    });

    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn rmcp_client_rejects_empty_and_whitespace_only_auth_token_fail_closed() {
    for bad_token in ["", " ", "   \t\n  "] {
        let opts = RmcpConnectOptions {
            auth_token: Some(bad_token.to_string()),
            ..RmcpConnectOptions::default()
        };
        let err = RmcpStreamableClient::connect_with_options("http://127.0.0.1:9/mcp", opts)
            .await
            .err()
            .expect("empty/whitespace auth_token must fail closed");
        assert!(
            matches!(err, McpError::InvalidArguments(ref msg) if msg.contains("must not be empty")),
            "expected InvalidArguments(must not be empty) for {bad_token:?}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn error_snippet_strips_unicode_bidi_and_invisible_formatting_chars() {
    let body =
        "err\u{200B}or:\tbad\u{202E}token\u{2066}hid\u{E0001}den\u{FE0F}\u{2069}\u{FEFF}\nnext";
    let resp = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = spawn_chunked_http_server(vec![(resp.into_bytes(), Duration::ZERO)]).await;

    let cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let err = client
        .stream_ril_events("click", "snapshot", &[], &[], &signal)
        .await
        .expect_err("HTTP 500 must fail");

    match err {
        L2LiveError::HttpStatus(500, snippet) => {
            for forbidden in [
                '\u{200B}',
                '\u{202E}',
                '\u{2066}',
                '\u{2069}',
                '\u{FEFF}',
                '\u{FE0F}',
                '\u{E0001}',
            ] {
                assert!(
                    !snippet.contains(forbidden),
                    "error snippet must strip {forbidden:?}, got {snippet:?}"
                );
            }
            assert_eq!(snippet, "error: badtokenhidden next");
        }
        other => panic!("expected HttpStatus(500, ..), got {other:?}"),
    }
}

#[tokio::test]
async fn error_snippet_redacts_api_key_straddling_2048_byte_scan_boundary() {
    // Place repeated secret tokens so earlier text compresses dramatically under redaction,
    // making the 2048-byte boundary visible within the 256-char output window, and straddle
    // the caller's api_key across byte 2048.
    let api_key = "sk-straddle-boundary-secret-9876543210";
    let repeated_mask = "Z".repeat(200);
    let mut body = String::new();
    // 10 * 200 = 2000 bytes of masked content + 36 bytes filler = 2036 bytes before api_key,
    // so api_key (38 bytes) starts at byte 2036 and ends at byte 2074 (straddling 2048).
    for _ in 0..10 {
        body.push_str(&repeated_mask);
    }
    body.push_str("123456789012345678901234567890123456");
    assert_eq!(body.len(), 2036);
    body.push_str(api_key);

    let resp = format!(
        "HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = spawn_chunked_http_server(vec![(resp.into_bytes(), Duration::ZERO)]).await;

    let cfg = L3ClientConfig::new(url, "planner-1")
        .expect("cfg")
        .with_api_key(api_key)
        .expect("api_key");
    let client = L3LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let err = client
        .plan_batch(
            "run workflow",
            "snapshot",
            &DeltaContext::default(),
            &[repeated_mask.as_str()],
            &signal,
        )
        .await
        .expect_err("HTTP 401 must fail");

    match err {
        L3LiveError::HttpStatus(401, snippet) => {
            assert!(
                !snippet.contains("sk-straddle"),
                "straddling api_key prefix must be redacted, got {snippet:?}"
            );
            assert!(
                !snippet.contains(api_key),
                "straddling api_key must be redacted, got {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(401, ..), got {other:?}"),
    }
}

#[tokio::test]
async fn l3_stalled_non_2xx_error_body_respects_max_request_duration_deadline() {
    let head = b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nContent-Length: 16\r\nConnection: close\r\n\r\n".to_vec();
    let url = spawn_chunked_http_server(vec![
        (head, Duration::ZERO),
        (b"late error body!".to_vec(), Duration::from_millis(1500)),
    ])
    .await;

    let mut cfg = L3ClientConfig::new(url, "planner-1").expect("l3 cfg");
    cfg.read_timeout = Duration::from_secs(5);
    cfg.max_request_duration = Duration::from_millis(140);
    let client = L3LiveClient::connect(cfg).await.expect("l3 connect");
    let signal = AbortSignal::new();

    let t0 = Instant::now();
    let err = client
        .plan_batch(
            "run workflow",
            "snapshot",
            &DeltaContext::default(),
            &[],
            &signal,
        )
        .await
        .expect_err("HTTP 502 must fail");

    assert_eq!(err, L3LiveError::HttpStatus(502, String::new()));
    assert!(
        t0.elapsed() < Duration::from_millis(900),
        "L3 deadline clamping failed: {:?}",
        t0.elapsed()
    );
}

#[tokio::test]
async fn l2_on_event_abort_short_circuits_immediately_on_multi_event_line_and_done() {
    let controls = vec![
        VisibleControl {
            index: 4,
            label: "First".to_string(),
            role: Some("button".to_string()),
            nearby_text: None,
        },
        VisibleControl {
            index: 5,
            label: "Second".to_string(),
            role: Some("button".to_string()),
            nearby_text: None,
        },
    ];

    // 1. Two actions in one SSE line: aborting inside on_event for the first stops the second.
    let body = "data: {\"choices\":[{\"delta\":{\"content\":\"c 4\\nc 5\\n\"}}]}\ndata: [DONE]\n";
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = spawn_chunked_http_server(vec![(resp.into_bytes(), Duration::ZERO)]).await;
    let client = L2LiveClient::connect(L2ClientConfig::new(url, "gpt-fast").expect("cfg"))
        .await
        .expect("connect");

    let signal = AbortSignal::new();
    let trigger = signal.clone();
    let mut seen = 0usize;
    let err = client
        .stream_ril_with_callback(
            "click",
            "[4] First [5] Second",
            &controls,
            &[],
            &signal,
            |_| {
                seen += 1;
                trigger.trigger();
            },
        )
        .await
        .expect_err("abort inside on_event must fail");
    assert_eq!(err, L2LiveError::Aborted);
    assert_eq!(seen, 1);

    // 2. Aborting inside on_event when [DONE] arrives still returns Aborted.
    let body_done = "data: [DONE]\n";
    let resp_done = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body_done.len(),
        body_done
    );
    let url_done = spawn_chunked_http_server(vec![(resp_done.into_bytes(), Duration::ZERO)]).await;
    let client_done =
        L2LiveClient::connect(L2ClientConfig::new(url_done, "gpt-fast").expect("cfg"))
            .await
            .expect("connect");

    let signal_done = AbortSignal::new();
    let trigger_done = signal_done.clone();
    let err_done = client_done
        .stream_ril_with_callback("click", "[4] First", &controls, &[], &signal_done, |_| {
            trigger_done.trigger();
        })
        .await
        .expect_err("abort on [DONE] must fail");
    assert_eq!(err_done, L2LiveError::Aborted);
}
