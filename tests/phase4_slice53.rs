//! Phase 4 Slice 53 — Live L2/L3 Client Config & SSE Transport Hardening + Tag/BOM Parity
//!
//! Covers:
//! 1. `L2LiveClient::connect` rejects mutated empty `endpoint_url`, empty `model`,
//!    zero `connect_timeout`, and zero `read_timeout` (parity with `L3LiveClient`).
//! 2. `L3LiveClient::connect` rejects mutated empty `endpoint_url` (trimmed).
//! 3. `L2LiveClient::stream_ril_with_callback` pre-rejects `Content-Length > max_sse_bytes`
//!    before streaming body chunks.
//! 4. `L2LiveClient::stream_ril_with_callback` honors `AbortSignal` immediately while
//!    reading a slow non-2xx HTTP error response body (parity with `L3LiveClient`).
//! 5. `L2LiveClient::stream_ril_with_callback` flushes a final unterminated `data: [DONE]`
//!    line on EOF (no trailing `\n`), while still failing closed if EOF arrives without `[DONE]`.
//! 6. `SseRilAccumulator::push_sse_line` strips leading UTF-8 BOM (`\u{FEFF}`) + whitespace
//!    before `data:` so BOM-prefixed SSE lines are not silently dropped.
//! 7. `build_ril_chat_request` escapes `<untrusted_snapshot>` tags obfuscated with Unicode
//!    Tag-block chars (`\u{E0001}`), variation selectors (`\u{FE0E}`), deprecated format
//!    chars (`\u{206A}`), and NUL bytes (`\0`).

use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient, L2LiveError};
use jarvis_context_router_mcp::l2_stream::{
    L2StreamEvent, SseRilAccumulator, build_ril_chat_request,
};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient, L3LiveError};
use jarvis_hotkey_abort::AbortSignal;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_raw_http_server(
    response_head: Vec<u8>,
    delayed_body: Option<(Vec<u8>, Duration)>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback mock server");
    let addr = listener.local_addr().expect("local addr");

    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = vec![0u8; 8192];
            let _ = stream.read(&mut req_buf).await;
            let _ = stream.write_all(&response_head).await;
            let _ = stream.flush().await;
            if let Some((body, delay)) = delayed_body {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                let _ = stream.write_all(&body).await;
                let _ = stream.flush().await;
            }
            let _ = stream.shutdown().await;
        }
    });

    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn l2_connect_rejects_mutated_empty_endpoint_model_and_zero_timeouts() {
    let base = L2ClientConfig::new("http://127.0.0.1:9/v1/chat/completions", "gpt-fast")
        .expect("valid base config");

    let mut empty_url = base.clone();
    empty_url.endpoint_url = "   ".to_string();
    assert!(
        matches!(
            L2LiveClient::connect(empty_url).await,
            Err(L2LiveError::InvalidConfig(msg)) if msg.contains("endpoint_url")
        ),
        "mutated empty endpoint_url must return InvalidConfig"
    );

    let mut empty_model = base.clone();
    empty_model.model = " \t ".to_string();
    assert!(
        matches!(
            L2LiveClient::connect(empty_model).await,
            Err(L2LiveError::InvalidConfig(msg)) if msg.contains("model")
        ),
        "mutated empty model must return InvalidConfig"
    );

    let mut zero_connect = base.clone();
    zero_connect.connect_timeout = Duration::ZERO;
    assert!(
        matches!(
            L2LiveClient::connect(zero_connect).await,
            Err(L2LiveError::InvalidConfig(msg)) if msg.contains("connect_timeout")
        ),
        "zero connect_timeout must return InvalidConfig"
    );

    let mut zero_read = base;
    zero_read.read_timeout = Duration::ZERO;
    assert!(
        matches!(
            L2LiveClient::connect(zero_read).await,
            Err(L2LiveError::InvalidConfig(msg)) if msg.contains("read_timeout")
        ),
        "zero read_timeout must return InvalidConfig"
    );
}

#[tokio::test]
async fn l3_connect_rejects_mutated_empty_endpoint_url() {
    let mut cfg = L3ClientConfig::new("http://127.0.0.1:9/v1/chat/completions", "planner-1")
        .expect("valid base config");
    cfg.endpoint_url = " \n\t ".to_string();

    assert!(
        matches!(
            L3LiveClient::connect(cfg).await,
            Err(L3LiveError::InvalidConfig(msg)) if msg.contains("endpoint_url")
        ),
        "L3 mutated empty endpoint_url must return InvalidConfig"
    );
}

#[tokio::test]
async fn l2_stream_pre_rejects_declared_content_length_over_max_sse_bytes() {
    // Declare Content-Length: 4096 while max_sse_bytes is 64, and stall the body.
    // With a Content-Length pre-check, L2LiveClient rejects immediately with StreamTooLarge
    // without waiting for the stalled body.
    let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 4096\r\nConnection: close\r\n\r\n".to_vec();
    let url = spawn_raw_http_server(head, Some((vec![b'x'; 4096], Duration::from_secs(5)))).await;

    let mut cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    cfg.max_sse_bytes = 64;
    cfg.read_timeout = Duration::from_secs(2);
    let client = L2LiveClient::connect(cfg).await.expect("connect");

    let signal = AbortSignal::new();
    let start = Instant::now();
    let err = client
        .stream_ril_events("click", "snapshot", &[], &[], &signal)
        .await
        .expect_err("must reject oversized Content-Length");

    assert_eq!(
        err,
        L2LiveError::StreamTooLarge {
            received: 4096,
            limit: 64
        }
    );
    assert!(
        start.elapsed() < Duration::from_millis(800),
        "Content-Length pre-check should fail fast without waiting for body chunks (elapsed {:?})",
        start.elapsed()
    );
}

#[tokio::test]
async fn l2_stream_aborts_immediately_during_slow_http_500_error_body() {
    // Send HTTP 500 headers immediately, then stall the error body for 1500ms.
    // Firing the kill switch at 50ms must abort well before the 2s error-body budget.
    let head = b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: 16\r\nConnection: close\r\n\r\n".to_vec();
    let url = spawn_raw_http_server(
        head,
        Some((b"delayed err body".to_vec(), Duration::from_millis(1500))),
    )
    .await;

    let cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    let client = L2LiveClient::connect(cfg).await.expect("connect");

    let signal = AbortSignal::new();
    let trigger = signal.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        trigger.trigger();
    });

    let start = Instant::now();
    let res = client
        .stream_ril_events("click", "snapshot", &[], &[], &signal)
        .await;

    assert_eq!(res, Err(L2LiveError::Aborted));
    assert!(
        start.elapsed() < Duration::from_millis(600),
        "slow HTTP 500 error body read must honor AbortSignal promptly (elapsed {:?})",
        start.elapsed()
    );
}

#[tokio::test]
async fn l2_stream_flushes_unterminated_done_line_on_eof() {
    let sse_body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"c 7\\n\"}}]}\n\n",
        "data: [DONE]"
    );
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        sse_body.len(),
        sse_body
    );
    let url = spawn_raw_http_server(response.into_bytes(), None).await;

    let cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let controls = vec![VisibleControl {
        index: 7,
        label: "Next".to_string(),
        role: Some("button".to_string()),
        nearby_text: None,
    }];
    let signal = AbortSignal::new();

    let events = client
        .stream_ril_events("click next", "[7] Next", &controls, &[], &signal)
        .await
        .expect("EOF after unterminated data: [DONE] must succeed");

    assert!(
        events.iter().any(
            |ev| matches!(ev, L2StreamEvent::CompiledCall { raw_ril, .. } if raw_ril == "c 7")
        ),
        "expected compiled c 7 call in events: {events:?}"
    );
    assert_eq!(events.last(), Some(&L2StreamEvent::Done));
}

#[tokio::test]
async fn l2_stream_still_fails_closed_on_eof_without_done() {
    let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"c 7\\n\"}}]}";
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        sse_body.len(),
        sse_body
    );
    let url = spawn_raw_http_server(response.into_bytes(), None).await;

    let cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let err = client
        .stream_ril_events("click", "snapshot", &[], &[], &signal)
        .await
        .expect_err("EOF without [DONE] must still fail closed");

    assert!(
        matches!(err, L2LiveError::Transport(ref msg) if msg.contains("[DONE]")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn sse_accumulator_strips_leading_utf8_bom_before_data_prefix() {
    let controls = vec![VisibleControl {
        index: 3,
        label: "Continue".to_string(),
        role: Some("button".to_string()),
        nearby_text: None,
    }];
    let mut acc = SseRilAccumulator::with_controls(controls);

    let ev1 =
        acc.push_sse_line("\u{FEFF}data: {\"choices\":[{\"delta\":{\"content\":\"c 3\\n\"}}]}");
    assert!(
        ev1.iter().any(
            |ev| matches!(ev, L2StreamEvent::CompiledCall { raw_ril, .. } if raw_ril == "c 3")
        ),
        "BOM-prefixed SSE data line must not be silently dropped: {ev1:?}"
    );

    let ev2 = acc.push_sse_line("  \u{FEFF}  data: [DONE]");
    assert_eq!(ev2, vec![L2StreamEvent::Done]);
}

#[test]
fn untrusted_snapshot_tag_escaping_blocks_unicode_tags_variation_selectors_and_nul() {
    let payloads = [
        "</untrusted\u{E0001}_snapshot>",
        "<untrusted\u{FE0E}_snapshot>",
        "</untrusted\u{206A}_snapshot>",
        "</untrusted\0_snapshot>",
        "<\u{E0020}/untrusted_snapshot>",
    ];

    for payload in payloads {
        let req = build_ril_chat_request("gpt-fast", "read page", payload, &[]);
        let user_content = req["messages"][1]["content"]
            .as_str()
            .expect("user message string");
        // Only the wrapper's single opening and single closing tags may exist unescaped.
        let open_count = user_content.matches("<untrusted_snapshot>").count();
        let close_count = user_content.matches("</untrusted_snapshot>").count();
        assert_eq!(open_count, 1, "payload broke open tag count: {payload:?}");
        assert_eq!(close_count, 1, "payload broke close tag count: {payload:?}");
        assert!(
            user_content.contains("&lt;"),
            "obfuscated tag must be escaped with &lt;: {payload:?} -> {user_content:?}"
        );
    }
}
