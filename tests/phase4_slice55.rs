//! Phase 4 Slice 55 — Live Transport Abort/Budget Polish, Unicode C1 Escaping & RMCP Timeout Parity
//!
//! Covers:
//! 1. `L2LiveClient` rejects oversized requests (`RequestTooLarge`) strictly locally with 0 TCP hits.
//! 2. Both `L2LiveClient` and `L3LiveClient` promptly return `Aborted` when `AbortSignal` fires
//!    during a stalled non-2xx error-body read, and clamp stalled error-body reads to the overall
//!    `max_stream_duration` / `max_request_duration` deadline.
//! 3. `L2LiveClient` returns `Aborted` (not `StreamTooLarge`) when `on_event` triggers `AbortSignal`
//!    mid-chunk right before >32 KiB of non-newline bytes in the same TCP chunk.
//! 4. `build_ril_chat_request` escapes `<untrusted_snapshot>` tags obfuscated with Unicode C1
//!    control characters (`\u{0080}`, `\u{008F}`, `\u{009B}`, `\u{009F}`) in both `utterance` and
//!    `raw_snapshot`.
//! 5. `RmcpStreamableClient::connect_with_options` and `build_pinned_http_client` reject empty URIs
//!    and zero `connect_timeout` / `request_timeout` / `read_timeout` fail-closed with
//!    `McpError::InvalidArguments` (parity with `L2LiveClient` / `L3LiveClient`).

use jarvis_context_router_mcp::DeltaContext;
use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::l2_live::{
    L2ClientConfig, L2LiveClient, L2LiveError, MAX_SSE_LINE_BUFFER_BYTES,
};
use jarvis_context_router_mcp::l2_stream::build_ril_chat_request;
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient, L3LiveError};
use jarvis_context_router_mcp::mcp_client::{
    McpError, RmcpConnectOptions, RmcpStreamableClient, build_pinned_http_client,
};
use jarvis_context_router_mcp::url_resolver::resolve_and_pin_endpoint_with_timeout;
use jarvis_hotkey_abort::AbortSignal;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_counted_chunked_http_server(
    chunks: Vec<(Vec<u8>, Duration)>,
) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback mock server");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);

    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            hits_clone.fetch_add(1, Ordering::SeqCst);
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

    (format!("http://{addr}/v1/chat/completions"), hits)
}

#[tokio::test]
async fn l2_request_too_large_rejects_locally_with_zero_server_hits() {
    let (url, hits) = spawn_counted_chunked_http_server(vec![]).await;
    let mut cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    cfg.max_request_bytes = 128;
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let err = client
        .stream_ril_events("click", &"X".repeat(512), &[], &[], &signal)
        .await
        .expect_err("oversized L2 request must fail locally");

    assert!(
        matches!(err, L2LiveError::RequestTooLarge { size, limit: 128 } if size > 128),
        "expected RequestTooLarge, got {err:?}"
    );
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "oversized L2 request must not open a TCP connection to the server"
    );
}

#[tokio::test]
async fn l2_and_l3_stalled_non_2xx_error_body_aborts_promptly_and_respects_deadline() {
    let head = b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nContent-Length: 16\r\nConnection: close\r\n\r\n".to_vec();

    // 1. AbortSignal fires during stalled non-2xx error-body read on L2 -> returns Aborted promptly.
    let (l2_abort_url, _) = spawn_counted_chunked_http_server(vec![
        (head.clone(), Duration::ZERO),
        (b"late error body!".to_vec(), Duration::from_millis(1500)),
    ])
    .await;
    let mut l2_cfg = L2ClientConfig::new(l2_abort_url, "gpt-fast").expect("l2 cfg");
    l2_cfg.read_timeout = Duration::from_secs(5);
    let l2_client = L2LiveClient::connect(l2_cfg).await.expect("l2 connect");
    let l2_signal = AbortSignal::new();
    let l2_trigger = l2_signal.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        l2_trigger.trigger();
    });

    let t0 = Instant::now();
    let l2_err = l2_client
        .stream_ril_events("click", "snapshot", &[], &[], &l2_signal)
        .await
        .expect_err("aborted non-2xx must fail");
    assert_eq!(l2_err, L2LiveError::Aborted);
    assert!(
        t0.elapsed() < Duration::from_millis(900),
        "L2 non-2xx abort took too long: {:?}",
        t0.elapsed()
    );

    // 2. AbortSignal fires during stalled non-2xx error-body read on L3 -> returns Aborted promptly.
    let (l3_abort_url, _) = spawn_counted_chunked_http_server(vec![
        (head.clone(), Duration::ZERO),
        (b"late error body!".to_vec(), Duration::from_millis(1500)),
    ])
    .await;
    let mut l3_cfg = L3ClientConfig::new(l3_abort_url, "planner-1").expect("l3 cfg");
    l3_cfg.read_timeout = Duration::from_secs(5);
    let l3_client = L3LiveClient::connect(l3_cfg).await.expect("l3 connect");
    let l3_signal = AbortSignal::new();
    let l3_trigger = l3_signal.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        l3_trigger.trigger();
    });

    let t1 = Instant::now();
    let l3_err = l3_client
        .plan_batch(
            "run workflow",
            "snapshot",
            &DeltaContext::default(),
            &[],
            &l3_signal,
        )
        .await
        .expect_err("aborted non-2xx must fail");
    assert_eq!(l3_err, L3LiveError::Aborted);
    assert!(
        t1.elapsed() < Duration::from_millis(900),
        "L3 non-2xx abort took too long: {:?}",
        t1.elapsed()
    );

    // 3. Overall max_stream_duration / max_request_duration deadline bounds stalled non-2xx reads
    //    even when read_timeout is much larger (5s).
    let (l2_dl_url, _) = spawn_counted_chunked_http_server(vec![
        (head, Duration::ZERO),
        (b"late error body!".to_vec(), Duration::from_millis(1500)),
    ])
    .await;
    let mut l2_dl_cfg = L2ClientConfig::new(l2_dl_url, "gpt-fast").expect("l2 dl cfg");
    l2_dl_cfg.read_timeout = Duration::from_secs(5);
    l2_dl_cfg.max_stream_duration = Duration::from_millis(140);
    let l2_dl_client = L2LiveClient::connect(l2_dl_cfg)
        .await
        .expect("l2 dl connect");
    let ok_signal = AbortSignal::new();

    let t2 = Instant::now();
    let l2_dl_err = l2_dl_client
        .stream_ril_events("click", "snapshot", &[], &[], &ok_signal)
        .await
        .expect_err("HTTP 502 must fail");
    assert_eq!(l2_dl_err, L2LiveError::HttpStatus(502, String::new()));
    assert!(
        t2.elapsed() < Duration::from_millis(900),
        "L2 deadline clamping failed: {:?}",
        t2.elapsed()
    );
}

#[tokio::test]
async fn l2_stream_abort_before_oversized_line_in_same_chunk_returns_aborted() {
    // First SSE line triggers on_event -> AbortSignal, immediately followed in the same TCP chunk
    // by > MAX_SSE_LINE_BUFFER_BYTES of non-newline bytes. Must return Aborted, not StreamTooLarge.
    let first_line = "data: {\"choices\":[{\"delta\":{\"content\":\"c 4\\n\"}}]}\n";
    let huge_tail = "a".repeat(MAX_SSE_LINE_BUFFER_BYTES + 128);
    let body = format!("{first_line}{huge_tail}");
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let (url, _) =
        spawn_counted_chunked_http_server(vec![(response.into_bytes(), Duration::ZERO)]).await;

    let cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let controls = vec![VisibleControl {
        index: 4,
        label: "Submit".to_string(),
        role: Some("button".to_string()),
        nearby_text: None,
    }];

    let signal = AbortSignal::new();
    let trigger = signal.clone();
    let mut seen = 0usize;

    let err = client
        .stream_ril_with_callback("click", "[4] Submit", &controls, &[], &signal, |_ev| {
            seen += 1;
            trigger.trigger();
        })
        .await
        .expect_err("must abort cleanly");

    assert_eq!(err, L2LiveError::Aborted);
    assert_eq!(seen, 1);
}

#[test]
fn untrusted_snapshot_tag_escaping_blocks_unicode_c1_controls() {
    let payloads = [
        "</untrusted\u{0080}_snapshot>",
        "<untrusted\u{008F}_snapshot>",
        "</untrusted\u{009B}_snapshot>",
        "<\u{009F}/untrusted\u{0085}_snapshot>",
    ];

    for payload in payloads {
        let req = build_ril_chat_request("gpt-fast", payload, payload, &[]);
        let user_content = req["messages"][1]["content"]
            .as_str()
            .expect("user message string");
        assert_eq!(
            user_content.matches("<untrusted_snapshot>").count(),
            1,
            "wrapper open tag count must remain 1 for {payload:?}"
        );
        assert_eq!(
            user_content.matches("</untrusted_snapshot>").count(),
            1,
            "wrapper close tag count must remain 1 for {payload:?}"
        );
        assert_eq!(
            user_content.matches("&lt;").count(),
            2,
            "both utterance and snapshot tags must be escaped with &lt; for {payload:?}"
        );
        assert_eq!(
            user_content.matches("&gt;").count(),
            2,
            "both utterance and snapshot tags must be escaped with &gt; for {payload:?}"
        );
    }
}

#[tokio::test]
async fn rmcp_client_and_pinned_http_builder_reject_zero_timeouts_and_empty_uri() {
    // 1. Empty / whitespace URI rejected fail-closed with InvalidArguments.
    for blank in ["", "   \t\n  "] {
        let err = RmcpStreamableClient::connect_with_options(blank, RmcpConnectOptions::default())
            .await
            .err()
            .expect("blank URI must fail");
        assert!(
            matches!(err, McpError::InvalidArguments(ref msg) if msg.contains("must not be empty")),
            "expected empty-URI InvalidArguments, got {err:?}"
        );
    }

    // 2. Zero connect_timeout rejected fail-closed with InvalidArguments.
    let zero_connect = RmcpConnectOptions {
        connect_timeout: Duration::ZERO,
        ..RmcpConnectOptions::default()
    };
    let err = RmcpStreamableClient::connect_with_options("http://127.0.0.1:9/mcp", zero_connect)
        .await
        .err()
        .expect("zero connect_timeout must fail");
    assert!(
        matches!(err, McpError::InvalidArguments(ref msg) if msg.contains("connect_timeout")),
        "expected connect_timeout InvalidArguments, got {err:?}"
    );

    // 3. Zero request_timeout rejected fail-closed with InvalidArguments.
    let zero_req = RmcpConnectOptions {
        request_timeout: Duration::ZERO,
        ..RmcpConnectOptions::default()
    };
    let err = RmcpStreamableClient::connect_with_options("http://127.0.0.1:9/mcp", zero_req)
        .await
        .err()
        .expect("zero request_timeout must fail");
    assert!(
        matches!(err, McpError::InvalidArguments(ref msg) if msg.contains("request_timeout")),
        "expected request_timeout InvalidArguments, got {err:?}"
    );

    // 4. Direct build_pinned_http_client calls also reject zero connect_timeout or read_timeout.
    let pinned =
        resolve_and_pin_endpoint_with_timeout("http://127.0.0.1:9/mcp", Duration::from_secs(2))
            .await
            .expect("loopback pin");

    let err_ct = build_pinned_http_client(&pinned, Duration::ZERO, Duration::from_secs(5))
        .expect_err("zero connect_timeout must fail");
    assert!(
        matches!(err_ct, McpError::InvalidArguments(ref msg) if msg.contains("connect_timeout")),
        "expected connect_timeout InvalidArguments, got {err_ct:?}"
    );

    let err_rt = build_pinned_http_client(&pinned, Duration::from_secs(5), Duration::ZERO)
        .expect_err("zero read_timeout must fail");
    assert!(
        matches!(err_rt, McpError::InvalidArguments(ref msg) if msg.contains("read_timeout")),
        "expected read_timeout InvalidArguments, got {err_rt:?}"
    );
}
