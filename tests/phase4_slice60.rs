use jarvis_context_router_mcp::DeltaContext;
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient, L2LiveError};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient};
use jarvis_hotkey_abort::AbortSignal;
use std::time::{Duration, Instant};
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

async fn spawn_chunked_http_server(chunks: Vec<(Duration, Vec<u8>)>, finish: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf).await;
            let header = b"HTTP/1.1 500 Internal Server Error\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            if stream.write_all(header).await.is_err() {
                return;
            }
            let _ = stream.flush().await;
            for (delay, payload) in chunks {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                let frame = format!("{:x}\r\n", payload.len());
                if stream.write_all(frame.as_bytes()).await.is_err() {
                    return;
                }
                if stream.write_all(&payload).await.is_err() {
                    return;
                }
                if stream.write_all(b"\r\n").await.is_err() {
                    return;
                }
                let _ = stream.flush().await;
            }
            if finish {
                let _ = stream.write_all(b"0\r\n\r\n").await;
                let _ = stream.flush().await;
            } else {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn l3_live_client_strips_leading_utf8_bom_before_parsing_completion_json() {
    let inner_plan = r#"{"summary":"Click submit","steps":[{"tool":"browser_act","arguments":{"action":"click","index":1}}]}"#;
    let envelope = serde_json::json!({
        "choices": [
            {
                "message": {
                    "content": inner_plan
                }
            }
        ]
    })
    .to_string();
    let mut body = vec![0xEFu8, 0xBB, 0xBF];
    body.extend_from_slice(envelope.as_bytes());

    let mut raw_resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    raw_resp.extend_from_slice(&body);

    let url = spawn_single_http_server(raw_resp).await;
    let cfg = L3ClientConfig::new(url, "gpt-planner").expect("cfg");
    let client = L3LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();
    let delta = DeltaContext::default();

    let plan = client
        .plan_batch("click submit", "[1] button Submit", &delta, &[], &signal)
        .await
        .expect("BOM-prefixed L3 JSON completion must parse cleanly");
    assert_eq!(plan.summary.as_deref(), Some("Click submit"));
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].tool, "browser_act");
}

#[tokio::test]
async fn chunked_error_body_deadline_expiration_preserves_partial_snippet() {
    let url = spawn_chunked_http_server(
        vec![(
            Duration::ZERO,
            b"{\"error\":\"timeout-partial-detail\"}".to_vec(),
        )],
        false,
    )
    .await;

    let mut cfg = L2ClientConfig::new(url, "gpt-fast").expect("cfg");
    cfg.read_timeout = Duration::from_millis(120);
    let client = L2LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();

    let started = Instant::now();
    let err = client
        .stream_ril_with_callback("click", "snapshot", &[], &[], &signal, |_| {})
        .await
        .expect_err("HTTP 500 must fail");
    let elapsed = started.elapsed();
    match err {
        L2LiveError::HttpStatus(500, snippet) => {
            assert_eq!(
                snippet, "{\"error\":\"timeout-partial-detail\"}",
                "deadline expiration mid-chunked-error must preserve chunk 1 snippet: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
    assert!(
        elapsed < Duration::from_millis(800),
        "chunked error deadline should fire promptly near 120ms, took {elapsed:?}"
    );
}

#[tokio::test]
async fn chunked_error_body_caps_at_max_bytes_and_redacts_straddling_key() {
    let api_key = "custom-multichunk-key-778899";
    // Build a >3000-byte body where `err=` starts at byte 2034 (678 * 3-byte ZWSP),
    // `api_key` starts at byte 2038 (< 2048) and straddles byte 2048, followed by >900 bytes of tail.
    let body = format!(
        "{}err={}AFTER_TAIL_{}",
        "\u{200B}".repeat(678),
        api_key,
        "X".repeat(1000)
    );
    assert!(body.len() > 3000);
    let chunks: Vec<(Duration, Vec<u8>)> = body
        .as_bytes()
        .chunks(200)
        .map(|slice| (Duration::ZERO, slice.to_vec()))
        .collect();
    assert!(chunks.len() > 12);

    let url = spawn_chunked_http_server(chunks, true).await;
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
                "multi-chunk >2560-byte error body must cap cleanly and redact straddling api_key without leaking tail: {snippet:?}"
            );
        }
        other => panic!("expected HttpStatus(500, _), got {other:?}"),
    }
}
