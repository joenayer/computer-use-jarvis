use computer_use_jarvis::orchestrator::{
    JarvisOrchestrator, OrchestratorConfig, OrchestratorOutcome, TurnInput,
};
use jarvis_context_router_mcp::grounding::parse_snapshot_controls;
use jarvis_context_router_mcp::mcp_client::{
    DispatchError, GuardedMcpClient, McpError, McpToolOutput, McpTransport, RmcpConnectOptions,
    RmcpStreamableClient,
};
use jarvis_context_router_mcp::streaming::TranscriptChunk;
use jarvis_context_router_mcp::url_resolver::{
    filter_and_pin_addrs, is_forbidden_ip_addr, validate_mcp_endpoint_url,
};
use jarvis_context_router_mcp::verifier::{FocusExpectation, UiFrameSnapshot};
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use jarvis_hud_overlay::dodge::{DodgeOutcome, HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::{HudSink, HudState, LatencyTelemetry};
use serde_json::{Value, json};
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Default)]
struct RecordingHudSink {
    states: Vec<HudState>,
}

impl HudSink for RecordingHudSink {
    fn render(&mut self, state: &HudState, _telemetry: Option<&LatencyTelemetry>) {
        self.states.push(state.clone());
    }
}

struct CountingTransport {
    calls: Arc<AtomicUsize>,
}

impl CountingTransport {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                calls: Arc::clone(&calls),
            },
            calls,
        )
    }
}

impl McpTransport for CountingTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async move { Ok(vec!["browser_act".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let tool = call.tool.clone();
        Box::pin(async move {
            Ok(McpToolOutput {
                text: format!("ok:{tool}"),
                is_error: false,
            })
        })
    }
}

fn sample_frame(seq: u64, dom_hash: &str) -> UiFrameSnapshot {
    UiFrameSnapshot {
        frame_seq: seq,
        active_window: "Chromium - Example".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://example.com/app".to_string()),
        dom_hash: dom_hash.to_string(),
        captured_at_ms: 10_000,
    }
}

#[test]
fn dns_pinning_blocks_ssrf_and_rebinding_addresses() {
    // Public HTTPS endpoint must reject any private, loopback, CGNAT, link-local, or ULA IP.
    let endpoint = validate_mcp_endpoint_url("https://mcp.example.com/mcp")
        .expect("public https endpoint should validate");
    assert_eq!(endpoint.host, "mcp.example.com");
    assert_eq!(endpoint.port, 443);
    assert!(!endpoint.is_loopback);

    // Empty DNS result fails closed.
    assert!(filter_and_pin_addrs(&endpoint, &[]).is_err());

    // Mixed public + private IP (DNS rebinding) fails closed.
    let public_ip = IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34));
    let private_v4 = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5));
    let cgnat_v4 = IpAddr::V4(Ipv4Addr::new(100, 64, 1, 2));
    let loopback_v4 = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let ula_v6 = IpAddr::V6(Ipv6Addr::new(0xfd12, 0x3456, 0, 0, 0, 0, 0, 1));
    let nat64_v6 = IpAddr::V6(Ipv6Addr::new(0x0064, 0xff9b, 0, 0, 0, 0, 0x7f00, 1));

    assert!(is_forbidden_ip_addr(private_v4, false));
    assert!(is_forbidden_ip_addr(cgnat_v4, false));
    assert!(is_forbidden_ip_addr(loopback_v4, false));
    assert!(is_forbidden_ip_addr(ula_v6, false));
    assert!(is_forbidden_ip_addr(nat64_v6, false));
    assert!(!is_forbidden_ip_addr(public_ip, false));

    for bad_ip in [private_v4, cgnat_v4, loopback_v4, ula_v6, nat64_v6] {
        let mixed = [SocketAddr::new(public_ip, 0), SocketAddr::new(bad_ip, 0)];
        assert!(
            filter_and_pin_addrs(&endpoint, &mixed).is_err(),
            "rebinding IP {bad_ip} must be rejected"
        );
    }

    // Pure public IP list succeeds and normalizes port to 443.
    let pinned = filter_and_pin_addrs(&endpoint, &[SocketAddr::new(public_ip, 0)])
        .expect("public IP should pin");
    assert_eq!(pinned, vec![SocketAddr::new(public_ip, 443)]);

    // Loopback endpoint rejects non-loopback /etc/hosts spoofing.
    let local = validate_mcp_endpoint_url("http://localhost:8765/mcp")
        .expect("loopback http endpoint should validate");
    assert!(local.is_loopback);
    assert_eq!(local.port, 8765);
    assert!(filter_and_pin_addrs(&local, &[SocketAddr::new(public_ip, 8765)]).is_err());
    let pinned_local = filter_and_pin_addrs(&local, &[SocketAddr::new(loopback_v4, 0)])
        .expect("loopback IP should pin");
    assert_eq!(pinned_local, vec![SocketAddr::new(loopback_v4, 8765)]);

    // Blocked loopback debug port still rejected.
    assert!(validate_mcp_endpoint_url("http://127.0.0.1:9222/mcp").is_err());
    assert!(validate_mcp_endpoint_url("http://mcp.example.com/mcp").is_err());
}

#[test]
fn config_debug_redacts_mcp_auth_token() {
    let cfg = McpEndpointConfig {
        mcp_url: Some("http://127.0.0.1:8765/mcp".to_string()),
        mcp_auth_token: Some("super-secret-bearer-value".to_string()),
        l2_endpoint: None,
        l3_model: "gpt-6.3-astra-low".to_string(),
    };
    let rendered = format!("{cfg:?}");
    assert!(
        !rendered.contains("super-secret-bearer-value"),
        "Debug output must redact auth token: {rendered}"
    );
    assert!(rendered.contains("REDACTED"));
}

/// Spawn a minimal local HTTP Streamable MCP server speaking JSON-RPC 2.0 over TCP
/// for live `rmcp = "=3.17.0"` client end-to-end verification.
async fn spawn_mock_streamable_mcp_server(expected_auth: Option<&'static str>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let addr = listener.local_addr().expect("local addr");

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");

                if let Some(token) = expected_auth {
                    let expected_hdr = format!("authorization: bearer {token}");
                    if !req.to_ascii_lowercase().contains(&expected_hdr) {
                        let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = socket.write_all(resp.as_bytes()).await;
                        return;
                    }
                }

                // GET SSE listener -> 405 Method Not Allowed (standard stateless MCP server).
                if first_line.starts_with("GET ") {
                    let resp = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }

                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let Ok(parsed): Result<Value, _> = serde_json::from_str(body) else {
                    let resp = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                };

                let method = parsed.get("method").and_then(Value::as_str).unwrap_or("");
                let id = parsed.get("id").cloned();

                // Notification (no id) -> 202 Accepted
                let Some(id_val) = id else {
                    let resp =
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                };

                let result_payload = match method {
                    "initialize" => json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "mock-computer-use-mini", "version": "0.1.0" }
                        }
                    }),
                    "tools/list" => json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "tools": [
                                {
                                    "name": "browser_act",
                                    "description": "Act on browser tab",
                                    "inputSchema": { "type": "object", "properties": {} }
                                }
                            ]
                        }
                    }),
                    "tools/call" => {
                        let tool_name = parsed
                            .pointer("/params/name")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id_val,
                            "result": {
                                "content": [{ "type": "text", "text": format!("executed:{tool_name}") }],
                                "isError": false
                            }
                        })
                    }
                    _ => json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "error": { "code": -32601, "message": "Method not found" }
                    }),
                };

                let payload_bytes = result_payload.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: test-session-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload_bytes.len(),
                    payload_bytes
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            });
        }
    });

    addr
}

#[tokio::test]
async fn live_rmcp_streamable_client_connects_lists_and_guards_calls() {
    let addr = spawn_mock_streamable_mcp_server(Some("local-test-token")).await;
    let uri = format!("http://{addr}/mcp");

    let opts = RmcpConnectOptions {
        auth_token: Some("local-test-token".to_string()),
        connect_timeout: Duration::from_secs(3),
        allow_stateless: true,
    };

    let client = RmcpStreamableClient::connect_with_options(uri, opts)
        .await
        .expect("live rmcp streamable client should connect to loopback mock server");

    let mut guarded = GuardedMcpClient::new(client);

    let tools = guarded
        .list_tools()
        .await
        .expect("list_tools should succeed");
    assert_eq!(tools, vec!["browser_act".to_string()]);

    let ok = guarded
        .dispatch(
            &McpToolCall::new(
                "browser_act",
                json!({ "action": "scroll", "direction": "down" }),
            ),
            None,
            None,
        )
        .await
        .expect("safe browser_act should dispatch over live rmcp");
    assert_eq!(ok.text, "executed:browser_act");
    assert!(!ok.is_error);

    // Destructive call must be blocked locally by GuardedMcpClient before touching rmcp.
    let blocked = guarded
        .dispatch(
            &McpToolCall::new("shell_exec", json!({ "command": "rm -rf /tmp/demo" })),
            None,
            None,
        )
        .await;
    assert!(matches!(blocked, Err(DispatchError::Blocked(_))));
}

#[tokio::test]
async fn orchestrator_require_confirmation_guard_rejects_empty_token_and_restores_hidden_hud() {
    let (transport, calls) = CountingTransport::new();
    let hud_sink = RecordingHudSink::default();
    let viewport = ScreenRect {
        x: 0,
        y: 0,
        width: 1920,
        height: 1080,
    };
    let config = OrchestratorConfig {
        hud_layout: HudLayout::new(viewport, 320, 44, 16, HudAnchor::TopCenter),
        ..OrchestratorConfig::default()
    };
    let mut orch = JarvisOrchestrator::new(transport, hud_sink, config);

    let snap = "[12] button \"Pay $49.00 Now\" checkout total";
    let controls = parse_snapshot_controls(snap);
    let before = sample_frame(1, "dom-pay-1");
    let focus = FocusExpectation {
        window_title: Some("Chromium".to_string()),
        tab_id: Some("tab-1".to_string()),
    };

    // Full-screen target forces DodgeOutcome::TemporarilyHidden.
    let input = TurnInput {
        chunk: TranscriptChunk {
            text: "click Pay $49.00 Now".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        raw_snapshot: snap,
        controls: &controls,
        target_rect: Some(viewport),
        expected_focus: &focus,
        before_frame: &before,
        now_ms: 10_050,
        approval_token: Some("   "),
    };

    let outcome = orch
        .step_turn(&input, || sample_frame(2, "dom-pay-2"))
        .await;
    assert!(
        matches!(outcome, OrchestratorOutcome::ConfirmationRequired { .. }),
        "expected ConfirmationRequired, got {outcome:?}"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "transport must never be called when confirmation is required"
    );

    // HUD must have emitted TemporarilyHidden before dispatch AND restored away from hidden on exit.
    let states = &orch.hud_sink().states;
    assert!(
        states.contains(&HudState::TemporarilyHidden),
        "expected TemporarilyHidden to be emitted before dispatch: {states:?}"
    );
    assert_ne!(
        states.last(),
        Some(&HudState::TemporarilyHidden),
        "HUD must not remain stuck in TemporarilyHidden on ConfirmationRequired: {states:?}"
    );
}

#[tokio::test]
async fn orchestrator_emits_pre_dispatch_hud_dodge_state() {
    let (transport, calls) = CountingTransport::new();
    let hud_sink = RecordingHudSink::default();
    let viewport = ScreenRect {
        x: 0,
        y: 0,
        width: 1920,
        height: 1080,
    };
    let config = OrchestratorConfig {
        hud_layout: HudLayout::new(viewport, 320, 44, 16, HudAnchor::TopCenter),
        ..OrchestratorConfig::default()
    };
    let mut orch = JarvisOrchestrator::new(transport, hud_sink, config);

    let snap = "[3] button \"Next Page\" pagination";
    let controls = parse_snapshot_controls(snap);
    let before = sample_frame(1, "dom-1");
    let focus = FocusExpectation {
        window_title: Some("Chromium".to_string()),
        tab_id: Some("tab-1".to_string()),
    };

    // Target directly overlaps the TopCenter HUD pill (x=800..1120, y=16..60).
    let overlap_rect = ScreenRect {
        x: 900,
        y: 20,
        width: 80,
        height: 30,
    };
    let input = TurnInput {
        chunk: TranscriptChunk {
            text: "click Next Page".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        raw_snapshot: snap,
        controls: &controls,
        target_rect: Some(overlap_rect),
        expected_focus: &focus,
        before_frame: &before,
        now_ms: 10_050,
        approval_token: None,
    };

    let outcome = orch.step_turn(&input, || sample_frame(2, "dom-2")).await;
    match outcome {
        OrchestratorOutcome::Executed { hud_dodge, .. } => {
            assert!(matches!(hud_dodge, Some(DodgeOutcome::Moved { .. })));
        }
        other => panic!("expected Executed, got {other:?}"),
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let states = &orch.hud_sink().states;
    let dodge_pos = states
        .iter()
        .position(|s| matches!(s, HudState::Dodged { .. }))
        .expect("expected HudState::Dodged before Executing");
    let exec_pos = states
        .iter()
        .position(|s| matches!(s, HudState::Executing { .. }))
        .expect("expected HudState::Executing");
    assert!(
        dodge_pos < exec_pos,
        "Dodged must be emitted before Executing: {states:?}"
    );
}

#[tokio::test]
async fn orchestrator_retry_inspects_refreshed_post_action_dom_for_captcha() {
    let (transport, calls) = CountingTransport::new();
    let hud_sink = RecordingHudSink::default();
    let mut orch = JarvisOrchestrator::new(transport, hud_sink, OrchestratorConfig::default());

    let before = sample_frame(1, "dom-clean");
    let focus = FocusExpectation {
        window_title: Some("Chromium".to_string()),
        tab_id: Some("tab-1".to_string()),
    };
    let input = TurnInput {
        chunk: TranscriptChunk {
            text: "scroll down".to_string(),
            is_final: true,
            stability_ms: 400,
        },
        raw_snapshot: "[1] article \"Welcome to Example\"",
        controls: &[],
        target_rect: None,
        expected_focus: &focus,
        before_frame: &before,
        now_ms: 10_050,
        approval_token: None,
    };

    // Post-action frame has unchanged DOM hash (so scroll retry would normally fire),
    // but the freshly captured DOM text now contains an injected Turnstile CAPTCHA!
    let outcome = orch
        .step_turn_with_post_capture(&input, || {
            (
                UiFrameSnapshot {
                    frame_seq: 2,
                    active_window: "Chromium - Example".to_string(),
                    active_tab_id: Some("tab-1".to_string()),
                    url: Some("https://example.com/app".to_string()),
                    dom_hash: "dom-clean".to_string(),
                    captured_at_ms: 10_100,
                },
                Some(
                    "<iframe src=\"https://challenges.cloudflare.com/turnstile\">Verify you are human</iframe>"
                        .to_string(),
                ),
            )
        })
        .await;

    assert!(
        matches!(outcome, OrchestratorOutcome::CaptchaPaused { .. }),
        "expected CaptchaPaused from refreshed post-action DOM, got {outcome:?}"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "orchestrator must pause BEFORE retrying when refreshed DOM shows CAPTCHA"
    );
}

#[tokio::test]
async fn live_rmcp_client_rejects_redirect_ssrf_and_unauthorized_token() {
    // 1. Wrong bearer token must fail handshake with error.
    let auth_addr = spawn_mock_streamable_mcp_server(Some("expected-secret")).await;
    let bad_auth = RmcpStreamableClient::connect_with_options(
        format!("http://{auth_addr}/mcp"),
        RmcpConnectOptions {
            auth_token: Some("wrong-secret".to_string()),
            connect_timeout: Duration::from_secs(2),
            allow_stateless: true,
        },
    )
    .await;
    assert!(bad_auth.is_err(), "401 Unauthorized must fail connect");

    // 2. 302 redirect server must be rejected (Policy::none() prevents redirect SSRF).
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind redirect listener");
    let redir_addr = listener.local_addr().expect("redir local addr");
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let resp = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9222/json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let redir_res = GuardedMcpClient::connect_rmcp(
        format!("http://{redir_addr}/mcp"),
        RmcpConnectOptions {
            connect_timeout: Duration::from_secs(2),
            ..RmcpConnectOptions::default()
        },
    )
    .await;
    assert!(redir_res.is_err(), "302 redirect must not be followed");

    // 3. RmcpConnectOptions Debug must redact auth_token.
    let opts = RmcpConnectOptions {
        auth_token: Some("tok-must-not-leak".to_string()),
        ..RmcpConnectOptions::default()
    };
    let dbg = format!("{opts:?}");
    assert!(!dbg.contains("tok-must-not-leak"));
    assert!(dbg.contains("REDACTED"));
}
