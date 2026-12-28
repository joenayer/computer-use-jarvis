//! Phase 4 Slice 14 — Live DNS-Pinned `L3LiveClient`, `LiveL3BatchPlanner`,
//! and `--daemon` L3 Runtime Wiring.
//!
//! Strict RED -> GREEN TDD integration tests verifying:
//! 1. `L3ClientConfig` redacts `api_key` in `Debug`/`Serialize` and rejects bad keys/bounds.
//! 2. `L3LiveClient` connects DNS-pinned, redacts secrets (0 vision tokens), and parses batch JSON.
//! 3. `L3LiveClient` rejects SSRF, redirects, oversized bodies, HTTP errors, and honors `AbortSignal`.
//! 4. `LiveL3BatchPlanner` wires end-to-end into `JarvisDaemon` for single-call compound `batch`.
//! 5. `DaemonRuntimeConfig` validates `JARVIS_L3_ENDPOINT`, redacts `l3_api_key`, and supports `--no-l3`.

use computer_use_jarvis::daemon::{
    DaemonConfig, DaemonTurnOutcome, JarvisDaemon, LiveContextSnapshot, LiveL3BatchPlanner,
    NoopL2RilPlanner,
};
use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use computer_use_jarvis::runtime::{
    CliCommand, DaemonCliOptions, DaemonRuntimeConfig, parse_cli_args,
};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient, L3LiveError};
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::verifier::UiFrameSnapshot;
use jarvis_context_router_mcp::{DeltaContext, McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, Modifier, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::{HotkeyEvent, SharedAbortLatch};
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_mock_l3_server(
    status_line: &'static str,
    extra_headers: &'static str,
    response_body: String,
) -> (String, Arc<Mutex<Option<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local L3 mock server");
    let addr = listener.local_addr().expect("local addr");
    let captured_req = Arc::new(Mutex::new(None));
    let cap_clone = Arc::clone(&captured_req);

    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = vec![0u8; 32 * 1024];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let req_text = String::from_utf8_lossy(&buf[..n]).to_string();
            *cap_clone.lock().expect("req lock") = Some(req_text);

            let resp = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{extra_headers}\r\n{response_body}",
                response_body.len()
            );
            let _ = socket.write_all(resp.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });

    (format!("http://{addr}/v1/chat/completions"), captured_req)
}

struct QueueSttBackend {
    responses: Mutex<VecDeque<String>>,
}

impl QueueSttBackend {
    fn new(items: &[&str]) -> Self {
        Self {
            responses: Mutex::new(items.iter().map(|s| (*s).to_string()).collect()),
        }
    }
}

impl SttBackend for QueueSttBackend {
    fn profile(&self) -> ModelProfile {
        ModelProfile::MoonshineBaseEnInt8
    }

    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String> {
        if pcm_i16.is_empty() {
            return Ok(TranscriptEvent::Cancelled);
        }
        let text = self
            .responses
            .lock()
            .expect("queue lock")
            .pop_front()
            .unwrap_or_default();
        if text.is_empty() {
            Ok(TranscriptEvent::Cancelled)
        } else {
            Ok(TranscriptEvent::Final(text))
        }
    }
}

struct RecordingTransport {
    calls: Arc<Mutex<Vec<McpToolCall>>>,
}

impl RecordingTransport {
    fn new() -> (Self, Arc<Mutex<Vec<McpToolCall>>>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                calls: Arc::clone(&calls),
            },
            calls,
        )
    }
}

impl McpTransport for RecordingTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async move { Ok(vec!["browser_act".to_string(), "batch".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        self.calls.lock().expect("calls lock").push(call.clone());
        let tool = call.tool.clone();
        Box::pin(async move {
            Ok(McpToolOutput {
                text: format!("ok:{tool}"),
                is_error: false,
            })
        })
    }
}

#[test]
fn l3_client_config_redacts_api_key_and_rejects_bad_keys_or_bounds() {
    let cfg = L3ClientConfig::new(
        "http://127.0.0.1:8080/v1/chat/completions",
        "gpt-6.3-astra-low",
    )
    .expect("valid config")
    .with_api_key("sk-live-secret-token-xyz")
    .expect("valid api key");

    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("sk-live-secret-token-xyz"));
    assert!(dbg.contains("[REDACTED]"));

    let json_str = serde_json::to_string(&cfg).expect("serialize");
    assert!(!json_str.contains("sk-live-secret-token-xyz"));

    assert!(L3ClientConfig::new("", "gpt-6.3-astra-low").is_err());
    assert!(L3ClientConfig::new("http://127.0.0.1:8080", "").is_err());
    assert!(cfg.clone().with_api_key("Bearer sk-dup").is_err());
    assert!(cfg.clone().with_api_key("bad\nkey").is_err());
    assert!(cfg.with_api_key("   ").is_err());
}

#[tokio::test]
async fn l3_live_client_connects_dns_pinned_redacts_prompt_and_parses_batch_plan() {
    let content = "```json\n{\"summary\": \"filter open invoices\", \"steps\": [{\"tool\": \"browser_act\", \"arguments\": {\"action\": \"fill\", \"index\": 1, \"text\": \"Q4\"}}, {\"tool\": \"browser_act\", \"arguments\": {\"action\": \"click\", \"index\": 2}}]}\n```";
    let resp_json = serde_json::json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": content
            }
        }]
    })
    .to_string();

    let (url, captured) = spawn_mock_l3_server("200 OK", "", resp_json).await;
    let cfg = L3ClientConfig::new(url, "gpt-6.3-astra-low")
        .expect("valid config")
        .with_api_key("sk-test-l3-key")
        .expect("valid key");
    let client = L3LiveClient::connect(cfg).await.expect("connect succeeds");

    let latch = SharedAbortLatch::new(Duration::from_millis(400));
    let delta = DeltaContext {
        tabs_summary: Some("tab=1 url=https://example.test?token=mysecret99".to_string()),
        desktop_summary: Some("window=Billing".to_string()),
        snapshot_diff: None,
    };
    let plan = client
        .plan_batch(
            "filter Q4 invoices using sk-proj-secret1234567890abcdef",
            "[1] Search\n[2] Apply Filter",
            &delta,
            &["CustomSecretTerm"],
            &latch.signal(),
        )
        .await
        .expect("plan_batch succeeds");

    assert_eq!(plan.steps.len(), 2);
    assert_eq!(plan.summary.as_deref(), Some("filter open invoices"));

    let raw_req = captured
        .lock()
        .expect("req lock")
        .clone()
        .expect("request captured");
    assert!(
        raw_req.contains("authorization: Bearer sk-test-l3-key")
            || raw_req.contains("Authorization: Bearer sk-test-l3-key")
    );
    assert!(!raw_req.contains("sk-proj-secret1234567890abcdef"));
    assert!(!raw_req.contains("mysecret99"));
}

#[tokio::test]
async fn l3_live_client_rejects_ssrf_redirects_oversized_body_http_errors_and_honors_abort() {
    // 1. SSRF metadata IP blocked at connect time.
    let ssrf_cfg = L3ClientConfig::new(
        "http://169.254.169.254/latest/meta-data/",
        "gpt-6.3-astra-low",
    )
    .expect("cfg");
    assert!(L3LiveClient::connect(ssrf_cfg).await.is_err());

    // 2. Redirects blocked (302 not followed).
    let (redir_url, _) = spawn_mock_l3_server(
        "302 Found",
        "Location: http://127.0.0.1:9/\r\n",
        String::new(),
    )
    .await;
    let redir_client =
        L3LiveClient::connect(L3ClientConfig::new(redir_url, "gpt-6.3-astra-low").expect("cfg"))
            .await
            .expect("connect");
    let latch = SharedAbortLatch::new(Duration::from_millis(400));
    let redir_err = redir_client
        .plan_batch(
            "do task",
            "[1] Ok",
            &DeltaContext::default(),
            &[],
            &latch.signal(),
        )
        .await
        .expect_err("redirect must fail");
    assert!(matches!(redir_err, L3LiveError::HttpStatus(302, _)));

    // 3. Oversized body rejected fail-closed.
    let big_body = "x".repeat(4096);
    let (big_url, _) = spawn_mock_l3_server("200 OK", "", big_body).await;
    let mut big_cfg = L3ClientConfig::new(big_url, "gpt-6.3-astra-low").expect("cfg");
    big_cfg.max_response_bytes = 512;
    let big_client = L3LiveClient::connect(big_cfg).await.expect("connect");
    let big_err = big_client
        .plan_batch(
            "do task",
            "[1] Ok",
            &DeltaContext::default(),
            &[],
            &latch.signal(),
        )
        .await
        .expect_err("oversized body must fail");
    assert!(matches!(big_err, L3LiveError::ResponseTooLarge { .. }));

    // 4. Pre-aborted signal returns L3LiveError::Aborted immediately.
    let abort_latch = SharedAbortLatch::new(Duration::from_millis(400));
    abort_latch.handle_event(HotkeyEvent::AbortTriggered, Instant::now());
    let abort_err = big_client
        .plan_batch(
            "do task",
            "[1] Ok",
            &DeltaContext::default(),
            &[],
            &abort_latch.signal(),
        )
        .await
        .expect_err("aborted must fail");
    assert_eq!(abort_err, L3LiveError::Aborted);
}

#[tokio::test]
async fn live_l3_batch_planner_wires_into_jarvis_daemon_end_to_end() {
    let content = r#"{"summary":"live l3 filter","steps":[{"tool":"browser_act","arguments":{"action":"fill","index":1,"text":"Q4"}},{"tool":"browser_act","arguments":{"action":"click","index":2}}]}"#;
    let resp_json = serde_json::json!({
        "choices": [{
            "message": { "role": "assistant", "content": content }
        }]
    })
    .to_string();
    let (url, _) = spawn_mock_l3_server("200 OK", "", resp_json).await;
    let l3_client =
        L3LiveClient::connect(L3ClientConfig::new(url, "gpt-6.3-astra-low").expect("cfg"))
            .await
            .expect("connect");
    let l3_planner = Arc::new(LiveL3BatchPlanner::new(l3_client));

    let driver = VirtualHotkeyDriver::default();
    let audio = ScriptedMicSource::new("test-mic", AudioCaptureConfig::default(), Vec::new());
    let stt_session = StreamingSttSession::new(
        QueueSttBackend::new(&["find Q4 invoices and filter by open"]),
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )
    .expect("stt");
    let (transport, calls) = RecordingTransport::new();
    let latch = SharedAbortLatch::new(Duration::from_millis(400));
    let hud = ManagedHudOverlay::new(
        HudLayout::new(
            ScreenRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
            320,
            44,
            16,
            HudAnchor::BottomRight,
        ),
        DpiScale::default(),
    );
    let orchestrator = JarvisOrchestrator::with_shared_abort_latch(
        transport,
        hud,
        OrchestratorConfig::default(),
        latch.clone(),
    );
    let router = GlobalHotkeyRouter::with_shared_latch(
        HotkeyBinding::parse("Alt+Space").expect("chord"),
        latch,
    );
    let pipeline = LiveVoicePipeline::new(
        driver,
        router,
        audio,
        stt_session,
        orchestrator,
        LiveSessionConfig::default(),
    );
    let mut daemon = JarvisDaemon::new(pipeline, NoopL2RilPlanner, DaemonConfig::default())
        .with_l3_planner(l3_planner);

    let now = Instant::now();
    daemon
        .pipeline_mut()
        .hotkey_driver_mut()
        .push_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![Modifier::Alt],
            pressed: true,
            is_repeat: false,
            at: now,
        });
    daemon
        .pipeline_mut()
        .hotkey_driver_mut()
        .push_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![Modifier::Alt],
            pressed: false,
            is_repeat: false,
            at: now + Duration::from_millis(80),
        });
    daemon
        .pipeline_mut()
        .mic_mut()
        .push_frame(PcmFrame::from_mono_i16(vec![4_000i16; 320], 16_000));
    daemon
        .pipeline_mut()
        .mic_mut()
        .push_frame(PcmFrame::from_mono_i16(vec![0i16; 320], 16_000));

    let ctx = LiveContextSnapshot {
        window_title: "Billing".to_string(),
        raw_snapshot: "[1] Search\n[2] Apply Filter".to_string(),
        url: Some("https://example.test/invoices".to_string()),
        active_tab_id: Some("tab-1".to_string()),
        captured_at_ms: 1_000,
        vision_tokens_used: 0,
    };

    let outcome = daemon
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 9,
            captured_at_ms: 1_050,
            active_window: "Billing".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            url: Some("https://example.test/invoices?q=Q4".to_string()),
            dom_hash: "filtered".to_string(),
        })
        .await
        .expect("tick succeeds");
    match outcome {
        DaemonTurnOutcome::L3BatchExecuted { steps, summary } => {
            assert_eq!(steps, 2);
            assert_eq!(summary, "live l3 filter");
        }
        other => panic!("expected L3BatchExecuted, got {other:?}"),
    }
    assert_eq!(daemon.metrics().l3_batch_executed, 1);
    let dispatched = calls.lock().expect("calls");
    assert_eq!(dispatched.len(), 1);
    assert_eq!(dispatched[0].tool, "batch");
}

#[test]
fn daemon_runtime_config_validates_l3_endpoint_redacts_key_and_parses_no_l3_flag() {
    let ep = McpEndpointConfig {
        mcp_url: Some("http://127.0.0.1:8787/mcp".to_string()),
        l3_endpoint: Some("http://169.254.169.254/v1/chat/completions".to_string()),
        l3_api_key: Some("sk-secret-l3-runtime".to_string()),
        ..McpEndpointConfig::default()
    };
    let dbg = format!("{ep:?}");
    assert!(!dbg.contains("sk-secret-l3-runtime"));
    let ser = serde_json::to_string(&ep).expect("serialize");
    assert!(!ser.contains("sk-secret-l3-runtime"));

    let runtime_cfg = DaemonRuntimeConfig {
        endpoint: ep,
        daemon: DaemonConfig::default(),
        cli: DaemonCliOptions::default(),
    };
    assert!(
        runtime_cfg.validate().is_err(),
        "invalid JARVIS_L3_ENDPOINT must fail closed"
    );

    let parsed =
        parse_cli_args(&["--daemon".to_string(), "--no-l3".to_string()]).expect("parse --no-l3");
    assert!(matches!(
        parsed,
        CliCommand::Daemon(opts) if opts.no_l3
    ));
}
