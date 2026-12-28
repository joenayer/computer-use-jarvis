use computer_use_jarvis::daemon::{
    DaemonConfig, DaemonTurnOutcome, JarvisDaemon, L2RilPlanner, LiveContextSnapshot,
    NoopL2RilPlanner, PlannedL2Step,
};
use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use computer_use_jarvis::runtime::{
    CliCommand, DaemonCliOptions, DaemonRuntimeConfig, JsonlHudSink, ShutdownReason,
    parse_cli_args, run_live_daemon_with_notify, run_live_daemon_with_reader,
};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::verifier::UiFrameSnapshot;
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, Modifier, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::{AbortSignal, SharedAbortLatch};
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay};
use jarvis_hud_overlay::{HudSink, HudState, LatencyTelemetry};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::future::Future;
use std::io::Cursor;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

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

struct CountingTransport {
    calls: Arc<AtomicUsize>,
    recorded: Arc<Mutex<Vec<McpToolCall>>>,
}

impl CountingTransport {
    fn new() -> (Self, Arc<AtomicUsize>, Arc<Mutex<Vec<McpToolCall>>>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                calls: Arc::clone(&calls),
                recorded: Arc::clone(&recorded),
            },
            calls,
            recorded,
        )
    }
}

impl McpTransport for CountingTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async move {
            Ok(vec![
                "browser_act".to_string(),
                "browser_snapshot".to_string(),
                "desktop_observe".to_string(),
            ])
        })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.recorded
            .lock()
            .expect("recorded lock")
            .push(call.clone());
        let tool = call.tool.clone();
        Box::pin(async move {
            Ok(McpToolOutput {
                text: format!("ok:{tool}"),
                is_error: false,
            })
        })
    }
}

struct StaticPlanL2 {
    steps: Vec<PlannedL2Step>,
}

impl L2RilPlanner for StaticPlanL2 {
    fn plan_ril<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _abort: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        let steps = self.steps.clone();
        Box::pin(async move { Ok(steps) })
    }
}

fn speech_frame() -> PcmFrame {
    PcmFrame::from_mono_i16(vec![4_000i16; 320], 16_000)
}

fn silence_frame() -> PcmFrame {
    PcmFrame::from_mono_i16(vec![0i16; 320], 16_000)
}

type TestDaemon<P> =
    JarvisDaemon<VirtualHotkeyDriver, ScriptedMicSource, QueueSttBackend, CountingTransport, P>;

fn push_turn_input<P: L2RilPlanner>(daemon: &mut TestDaemon<P>, at: Instant) {
    daemon
        .pipeline_mut()
        .hotkey_driver_mut()
        .push_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![Modifier::Alt],
            pressed: true,
            is_repeat: false,
            at,
        });
    daemon
        .pipeline_mut()
        .hotkey_driver_mut()
        .push_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![Modifier::Alt],
            pressed: false,
            is_repeat: false,
            at: at + Duration::from_millis(80),
        });
    daemon.pipeline_mut().mic_mut().push_frame(speech_frame());
    daemon.pipeline_mut().mic_mut().push_frame(silence_frame());
}

fn build_daemon_with_planner<P: L2RilPlanner>(
    utterances: &[&str],
    planner: P,
) -> (
    TestDaemon<P>,
    Arc<AtomicUsize>,
    Arc<Mutex<Vec<McpToolCall>>>,
) {
    let driver = VirtualHotkeyDriver::default();
    let audio = ScriptedMicSource::new("test-mic", AudioCaptureConfig::default(), Vec::new());
    let stt_backend = QueueSttBackend::new(utterances);
    let stt_session = StreamingSttSession::new(
        stt_backend,
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )
    .expect("stt session");
    let (transport, calls, recorded) = CountingTransport::new();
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
    let binding = HotkeyBinding::parse("Alt+Space").expect("valid chord");
    let router = GlobalHotkeyRouter::with_shared_latch(binding, latch);
    let pipeline = LiveVoicePipeline::new(
        driver,
        router,
        audio,
        stt_session,
        orchestrator,
        LiveSessionConfig::default(),
    );
    let mut daemon = JarvisDaemon::new(pipeline, planner, DaemonConfig::default());
    if !utterances.is_empty() {
        push_turn_input(&mut daemon, Instant::now());
    }
    (daemon, calls, recorded)
}

#[test]
fn cli_parser_and_runtime_config_validate_flags_and_never_leak_secrets() {
    let args: Vec<String> = [
        "--daemon",
        "--max-turns",
        "12",
        "--confirmation-ttl-ms",
        "9000",
        "--max-l2-actions",
        "4",
        "--ptt-chord",
        "Ctrl+Shift+Space",
        "--no-l2",
        "--json-hud",
        "--stdin-voice",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();

    let cmd = parse_cli_args(&args).expect("valid daemon flags");
    assert_eq!(
        cmd,
        CliCommand::Daemon(DaemonCliOptions {
            max_turns: Some(12),
            confirmation_ttl_ms: 9_000,
            max_l2_actions_per_turn: 4,
            ptt_chord: "Ctrl+Shift+Space".to_string(),
            no_l2: true,
            json_hud: true,
            stdin_voice: true,
            ..DaemonCliOptions::default()
        })
    );

    // Reject unknown flags, zero bounds, and missing flag values.
    assert!(parse_cli_args(&["--daemon".into(), "--unknown".into()]).is_err());
    assert!(parse_cli_args(&["--daemon".into(), "--max-turns".into(), "0".into()]).is_err());
    assert!(parse_cli_args(&["--daemon".into(), "--max-turns".into()]).is_err());
    assert!(
        parse_cli_args(&[
            "--daemon".into(),
            "--confirmation-ttl-ms".into(),
            "0".into()
        ])
        .is_err()
    );
    assert!(parse_cli_args(&["--daemon".into(), "--max-l2-actions".into(), "0".into()]).is_err());
    assert!(parse_cli_args(&["--daemon".into(), "--ptt-chord".into(), "".into()]).is_err());

    // DaemonRuntimeConfig validates required MCP URL and never leaks secrets in Debug.
    let mut cfg = DaemonRuntimeConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some("http://127.0.0.1:4199/mcp".to_string()),
            mcp_auth_token: Some("super-secret-mcp-token-999".to_string()),
            l2_endpoint: Some("http://127.0.0.1:4200/v1/chat/completions".to_string()),
            l2_api_key: Some("super-secret-l2-key-888".to_string()),
            l2_model: "gemini-2.5-flash-lite".to_string(),
            l3_model: "gemini-2.5-pro".to_string(),
            ..McpEndpointConfig::default()
        },
        daemon: DaemonConfig::default(),
        cli: DaemonCliOptions::default(),
    };
    cfg.validate().expect("valid runtime config");
    let dbg = format!("{cfg:?}");
    assert!(
        !dbg.contains("super-secret-mcp-token-999"),
        "Debug leaked mcp_auth_token: {dbg}"
    );
    assert!(
        !dbg.contains("super-secret-l2-key-888"),
        "Debug leaked l2_api_key: {dbg}"
    );

    cfg.endpoint.mcp_url = None;
    assert!(cfg.validate().is_err(), "missing mcp_url must fail closed");

    // cli/daemon parameter drift must fail closed.
    let mut drift_cfg = DaemonRuntimeConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some("http://127.0.0.1:4199/mcp".to_string()),
            mcp_auth_token: None,
            l2_endpoint: None,
            l2_api_key: None,
            l2_model: "gemini-2.5-flash-lite".to_string(),
            l3_model: "gemini-2.5-pro".to_string(),
            ..McpEndpointConfig::default()
        },
        daemon: DaemonConfig::default(),
        cli: DaemonCliOptions {
            confirmation_ttl_ms: 9_000,
            ..DaemonCliOptions::default()
        },
    };
    assert!(
        drift_cfg.validate().is_err(),
        "cli/daemon confirmation_ttl_ms mismatch must fail closed"
    );
    drift_cfg.cli.confirmation_ttl_ms = drift_cfg.daemon.confirmation_ttl_ms;
    drift_cfg.cli.max_l2_actions_per_turn = 3;
    assert!(
        drift_cfg.validate().is_err(),
        "cli/daemon max_l2_actions_per_turn mismatch must fail closed"
    );
}

#[tokio::test]
async fn url_aware_captcha_inspection_and_unrelated_confirmation_metric() {
    // 1. URL-aware CAPTCHA detection: benign snapshot text, but Turnstile CAPTCHA URL.
    let (mut daemon, calls, _) = build_daemon_with_planner(&["scroll down"], NoopL2RilPlanner);
    let captcha_ctx = LiveContextSnapshot {
        window_title: "Chromium - Checkout".to_string(),
        raw_snapshot: "[1] button \"Continue\"".to_string(),
        url: Some("https://challenges.cloudflare.com/turnstile/v0/api".to_string()),
        active_tab_id: Some("tab-checkout".to_string()),
        captured_at_ms: 1_500,
        vision_tokens_used: 0,
    };
    let post = UiFrameSnapshot {
        frame_seq: 99,
        captured_at_ms: 1_600,
        active_window: captcha_ctx.window_title.clone(),
        active_tab_id: captcha_ctx.active_tab_id.clone(),
        url: captcha_ctx.url.clone(),
        dom_hash: "fnv1a64:0000000000000001".to_string(),
    };
    let out = daemon
        .step_tick_with_context(&captcha_ctx, || post.clone())
        .await
        .expect("step ok");
    assert!(
        matches!(out, DaemonTurnOutcome::CaptchaPaused { .. }),
        "expected CaptchaPaused from URL inspection, got {out:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(daemon.metrics().captcha_paused, 1);

    // 2. Dedicated confirmations_unrelated counter (distinct from confirmations_expired).
    let (mut daemon2, calls2, _) =
        build_daemon_with_planner(&["click Pay", "what time is it"], NoopL2RilPlanner);
    let pay_ctx = LiveContextSnapshot {
        window_title: "Chromium - Checkout".to_string(),
        raw_snapshot: "[1] button \"Pay\"".to_string(),
        url: Some("https://shop.example.com/pay".to_string()),
        active_tab_id: Some("tab-1".to_string()),
        captured_at_ms: 1_500,
        vision_tokens_used: 0,
    };
    let out1 = daemon2
        .step_tick_with_context(&pay_ctx, || post.clone())
        .await
        .expect("tick 1");
    assert!(matches!(
        out1,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    assert!(daemon2.has_pending_confirmation());

    let mut ctx2 = pay_ctx.clone();
    ctx2.captured_at_ms = 2_500;
    push_turn_input(&mut daemon2, Instant::now() + Duration::from_millis(500));
    let out2 = daemon2
        .step_tick_with_context(&ctx2, || post.clone())
        .await
        .expect("tick 2");
    assert!(matches!(
        out2,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert_eq!(daemon2.metrics().confirmations_unrelated, 1);
    assert_eq!(
        daemon2.metrics().confirmations_expired,
        0,
        "unrelated utterance must not inflate confirmations_expired"
    );
    assert_eq!(calls2.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn l2_plan_pre_scan_fails_closed_before_executing_any_step() {
    let ctx = LiveContextSnapshot {
        window_title: "Chromium - Dashboard".to_string(),
        raw_snapshot: "[1] button \"Refresh\"".to_string(),
        url: Some("https://app.example.com/dash".to_string()),
        active_tab_id: Some("tab-dash".to_string()),
        captured_at_ms: 1_500,
        vision_tokens_used: 0,
    };
    let post = UiFrameSnapshot {
        frame_seq: 10,
        captured_at_ms: 1_600,
        active_window: ctx.window_title.clone(),
        active_tab_id: ctx.active_tab_id.clone(),
        url: ctx.url.clone(),
        dom_hash: "fnv1a64:0000000000000002".to_string(),
    };

    // Case 1: Safe step followed by destructive blocked shell step -> 0 steps executed.
    let planner_blocked = StaticPlanL2 {
        steps: vec![
            PlannedL2Step::compiled(McpToolCall {
                tool: "browser_act".to_string(),
                arguments: json!({"action": "scroll", "direction": "down", "amount": 300}),
            }),
            PlannedL2Step::compiled(McpToolCall {
                tool: "shell_exec".to_string(),
                arguments: json!({"command": "rm -rf /"}),
            }),
        ],
    };
    let (mut daemon1, calls1, _) =
        build_daemon_with_planner(&["clean up the workspace"], planner_blocked);
    let out1 = daemon1
        .step_tick_with_context(&ctx, || post.clone())
        .await
        .expect("step 1");
    assert!(
        matches!(out1, DaemonTurnOutcome::Blocked { .. }),
        "expected Blocked from pre-scan, got {out1:?}"
    );
    assert_eq!(
        calls1.load(Ordering::SeqCst),
        0,
        "safe step 0 must not execute when later step is blocked"
    );

    // Case 2: Safe step followed by ungrounded click [99] -> 0 steps executed.
    let planner_ungrounded = StaticPlanL2 {
        steps: vec![
            PlannedL2Step::compiled(McpToolCall {
                tool: "browser_act".to_string(),
                arguments: json!({"action": "scroll", "direction": "down", "amount": 300}),
            }),
            PlannedL2Step::compiled(McpToolCall {
                tool: "browser_act".to_string(),
                arguments: json!({"action": "click", "index": 99}),
            }),
        ],
    };
    let (mut daemon2, calls2, _) =
        build_daemon_with_planner(&["open the hidden menu"], planner_ungrounded);
    let out2 = daemon2
        .step_tick_with_context(&ctx, || post.clone())
        .await
        .expect("step 2");
    assert!(
        matches!(out2, DaemonTurnOutcome::Blocked { .. }),
        "expected Blocked from ungrounded pre-scan, got {out2:?}"
    );
    assert_eq!(
        calls2.load(Ordering::SeqCst),
        0,
        "safe step 0 must not execute when later step has ungrounded index"
    );
}

#[test]
fn jsonl_hud_sink_sanitizes_control_chars_and_emits_valid_single_line_json() {
    let buf: Vec<u8> = Vec::new();
    let mut sink = JsonlHudSink::new(buf);
    sink.render(
        &HudState::Executing {
            layer: "L1".to_string(),
            summary: "\x1b[31mclick\n\r\u{202E}evil\x07".to_string(),
        },
        Some(&LatencyTelemetry {
            stt_ms: 10,
            l1_ms: 2,
            l2_ms: 0,
            l3_ms: 0,
            total_ms: 12,
        }),
    );
    sink.render(&HudState::Idle, None);

    let raw = String::from_utf8(sink.into_inner()).expect("utf8 jsonl");
    let lines: Vec<&str> = raw.lines().collect();
    assert_eq!(lines.len(), 2, "must emit exactly 1 line per HUD frame");
    let first: Value = serde_json::from_str(lines[0]).expect("valid json line 0");
    assert_eq!(first["kind"], "executing");
    let summary = first["summary"].as_str().expect("summary string");
    assert!(!summary.contains('\x1b'));
    assert!(!summary.contains('\n'));
    assert!(!summary.contains('\u{202E}'));
    assert_eq!(first["telemetry"]["total_ms"], 12);

    let second: Value = serde_json::from_str(lines[1]).expect("valid json line 1");
    assert_eq!(second["kind"], "idle");
}

async fn read_full_http_request(socket: &mut TcpStream) -> Option<(String, String)> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 2048];
    let header_end = loop {
        let n = socket.read(&mut buf).await.ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let header_str = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let content_len = header_str
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while raw.len() < header_end + content_len {
        let n = socket.read(&mut buf).await.ok()?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
    }
    let body = String::from_utf8_lossy(&raw[header_end..header_end + content_len]).to_string();
    Some((header_str, body))
}

async fn spawn_mock_mcp_server() -> (String, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mcp");
    let addr = listener.local_addr().expect("local addr");
    let act_count = Arc::new(AtomicUsize::new(0));
    let snapshot_count = Arc::new(AtomicUsize::new(0));
    let act_count_bg = Arc::clone(&act_count);
    let snapshot_count_bg = Arc::clone(&snapshot_count);
    tokio::spawn(async move {
        let session_id = "jarvis-slice9-session";
        while let Ok((mut socket, _)) = listener.accept().await {
            let Some((headers, body)) = read_full_http_request(&mut socket).await else {
                continue;
            };
            let first_line = headers.lines().next().unwrap_or_default();
            if first_line.starts_with("GET ") || first_line.starts_with("DELETE ") {
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = socket.write_all(resp.as_bytes()).await;
                continue;
            }
            let req: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({}));
            let method = req.get("method").and_then(Value::as_str).unwrap_or("");
            let id = req.get("id").cloned().unwrap_or(Value::Null);

            if method == "notifications/initialized" {
                let resp =
                    "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = socket.write_all(resp.as_bytes()).await;
                continue;
            }

            let rpc_resp = match method {
                "initialize" => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "mock-mini-mcp", "version": "0.1.0" }
                    }
                }),
                "tools/list" => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [
                            { "name": "browser_snapshot", "description": "snapshot", "inputSchema": {"type": "object"} },
                            { "name": "desktop_observe", "description": "observe", "inputSchema": {"type": "object"} },
                            { "name": "browser_act", "description": "act", "inputSchema": {"type": "object"} }
                        ]
                    }
                }),
                "tools/call" => {
                    let tool = req["params"]["name"].as_str().unwrap_or("");
                    let payload = match tool {
                        "browser_snapshot" => {
                            let snap_n = snapshot_count_bg.fetch_add(1, Ordering::SeqCst) + 1;
                            let acts = act_count_bg.load(Ordering::SeqCst);
                            json!({
                                "snapshot": format!("[1] button \"Billing Summary\" (acts={acts}, snap={snap_n})"),
                                "url": "https://app.example.com/home",
                                "tab_id": "tab-home"
                            })
                            .to_string()
                        }
                        "desktop_observe" => json!({
                            "active_window": "Chromium - Home"
                        })
                        .to_string(),
                        "browser_act" => {
                            act_count_bg.fetch_add(1, Ordering::SeqCst);
                            format!("executed:{tool}")
                        }
                        _ => format!("executed:{tool}"),
                    };
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": payload }],
                            "isError": false
                        }
                    })
                }
                _ => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {}
                }),
            };

            let resp_body = rpc_resp.to_string();
            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: {session_id}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = socket.write_all(http_resp.as_bytes()).await;
        }
    });
    (format!("http://{addr}/mcp"), act_count, snapshot_count)
}

async fn spawn_mock_l2_sse_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind l2");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let _ = read_full_http_request(&mut socket).await;
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"c 1\\n\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = socket.write_all(resp.as_bytes()).await;
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn live_daemon_runner_executes_end_to_end_over_rmcp_and_l2_sse_with_stdin_voice() {
    let (mcp_url, act_count, snapshot_count) = spawn_mock_mcp_server().await;
    let l2_url = spawn_mock_l2_sse_server().await;

    let cfg = DaemonRuntimeConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url),
            mcp_auth_token: Some("test-bearer-token".to_string()),
            l2_endpoint: Some(l2_url),
            l2_api_key: Some("test-l2-key".to_string()),
            l2_model: "gemini-2.5-flash-lite".to_string(),
            l3_model: "gemini-2.5-pro".to_string(),
            ..McpEndpointConfig::default()
        },
        daemon: DaemonConfig {
            confirmation_ttl_ms: 8_000,
            max_l2_actions_per_turn: 4,
        },
        cli: DaemonCliOptions {
            max_turns: Some(5),
            confirmation_ttl_ms: 8_000,
            max_l2_actions_per_turn: 4,
            ptt_chord: "Alt+Space".to_string(),
            no_l2: false,
            json_hud: true,
            stdin_voice: true,
            ..DaemonCliOptions::default()
        },
    };

    let input = Cursor::new(b"scroll down\nsummarize my invoice breakdown\n".to_vec());
    let mut hud_out: Vec<u8> = Vec::new();
    let shutdown = Arc::new(AtomicBool::new(false));

    let summary = run_live_daemon_with_reader(&cfg, input, &mut hud_out, shutdown)
        .await
        .expect("live daemon run should succeed");

    assert_eq!(summary.turns_executed, 2);
    assert_eq!(summary.metrics.l1_executed, 1);
    assert_eq!(summary.metrics.l2_executed, 1);
    assert_eq!(summary.shutdown_reason, ShutdownReason::InputEof);
    // Live async post-action verification: exactly 2 actions (0 spurious retries!)
    // and >= 4 snapshots (before + after for both turns).
    assert_eq!(
        act_count.load(Ordering::SeqCst),
        2,
        "live post-action verification should succeed on 1st attempt with 0 spurious retries"
    );
    assert!(
        snapshot_count.load(Ordering::SeqCst) >= 4,
        "expected before+after browser_snapshot calls per turn, got {}",
        snapshot_count.load(Ordering::SeqCst)
    );

    let hud_text = String::from_utf8(hud_out).expect("utf8 hud output");
    let lines: Vec<&str> = hud_text.lines().collect();
    assert!(
        !lines.is_empty(),
        "json_hud mode should emit at least one HUD JSONL line"
    );
    for line in lines {
        let parsed: Value = serde_json::from_str(line).expect("each HUD line must be valid JSON");
        assert!(parsed.get("kind").is_some());
    }
}

#[tokio::test]
async fn pending_confirmation_expires_fail_closed_on_url_or_tab_shift() {
    let post = UiFrameSnapshot {
        frame_seq: 99,
        captured_at_ms: 1_600,
        active_window: "Chromium - Checkout".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://shop.example.com/pay".to_string()),
        dom_hash: "fnv1a64:0000000000000009".to_string(),
    };

    // Case 1: URL changes while confirmation is pending -> fail-closed expiry.
    let (mut daemon_url, calls_url, _) =
        build_daemon_with_planner(&["click Pay", "yes confirm"], NoopL2RilPlanner);
    let pay_ctx = LiveContextSnapshot {
        window_title: "Chromium - Checkout".to_string(),
        raw_snapshot: "[1] button \"Pay\"".to_string(),
        url: Some("https://shop.example.com/pay".to_string()),
        active_tab_id: Some("tab-1".to_string()),
        captured_at_ms: 1_500,
        vision_tokens_used: 0,
    };
    let out1 = daemon_url
        .step_tick_with_context(&pay_ctx, || post.clone())
        .await
        .expect("tick 1");
    assert!(matches!(
        out1,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));

    let mut shifted_url_ctx = pay_ctx.clone();
    shifted_url_ctx.url = Some("https://evil.example.com/pay".to_string());
    shifted_url_ctx.captured_at_ms = 2_000;
    push_turn_input(&mut daemon_url, Instant::now() + Duration::from_millis(500));
    let out2 = daemon_url
        .step_tick_with_context(&shifted_url_ctx, || post.clone())
        .await
        .expect("tick 2");
    assert!(matches!(
        out2,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert_eq!(daemon_url.metrics().confirmations_expired, 1);
    assert_eq!(calls_url.load(Ordering::SeqCst), 0);

    // Case 2: active_tab_id changes while confirmation is pending -> fail-closed expiry.
    let (mut daemon_tab, calls_tab, _) =
        build_daemon_with_planner(&["click Pay", "yes confirm"], NoopL2RilPlanner);
    let out3 = daemon_tab
        .step_tick_with_context(&pay_ctx, || post.clone())
        .await
        .expect("tick 3");
    assert!(matches!(
        out3,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));

    let mut shifted_tab_ctx = pay_ctx.clone();
    shifted_tab_ctx.active_tab_id = Some("tab-2".to_string());
    shifted_tab_ctx.captured_at_ms = 2_000;
    push_turn_input(&mut daemon_tab, Instant::now() + Duration::from_millis(500));
    let out4 = daemon_tab
        .step_tick_with_context(&shifted_tab_ctx, || post.clone())
        .await
        .expect("tick 4");
    assert!(matches!(
        out4,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert_eq!(daemon_tab.metrics().confirmations_expired, 1);
    assert_eq!(calls_tab.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn jsonl_hud_continues_emitting_past_max_hud_history_cap() {
    let (mcp_url, _, _) = spawn_mock_mcp_server().await;
    let cfg = DaemonRuntimeConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url),
            mcp_auth_token: None,
            l2_endpoint: None,
            l2_api_key: None,
            l2_model: "gemini-2.5-flash-lite".to_string(),
            l3_model: "gemini-2.5-pro".to_string(),
            ..McpEndpointConfig::default()
        },
        daemon: DaemonConfig::default(),
        cli: DaemonCliOptions {
            max_turns: Some(25),
            no_l2: true,
            json_hud: true,
            stdin_voice: true,
            ..DaemonCliOptions::default()
        },
    };

    // 20 turns x >=2 HUD frames/turn = >=40 HUD frames (> MAX_HUD_HISTORY = 32).
    let input_str = "scroll down\n".repeat(20);
    let input = Cursor::new(input_str.into_bytes());
    let mut hud_out: Vec<u8> = Vec::new();
    let shutdown = Arc::new(AtomicBool::new(false));

    let summary = run_live_daemon_with_reader(&cfg, input, &mut hud_out, shutdown)
        .await
        .expect("20-turn daemon run should succeed");
    assert_eq!(summary.turns_executed, 20);
    let hud_text = String::from_utf8(hud_out).expect("utf8 hud output");
    let line_count = hud_text.lines().count();
    assert!(
        line_count > 32,
        "JSONL HUD must keep emitting past MAX_HUD_HISTORY=32, got {line_count} lines"
    );
}

struct BlockingReader {
    rx: std::sync::mpsc::Receiver<()>,
}

impl std::io::Read for BlockingReader {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        // Block until the test drops the sender (simulating idle stdin).
        let _ = self.rx.recv();
        Ok(0)
    }
}

impl std::io::BufRead for BlockingReader {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        let _ = self.rx.recv();
        Ok(&[])
    }

    fn consume(&mut self, _amt: usize) {}
}

#[tokio::test]
async fn shutdown_notify_interrupts_idle_blocked_stdin_immediately() {
    let (mcp_url, _, _) = spawn_mock_mcp_server().await;
    let cfg = DaemonRuntimeConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url),
            mcp_auth_token: None,
            l2_endpoint: None,
            l2_api_key: None,
            l2_model: "gemini-2.5-flash-lite".to_string(),
            l3_model: "gemini-2.5-pro".to_string(),
            ..McpEndpointConfig::default()
        },
        daemon: DaemonConfig::default(),
        cli: DaemonCliOptions {
            max_turns: None,
            no_l2: true,
            json_hud: false,
            stdin_voice: true,
            ..DaemonCliOptions::default()
        },
    };

    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let reader = BlockingReader { rx };
    let shutdown = Arc::new(AtomicBool::new(false));
    let notify = Arc::new(tokio::sync::Notify::new());
    let shutdown_bg = Arc::clone(&shutdown);
    let notify_bg = Arc::clone(&notify);

    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        shutdown_bg.store(true, Ordering::Release);
        notify_bg.notify_waiters();
    });

    let start = Instant::now();
    let mut hud_out: Vec<u8> = Vec::new();
    let summary = run_live_daemon_with_notify(&cfg, reader, &mut hud_out, shutdown, notify)
        .await
        .expect("shutdown should return cleanly");
    let elapsed = start.elapsed();
    drop(tx);

    assert_eq!(summary.shutdown_reason, ShutdownReason::SignalRequested);
    assert_eq!(summary.turns_executed, 0);
    assert!(
        elapsed < Duration::from_secs(1),
        "shutdown_notify must wake immediately while stdin is blocked, took {elapsed:?}"
    );
}
