use computer_use_jarvis::daemon::{
    ContextSnapshotProvider, DaemonConfig, DaemonTurnOutcome, JarvisDaemon, L2RilPlanner,
    LiveL2RilPlanner, McpContextProvider, NoopL2RilPlanner, VoiceConfirmationIntent,
    classify_confirmation_intent,
};
use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient};
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::verifier::UiFrameSnapshot;
use jarvis_hotkey_abort::SharedAbortLatch;
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, Modifier, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay};
use serde_json::json;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Default)]
struct RecordingTransport {
    calls: Arc<Mutex<Vec<McpToolCall>>>,
    snapshot_reply: Option<String>,
    window_reply: Option<String>,
}

impl McpTransport for RecordingTransport {
    fn list_tools<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + 'a>> {
        Box::pin(async {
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
        let calls = Arc::clone(&self.calls);
        let snap = self.snapshot_reply.clone();
        let win = self.window_reply.clone();
        let call_owned = call.clone();
        Box::pin(async move {
            calls.lock().expect("lock calls").push(call_owned.clone());
            let payload = match call_owned.tool.as_str() {
                "browser_snapshot" => json!({
                    "snapshot": snap.unwrap_or_else(|| "[1] button \"Next\"".to_string()),
                    "url": "https://example.com/checkout",
                    "tab_id": "tab-42"
                }),
                "desktop_observe" => json!({
                    "active_window": win.unwrap_or_else(|| "Checkout - Browser".to_string())
                }),
                _ => json!({ "ok": true, "tool": call_owned.tool }),
            };
            Ok(McpToolOutput {
                text: payload.to_string(),
                is_error: false,
            })
        })
    }
}

#[derive(Debug)]
struct QueueStt {
    responses: Mutex<VecDeque<String>>,
}

impl QueueStt {
    fn new(items: Vec<&str>) -> Self {
        Self {
            responses: Mutex::new(items.into_iter().map(str::to_string).collect()),
        }
    }
}

impl SttBackend for QueueStt {
    fn profile(&self) -> ModelProfile {
        ModelProfile::MoonshineBaseEnInt8
    }

    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String> {
        if pcm_i16.is_empty() {
            return Ok(TranscriptEvent::Cancelled);
        }
        let next = self
            .responses
            .lock()
            .expect("lock stt")
            .pop_front()
            .unwrap_or_default();
        if next.is_empty() {
            Ok(TranscriptEvent::Cancelled)
        } else {
            Ok(TranscriptEvent::Final(next))
        }
    }
}

#[derive(Debug)]
struct StaticL2Planner {
    plan: Vec<McpToolCall>,
    calls: Arc<AtomicUsize>,
}

impl L2RilPlanner for StaticL2Planner {
    fn plan_ril<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _abort_signal: &'a jarvis_hotkey_abort::AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<McpToolCall>, String>> + Send + 'a>> {
        let plan = self.plan.clone();
        let calls = Arc::clone(&self.calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(plan)
        })
    }
}

type TestPipeline =
    LiveVoicePipeline<VirtualHotkeyDriver, ScriptedMicSource, QueueStt, RecordingTransport>;

fn push_ptt_utterance(pipeline: &mut TestPipeline, now: Instant) {
    pipeline.hotkey_driver_mut().push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: true,
        is_repeat: false,
        at: now,
    });
    pipeline.hotkey_driver_mut().push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: false,
        is_repeat: false,
        at: now + Duration::from_millis(80),
    });
    pipeline
        .mic_mut()
        .push_frame(PcmFrame::from_mono_i16(vec![4_000_i16; 320], 16_000));
    pipeline
        .mic_mut()
        .push_frame(PcmFrame::from_mono_i16(vec![0_i16; 320], 16_000));
}

fn build_pipeline(
    stt_queue: Vec<&str>,
) -> (TestPipeline, Arc<Mutex<Vec<McpToolCall>>>, SharedAbortLatch) {
    let shared_latch = SharedAbortLatch::new(Duration::from_millis(400));
    let transport = RecordingTransport::default();
    let calls = Arc::clone(&transport.calls);
    let hud_layout = HudLayout::new(
        ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        320,
        44,
        16,
        HudAnchor::TopCenter,
    );
    let hud = ManagedHudOverlay::new(hud_layout, DpiScale::default());
    let orchestrator = JarvisOrchestrator::with_shared_abort_latch(
        transport,
        hud,
        OrchestratorConfig::default(),
        shared_latch.clone(),
    );
    let binding = HotkeyBinding::parse("ctrl+space").expect("binding");
    let router = GlobalHotkeyRouter::with_shared_latch(binding, shared_latch.clone());
    let stt = StreamingSttSession::new(
        QueueStt::new(stt_queue),
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )
    .expect("stt session");
    let mic = ScriptedMicSource::new("test-mic", AudioCaptureConfig::default(), Vec::new());
    let driver = VirtualHotkeyDriver::default();
    let pipeline = LiveVoicePipeline::new(
        driver,
        router,
        mic,
        stt,
        orchestrator,
        LiveSessionConfig::default(),
    );
    (pipeline, calls, shared_latch)
}

#[tokio::test]
async fn daemon_voice_confirmation_approves_on_final_confirm_and_rejects_partial_or_focus_shift_or_expiry()
 {
    assert_eq!(
        classify_confirmation_intent("confirm pay", "confirm pay", true),
        VoiceConfirmationIntent::Approve
    );
    assert_eq!(
        classify_confirmation_intent("  Confirm Pay! ", "confirm pay", true),
        VoiceConfirmationIntent::Approve
    );
    assert_eq!(
        classify_confirmation_intent("confirm pay", "confirm pay", false),
        VoiceConfirmationIntent::Unrelated
    );
    assert_eq!(
        classify_confirmation_intent("yes", "confirm pay", true),
        VoiceConfirmationIntent::Unrelated
    );
    assert_eq!(
        classify_confirmation_intent("never mind", "confirm pay", true),
        VoiceConfirmationIntent::Deny
    );
    assert_eq!(
        classify_confirmation_intent("scroll down", "confirm pay", true),
        VoiceConfirmationIntent::Unrelated
    );

    let (pipeline, calls, _latch) = build_pipeline(vec![
        "click Pay",
        "confirm pay",
        "click Pay",
        "confirm pay",
        "click Pay",
        "cancel",
        "click Pay",
        "confirm pay",
        "confirm pay",
    ]);
    let cfg = DaemonConfig::new(5_000, 4).expect("valid daemon config");
    let mut daemon = JarvisDaemon::new(pipeline, NoopL2RilPlanner, cfg);
    let snap = "[1] button \"Pay\" checkout total $42.00";
    let base = Instant::now();
    let seq = Arc::new(AtomicUsize::new(100));

    let make_post = |win: &'static str, seq: Arc<AtomicUsize>, t: u64| {
        move || {
            let n = seq.fetch_add(1, Ordering::SeqCst) as u64;
            UiFrameSnapshot {
                frame_seq: n,
                captured_at_ms: t + 20,
                active_window: win.to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: format!("post-{n}"),
            }
        }
    };

    // 1. Trigger confirmation, then shift focus -> must expire fail-closed.
    push_ptt_utterance(daemon.pipeline_mut(), base);
    let r1 = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            1_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 1_000),
        )
        .await
        .expect("tick 1");
    assert!(matches!(
        r1,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    assert!(calls.lock().expect("calls").is_empty());

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(1));
    let r1_shift = daemon
        .step_tick(
            "Settings - Browser",
            snap,
            1_500,
            make_post("Settings - Browser", Arc::clone(&seq), 1_500),
        )
        .await
        .expect("tick 1 shift");
    assert!(matches!(
        r1_shift,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls.lock().expect("calls").is_empty());

    // 2. Trigger confirmation, then exceed TTL -> must expire fail-closed.
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(2));
    let r2 = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            2_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 2_000),
        )
        .await
        .expect("tick 2");
    assert!(matches!(
        r2,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(9));
    let r2_exp = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            7_500,
            make_post("Checkout - Browser", Arc::clone(&seq), 7_500),
        )
        .await
        .expect("tick 2 expire");
    assert!(matches!(
        r2_exp,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls.lock().expect("calls").is_empty());

    // 3. Trigger confirmation, then say "cancel" -> denied, zero calls.
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(10));
    let _ = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            10_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 10_000),
        )
        .await
        .expect("tick 3");

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(11));
    let r3_deny = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            11_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 11_000),
        )
        .await
        .expect("tick 3 deny");
    assert!(matches!(r3_deny, DaemonTurnOutcome::ConfirmationDenied));
    assert!(calls.lock().expect("calls").is_empty());

    // 4. Trigger confirmation, then say "yes" within TTL & same window -> executes once!
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(12));
    let _ = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            12_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 12_000),
        )
        .await
        .expect("tick 4");

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(13));
    let r4_ok = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            13_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 13_000),
        )
        .await
        .expect("tick 4 approve");
    assert!(matches!(r4_ok, DaemonTurnOutcome::Executed { .. }));
    assert_eq!(calls.lock().expect("calls").len(), 1);

    // 5. Repeating "yes" after consumption must NOT replay the click.
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(14));
    let _ = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            14_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 14_000),
        )
        .await
        .expect("tick 5");
    assert_eq!(calls.lock().expect("calls").len(), 1);
    assert_eq!(daemon.metrics().confirmations_expired, 2);
    assert_eq!(daemon.metrics().confirmations_denied, 1);
    assert_eq!(daemon.metrics().confirmations_approved, 1);
}

#[tokio::test]
async fn daemon_streams_live_l2_ril_fallback_with_redacted_snapshot_and_safety_gates() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured_body = Arc::new(Mutex::new(String::new()));
    let captured_body_srv = Arc::clone(&captured_body);

    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        let mut buf = vec![0u8; 8192];
        let n = socket.read(&mut buf).await.expect("read");
        let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
        *captured_body_srv.lock().expect("body") = req_str;

        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"s down 400\\n\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"c 2\\n\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse.len(),
            sse
        );
        socket.write_all(resp.as_bytes()).await.expect("write");
    });

    let mut l2_cfg = L2ClientConfig::new(
        format!("http://{addr}/v1/chat/completions"),
        "test-l2-model",
    )
    .expect("l2 cfg");
    l2_cfg.api_key = Some("sk-demo-key-123".to_string());
    let l2_client = L2LiveClient::connect(l2_cfg).await.expect("connect L2");
    let planner = LiveL2RilPlanner::new(l2_client);

    let (pipeline, calls, _latch) = build_pipeline(vec!["review the summary and advance"]);
    let mut daemon = JarvisDaemon::new(pipeline, planner, DaemonConfig::default());

    let raw_snap = "[1] textbox \"Password\" value=\"SuperSecretPass99!\"\n[2] button \"Next\"";
    push_ptt_utterance(daemon.pipeline_mut(), Instant::now());
    let seq = Arc::new(AtomicUsize::new(10));
    let out = daemon
        .step_tick("Docs - Browser", raw_snap, 5_000, || {
            let n = seq.fetch_add(1, Ordering::SeqCst) as u64;
            UiFrameSnapshot {
                frame_seq: n,
                captured_at_ms: 5_020,
                active_window: "Docs - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: format!("after-{n}"),
            }
        })
        .await
        .expect("l2 tick");

    server.await.expect("server join");

    assert!(matches!(
        out,
        DaemonTurnOutcome::L2Executed { steps: 2, .. }
    ));
    assert_eq!(daemon.metrics().l2_executed, 2);
    assert_eq!(calls.lock().expect("calls").len(), 2);

    let req_body = captured_body.lock().expect("captured").clone();
    assert!(
        !req_body.contains("SuperSecretPass99!"),
        "L2 request must NEVER leak unredacted password field"
    );
}

#[tokio::test]
async fn daemon_l2_fallback_halts_fail_closed_on_blocked_action_or_confirmation_or_action_cap() {
    // A: Destructive L2 action blocks and halts remaining steps.
    let plan_a = vec![
        McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        },
        McpToolCall {
            tool: "shell_exec".to_string(),
            arguments: json!({"command": "rm -rf /"}),
        },
        McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "up", "amount": 200}),
        },
    ];
    let planner_a = StaticL2Planner {
        plan: plan_a,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let (pipeline_a, calls_a, _latch_a) = build_pipeline(vec!["clean up and scroll"]);
    let mut daemon_a = JarvisDaemon::new(pipeline_a, planner_a, DaemonConfig::default());
    push_ptt_utterance(daemon_a.pipeline_mut(), Instant::now());
    let seq = Arc::new(AtomicUsize::new(1));
    let out_a = daemon_a
        .step_tick("Docs - Browser", "[1] button \"Next\"", 1_000, || {
            let n = seq.fetch_add(1, Ordering::SeqCst) as u64;
            UiFrameSnapshot {
                frame_seq: n,
                captured_at_ms: 1_010,
                active_window: "Docs - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: format!("a-{n}"),
            }
        })
        .await
        .expect("tick a");
    assert!(matches!(out_a, DaemonTurnOutcome::Blocked { .. }));
    assert_eq!(
        calls_a.lock().expect("calls_a").len(),
        1,
        "step 1 ran, step 2 blocked, step 3 must not execute"
    );

    // B: Action cap rejects runaway L2 plan without executing anything.
    let plan_b: Vec<McpToolCall> = (0..10)
        .map(|_| McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 100}),
        })
        .collect();
    let planner_b = StaticL2Planner {
        plan: plan_b,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let (pipeline_b, calls_b, _latch_b) = build_pipeline(vec!["keep scrolling forever"]);
    let cfg_b = DaemonConfig::new(15_000, 3).expect("cfg_b");
    let mut daemon_b = JarvisDaemon::new(pipeline_b, planner_b, cfg_b);
    push_ptt_utterance(daemon_b.pipeline_mut(), Instant::now());
    let out_b = daemon_b
        .step_tick("Docs - Browser", "[1] button \"Next\"", 2_000, || {
            UiFrameSnapshot {
                frame_seq: 9,
                captured_at_ms: 2_010,
                active_window: "Docs - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: "b-9".to_string(),
            }
        })
        .await
        .expect("tick b");
    assert!(matches!(out_b, DaemonTurnOutcome::Blocked { .. }));
    assert!(calls_b.lock().expect("calls_b").is_empty());

    // C: L2-planned irreversible click requires voice confirmation and executes only after "confirm".
    let plan_c = vec![McpToolCall {
        tool: "browser_act".to_string(),
        arguments: json!({"action": "click", "index": 1}),
    }];
    let planner_c = StaticL2Planner {
        plan: plan_c,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let (pipeline_c, calls_c, _latch_c) =
        build_pipeline(vec!["remove my old account", "confirm delete"]);
    let mut daemon_c = JarvisDaemon::new(pipeline_c, planner_c, DaemonConfig::default());
    let t0 = Instant::now();
    push_ptt_utterance(daemon_c.pipeline_mut(), t0);
    let out_c1 = daemon_c
        .step_tick(
            "Settings - Browser",
            "[1] button \"Delete Account\"",
            3_000,
            || UiFrameSnapshot {
                frame_seq: 20,
                captured_at_ms: 3_010,
                active_window: "Settings - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: "c-20".to_string(),
            },
        )
        .await
        .expect("tick c1");
    assert!(matches!(
        out_c1,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    assert!(calls_c.lock().expect("calls_c").is_empty());

    push_ptt_utterance(daemon_c.pipeline_mut(), t0 + Duration::from_secs(1));
    let out_c2 = daemon_c
        .step_tick(
            "Settings - Browser",
            "[1] button \"Delete Account\"",
            4_000,
            || UiFrameSnapshot {
                frame_seq: 21,
                captured_at_ms: 4_010,
                active_window: "Settings - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: "c-21".to_string(),
            },
        )
        .await
        .expect("tick c2");
    assert!(matches!(out_c2, DaemonTurnOutcome::Executed { .. }));
    assert_eq!(calls_c.lock().expect("calls_c").len(), 1);
    assert_eq!(daemon_c.metrics().confirmations_approved, 1);
}

#[tokio::test]
async fn daemon_config_validation_abort_and_graceful_shutdown() {
    assert!(DaemonConfig::new(0, 4).is_err());
    assert!(DaemonConfig::new(60_001, 4).is_err());
    assert!(DaemonConfig::new(15_000, 0).is_err());
    assert!(DaemonConfig::new(15_000, 17).is_err());

    let l2_calls = Arc::new(AtomicUsize::new(0));
    let planner = StaticL2Planner {
        plan: vec![McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 100}),
        }],
        calls: Arc::clone(&l2_calls),
    };
    let (pipeline, _calls, latch) = build_pipeline(vec!["summarize this"]);
    let mut daemon = JarvisDaemon::new(pipeline, planner, DaemonConfig::default());

    // Double-Esc abort via shared latch must stop tick before calling L2.
    let t0 = Instant::now();
    latch.handle_event(jarvis_hotkey_abort::HotkeyEvent::EscPressed, t0);
    latch.handle_event(
        jarvis_hotkey_abort::HotkeyEvent::EscPressed,
        t0 + Duration::from_millis(120),
    );
    let out = daemon
        .step_tick("Docs - Browser", "[1] button \"Next\"", 3_000, || {
            UiFrameSnapshot {
                frame_seq: 1,
                captured_at_ms: 3_010,
                active_window: "Docs - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: "c-1".to_string(),
            }
        })
        .await
        .expect("abort tick");
    assert!(matches!(out, DaemonTurnOutcome::Aborted { .. }));
    assert_eq!(l2_calls.load(Ordering::SeqCst), 0);
    assert_eq!(daemon.metrics().aborts, 1);

    // Graceful shutdown flag halts run_bounded immediately.
    let shutdown = Arc::new(AtomicBool::new(true));
    let executed_ticks = daemon
        .run_bounded(5, Arc::clone(&shutdown), || async {
            Ok((
                "Docs - Browser".to_string(),
                "[1] button \"Next\"".to_string(),
                4_000u64,
                UiFrameSnapshot {
                    frame_seq: 2,
                    captured_at_ms: 4_010,
                    active_window: "Docs - Browser".to_string(),
                    active_tab_id: None,
                    url: None,
                    dom_hash: "c-2".to_string(),
                },
            ))
        })
        .await
        .expect("run_bounded");
    assert_eq!(executed_ticks, 0);
}

#[tokio::test]
async fn mcp_context_provider_fetches_delta_context_with_zero_vision_tokens() {
    let transport = RecordingTransport {
        calls: Arc::new(Mutex::new(Vec::new())),
        snapshot_reply: Some("[1] button \"Submit Order\"".to_string()),
        window_reply: Some("Checkout - Chrome".to_string()),
    };
    let mut provider = McpContextProvider::new(transport);
    let ctx = provider
        .capture_before(1_234)
        .await
        .expect("capture_before");
    assert_eq!(ctx.window_title, "Checkout - Chrome");
    assert!(ctx.raw_snapshot.contains("Submit Order"));
    assert_eq!(ctx.url.as_deref(), Some("https://example.com/checkout"));
    assert_eq!(ctx.active_tab_id.as_deref(), Some("tab-42"));
    assert_eq!(ctx.vision_tokens_used, 0);

    let after = provider.capture_after(1_280).await.expect("capture_after");
    assert_eq!(after.active_window, "Checkout - Chrome");
    assert_eq!(after.captured_at_ms, 1_280);
    assert_eq!(after.active_tab_id.as_deref(), Some("tab-42"));
}
