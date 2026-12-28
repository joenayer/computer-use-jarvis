use computer_use_jarvis::daemon::{
    ContextSnapshotProvider, DaemonConfig, DaemonTurnOutcome, JarvisDaemon, L2RilPlanner,
    LiveL2RilPlanner, MAX_LIVE_SNAPSHOT_BYTES, McpContextProvider, NoopL2RilPlanner, PlannedL2Step,
    VoiceConfirmationIntent, classify_confirmation_intent, snapshot_content_hash,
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
use jarvis_hud_overlay::HudState;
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
    fail_desktop_observe: bool,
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
        let fail_win = self.fail_desktop_observe;
        let call_owned = call.clone();
        Box::pin(async move {
            calls.lock().expect("lock calls").push(call_owned.clone());
            if call_owned.tool == "desktop_observe" && fail_win {
                return Err(McpError::Transport(
                    "desktop_observe unavailable".to_string(),
                ));
            }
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
    plan: Vec<PlannedL2Step>,
    calls: Arc<AtomicUsize>,
}

impl L2RilPlanner for StaticL2Planner {
    fn plan_ril<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _abort_signal: &'a jarvis_hotkey_abort::AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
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
async fn daemon_voice_confirmation_approves_on_final_confirm_and_rejects_partial_or_focus_shift_or_toctou_or_expiry()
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

    // Content hash distinguishes same-length DOM mutations.
    assert_ne!(
        snapshot_content_hash("[1] button \"Pay\" checkout total $42.00"),
        snapshot_content_hash("[1] button \"Pay\" checkout total $99.00")
    );

    let (pipeline, calls, _latch) = build_pipeline(vec![
        "click Pay",
        "confirm pay",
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
    let mutated_same_len_snap = "[1] button \"Pay\" checkout total $99.00";
    assert_eq!(snap.len(), mutated_same_len_snap.len());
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

    // 1. Trigger confirmation, then shift focus -> must expire fail-closed & reset HUD.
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
    assert_eq!(
        daemon.pipeline().hud().history().back().map(|f| &f.state),
        Some(&HudState::Idle)
    );
    assert!(calls.lock().expect("calls").is_empty());

    // 2. Trigger confirmation, then mutate same-length DOM snapshot in same window -> TOCTOU expire!
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(2));
    let r_toctou_req = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            2_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 2_000),
        )
        .await
        .expect("tick toctou req");
    assert!(matches!(
        r_toctou_req,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(3));
    let r_toctou_exp = daemon
        .step_tick(
            "Checkout - Browser",
            mutated_same_len_snap,
            2_500,
            make_post("Checkout - Browser", Arc::clone(&seq), 2_500),
        )
        .await
        .expect("tick toctou expire");
    assert!(matches!(
        r_toctou_exp,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls.lock().expect("calls").is_empty());

    // 3. Trigger confirmation, then exceed TTL -> must expire fail-closed.
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(4));
    let r2 = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            3_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 3_000),
        )
        .await
        .expect("tick 3");
    assert!(matches!(
        r2,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(10));
    let r2_exp = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            8_500,
            make_post("Checkout - Browser", Arc::clone(&seq), 8_500),
        )
        .await
        .expect("tick 3 expire");
    assert!(matches!(
        r2_exp,
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls.lock().expect("calls").is_empty());

    // 4. Trigger confirmation, then say "cancel" -> denied, HUD reset to Idle, zero calls.
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(11));
    let _ = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            10_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 10_000),
        )
        .await
        .expect("tick 4");

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(12));
    let r3_deny = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            11_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 11_000),
        )
        .await
        .expect("tick 4 deny");
    assert!(matches!(r3_deny, DaemonTurnOutcome::ConfirmationDenied));
    assert_eq!(
        daemon.pipeline().hud().history().back().map(|f| &f.state),
        Some(&HudState::Idle)
    );
    assert!(calls.lock().expect("calls").is_empty());

    // 5. Trigger confirmation, then say "confirm pay" within TTL & same snapshot -> executes once!
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(13));
    let _ = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            12_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 12_000),
        )
        .await
        .expect("tick 5");

    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(14));
    let r4_ok = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            13_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 13_000),
        )
        .await
        .expect("tick 5 approve");
    assert!(matches!(r4_ok, DaemonTurnOutcome::Executed { .. }));
    assert_eq!(calls.lock().expect("calls").len(), 1);

    // 6. Repeating "confirm pay" after token consumption must NOT replay the click.
    push_ptt_utterance(daemon.pipeline_mut(), base + Duration::from_secs(15));
    let _ = daemon
        .step_tick(
            "Checkout - Browser",
            snap,
            14_000,
            make_post("Checkout - Browser", Arc::clone(&seq), 14_000),
        )
        .await
        .expect("tick 6");
    assert_eq!(calls.lock().expect("calls").len(), 1);
    assert_eq!(daemon.metrics().confirmations_expired, 3);
    assert_eq!(daemon.metrics().confirmations_denied, 1);
    assert_eq!(daemon.metrics().confirmations_approved, 1);
}

#[tokio::test]
async fn daemon_streams_live_l2_ril_fallback_with_redacted_snapshot_and_custom_mask_patterns() {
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
    let planner =
        LiveL2RilPlanner::with_mask_patterns(l2_client, vec!["INTERNAL-CODE-7788".to_string()]);

    let (pipeline, calls, _latch) = build_pipeline(vec!["review the summary and advance"]);
    let mut daemon = JarvisDaemon::new(pipeline, planner, DaemonConfig::default());

    let raw_snap = "[1] textbox \"Password\" value=\"SuperSecretPass99!\" INTERNAL-CODE-7788\n[2] button \"Next\"";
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
    assert!(
        !req_body.contains("INTERNAL-CODE-7788"),
        "L2 request must apply custom_mask_patterns"
    );
}

#[tokio::test]
async fn daemon_l2_fallback_halts_fail_closed_on_blocked_ungrounded_confirmation_and_cap() {
    // A: Destructive L2 action blocks and halts remaining steps.
    let plan_a = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "shell_exec".to_string(),
            arguments: json!({"command": "rm -rf /"}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "up", "amount": 200}),
        }),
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
        0,
        "pre-scan blocks entire L2 plan before executing step 1"
    );

    // B: Action cap rejects runaway L2 plan without executing anything.
    let plan_b: Vec<PlannedL2Step> = (0..10)
        .map(|_| {
            PlannedL2Step::compiled(McpToolCall {
                tool: "browser_act".to_string(),
                arguments: json!({"action": "scroll", "direction": "down", "amount": 100}),
            })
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

    // C: Ungrounded L2 click targeting index [99] absent from controls fails closed.
    let plan_ungrounded = vec![PlannedL2Step::compiled(McpToolCall {
        tool: "browser_act".to_string(),
        arguments: json!({"action": "click", "index": 99}),
    })];
    let planner_ungrounded = StaticL2Planner {
        plan: plan_ungrounded,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let (pipeline_u, calls_u, _latch_u) = build_pipeline(vec!["click the phantom button"]);
    let mut daemon_u = JarvisDaemon::new(pipeline_u, planner_ungrounded, DaemonConfig::default());
    push_ptt_utterance(daemon_u.pipeline_mut(), Instant::now());
    let out_u = daemon_u
        .step_tick("Docs - Browser", "[1] button \"Next\"", 2_500, || {
            UiFrameSnapshot {
                frame_seq: 11,
                captured_at_ms: 2_510,
                active_window: "Docs - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: "u-11".to_string(),
            }
        })
        .await
        .expect("tick ungrounded");
    assert!(matches!(out_u, DaemonTurnOutcome::Blocked { .. }));
    assert!(calls_u.lock().expect("calls_u").is_empty());

    // D: force_confirmation on a benign-looking step cannot be silently downgraded to Allow.
    let plan_forced = vec![PlannedL2Step::require_confirmation(McpToolCall {
        tool: "browser_act".to_string(),
        arguments: json!({"action": "scroll", "direction": "down", "amount": 100}),
    })];
    let planner_forced = StaticL2Planner {
        plan: plan_forced,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let (pipeline_f, calls_f, _latch_f) = build_pipeline(vec!["scroll carefully"]);
    let mut daemon_f = JarvisDaemon::new(pipeline_f, planner_forced, DaemonConfig::default());
    push_ptt_utterance(daemon_f.pipeline_mut(), Instant::now());
    let out_f = daemon_f
        .step_tick("Docs - Browser", "[1] button \"Next\"", 2_700, || {
            UiFrameSnapshot {
                frame_seq: 12,
                captured_at_ms: 2_710,
                active_window: "Docs - Browser".to_string(),
                active_tab_id: None,
                url: None,
                dom_hash: "f-12".to_string(),
            }
        })
        .await
        .expect("tick forced");
    assert!(matches!(out_f, DaemonTurnOutcome::Blocked { .. }));
    assert!(calls_f.lock().expect("calls_f").is_empty());

    // E: L2-planned irreversible click requires voice confirmation and executes only after "confirm delete".
    let plan_c = vec![PlannedL2Step::require_confirmation(McpToolCall {
        tool: "browser_act".to_string(),
        arguments: json!({"action": "click", "index": 1}),
    })];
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
async fn daemon_config_validation_mid_plan_abort_receipt_and_run_bounded_stop() {
    assert!(DaemonConfig::new(0, 4).is_err());
    assert!(DaemonConfig::new(60_001, 4).is_err());
    assert!(DaemonConfig::new(15_000, 0).is_err());
    assert!(DaemonConfig::new(15_000, 17).is_err());

    // Mid-plan abort: step 0 executes, post_capture triggers double-Esc, step 1 & step 2
    // must BOTH appear in the returned StopReceipt.queued!
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 100}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_tabs".to_string(),
            arguments: json!({"action": "new"}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "desktop_observe".to_string(),
            arguments: json!({"mode": "active_window"}),
        }),
    ];
    let planner = StaticL2Planner {
        plan,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let (pipeline, _calls, latch) = build_pipeline(vec!["scroll and open a tab"]);
    let mut daemon = JarvisDaemon::new(pipeline, planner, DaemonConfig::default());
    push_ptt_utterance(daemon.pipeline_mut(), Instant::now());
    let latch_for_post = latch.clone();
    let out = daemon
        .step_tick("Docs - Browser", "[1] button \"Next\"", 3_000, move || {
            let now = Instant::now();
            latch_for_post.handle_event(jarvis_hotkey_abort::HotkeyEvent::EscPressed, now);
            latch_for_post.handle_event(
                jarvis_hotkey_abort::HotkeyEvent::EscPressed,
                now + Duration::from_millis(80),
            );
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
        .expect("mid-plan abort tick");
    match out {
        DaemonTurnOutcome::Aborted { receipt } => {
            assert!(
                receipt.queued.iter().any(|q| q.contains("browser_tabs")),
                "StopReceipt must include aborted step: {:?}",
                receipt.queued
            );
            assert!(
                receipt.queued.iter().any(|q| q.contains("desktop_observe")),
                "StopReceipt must include remaining queued steps before build_stop_receipt: {:?}",
                receipt.queued
            );
        }
        other => panic!("expected Aborted with StopReceipt, got {other:?}"),
    }
    assert_eq!(daemon.metrics().aborts, 1);

    // run_bounded must break immediately on Aborted (only 1 tick executed out of 5).
    let shutdown = Arc::new(AtomicBool::new(false));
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
        .expect("run_bounded abort break");
    assert_eq!(executed_ticks, 1);

    // Graceful shutdown toggled during next_context().await halts before step_tick.
    let shutdown2 = Arc::new(AtomicBool::new(false));
    let shutdown2_inner = Arc::clone(&shutdown2);
    let executed_ticks2 = daemon
        .run_bounded(5, shutdown2, move || {
            let flag = Arc::clone(&shutdown2_inner);
            async move {
                flag.store(true, Ordering::Release);
                Ok((
                    "Docs - Browser".to_string(),
                    "[1] button \"Next\"".to_string(),
                    5_000u64,
                    UiFrameSnapshot {
                        frame_seq: 3,
                        captured_at_ms: 5_010,
                        active_window: "Docs - Browser".to_string(),
                        active_tab_id: None,
                        url: None,
                        dom_hash: "c-3".to_string(),
                    },
                ))
            }
        })
        .await
        .expect("run_bounded post-await shutdown");
    assert_eq!(executed_ticks2, 0);
}

#[tokio::test]
async fn mcp_context_provider_fetches_delta_context_and_fails_closed_on_focus_or_size() {
    let transport = RecordingTransport {
        calls: Arc::new(Mutex::new(Vec::new())),
        snapshot_reply: Some("[1] button \"Submit Order\"".to_string()),
        window_reply: Some("Checkout - Chrome".to_string()),
        fail_desktop_observe: false,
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
    assert!(after.dom_hash.starts_with("fnv1a64:"));

    // Failing desktop_observe must fail closed (never silently fall back to "Active Window").
    let bad_focus = RecordingTransport {
        calls: Arc::new(Mutex::new(Vec::new())),
        snapshot_reply: Some("[1] button \"Pay\"".to_string()),
        window_reply: None,
        fail_desktop_observe: true,
    };
    let mut bad_provider = McpContextProvider::new(bad_focus);
    assert!(bad_provider.capture_before(2_000).await.is_err());

    // Oversized snapshot must fail closed.
    let huge = RecordingTransport {
        calls: Arc::new(Mutex::new(Vec::new())),
        snapshot_reply: Some("x".repeat(MAX_LIVE_SNAPSHOT_BYTES + 1)),
        window_reply: Some("Docs - Chrome".to_string()),
        fail_desktop_observe: false,
    };
    let mut huge_provider = McpContextProvider::new(huge);
    assert!(huge_provider.capture_before(3_000).await.is_err());
}
