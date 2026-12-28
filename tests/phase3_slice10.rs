//! Phase 3 Slice 10 integration tests:
//! - Live mid-task voice steering (`VoiceSteerQueue`, `JarvisDaemon::steer_handle`,
//!   `DaemonTurnOutcome::Steered`, `DaemonMetrics::mid_task_steers`)
//! - Multilingual mid-task barge-in abort with full `StopReceipt.queued`
//! - Steer depth cap (`DEFAULT_MAX_STEERS_PER_TURN`) and safety-gate preservation
//! - Multi-step L2 atomic confirmation pre-scan (0 partial side effects before approval)
//!   and full-plan continuation on voice confirmation

use computer_use_jarvis::daemon::{
    ContextSnapshotProvider, DEFAULT_MAX_STEERS_PER_TURN, DaemonConfig, DaemonTurnOutcome,
    JarvisDaemon, L2RilPlanner, LiveContextSnapshot, MAX_STEER_QUEUE, MAX_STEER_UTTERANCE_BYTES,
    PlannedL2Step, VoiceSteerQueue,
};
use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{
    JarvisOrchestrator, OrchestratorConfig, PostCaptureFuture,
};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::verifier::UiFrameSnapshot;
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, Modifier, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::{AbortSignal, SharedAbortLatch};
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay};
use serde_json::json;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
        Box::pin(async move { Ok(vec!["browser_act".to_string()]) })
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
    JarvisDaemon<VirtualHotkeyDriver, ScriptedMicSource, QueueSttBackend, RecordingTransport, P>;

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

fn build_daemon<P: L2RilPlanner>(
    utterances: &[&str],
    planner: P,
) -> (TestDaemon<P>, Arc<Mutex<Vec<McpToolCall>>>) {
    let driver = VirtualHotkeyDriver::default();
    let audio = ScriptedMicSource::new("test-mic", AudioCaptureConfig::default(), Vec::new());
    let stt_backend = QueueSttBackend::new(utterances);
    let stt_session = StreamingSttSession::new(
        stt_backend,
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )
    .expect("stt session");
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
    (daemon, calls)
}

#[test]
fn voice_steer_queue_bounds_sanitizes_and_fails_closed() {
    let q = VoiceSteerQueue::new();
    assert!(q.is_empty());
    assert!(q.push("   ").is_err(), "blank steer must be rejected");
    assert!(
        q.push("click\nBilling").is_err(),
        "newline control char must be rejected"
    );
    assert!(
        q.push("\tclick Save").is_err(),
        "leading control char must be rejected before trim"
    );
    let oversized = "a".repeat(MAX_STEER_UTTERANCE_BYTES + 1);
    assert!(
        q.push(&oversized).is_err(),
        "oversized steer utterance must fail closed"
    );
    let padded_oversized = format!("{}a", " ".repeat(MAX_STEER_UTTERANCE_BYTES));
    assert!(
        q.push(&padded_oversized).is_err(),
        "whitespace-padded oversized raw input must fail closed before trim"
    );

    for i in 0..MAX_STEER_QUEUE {
        q.push(format!("  steer {i}  "))
            .expect("within queue capacity");
    }
    assert_eq!(q.len(), MAX_STEER_QUEUE);
    assert!(q.push("overflow").is_err(), "full queue must fail closed");
    assert_eq!(q.pop().as_deref(), Some("steer 0"));
    q.clear();
    assert!(q.is_empty());
}

#[tokio::test]
async fn mid_task_voice_steering_redirects_multi_step_l2_plan_without_executing_stale_steps() {
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "click", "index": 2}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        }),
    ];
    let (mut daemon, calls) =
        build_daemon(&["review my account details"], StaticPlanL2 { steps: plan });
    let steer = daemon.steer_handle();

    let ctx = LiveContextSnapshot {
        window_title: "Chromium - Portal".to_string(),
        raw_snapshot: "[1] button \"Billing\"\n[2] button \"Old Target\"".to_string(),
        url: Some("https://app.example.com/portal".to_string()),
        active_tab_id: Some("tab-portal".to_string()),
        captured_at_ms: 2_000,
        vision_tokens_used: 0,
    };

    let post_calls = Arc::new(AtomicUsize::new(0));
    let post_calls_cb = Arc::clone(&post_calls);
    let out = daemon
        .step_tick_with_context(&ctx, || {
            let n = post_calls_cb.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                // Live user voice arrives mid-task right after step 0 completes!
                steer
                    .push("click Billing")
                    .expect("push live mid-task steer");
            }
            UiFrameSnapshot {
                frame_seq: 100 + n as u64,
                captured_at_ms: 2_000 + (n as u64) * 20,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000000{n:02}"),
            }
        })
        .await
        .expect("steered tick");

    match out {
        DaemonTurnOutcome::Steered {
            steps_completed_before_steer,
            steer_utterance,
            outcome,
        } => {
            assert_eq!(steps_completed_before_steer, 1);
            assert_eq!(steer_utterance, "click Billing");
            assert!(
                matches!(
                    *outcome,
                    DaemonTurnOutcome::Executed { ref layer, .. } if layer == "L1"
                ),
                "expected L1 Executed inner outcome, got {outcome:?}"
            );
        }
        other => panic!("expected DaemonTurnOutcome::Steered, got {other:?}"),
    }

    assert_eq!(daemon.metrics().mid_task_steers, 1);
    let recorded = calls.lock().expect("calls");
    assert_eq!(
        recorded.len(),
        2,
        "stale steps 1 & 2 must NOT execute after mid-task steer"
    );
    assert_eq!(recorded[0].arguments["action"], "scroll");
    assert_eq!(recorded[1].arguments["action"], "click");
    assert_eq!(recorded[1].arguments["index"], 1);
}

#[tokio::test]
async fn mid_task_voice_steering_barge_in_aborts_and_records_remaining_l2_steps_in_stop_receipt() {
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "click", "index": 1}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "up", "amount": 200}),
        }),
    ];
    let (mut daemon, calls) = build_daemon(
        &["navigate through dashboard"],
        StaticPlanL2 { steps: plan },
    );
    let steer = daemon.steer_handle();

    let ctx = LiveContextSnapshot {
        window_title: "Chromium - Portal".to_string(),
        raw_snapshot: "[1] button \"Billing\"".to_string(),
        url: Some("https://app.example.com/portal".to_string()),
        active_tab_id: Some("tab-portal".to_string()),
        captured_at_ms: 2_500,
        vision_tokens_used: 0,
    };

    let post_calls = Arc::new(AtomicUsize::new(0));
    let post_calls_cb = Arc::clone(&post_calls);
    let out = daemon
        .step_tick_with_context(&ctx, || {
            let n = post_calls_cb.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                steer.push("parar").expect("push multilingual barge-in");
            }
            UiFrameSnapshot {
                frame_seq: 200 + n as u64,
                captured_at_ms: 2_500 + (n as u64) * 20,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000001{n:02}"),
            }
        })
        .await
        .expect("aborted tick");

    match out {
        DaemonTurnOutcome::Aborted { receipt } => {
            assert_eq!(
                receipt.queued,
                vec!["browser_act".to_string(), "browser_act".to_string()],
                "remaining 2 unexecuted L2 steps must appear in StopReceipt.queued"
            );
        }
        other => panic!("expected DaemonTurnOutcome::Aborted, got {other:?}"),
    }
    assert_eq!(daemon.metrics().aborts, 1);
    assert_eq!(calls.lock().expect("calls").len(), 1);
}

#[tokio::test]
async fn mid_task_voice_steering_enforces_depth_limit_and_safety_gates() {
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "up", "amount": 200}),
        }),
    ];

    // Case A: Steer targeting irreversible "Pay" button MUST still require confirmation.
    let (mut daemon_a, calls_a) = build_daemon(
        &["inspect invoice"],
        StaticPlanL2 {
            steps: plan.clone(),
        },
    );
    let steer_a = daemon_a.steer_handle();
    let ctx_a = LiveContextSnapshot {
        window_title: "Chromium - Checkout".to_string(),
        raw_snapshot: "[1] button \"Pay\"".to_string(),
        url: Some("https://shop.example.com/pay".to_string()),
        active_tab_id: Some("tab-pay".to_string()),
        captured_at_ms: 3_000,
        vision_tokens_used: 0,
    };
    let n_a = Arc::new(AtomicUsize::new(0));
    let n_a_cb = Arc::clone(&n_a);
    let out_a = daemon_a
        .step_tick_with_context(&ctx_a, || {
            let n = n_a_cb.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                steer_a.push("click Pay").expect("push pay steer");
            }
            UiFrameSnapshot {
                frame_seq: 300 + n as u64,
                captured_at_ms: 3_000 + (n as u64) * 20,
                active_window: ctx_a.window_title.clone(),
                active_tab_id: ctx_a.active_tab_id.clone(),
                url: ctx_a.url.clone(),
                dom_hash: format!("fnv1a64:00000000000002{n:02}"),
            }
        })
        .await
        .expect("steer safety tick");

    match out_a {
        DaemonTurnOutcome::Steered { outcome, .. } => {
            assert!(
                matches!(
                    *outcome,
                    DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
                ),
                "irreversible steer must require voice confirmation, got {outcome:?}"
            );
        }
        other => panic!("expected Steered -> AwaitingVoiceConfirmation, got {other:?}"),
    }
    assert!(daemon_a.has_pending_confirmation());
    assert_eq!(
        calls_a.lock().expect("calls_a").len(),
        1,
        "Pay button must NOT execute without confirmation"
    );

    // Case B: Steer depth cap prevents infinite mid-task steer recursion.
    let (mut daemon_b, _calls_b) = build_daemon(&["start workflow"], StaticPlanL2 { steps: plan });
    let steer_b = daemon_b.steer_handle();
    let n_b = Arc::new(AtomicUsize::new(0));
    let n_b_cb = Arc::clone(&n_b);
    let out_b = daemon_b
        .step_tick_with_context(&ctx_a, || {
            let n = n_b_cb.fetch_add(1, Ordering::SeqCst) + 1;
            if n <= DEFAULT_MAX_STEERS_PER_TURN + 2 {
                let _ = steer_b.push("keep redirecting workflow");
            }
            UiFrameSnapshot {
                frame_seq: 400 + n as u64,
                captured_at_ms: 3_500 + (n as u64) * 20,
                active_window: ctx_a.window_title.clone(),
                active_tab_id: ctx_a.active_tab_id.clone(),
                url: ctx_a.url.clone(),
                dom_hash: format!("fnv1a64:00000000000003{n:02}"),
            }
        })
        .await
        .expect("steer depth tick");

    fn innermost_outcome(out: &DaemonTurnOutcome) -> &DaemonTurnOutcome {
        match out {
            DaemonTurnOutcome::Steered { outcome, .. } => innermost_outcome(outcome),
            other => other,
        }
    }
    assert!(
        matches!(innermost_outcome(&out_b), DaemonTurnOutcome::Blocked { .. }),
        "exceeding DEFAULT_MAX_STEERS_PER_TURN must fail closed with Blocked, got {out_b:?}"
    );
    assert_eq!(
        daemon_b.metrics().mid_task_steers,
        DEFAULT_MAX_STEERS_PER_TURN as u64
    );
}

#[tokio::test]
async fn multi_step_l2_atomic_confirmation_prevents_partial_side_effects_and_runs_full_plan_on_approve()
 {
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 200}),
        }),
        PlannedL2Step::require_confirmation(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "click", "index": 1}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "up", "amount": 200}),
        }),
    ];

    let ctx = LiveContextSnapshot {
        window_title: "Chromium - Checkout".to_string(),
        raw_snapshot: "[1] button \"Pay\"".to_string(),
        url: Some("https://shop.example.com/pay".to_string()),
        active_tab_id: Some("tab-pay".to_string()),
        captured_at_ms: 4_000,
        vision_tokens_used: 0,
    };

    // Subcase A: Deny -> 0 partial side effects (step 0 never executed!).
    let (mut daemon_deny, calls_deny) = build_daemon(
        &["scroll and complete checkout", "cancel"],
        StaticPlanL2 {
            steps: plan.clone(),
        },
    );
    let seq_d = Arc::new(AtomicUsize::new(1));
    let seq_d_cb = Arc::clone(&seq_d);
    let out_d1 = daemon_deny
        .step_tick_with_context(&ctx, || {
            let n = seq_d_cb.fetch_add(1, Ordering::SeqCst) as u64;
            UiFrameSnapshot {
                frame_seq: 500 + n,
                captured_at_ms: 4_010 + n,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000004{n:02}"),
            }
        })
        .await
        .expect("deny tick 1");
    assert!(matches!(
        out_d1,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    assert_eq!(
        calls_deny.lock().expect("calls_deny").len(),
        0,
        "step 0 must NOT execute before step 1 is confirmed"
    );

    let mut ctx_d2 = ctx.clone();
    ctx_d2.captured_at_ms = 4_500;
    push_turn_input(
        &mut daemon_deny,
        Instant::now() + Duration::from_millis(500),
    );
    let out_d2 = daemon_deny
        .step_tick_with_context(&ctx_d2, || UiFrameSnapshot {
            frame_seq: 599,
            captured_at_ms: 4_510,
            active_window: ctx.window_title.clone(),
            active_tab_id: ctx.active_tab_id.clone(),
            url: ctx.url.clone(),
            dom_hash: "fnv1a64:00000000000004ff".to_string(),
        })
        .await
        .expect("deny tick 2");
    assert!(matches!(out_d2, DaemonTurnOutcome::ConfirmationDenied));
    assert_eq!(calls_deny.lock().expect("calls_deny").len(), 0);

    // Subcase B: Approve -> ALL 3 steps execute atomically in order!
    let (mut daemon_ok, calls_ok) = build_daemon(
        &["scroll and complete checkout", "confirm pay"],
        StaticPlanL2 { steps: plan },
    );
    let seq_ok = Arc::new(AtomicUsize::new(1));
    let seq_ok_cb = Arc::clone(&seq_ok);
    let out_ok1 = daemon_ok
        .step_tick_with_context(&ctx, || {
            let n = seq_ok_cb.fetch_add(1, Ordering::SeqCst) as u64;
            UiFrameSnapshot {
                frame_seq: 600 + n,
                captured_at_ms: 4_010 + n,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000005{n:02}"),
            }
        })
        .await
        .expect("ok tick 1");
    assert!(matches!(
        out_ok1,
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    assert_eq!(calls_ok.lock().expect("calls_ok").len(), 0);

    let mut ctx_ok2 = ctx.clone();
    ctx_ok2.captured_at_ms = 4_500;
    push_turn_input(&mut daemon_ok, Instant::now() + Duration::from_millis(500));
    let out_ok2 = daemon_ok
        .step_tick_with_context(&ctx_ok2, || {
            let n = seq_ok_cb.fetch_add(1, Ordering::SeqCst) as u64;
            UiFrameSnapshot {
                frame_seq: 650 + n,
                captured_at_ms: 4_510 + n,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000006{n:02}"),
            }
        })
        .await
        .expect("ok tick 2");
    assert!(
        matches!(out_ok2, DaemonTurnOutcome::L2Executed { steps: 3, .. }),
        "approving multi-step L2 plan must execute all 3 steps, got {out_ok2:?}"
    );
    assert_eq!(daemon_ok.metrics().confirmations_approved, 1);
    assert_eq!(daemon_ok.metrics().l2_executed, 3);
    let recorded_ok = calls_ok.lock().expect("calls_ok");
    assert_eq!(recorded_ok.len(), 3);
    assert_eq!(recorded_ok[0].arguments["direction"], "down");
    assert_eq!(recorded_ok[1].arguments["action"], "click");
    assert_eq!(recorded_ok[2].arguments["direction"], "up");
}

#[tokio::test]
async fn stale_steer_queue_is_cleared_across_turns() {
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 150}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "up", "amount": 150}),
        }),
    ];
    let (mut daemon, calls) =
        build_daemon(&["first task", "second task"], StaticPlanL2 { steps: plan });
    let steer = daemon.steer_handle();
    let ctx = LiveContextSnapshot {
        window_title: "Chromium - Portal".to_string(),
        raw_snapshot: "[1] button \"Billing\"".to_string(),
        url: Some("https://app.example.com/portal".to_string()),
        active_tab_id: Some("tab-portal".to_string()),
        captured_at_ms: 5_000,
        vision_tokens_used: 0,
    };

    // During turn 1, push TWO steers: the first redirects to L1 ("click Billing"),
    // leaving "parar" unconsumed in the queue when turn 1 finishes.
    let seq = Arc::new(AtomicUsize::new(0));
    let seq_cb = Arc::clone(&seq);
    let out1 = daemon
        .step_tick_with_context(&ctx, || {
            let n = seq_cb.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                steer.push("click Billing").expect("push steer 1");
                steer.push("parar").expect("push leftover barge-in");
            }
            UiFrameSnapshot {
                frame_seq: 700 + n as u64,
                captured_at_ms: 5_000 + (n as u64) * 20,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000007{n:02}"),
            }
        })
        .await
        .expect("turn 1");
    assert!(matches!(out1, DaemonTurnOutcome::Steered { .. }));
    assert!(
        steer.is_empty(),
        "leftover steer utterances must be cleared when turn 1 ends"
    );

    // Turn 2 must execute its full 2-step L2 plan without being aborted by leftover "parar".
    let mut ctx2 = ctx.clone();
    ctx2.captured_at_ms = 5_500;
    push_turn_input(&mut daemon, Instant::now() + Duration::from_millis(500));
    let seq2 = Arc::clone(&seq);
    let out2 = daemon
        .step_tick_with_context(&ctx2, || {
            let n = seq2.fetch_add(1, Ordering::SeqCst) + 1;
            UiFrameSnapshot {
                frame_seq: 750 + n as u64,
                captured_at_ms: 5_500 + (n as u64) * 20,
                active_window: ctx.window_title.clone(),
                active_tab_id: ctx.active_tab_id.clone(),
                url: ctx.url.clone(),
                dom_hash: format!("fnv1a64:00000000000008{n:02}"),
            }
        })
        .await
        .expect("turn 2");
    assert!(
        matches!(out2, DaemonTurnOutcome::L2Executed { steps: 2, .. }),
        "turn 2 must complete cleanly without stale steer leakage, got {out2:?}"
    );
    assert_eq!(daemon.metrics().aborts, 0);
    assert_eq!(calls.lock().expect("calls").len(), 4);
}

struct LiveDomRefreshProvider {
    steer: VoiceSteerQueue,
    post_timestamps: Arc<Mutex<Vec<u64>>>,
    post_calls: usize,
}

impl ContextSnapshotProvider for LiveDomRefreshProvider {
    fn capture_before<'a>(
        &'a mut self,
        now_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<LiveContextSnapshot, String>> + Send + 'a>> {
        Box::pin(async move {
            Ok(LiveContextSnapshot {
                window_title: "Chromium - Portal".to_string(),
                raw_snapshot: "[1] button \"Old Button\"".to_string(),
                url: Some("https://app.example.com/portal".to_string()),
                active_tab_id: Some("tab-1".to_string()),
                captured_at_ms: now_ms,
                vision_tokens_used: 0,
            })
        })
    }

    fn capture_after<'a>(
        &'a mut self,
        now_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<UiFrameSnapshot, String>> + Send + 'a>> {
        self.post_calls += 1;
        let n = self.post_calls as u64;
        Box::pin(async move {
            Ok(UiFrameSnapshot {
                frame_seq: n,
                captured_at_ms: now_ms,
                active_window: "Chromium - Portal".to_string(),
                active_tab_id: Some("tab-1".to_string()),
                url: Some("https://app.example.com/portal".to_string()),
                dom_hash: format!("fnv1a64:00000000000009{n:02}"),
            })
        })
    }

    fn capture_after_with_dom(&mut self, now_ms: u64) -> PostCaptureFuture<'_> {
        self.post_calls += 1;
        let n = self.post_calls as u64;
        self.post_timestamps.lock().expect("ts lock").push(now_ms);
        if n == 1 {
            self.steer
                .push("click Download Invoice")
                .expect("push steer targeting newly rendered control");
        }
        let fresh_dom = "[1] button \"Old Button\"\n[3] button \"Download Invoice\"".to_string();
        Box::pin(async move {
            Ok((
                UiFrameSnapshot {
                    frame_seq: n,
                    captured_at_ms: now_ms,
                    active_window: "Chromium - Portal".to_string(),
                    active_tab_id: Some("tab-1".to_string()),
                    url: Some("https://app.example.com/portal".to_string()),
                    dom_hash: format!("fnv1a64:0000000000000a{n:02}"),
                },
                Some(fresh_dom),
            ))
        })
    }
}

#[tokio::test]
async fn step_tick_live_refreshes_post_action_dom_and_monotonic_timestamps_on_mid_task_steer() {
    let plan = vec![
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "scroll", "direction": "down", "amount": 250}),
        }),
        PlannedL2Step::compiled(McpToolCall {
            tool: "browser_act".to_string(),
            arguments: json!({"action": "click", "index": 1}),
        }),
    ];
    let (mut daemon, calls) = build_daemon(&["open latest invoice"], StaticPlanL2 { steps: plan });
    let post_timestamps = Arc::new(Mutex::new(Vec::new()));
    let mut provider = LiveDomRefreshProvider {
        steer: daemon.steer_handle(),
        post_timestamps: Arc::clone(&post_timestamps),
        post_calls: 0,
    };

    let out = daemon
        .step_tick_live(&mut provider, 6_000)
        .await
        .expect("live steered tick");

    match out {
        DaemonTurnOutcome::Steered {
            steps_completed_before_steer,
            steer_utterance,
            outcome,
        } => {
            assert_eq!(steps_completed_before_steer, 1);
            assert_eq!(steer_utterance, "click Download Invoice");
            assert!(matches!(
                *outcome,
                DaemonTurnOutcome::Executed { ref layer, .. } if layer == "L1"
            ));
        }
        other => panic!("expected Steered -> L1 Executed on fresh DOM, got {other:?}"),
    }

    let recorded = calls.lock().expect("calls");
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[1].arguments["action"], "click");
    assert_eq!(
        recorded[1].arguments["index"], 3,
        "mid-task steer must ground against newly appeared [3] Download Invoice control"
    );

    let ts = post_timestamps.lock().expect("ts");
    assert_eq!(ts.len(), 2);
    assert!(
        ts[1] > ts[0],
        "LiveContextPostCapture post_now_ms must advance monotonically: {ts:?}"
    );
}
