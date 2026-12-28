//! Phase 4 Slice 13 — L3 Compound `batch` Escalation & Fail-Closed Pre-Scan Executor.
//!
//! Strict RED -> GREEN TDD integration tests verifying:
//! 1. L3 JSON parsing + pre-scan fail-closed rejection (oversized, empty, >32 steps,
//!    nested `batch`, `confirm_destructive: true`, destructive shell, ungrounded click).
//! 2. L3 delta prompt redaction (PII/secret scrubbing + 0 vision tokens).
//! 3. End-to-end single-call compound `batch` execution through `JarvisDaemon` + HUD.
//! 4. Atomic confirmation gating when any step in an L3 compound batch is irreversible.
//! 5. Double-Esc abort during L3 escalation + backward-compatible `NoopL3BatchPlanner` fallback.

use computer_use_jarvis::daemon::{
    DaemonConfig, DaemonTurnOutcome, JarvisDaemon, L3BatchPlanner, LiveContextSnapshot,
    NoopL2RilPlanner,
};
use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::grounding::parse_snapshot_controls;
use jarvis_context_router_mcp::l3_batch::{
    L3BatchPlan, L3BatchPreScan, MAX_L3_BATCH_STEPS, MAX_L3_RESPONSE_BYTES, build_l3_delta_prompt,
    compile_verified_l3_batch, parse_l3_batch_json,
};
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::safety::IrreversibleCategory;
use jarvis_context_router_mcp::verifier::UiFrameSnapshot;
use jarvis_context_router_mcp::{DeltaContext, McpToolCall};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, Modifier, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::{AbortSignal, SharedAbortLatch};
use jarvis_hud_overlay::HudState;
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay};
use serde_json::json;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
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

struct StaticL3Planner {
    plan: Option<L3BatchPlan>,
}

impl L3BatchPlanner for StaticL3Planner {
    fn plan_batch<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _delta: &'a DeltaContext,
        abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Option<L3BatchPlan>, String>> + Send + 'a>> {
        let plan = self.plan.clone();
        let aborted = abort_signal.is_aborted();
        Box::pin(async move {
            if aborted {
                return Err("aborted".to_string());
            }
            Ok(plan)
        })
    }
}

type TestDaemon = JarvisDaemon<
    VirtualHotkeyDriver,
    ScriptedMicSource,
    QueueSttBackend,
    RecordingTransport,
    NoopL2RilPlanner,
>;

fn push_turn_input(daemon: &mut TestDaemon, at: Instant) {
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
    daemon
        .pipeline_mut()
        .mic_mut()
        .push_frame(PcmFrame::from_mono_i16(vec![4_000i16; 320], 16_000));
    daemon
        .pipeline_mut()
        .mic_mut()
        .push_frame(PcmFrame::from_mono_i16(vec![0i16; 320], 16_000));
}

fn push_double_esc(daemon: &mut TestDaemon, at: Instant) {
    for offset_ms in [0_u64, 50_u64] {
        daemon
            .pipeline_mut()
            .hotkey_driver_mut()
            .push_raw(RawKeyEvent {
                key: KeyCode::Escape,
                modifiers: Vec::new(),
                pressed: true,
                is_repeat: false,
                at: at + Duration::from_millis(offset_ms),
            });
    }
}

fn build_daemon(
    utterances: &[&str],
    l3_planner: Option<Arc<dyn L3BatchPlanner>>,
) -> (TestDaemon, Arc<Mutex<Vec<McpToolCall>>>) {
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
    let mut daemon = JarvisDaemon::new(pipeline, NoopL2RilPlanner, DaemonConfig::default());
    if let Some(planner) = l3_planner {
        daemon = daemon.with_l3_planner(planner);
    }
    (daemon, calls)
}

#[test]
fn l3_batch_parser_and_prescan_rejects_nested_batch_oversized_and_destructive_steps() {
    // 1. Oversized JSON payload rejected before parsing.
    let huge = " ".repeat(MAX_L3_RESPONSE_BYTES + 1);
    assert!(parse_l3_batch_json(&huge).is_err());

    // 2. Empty steps rejected.
    let empty = parse_l3_batch_json(r#"{"steps": []}"#).expect("valid json shape");
    let controls = parse_snapshot_controls("[1] Search\n[2] Apply Filter");
    assert!(matches!(
        compile_verified_l3_batch(&empty, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 3. Exceeding MAX_L3_BATCH_STEPS rejected.
    let too_many = L3BatchPlan {
        steps: (0..=MAX_L3_BATCH_STEPS)
            .map(|_| McpToolCall::new("browser_act", json!({"action": "scroll", "delta_y": 100})))
            .collect(),
        summary: Some("too many".to_string()),
    };
    assert!(matches!(
        compile_verified_l3_batch(&too_many, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 4. Nested batch step rejected fail-closed.
    let nested = L3BatchPlan {
        steps: vec![McpToolCall::new(
            "batch",
            json!({"steps": [{"tool": "browser_act", "arguments": {"action": "scroll"}}]}),
        )],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&nested, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 5. Destructive shell step rejected fail-closed.
    let destructive = L3BatchPlan {
        steps: vec![
            McpToolCall::new("browser_act", json!({"action": "click", "index": 1})),
            McpToolCall::new("shell_exec", json!({"command": "rm -rf /tmp/workspace"})),
        ],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&destructive, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 6. Ungrounded click index rejected fail-closed.
    let ungrounded = L3BatchPlan {
        steps: vec![McpToolCall::new(
            "browser_act",
            json!({"action": "click", "index": 99}),
        )],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&ungrounded, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 7. Valid grounded multi-step plan compiles to Ready single `batch` call.
    let raw_valid = r#"{
        "summary": "search and filter invoices",
        "steps": [
            {"tool": "browser_act", "arguments": {"action": "fill", "index": 1, "text": "Q4 invoice"}},
            {"tool": "browser_act", "arguments": {"action": "click", "index": 2}}
        ]
    }"#;
    let parsed = parse_l3_batch_json(raw_valid).expect("valid L3 JSON parses");
    match compile_verified_l3_batch(&parsed, &controls) {
        L3BatchPreScan::Ready {
            batch_call,
            step_count,
            summary,
            ..
        } => {
            assert_eq!(batch_call.tool, "batch");
            assert_eq!(step_count, 2);
            assert_eq!(summary, "search and filter invoices");
        }
        other => panic!("expected Ready, got {other:?}"),
    }
}

#[test]
fn l3_delta_prompt_redacts_secrets_and_stays_zero_vision_tokens() {
    let raw_snapshot = "[1] Email: alice@example.com\n[2] Token: sk-proj-secret1234567890abcdef";
    let delta = DeltaContext {
        tabs_summary: Some("Tab 1: Billing (Bearer eyJhbGciOiJIUzI1NiJ9.abc.def)".to_string()),
        desktop_summary: Some("Browser active".to_string()),
        snapshot_diff: Some("+ [3] Card 4111-1111-1111-1111".to_string()),
    };
    let built = build_l3_delta_prompt(
        "find the latest invoice and export csv",
        raw_snapshot,
        &delta,
        &[],
    );
    assert_eq!(built.vision_tokens, 0);
    assert!(!built.prompt.contains("sk-proj-secret1234567890abcdef"));
    assert!(!built.prompt.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(!built.prompt.contains("4111-1111-1111-1111"));
    assert!(
        built
            .prompt
            .contains("find the latest invoice and export csv")
    );
}

#[tokio::test]
async fn daemon_l3_compound_batch_executes_multi_step_workflow_in_single_mcp_call() {
    let planner = Arc::new(StaticL3Planner {
        plan: Some(L3BatchPlan {
            steps: vec![
                McpToolCall::new(
                    "browser_act",
                    json!({"action": "fill", "index": 1, "text": "Q4 invoice"}),
                ),
                McpToolCall::new("browser_act", json!({"action": "click", "index": 2})),
                McpToolCall::new("browser_act", json!({"action": "scroll", "delta_y": 240})),
            ],
            summary: Some("filter open Q4 invoices".to_string()),
        }),
    });
    let (mut daemon, calls) =
        build_daemon(&["find the Q4 invoice and filter by open"], Some(planner));
    let now = Instant::now();
    push_turn_input(&mut daemon, now);

    let ctx = LiveContextSnapshot {
        window_title: "Billing Portal".to_string(),
        raw_snapshot: "[1] Search\n[2] Apply Filter".to_string(),
        url: Some("https://example.test/invoices".to_string()),
        active_tab_id: Some("tab-1".to_string()),
        captured_at_ms: 1_000,
        vision_tokens_used: 0,
    };

    let outcome = daemon
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 99,
            captured_at_ms: 1_050,
            active_window: "Billing Portal".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            url: Some("https://example.test/invoices?filter=open".to_string()),
            dom_hash: "after-l3-batch".to_string(),
        })
        .await
        .expect("tick succeeds");
    match outcome {
        DaemonTurnOutcome::L3BatchExecuted { steps, summary } => {
            assert_eq!(steps, 3);
            assert_eq!(summary, "filter open Q4 invoices");
        }
        other => panic!("expected L3BatchExecuted, got {other:?}"),
    }

    assert_eq!(daemon.metrics().l3_batch_executed, 1);
    let dispatched = calls.lock().expect("calls lock");
    assert_eq!(
        dispatched.len(),
        1,
        "compound batch must dispatch in 1 MCP call"
    );
    assert_eq!(dispatched[0].tool, "batch");
    assert_eq!(
        dispatched[0].arguments["steps"].as_array().map(Vec::len),
        Some(3)
    );
    let latest_hud = daemon
        .pipeline()
        .hud()
        .history()
        .back()
        .expect("HUD frame rendered");
    assert!(matches!(
        &latest_hud.state,
        HudState::Executing { layer, .. } if layer == "L3"
    ));
}

#[tokio::test]
async fn daemon_l3_compound_batch_gates_irreversible_step_and_executes_atomically_on_confirm() {
    let planner = Arc::new(StaticL3Planner {
        plan: Some(L3BatchPlan {
            steps: vec![
                McpToolCall::new(
                    "browser_act",
                    json!({"action": "fill", "index": 1, "text": "SAVE10"}),
                ),
                McpToolCall::new("browser_act", json!({"action": "click", "index": 2})),
            ],
            summary: Some("apply promo and pay invoice".to_string()),
        }),
    });
    let (mut daemon, calls) = build_daemon(
        &["fill the promo code and pay the invoice", "confirm pay"],
        Some(planner),
    );
    let now = Instant::now();
    push_turn_input(&mut daemon, now);

    let ctx = LiveContextSnapshot {
        window_title: "Checkout".to_string(),
        raw_snapshot: "[1] Promo Code\n[2] Pay Now".to_string(),
        url: Some("https://example.test/checkout".to_string()),
        active_tab_id: Some("tab-2".to_string()),
        captured_at_ms: 2_000,
        vision_tokens_used: 0,
    };

    // Turn 1: must gate BEFORE dispatching any step.
    let turn1 = daemon
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 10,
            captured_at_ms: 2_050,
            active_window: "Checkout".to_string(),
            active_tab_id: Some("tab-2".to_string()),
            url: Some("https://example.test/checkout".to_string()),
            dom_hash: "unchanged".to_string(),
        })
        .await
        .expect("turn 1 succeeds");
    match turn1 {
        DaemonTurnOutcome::AwaitingVoiceConfirmation { challenge } => {
            assert_eq!(challenge.category, IrreversibleCategory::Pay);
            assert_eq!(challenge.expected_phrase, "confirm pay");
        }
        other => panic!("expected AwaitingVoiceConfirmation, got {other:?}"),
    }
    assert!(
        calls.lock().expect("calls lock").is_empty(),
        "zero MCP calls may execute before voice confirmation"
    );

    // Turn 2: voice confirmation executes the entire batch atomically in 1 MCP call.
    push_turn_input(&mut daemon, now + Duration::from_millis(500));
    let ctx2 = LiveContextSnapshot {
        captured_at_ms: 2_500,
        ..ctx
    };
    let turn2 = daemon
        .step_tick_with_context(&ctx2, || UiFrameSnapshot {
            frame_seq: 11,
            captured_at_ms: 2_550,
            active_window: "Checkout".to_string(),
            active_tab_id: Some("tab-2".to_string()),
            url: Some("https://example.test/checkout/receipt".to_string()),
            dom_hash: "paid-receipt".to_string(),
        })
        .await
        .expect("turn 2 succeeds");
    match turn2 {
        DaemonTurnOutcome::L3BatchExecuted { steps, summary } => {
            assert_eq!(steps, 2);
            assert_eq!(summary, "apply promo and pay invoice");
        }
        other => panic!("expected L3BatchExecuted, got {other:?}"),
    }
    assert_eq!(daemon.metrics().confirmations_approved, 1);
    assert_eq!(daemon.metrics().l3_batch_executed, 1);
    assert_eq!(calls.lock().expect("calls lock").len(), 1);
}

#[tokio::test]
async fn daemon_l3_compound_batch_aborts_on_double_esc_and_falls_back_on_noop_planner() {
    // 1. Default daemon (NoopL3BatchPlanner) still returns EscalatedL3.
    let (mut daemon_noop, _) = build_daemon(
        &["summarize all quarterly invoices and prepare a brief"],
        None,
    );
    let now = Instant::now();
    push_turn_input(&mut daemon_noop, now);
    let ctx = LiveContextSnapshot {
        window_title: "Reports".to_string(),
        raw_snapshot: "[1] Export".to_string(),
        url: Some("https://example.test/reports".to_string()),
        active_tab_id: Some("tab-3".to_string()),
        captured_at_ms: 3_000,
        vision_tokens_used: 0,
    };
    let out_noop = daemon_noop
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 20,
            captured_at_ms: 3_050,
            active_window: "Reports".to_string(),
            active_tab_id: Some("tab-3".to_string()),
            url: Some("https://example.test/reports".to_string()),
            dom_hash: "noop".to_string(),
        })
        .await
        .expect("noop tick succeeds");
    assert!(matches!(out_noop, DaemonTurnOutcome::EscalatedL3 { .. }));

    // 2. Pre-aborted double-Esc prevents L3 batch execution with zero MCP calls.
    let planner = Arc::new(StaticL3Planner {
        plan: Some(L3BatchPlan {
            steps: vec![McpToolCall::new(
                "browser_act",
                json!({"action": "click", "index": 1}),
            )],
            summary: Some("should not run".to_string()),
        }),
    });
    let (mut daemon_abort, abort_calls) =
        build_daemon(&["find the Q4 invoice and filter by open"], Some(planner));
    push_double_esc(&mut daemon_abort, now);
    push_turn_input(&mut daemon_abort, now + Duration::from_millis(120));
    let out_abort = daemon_abort
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 21,
            captured_at_ms: 3_100,
            active_window: "Reports".to_string(),
            active_tab_id: Some("tab-3".to_string()),
            url: Some("https://example.test/reports".to_string()),
            dom_hash: "aborted".to_string(),
        })
        .await
        .expect("abort tick succeeds");
    assert!(matches!(out_abort, DaemonTurnOutcome::Aborted { .. }));
    assert!(abort_calls.lock().expect("calls lock").is_empty());
}

struct RecordingDeltaL3Planner {
    captured_delta: Arc<Mutex<Option<DeltaContext>>>,
    result: Result<Option<L3BatchPlan>, String>,
}

impl L3BatchPlanner for RecordingDeltaL3Planner {
    fn plan_batch<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        delta: &'a DeltaContext,
        _abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Option<L3BatchPlan>, String>> + Send + 'a>> {
        *self.captured_delta.lock().expect("delta lock") = Some(delta.clone());
        let res = self.result.clone();
        Box::pin(async move { res })
    }
}

#[test]
fn l3_parser_handles_markdown_fences_and_rejects_malformed_fences() {
    let fenced_lower = "```json\n{\"summary\": \"ok\", \"steps\": [{\"tool\": \"browser_act\", \"arguments\": {\"action\": \"scroll\", \"delta_y\": 50}}]}\n```";
    let parsed = parse_l3_batch_json(fenced_lower).expect("valid lowercase json fence");
    assert_eq!(parsed.steps.len(), 1);
    assert_eq!(parsed.summary.as_deref(), Some("ok"));

    let fenced_upper = "```JSON\n{\"steps\": [{\"tool\": \"browser_act\", \"arguments\": {\"action\": \"scroll\"}}]}\n```";
    assert!(parse_l3_batch_json(fenced_upper).is_ok());

    let unclosed = "```json\n{\"steps\": []}";
    assert!(parse_l3_batch_json(unclosed).is_err());

    let missing_ws = "```json{\"steps\": []}\n```";
    assert!(parse_l3_batch_json(missing_ws).is_err());
}

#[tokio::test]
async fn l3_prescan_handles_mixed_browser_and_desktop_act_multi_category_submit_drag_and_confirm_destructive()
 {
    let controls = parse_snapshot_controls("[1] Search\n[2] Delete Draft\n[3] Pay Now");

    // 1. Mixed benign browser_act + unverified desktop_act must preserve ui_ctx=None
    //    and gate cleanly via AwaitingVoiceConfirmation (never downstream mismatch).
    let mixed_plan = L3BatchPlan {
        steps: vec![
            McpToolCall::new("browser_act", json!({"action": "click", "index": 1})),
            McpToolCall::new(
                "desktop_act",
                json!({"action": "click", "x": 500, "y": 400}),
            ),
        ],
        summary: Some("search then click desktop sk-proj-secret1234567890abcdef".to_string()),
    };
    match compile_verified_l3_batch(&mixed_plan, &controls) {
        L3BatchPreScan::RequireConfirmation {
            ui_ctx,
            category,
            summary,
            ..
        } => {
            assert!(ui_ctx.is_none(), "must not inherit unrelated Allow label");
            assert_eq!(category, IrreversibleCategory::UnverifiedTarget);
            assert!(!summary.contains("sk-proj-secret1234567890abcdef"));
        }
        other => panic!("expected RequireConfirmation, got {other:?}"),
    }

    let planner = Arc::new(StaticL3Planner {
        plan: Some(mixed_plan),
    });
    let (mut daemon, calls) = build_daemon(&["search and click desktop button"], Some(planner));
    push_turn_input(&mut daemon, Instant::now());
    let ctx = LiveContextSnapshot {
        window_title: "Workspace".to_string(),
        raw_snapshot: "[1] Search\n[2] Delete Draft\n[3] Pay Now".to_string(),
        url: Some("https://example.test/app".to_string()),
        active_tab_id: Some("tab-9".to_string()),
        captured_at_ms: 1_000,
        vision_tokens_used: 0,
    };
    let out = daemon
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 1,
            captured_at_ms: 1_010,
            active_window: "Workspace".to_string(),
            active_tab_id: Some("tab-9".to_string()),
            url: Some("https://example.test/app".to_string()),
            dom_hash: "unchanged".to_string(),
        })
        .await
        .expect("mixed batch tick succeeds");
    assert!(
        matches!(
            out,
            DaemonTurnOutcome::AwaitingVoiceConfirmation { ref challenge }
                if challenge.category == IrreversibleCategory::UnverifiedTarget
        ),
        "expected AwaitingVoiceConfirmation(UnverifiedTarget), got {out:?}"
    );
    assert!(calls.lock().expect("calls lock").is_empty());

    // 2. Multi-category irreversible compound batch (Delete + Pay) rejected fail-closed.
    let multi_cat = L3BatchPlan {
        steps: vec![
            McpToolCall::new("browser_act", json!({"action": "click", "index": 2})),
            McpToolCall::new("browser_act", json!({"action": "click", "index": 3})),
        ],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&multi_cat, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 3. Unindexed browser_act submit and drag rejected fail-closed.
    for action in ["submit", "drag"] {
        let plan = L3BatchPlan {
            steps: vec![McpToolCall::new("browser_act", json!({"action": action}))],
            summary: None,
        };
        assert!(matches!(
            compile_verified_l3_batch(&plan, &controls),
            L3BatchPreScan::Blocked { .. }
        ));
    }

    // 4. confirm_destructive: true rejected fail-closed.
    let destructive_flag = L3BatchPlan {
        steps: vec![McpToolCall::new(
            "fs_write",
            json!({"action": "write", "path": "a.txt", "confirm_destructive": true}),
        )],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&destructive_flag, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    // 5. Whitespace-padded nested batch and oversized in-memory plan rejected.
    let padded_batch = L3BatchPlan {
        steps: vec![McpToolCall::new(" batch ", json!({"steps": []}))],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&padded_batch, &controls),
        L3BatchPreScan::Blocked { .. }
    ));

    let oversized_plan = L3BatchPlan {
        steps: vec![McpToolCall::new(
            "browser_act",
            json!({"action": "scroll", "note": "x".repeat(MAX_L3_RESPONSE_BYTES + 128)}),
        )],
        summary: None,
    };
    assert!(matches!(
        compile_verified_l3_batch(&oversized_plan, &controls),
        L3BatchPreScan::Blocked { .. }
    ));
}

#[tokio::test]
async fn daemon_l3_confirmation_denial_expiry_toctou_and_unrelated_utterance() {
    let pay_plan = || {
        Arc::new(StaticL3Planner {
            plan: Some(L3BatchPlan {
                steps: vec![
                    McpToolCall::new(
                        "browser_act",
                        json!({"action": "fill", "index": 1, "text": "SAVE10"}),
                    ),
                    McpToolCall::new("browser_act", json!({"action": "click", "index": 2})),
                ],
                summary: Some("pay invoice".to_string()),
            }),
        }) as Arc<dyn L3BatchPlanner>
    };
    let base_ctx = LiveContextSnapshot {
        window_title: "Checkout".to_string(),
        raw_snapshot: "[1] Promo Code\n[2] Pay Now".to_string(),
        url: Some("https://example.test/checkout".to_string()),
        active_tab_id: Some("tab-2".to_string()),
        captured_at_ms: 10_000,
        vision_tokens_used: 0,
    };
    let dummy_post = || UiFrameSnapshot {
        frame_seq: 5,
        captured_at_ms: 10_050,
        active_window: "Checkout".to_string(),
        active_tab_id: Some("tab-2".to_string()),
        url: Some("https://example.test/checkout".to_string()),
        dom_hash: "same".to_string(),
    };

    // 1. Denial ("cancel").
    let (mut d_deny, calls_deny) = build_daemon(&["pay invoice", "cancel"], Some(pay_plan()));
    let now = Instant::now();
    push_turn_input(&mut d_deny, now);
    assert!(matches!(
        d_deny
            .step_tick_with_context(&base_ctx, dummy_post)
            .await
            .expect("t1"),
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    push_turn_input(&mut d_deny, now + Duration::from_millis(200));
    let ctx_t2 = LiveContextSnapshot {
        captured_at_ms: 10_500,
        ..base_ctx.clone()
    };
    assert!(matches!(
        d_deny
            .step_tick_with_context(&ctx_t2, dummy_post)
            .await
            .expect("t2"),
        DaemonTurnOutcome::ConfirmationDenied
    ));
    assert!(calls_deny.lock().expect("calls").is_empty());

    // 2. TTL expiry.
    let (mut d_exp, calls_exp) = build_daemon(&["pay invoice", "confirm pay"], Some(pay_plan()));
    push_turn_input(&mut d_exp, now);
    assert!(matches!(
        d_exp
            .step_tick_with_context(&base_ctx, dummy_post)
            .await
            .expect("t1"),
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    push_turn_input(&mut d_exp, now + Duration::from_millis(200));
    let ctx_expired = LiveContextSnapshot {
        captured_at_ms: 10_000 + DaemonConfig::default().confirmation_ttl_ms + 500,
        ..base_ctx.clone()
    };
    assert!(matches!(
        d_exp
            .step_tick_with_context(&ctx_expired, dummy_post)
            .await
            .expect("t2"),
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls_exp.lock().expect("calls").is_empty());

    // 3. TOCTOU drift (DOM snapshot changed before approval).
    let (mut d_toctou, calls_toctou) =
        build_daemon(&["pay invoice", "confirm pay"], Some(pay_plan()));
    push_turn_input(&mut d_toctou, now);
    assert!(matches!(
        d_toctou
            .step_tick_with_context(&base_ctx, dummy_post)
            .await
            .expect("t1"),
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    push_turn_input(&mut d_toctou, now + Duration::from_millis(200));
    let ctx_drifted = LiveContextSnapshot {
        raw_snapshot: "[1] Promo Code\n[2] Pay $9999 Now".to_string(),
        captured_at_ms: 10_500,
        ..base_ctx.clone()
    };
    assert!(matches!(
        d_toctou
            .step_tick_with_context(&ctx_drifted, dummy_post)
            .await
            .expect("t2"),
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls_toctou.lock().expect("calls").is_empty());

    // 4. Unrelated utterance clears pending confirmation.
    let (mut d_unrel, calls_unrel) =
        build_daemon(&["pay invoice", "what is the weather"], Some(pay_plan()));
    push_turn_input(&mut d_unrel, now);
    assert!(matches!(
        d_unrel
            .step_tick_with_context(&base_ctx, dummy_post)
            .await
            .expect("t1"),
        DaemonTurnOutcome::AwaitingVoiceConfirmation { .. }
    ));
    push_turn_input(&mut d_unrel, now + Duration::from_millis(200));
    assert!(matches!(
        d_unrel
            .step_tick_with_context(&ctx_t2, dummy_post)
            .await
            .expect("t2"),
        DaemonTurnOutcome::ConfirmationExpired { .. }
    ));
    assert!(calls_unrel.lock().expect("calls").is_empty());
}

#[tokio::test]
async fn daemon_l3_plumbs_live_delta_context_and_handles_planner_errors() {
    let captured_delta = Arc::new(Mutex::new(None));
    let planner = Arc::new(RecordingDeltaL3Planner {
        captured_delta: Arc::clone(&captured_delta),
        result: Err("upstream L3 timeout".to_string()),
    });
    let (mut daemon, calls) = build_daemon(
        &["compile quarterly report across all open tabs"],
        Some(planner),
    );
    push_turn_input(&mut daemon, Instant::now());
    let ctx = LiveContextSnapshot {
        window_title: "Finance Dashboard".to_string(),
        raw_snapshot: "[1] Export CSV".to_string(),
        url: Some("https://example.test/finance?token=secret123".to_string()),
        active_tab_id: Some("tab-42".to_string()),
        captured_at_ms: 5_000,
        vision_tokens_used: 0,
    };
    let out = daemon
        .step_tick_with_context(&ctx, || UiFrameSnapshot {
            frame_seq: 1,
            captured_at_ms: 5_020,
            active_window: "Finance Dashboard".to_string(),
            active_tab_id: Some("tab-42".to_string()),
            url: Some("https://example.test/finance".to_string()),
            dom_hash: "h".to_string(),
        })
        .await
        .expect("tick succeeds");
    assert!(matches!(
        out,
        DaemonTurnOutcome::Blocked { ref reason } if reason.contains("L3 planner error")
    ));
    assert!(calls.lock().expect("calls").is_empty());

    let delta = captured_delta
        .lock()
        .expect("delta lock")
        .clone()
        .expect("L3 planner must receive live DeltaContext");
    let tabs = delta.tabs_summary.expect("tabs_summary populated");
    assert!(tabs.contains("tab=tab-42"));
    assert!(
        !tabs.contains("secret123"),
        "URL query secret must be redacted"
    );
    assert_eq!(
        delta.desktop_summary.as_deref(),
        Some("window=Finance Dashboard")
    );
    assert!(
        delta
            .snapshot_diff
            .as_deref()
            .is_some_and(|s| s.contains("Export CSV"))
    );
}
