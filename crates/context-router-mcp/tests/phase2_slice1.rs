use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::mcp_client::{
    DispatchError, GuardedMcpClient, McpError, McpToolOutput, McpTransport, VerifiedDispatchContext,
};
use jarvis_context_router_mcp::safety::{
    ConfirmationGate, IrreversibleCategory, SafetyVerdict, TargetUiContext, evaluate_tool_call,
};
use jarvis_context_router_mcp::verifier::{
    ActionVerifier, FocusExpectation, PostActionVerdict, PreActionFailure, UiFrameSnapshot,
};
use serde_json::json;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct FakeMcpTransport {
    calls: Arc<Mutex<Vec<McpToolCall>>>,
    fail_tools: Vec<String>,
    error_tools: Vec<String>,
}

impl FakeMcpTransport {
    fn recorded_calls(&self) -> Vec<McpToolCall> {
        self.calls.lock().expect("lock").clone()
    }
}

impl McpTransport for FakeMcpTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async {
            Ok(vec![
                "browser_act".to_string(),
                "browser_snapshot".to_string(),
                "browser_tabs".to_string(),
                "desktop_observe".to_string(),
                "batch".to_string(),
            ])
        })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let call = call.clone();
        let calls = Arc::clone(&self.calls);
        let should_fail = self.fail_tools.iter().any(|t| t == &call.tool);
        let should_err = self.error_tools.iter().any(|t| t == &call.tool);
        Box::pin(async move {
            calls.lock().expect("lock").push(call.clone());
            if should_fail {
                return Err(McpError::Transport(format!("{} unreachable", call.tool)));
            }
            if should_err {
                return Ok(McpToolOutput {
                    text: format!("tool error in {}", call.tool),
                    is_error: true,
                });
            }
            let text = match call.tool.as_str() {
                "browser_tabs" => "tab-1: Inbox (active)".to_string(),
                "desktop_observe" => "Chrome - Inbox".to_string(),
                "browser_snapshot" => "[1] Reply [2] Send".to_string(),
                _ => format!("ok:{}", call.tool),
            };
            Ok(McpToolOutput {
                text,
                is_error: false,
            })
        })
    }
}

#[test]
fn irreversible_ui_actions_require_confirmation_and_block_double_press() {
    let click_pay = McpToolCall::new("browser_act", json!({ "action": "click", "index": 9 }));
    let ui_ctx = TargetUiContext {
        control_label: Some("Pay $49.00".to_string()),
        nearby_text: Some("Complete checkout".to_string()),
        ..Default::default()
    };

    match evaluate_tool_call(&click_pay, Some(&ui_ctx)) {
        SafetyVerdict::RequireConfirmation { category, .. } => {
            assert_eq!(category, IrreversibleCategory::Pay);
        }
        other => panic!("expected RequireConfirmation(Pay), got {other:?}"),
    }

    // Unnamed button whose nearby screen text indicates transfer must also gate.
    let unnamed_btn = TargetUiContext {
        control_label: None,
        nearby_text: Some("Transfer Funds Now".to_string()),
        ..Default::default()
    };
    match evaluate_tool_call(&click_pay, Some(&unnamed_btn)) {
        SafetyVerdict::RequireConfirmation { category, .. } => {
            assert_eq!(category, IrreversibleCategory::Transfer);
        }
        other => panic!("expected RequireConfirmation(Transfer), got {other:?}"),
    }

    let mut gate = ConfirmationGate::default();
    let challenge = gate.issue(IrreversibleCategory::Pay, "Pay $49.00", "fp-pay-49");
    assert!(
        gate.verify_and_consume(&challenge.id, "wrong phrase")
            .is_err()
    );
    let tok = gate
        .verify_and_consume(&challenge.id, &challenge.expected_phrase)
        .expect("matching phrase succeeds");
    // Second consumption must fail closed (payment double-press protection).
    assert!(
        gate.verify_and_consume(&challenge.id, &challenge.expected_phrase)
            .is_err()
    );
    // Cross-target replay with wrong fingerprint must fail closed.
    assert!(!gate.take_approved_token(&tok, IrreversibleCategory::Pay, "fp-pay-999"));
    // Exact fingerprint succeeds once, then cannot be reused.
    assert!(gate.take_approved_token(&tok, IrreversibleCategory::Pay, "fp-pay-49"));
    assert!(!gate.take_approved_token(&tok, IrreversibleCategory::Pay, "fp-pay-49"));
}

#[test]
fn pre_click_freshness_clock_skew_focus_ownership_and_post_click_verification() {
    let mut verifier = ActionVerifier::new(1_500);
    let snap = UiFrameSnapshot {
        frame_seq: 10,
        active_window: "Chrome".to_string(),
        active_tab_id: Some("tab-42".to_string()),
        url: Some("https://shop.example/checkout".to_string()),
        dom_hash: "hash-a".to_string(),
        captured_at_ms: 10_000,
    };
    let expected = FocusExpectation {
        window_title: Some("Chrome".to_string()),
        tab_id: Some("tab-42".to_string()),
    };

    // Clock skew (future timestamp) rejected fail-closed
    assert_eq!(
        verifier.check_pre_action(&expected, &snap, 9_500, "click:9", true),
        Err(PreActionFailure::FutureFrameTimestamp {
            captured_at_ms: 10_000,
            now_ms: 9_500
        })
    );

    // Empty window_title expectation rejected fail-closed
    let empty_focus = FocusExpectation {
        window_title: Some("   ".to_string()),
        tab_id: None,
    };
    assert!(matches!(
        verifier.check_pre_action(&empty_focus, &snap, 10_100, "click:9", true),
        Err(PreActionFailure::InvalidFocusExpectation { .. })
    ));

    // Stale frame rejected
    assert_eq!(
        verifier.check_pre_action(&expected, &snap, 12_000, "click:9", true),
        Err(PreActionFailure::StaleFrame {
            age_ms: 2_000,
            max_age_ms: 1_500
        })
    );

    // Wrong tab rejected
    let wrong_tab = FocusExpectation {
        window_title: Some("Chrome".to_string()),
        tab_id: Some("tab-99".to_string()),
    };
    assert!(matches!(
        verifier.check_pre_action(&wrong_tab, &snap, 10_200, "click:9", true),
        Err(PreActionFailure::TabMismatch { .. })
    ));

    // Non-idempotent click succeeds once, then duplicate is blocked
    assert!(
        verifier
            .check_pre_action(&expected, &snap, 10_200, "pay:order-1", false)
            .is_ok()
    );
    verifier.record_non_idempotent_dispatch("pay:order-1");
    assert_eq!(
        verifier.check_pre_action(&expected, &snap, 10_300, "pay:order-1", false),
        Err(PreActionFailure::DuplicateNonIdempotent {
            action_key: "pay:order-1".to_string()
        })
    );

    // Post-click verification: unchanged DOM -> retry allowed only if idempotent
    let unchanged = snap.clone();
    assert_eq!(
        verifier.verify_post_action(&snap, &unchanged, true),
        PostActionVerdict::NoChangeRetryAllowed
    );
    assert_eq!(
        verifier.verify_post_action(&snap, &unchanged, false),
        PostActionVerdict::UncertainNoRetry
    );

    let changed = UiFrameSnapshot {
        frame_seq: 11,
        dom_hash: "hash-b".to_string(),
        ..snap.clone()
    };
    assert_eq!(
        verifier.verify_post_action(&snap, &changed, false),
        PostActionVerdict::VerifiedChanged
    );
}

#[tokio::test]
async fn guarded_mcp_client_blocks_cross_target_replay_and_wires_verifier() {
    let transport = FakeMcpTransport::default();
    let mut client = GuardedMcpClient::new(transport);

    // Destructive shell call is blocked before hitting transport
    let bad = McpToolCall::new("shell_exec", json!({ "command": "rm -rf /tmp/x" }));
    assert!(matches!(
        client.dispatch(&bad, None, None).await,
        Err(DispatchError::Blocked(_))
    ));
    assert!(client.transport().recorded_calls().is_empty());

    // Irreversible Send click requires confirmation first
    let send_alice = McpToolCall::new("browser_act", json!({ "action": "click", "index": 2 }));
    let alice_ctx = TargetUiContext {
        control_label: Some("Send to Alice".to_string()),
        nearby_text: None,
        ..Default::default()
    };
    let bob_ctx = TargetUiContext {
        control_label: Some("Send to Bob".to_string()),
        nearby_text: None,
        ..Default::default()
    };

    let challenge = match client.dispatch(&send_alice, Some(&alice_ctx), None).await {
        Err(DispatchError::ConfirmationRequired(c)) => c,
        other => panic!("expected ConfirmationRequired, got {other:?}"),
    };
    let token = client
        .confirm_voice_phrase(&challenge.id, &challenge.expected_phrase)
        .expect("phrase accepted");

    // Cross-target replay on Bob with Alice's token must fail closed!
    assert!(matches!(
        client
            .dispatch(&send_alice, Some(&bob_ctx), Some(&token))
            .await,
        Err(DispatchError::ConfirmationRequired(_))
    ));
    assert!(client.transport().recorded_calls().is_empty());

    // Verified dispatch on Alice issues an origin-bound challenge (bound to window/tab/URL)
    let snap = UiFrameSnapshot {
        frame_seq: 1,
        active_window: "Chrome".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://mail.example".to_string()),
        dom_hash: "dom-1".to_string(),
        captured_at_ms: 5_000,
    };
    let focus = FocusExpectation {
        window_title: Some("Chrome".to_string()),
        tab_id: Some("tab-1".to_string()),
    };

    let unconfirmed_ctx = VerifiedDispatchContext {
        ui_ctx: Some(&alice_ctx),
        expected_focus: &focus,
        current_snapshot: &snap,
        now_ms: 5_100,
        idempotent: false,
        approval_token: Some(&token), // non-origin-bound token from dispatch() must be rejected!
    };
    let verified_challenge = match client
        .dispatch_verified(&send_alice, &unconfirmed_ctx)
        .await
    {
        Err(DispatchError::ConfirmationRequired(c)) => c,
        other => panic!("expected origin-bound ConfirmationRequired, got {other:?}"),
    };
    let verified_token = client
        .confirm_voice_phrase(&verified_challenge.id, &verified_challenge.expected_phrase)
        .expect("verified phrase accepted");

    // Stale frame fails BEFORE burning the valid token!
    let stale_ctx = VerifiedDispatchContext {
        ui_ctx: Some(&alice_ctx),
        expected_focus: &focus,
        current_snapshot: &snap,
        now_ms: 9_000,
        idempotent: false,
        approval_token: Some(&verified_token),
    };
    assert!(matches!(
        client.dispatch_verified(&send_alice, &stale_ctx).await,
        Err(DispatchError::PreActionFailed(
            PreActionFailure::StaleFrame { .. }
        ))
    ));

    // Fresh frame succeeds with the still-unburned token!
    let fresh_ctx = VerifiedDispatchContext {
        now_ms: 5_200,
        ..stale_ctx
    };
    let out = client
        .dispatch_verified(&send_alice, &fresh_ctx)
        .await
        .expect("verified dispatch succeeds");
    assert_eq!(out.text, "ok:browser_act");
    assert_eq!(client.transport().recorded_calls().len(), 1);

    // Repeating same non-idempotent call is blocked by ActionVerifier before transport
    assert!(matches!(
        client.dispatch_verified(&send_alice, &fresh_ctx).await,
        Err(DispatchError::PreActionFailed(
            PreActionFailure::DuplicateNonIdempotent { .. }
        ))
    ));
}

#[tokio::test]
async fn fetch_delta_context_handles_partial_total_and_tool_errors() {
    // 1. All 3 succeed
    let client = GuardedMcpClient::new(FakeMcpTransport::default());
    let delta = client.fetch_delta_context().await.expect("all 3 succeed");
    assert_eq!(delta.tabs_summary.as_deref(), Some("tab-1: Inbox (active)"));
    assert_eq!(delta.desktop_summary.as_deref(), Some("Chrome - Inbox"));
    assert_eq!(delta.snapshot_diff.as_deref(), Some("[1] Reply [2] Send"));

    // 2. Partial failure (1 transport error + 1 is_error=true, 1 ok) -> Ok with None for failed legs
    let partial = GuardedMcpClient::new(FakeMcpTransport {
        fail_tools: vec!["desktop_observe".to_string()],
        error_tools: vec!["browser_snapshot".to_string()],
        ..FakeMcpTransport::default()
    });
    let delta = partial
        .fetch_delta_context()
        .await
        .expect("partial degradation returns Ok");
    assert_eq!(delta.tabs_summary.as_deref(), Some("tab-1: Inbox (active)"));
    assert!(delta.desktop_summary.is_none());
    assert!(delta.snapshot_diff.is_none());

    // 3. Total failure (all 3 fail or return is_error) -> Err (never silent Ok(default))
    let total_fail = GuardedMcpClient::new(FakeMcpTransport {
        fail_tools: vec!["browser_tabs".to_string(), "desktop_observe".to_string()],
        error_tools: vec!["browser_snapshot".to_string()],
        ..FakeMcpTransport::default()
    });
    assert!(total_fail.fetch_delta_context().await.is_err());
}
