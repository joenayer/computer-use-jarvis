use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::mcp_client::{
    DispatchError, GuardedMcpClient, McpError, McpToolOutput, McpTransport, VerifiedDispatchContext,
};
use jarvis_context_router_mcp::safety::{
    SafetyVerdict, TargetUiContext, compute_action_fingerprint, evaluate_tool_call,
};
use jarvis_context_router_mcp::url_resolver::{UrlResolveError, resolve_voice_url};
use jarvis_context_router_mcp::verifier::{FocusExpectation, PreActionFailure, UiFrameSnapshot};
use serde_json::json;

struct CountingTransport {
    calls: Arc<AtomicUsize>,
}

impl McpTransport for CountingTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async { Ok(vec!["browser_act".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        _call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let calls = Arc::clone(&self.calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(McpToolOutput {
                text: "ok".to_string(),
                is_error: false,
            })
        })
    }
}

#[tokio::test]
async fn dispatch_verified_blocks_unsafe_calls_before_pre_action_and_dedupes_padded_variants() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut client = GuardedMcpClient::new(CountingTransport {
        calls: Arc::clone(&calls),
    });

    let expected = FocusExpectation {
        window_title: Some("Chrome".to_string()),
        tab_id: Some("tab-1".to_string()),
    };

    // Stale snapshot (age > default max age) + hard-blocked call must return Blocked, NOT PreActionFailed.
    let stale_snapshot = UiFrameSnapshot {
        captured_at_ms: 1_000,
        frame_seq: 1,
        active_window: "Chrome".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://example.com/checkout".to_string()),
        dom_hash: "h1".to_string(),
    };
    let blocked_call = McpToolCall::new("Browser_Eval", json!({ "script": "document.cookie" }));
    let blocked_ctx = VerifiedDispatchContext {
        ui_ctx: None,
        approval_token: None,
        expected_focus: &expected,
        current_snapshot: &stale_snapshot,
        now_ms: 10_000,
        idempotent: false,
    };
    let err = client
        .dispatch_verified(&blocked_call, &blocked_ctx)
        .await
        .expect_err("blocked call must fail");
    assert!(
        matches!(err, DispatchError::Blocked(_)),
        "hard-blocked call must return Blocked even on stale snapshot, got: {err:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // Fresh snapshot: issue confirmation on canonical call, approve, then dispatch padded/mixed-case
    // variant with the same token -> succeeds once, then canonical replay is rejected as duplicate.
    let fresh_snapshot = UiFrameSnapshot {
        captured_at_ms: 10_000,
        frame_seq: 2,
        active_window: "Chrome".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://example.com/checkout".to_string()),
        dom_hash: "h2".to_string(),
    };
    let pay_ui = TargetUiContext {
        control_label: Some("Pay Now".to_string()),
        nearby_text: None,
        control_role: Some("button".to_string()),
    };
    let canonical_click = McpToolCall::new("browser_act", json!({ "action": "click", "index": 5 }));
    let padded_click =
        McpToolCall::new(" Browser_Act ", json!({ "action": " CLICK ", "index": 5 }));

    let challenge = match client
        .dispatch_verified(
            &canonical_click,
            &VerifiedDispatchContext {
                ui_ctx: Some(&pay_ui),
                approval_token: None,
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_200,
                idempotent: false,
            },
        )
        .await
    {
        Err(DispatchError::ConfirmationRequired(ch)) => ch,
        other => panic!("expected ConfirmationRequired, got {other:?}"),
    };

    let token = client
        .confirm_voice_phrase(&challenge.id, "confirm pay")
        .expect("confirm pay succeeds");

    // Dispatching the whitespace/case-padded variant with the canonical approval token succeeds
    // because both share the same canonical fingerprint.
    client
        .dispatch_verified(
            &padded_click,
            &VerifiedDispatchContext {
                ui_ctx: Some(&pay_ui),
                approval_token: Some(&token),
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_300,
                idempotent: false,
            },
        )
        .await
        .expect("canonicalized padded click should accept approval token");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Replaying the canonical click immediately must be blocked as DuplicateNonIdempotent.
    let dup_err = client
        .dispatch_verified(
            &canonical_click,
            &VerifiedDispatchContext {
                ui_ctx: Some(&pay_ui),
                approval_token: None,
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_400,
                idempotent: false,
            },
        )
        .await
        .expect_err("duplicate non-idempotent replay must be rejected");
    assert!(
        matches!(
            dup_err,
            DispatchError::PreActionFailed(PreActionFailure::DuplicateNonIdempotent { .. })
        ),
        "expected DuplicateNonIdempotent, got: {dup_err:?}"
    );
}

#[test]
fn safety_browser_inspect_validates_both_fetch_url_and_url_and_batch_fingerprint_is_canonical() {
    // Dual-key defense-in-depth: safe fetch_url paired with unsafe url must still Block.
    let dual_unsafe_url = McpToolCall::new(
        "browser_inspect",
        json!({
            "action": "fetch_url",
            "fetch_url": "https://example.com/safe",
            "url": "http://169.254.169.254/latest/meta-data"
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&dual_unsafe_url, None),
        SafetyVerdict::Block { .. }
    ));

    // Safe url paired with unsafe fetch_url must Block.
    let dual_unsafe_fetch = McpToolCall::new(
        "browser_inspect",
        json!({
            "action": "fetch_url",
            "fetch_url": "javascript:alert(1)",
            "url": "https://example.com/safe"
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&dual_unsafe_fetch, None),
        SafetyVerdict::Block { .. }
    ));

    // Non-string url alongside safe fetch_url fails closed.
    let dual_non_string = McpToolCall::new(
        "browser_inspect",
        json!({
            "fetch_url": "https://example.com/safe",
            "url": 123
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&dual_non_string, None),
        SafetyVerdict::Block { .. }
    ));

    // Both keys safe -> Allow.
    let dual_safe = McpToolCall::new(
        "browser_inspect",
        json!({
            "action": "fetch_url",
            "fetch_url": "https://example.com/a",
            "url": "https://example.com/b"
        }),
    );
    assert_eq!(evaluate_tool_call(&dual_safe, None), SafetyVerdict::Allow);

    // Nested batch step canonicalization produces identical fingerprints.
    let batch_a = McpToolCall::new(
        "batch",
        json!({
            "steps": [
                { "tool": "browser_act", "arguments": { "action": "click", "index": 1 } }
            ]
        }),
    );
    let batch_b = McpToolCall::new(
        " BATCH ",
        json!({
            "steps": [
                { "tool": " Browser_Act ", "arguments": { "action": " CLICK ", "index": 1 } }
            ]
        }),
    );
    assert_eq!(
        compute_action_fingerprint(&batch_a, None),
        compute_action_fingerprint(&batch_b, None)
    );
}

#[test]
fn compound_url_tokens_reject_backtick_and_brace_wrapped_schemes_and_loopback_ports() {
    assert_eq!(
        resolve_voice_url("open Settings and visit `javascript:alert(1)`", None),
        Err(UrlResolveError::ForbiddenScheme("javascript".to_string()))
    );
    assert!(matches!(
        resolve_voice_url("open Settings and visit {localhost:9222}", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit {[::1]:9222}", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit `[::1]:9229`", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
}

#[tokio::test]
async fn dispatch_verified_preserves_approval_token_on_stale_frame_and_dedupes_press_key_and_batch()
{
    let calls = Arc::new(AtomicUsize::new(0));
    let mut client = GuardedMcpClient::new(CountingTransport {
        calls: Arc::clone(&calls),
    });

    let expected = FocusExpectation {
        window_title: Some("Chrome".to_string()),
        tab_id: Some("tab-1".to_string()),
    };
    let stale_snapshot = UiFrameSnapshot {
        captured_at_ms: 1_000,
        frame_seq: 1,
        active_window: "Chrome".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://example.com/checkout".to_string()),
        dom_hash: "h1".to_string(),
    };
    let fresh_snapshot = UiFrameSnapshot {
        captured_at_ms: 10_000,
        frame_seq: 2,
        active_window: "Chrome".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        url: Some("https://example.com/checkout".to_string()),
        dom_hash: "h2".to_string(),
    };
    let delete_ui = TargetUiContext {
        control_label: Some("Delete Item".to_string()),
        nearby_text: None,
        control_role: Some("button".to_string()),
    };
    let delete_click = McpToolCall::new("browser_act", json!({ "action": "click", "index": 9 }));

    // 1. Issue confirmation challenge on fresh snapshot.
    let challenge = match client
        .dispatch_verified(
            &delete_click,
            &VerifiedDispatchContext {
                ui_ctx: Some(&delete_ui),
                approval_token: None,
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_100,
                idempotent: false,
            },
        )
        .await
    {
        Err(DispatchError::ConfirmationRequired(ch)) => ch,
        other => panic!("expected ConfirmationRequired, got {other:?}"),
    };
    let token = client
        .confirm_voice_phrase(&challenge.id, "confirm delete")
        .expect("confirm delete succeeds");

    // 2. Dispatch with valid token on a STALE snapshot -> PreActionFailed(StaleFrame),
    //    and MUST NOT burn the single-use approval token.
    let stale_err = client
        .dispatch_verified(
            &delete_click,
            &VerifiedDispatchContext {
                ui_ctx: Some(&delete_ui),
                approval_token: Some(&token),
                expected_focus: &expected,
                current_snapshot: &stale_snapshot,
                now_ms: 10_200,
                idempotent: false,
            },
        )
        .await
        .expect_err("stale snapshot must fail pre-action check");
    assert!(
        matches!(
            stale_err,
            DispatchError::PreActionFailed(PreActionFailure::StaleFrame { .. })
        ),
        "expected StaleFrame, got {stale_err:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // 3. Retry with the SAME token on the fresh snapshot -> succeeds!
    client
        .dispatch_verified(
            &delete_click,
            &VerifiedDispatchContext {
                ui_ctx: Some(&delete_ui),
                approval_token: Some(&token),
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_300,
                idempotent: false,
            },
        )
        .await
        .expect("approval token must survive stale-frame pre-action failure");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 4. press_key canonical fingerprint normalizes arguments.key ("Delete" vs " delete ").
    let key_a = McpToolCall::new(
        "browser_act",
        json!({ "action": "press_key", "key": "Delete" }),
    );
    let key_b = McpToolCall::new(
        " Browser_Act ",
        json!({ "action": " PRESS_KEY ", "key": " delete " }),
    );
    assert_eq!(
        compute_action_fingerprint(&key_a, None),
        compute_action_fingerprint(&key_b, None)
    );

    // 5. Padded/mixed-case batch non-idempotent dedup in dispatch_verified.
    let safe_batch_a = McpToolCall::new(
        "batch",
        json!({
            "steps": [
                { "tool": "browser_act", "arguments": { "action": "scroll", "direction": "down", "amount": 200 } }
            ]
        }),
    );
    let safe_batch_b = McpToolCall::new(
        " BATCH ",
        json!({
            "steps": [
                { "tool": " Browser_Act ", "arguments": { "action": " SCROLL ", "direction": "down", "amount": 200 } }
            ]
        }),
    );
    client
        .dispatch_verified(
            &safe_batch_b,
            &VerifiedDispatchContext {
                ui_ctx: None,
                approval_token: None,
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_400,
                idempotent: false,
            },
        )
        .await
        .expect("first padded batch dispatch succeeds");
    let dup_batch = client
        .dispatch_verified(
            &safe_batch_a,
            &VerifiedDispatchContext {
                ui_ctx: None,
                approval_token: None,
                expected_focus: &expected,
                current_snapshot: &fresh_snapshot,
                now_ms: 10_500,
                idempotent: false,
            },
        )
        .await
        .expect_err("canonical batch replay must be deduplicated");
    assert!(matches!(
        dup_batch,
        DispatchError::PreActionFailed(PreActionFailure::DuplicateNonIdempotent { .. })
    ));
}

#[test]
fn safety_browser_inspect_benign_actions_and_batch_bounds_and_bracket_ipv6_wrappers() {
    // Benign browser_inspect actions with no url/fetch_url remain Allow.
    for action in ["console", "page_text"] {
        let benign = McpToolCall::new("browser_inspect", json!({ "action": action }));
        assert_eq!(evaluate_tool_call(&benign, None), SafetyVerdict::Allow);

        // Same benign action carrying an unsafe url key must Block fail-closed.
        let poisoned = McpToolCall::new(
            "browser_inspect",
            json!({ "action": action, "url": "javascript:alert(1)" }),
        );
        assert!(matches!(
            evaluate_tool_call(&poisoned, None),
            SafetyVerdict::Block { .. }
        ));
    }

    // Oversized batch (33 steps > MAX_BATCH_STEPS) blocks in evaluate_tool_call and does not
    // panic or over-clone in compute_action_fingerprint.
    let many_steps: Vec<_> = (0..33)
        .map(|_| json!({ "tool": "browser_act", "arguments": { "action": "scroll", "direction": "down", "amount": 10 } }))
        .collect();
    let oversized_batch = McpToolCall::new("batch", json!({ "steps": many_steps }));
    assert!(matches!(
        evaluate_tool_call(&oversized_batch, None),
        SafetyVerdict::Block { .. }
    ));
    assert!(!compute_action_fingerprint(&oversized_batch, None).is_empty());

    // Deeply nested batch (depth > MAX_BATCH_DEPTH) blocks cleanly.
    let deep_batch = McpToolCall::new(
        "batch",
        json!({
            "steps": [{
                "tool": "batch",
                "arguments": {
                    "steps": [{
                        "tool": "batch",
                        "arguments": {
                            "steps": [{ "tool": "browser_act", "arguments": { "action": "scroll" } }]
                        }
                    }]
                }
            }]
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&deep_batch, None),
        SafetyVerdict::Block { .. }
    ));
    assert!(!compute_action_fingerprint(&deep_batch, None).is_empty());

    // Bracket-wrapped non-IPv6 schemes, unbracketed IPv6, non-loopback IPv6, and nested wrappers.
    assert_eq!(
        resolve_voice_url("open Settings and visit [javascript:alert(1)]", None),
        Err(UrlResolveError::ForbiddenScheme("javascript".to_string()))
    );
    assert_eq!(
        resolve_voice_url("open Settings and visit (`javascript:alert(1)`)", None),
        Err(UrlResolveError::ForbiddenScheme("javascript".to_string()))
    );
    assert!(matches!(
        resolve_voice_url("open Settings and visit [localhost:9222]", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit {::1}", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit `fe80::1`", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit {[fe80::1]:8080}", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit `[fc00::1]`", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
}

#[test]
fn round3_zone_id_double_bracket_ipv6_key_chord_and_batch_exact_bounds() {
    // P1-1: IPv6 zone-ID literals (bracketed and unbracketed) must fail closed in compound utterances.
    for utt in [
        "open Settings and visit [fe80::1%eth0]",
        "open Settings and visit [fe80::1%25eth0]",
        "open Settings and visit {fe80::1%eth0}",
    ] {
        assert!(
            matches!(
                resolve_voice_url(utt, None),
                Err(UrlResolveError::InvalidUrl(_))
            ),
            "IPv6 zone-ID `{utt}` must fail closed"
        );
    }

    // P1-2: Double-bracketed IPv6-with-port must peel one bracket layer per pass and fail closed.
    for utt in [
        "open Settings and visit [[::1]:9222]",
        "open Settings and visit [[fe80::1]:8080]",
    ] {
        assert!(
            matches!(
                resolve_voice_url(utt, None),
                Err(UrlResolveError::InvalidUrl(_))
            ),
            "double-bracketed IPv6 `{utt}` must fail closed"
        );
    }

    // P2-1 & P2-2: press_key chord whitespace canonicalization + scoping away from non-UI tools.
    let chord_a = McpToolCall::new(
        "browser_act",
        json!({ "action": "press_key", "key": "Ctrl+Delete" }),
    );
    let chord_b = McpToolCall::new(
        " Browser_Act ",
        json!({ "action": " PRESS_KEY ", "key": " Ctrl + Delete " }),
    );
    assert_eq!(
        compute_action_fingerprint(&chord_a, None),
        compute_action_fingerprint(&chord_b, None)
    );
    let non_ui_a = McpToolCall::new("kv_store", json!({ "action": "get", "key": "TokenA" }));
    let non_ui_b = McpToolCall::new("kv_store", json!({ "action": "get", "key": "tokena" }));
    assert_ne!(
        compute_action_fingerprint(&non_ui_a, None),
        compute_action_fingerprint(&non_ui_b, None)
    );

    // P2-3: Exact batch step bounds: 32 steps -> Allow, 0 steps -> Block.
    let exact_32: Vec<_> = (0..32)
        .map(|_| json!({ "tool": "browser_act", "arguments": { "action": "scroll", "direction": "down", "amount": 10 } }))
        .collect();
    let batch_32 = McpToolCall::new("batch", json!({ "steps": exact_32 }));
    assert_eq!(evaluate_tool_call(&batch_32, None), SafetyVerdict::Allow);

    let batch_0 = McpToolCall::new("batch", json!({ "steps": [] }));
    assert!(matches!(
        evaluate_tool_call(&batch_0, None),
        SafetyVerdict::Block { .. }
    ));
}
