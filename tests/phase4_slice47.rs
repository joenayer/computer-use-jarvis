use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::ril::compile_ril;
use jarvis_context_router_mcp::safety::{
    IrreversibleCategory, SafetyVerdict, TargetUiContext, compute_action_fingerprint,
    compute_origin_bound_fingerprint, evaluate_tool_call, guard_tool_call,
};
use jarvis_context_router_mcp::url_resolver::{UrlResolveError, resolve_voice_url};
use serde_json::json;

#[test]
fn safety_blocks_unsafe_navigate_urls_in_direct_ril_and_batch_calls() {
    // Direct L2 RIL `u "..."` compiled navigate calls with dangerous schemes, SSRF IPs,
    // blocked loopback debug ports, or userinfo must be blocked by safety gate.
    let blocked_ril = [
        "u \"javascript:alert(1)\"",
        "u \"file:///etc/passwd\"",
        "u \"data:text/html,<h1>hi</h1>\"",
        "u \"http://example.com/phish\"",
        "u \"https://192.0.2.1/admin\"",
        "u \"http://169.254.169.254/latest/meta-data\"",
        "u \"http://localhost:9222/json\"",
        "u \"http://127.0.0.1:9229/ws\"",
        "u \"https://user@example.com\"",
    ];

    for line in blocked_ril {
        let call = compile_ril(line).expect("ril syntax compiles");
        assert!(
            matches!(evaluate_tool_call(&call, None), SafetyVerdict::Block { .. }),
            "unsafe RIL navigate `{line}` must be blocked by evaluate_tool_call"
        );
        assert!(
            guard_tool_call(&call).is_err(),
            "unsafe RIL navigate `{line}` must be rejected by guard_tool_call"
        );
    }

    // Missing or non-string url on browser_act(navigate) fails closed.
    let missing_url = McpToolCall::new("browser_act", json!({ "action": "navigate" }));
    assert!(matches!(
        evaluate_tool_call(&missing_url, None),
        SafetyVerdict::Block { .. }
    ));

    // Whitespace-padded action (" navigate ") still validates url fail-closed.
    let padded_nav = McpToolCall::new(
        "browser_act",
        json!({ "action": " navigate ", "url": "javascript:alert(1)" }),
    );
    assert!(matches!(
        evaluate_tool_call(&padded_nav, None),
        SafetyVerdict::Block { .. }
    ));

    // Unsafe navigate inside a compound batch fails closed for the entire batch.
    let bad_batch = McpToolCall::new(
        "batch",
        json!({
            "steps": [
                { "tool": "browser_act", "arguments": { "action": "scroll", "direction": "down", "amount": 300 } },
                { "tool": "browser_act", "arguments": { "action": "navigate", "url": "http://localhost:9222/json" } }
            ]
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&bad_batch, None),
        SafetyVerdict::Block { .. }
    ));

    // Safe HTTPS and safe loopback navigate calls remain allowed.
    for safe_line in [
        "u \"https://github.com/joenayer/computer-use-jarvis\"",
        "u \"http://localhost:3000/health\"",
        "u \"http://127.0.0.1:8080/status\"",
    ] {
        let call = compile_ril(safe_line).expect("ril compiles");
        assert_eq!(
            evaluate_tool_call(&call, None),
            SafetyVerdict::Allow,
            "safe RIL navigate `{safe_line}` should be allowed"
        );
    }
}

#[test]
fn safety_trims_whitespace_padded_actions_and_tool_names() {
    let pw_ctx = TargetUiContext {
        control_label: Some("Password".to_string()),
        nearby_text: None,
        control_role: Some("password".to_string()),
    };

    // Whitespace-padded fill/type/select must not bypass sensitive-field blocking.
    for action in [" fill ", "  type\t", " select "] {
        let call = McpToolCall::new(
            "browser_act",
            json!({ "action": action, "index": 1, "text": "hunter2" }),
        );
        assert!(
            matches!(
                evaluate_tool_call(&call, Some(&pw_ctx)),
                SafetyVerdict::Block { .. }
            ),
            "padded `{action}` into password field must be blocked"
        );
    }

    // Whitespace-padded click/submit with ui_ctx = None must still require UnverifiedTarget confirmation.
    for action in [" click ", " submit ", " double_click "] {
        let call = McpToolCall::new("browser_act", json!({ "action": action, "index": 2 }));
        assert!(
            matches!(
                evaluate_tool_call(&call, None),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::UnverifiedTarget,
                    ..
                }
            ),
            "padded `{action}` without ui_ctx must require UnverifiedTarget confirmation"
        );
    }

    // Whitespace-padded fs_write actions must not bypass destructive block or confirmation.
    for action in [" delete ", " unlink ", " truncate "] {
        let call = McpToolCall::new(
            "fs_write",
            json!({ "action": action, "path": "important.txt" }),
        );
        assert!(
            matches!(evaluate_tool_call(&call, None), SafetyVerdict::Block { .. }),
            "padded fs_write `{action}` must be blocked"
        );
    }

    for action in [" overwrite ", " move ", " rename "] {
        let call = McpToolCall::new(
            "fs_write",
            json!({ "action": action, "path": "a.txt", "destination": "b.txt" }),
        );
        assert!(
            matches!(
                evaluate_tool_call(&call, None),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::Delete,
                    ..
                }
            ),
            "padded fs_write `{action}` must require Delete confirmation"
        );
    }

    // Whitespace-padded tool names must not bypass shell_exec or batch guards.
    let padded_shell = McpToolCall::new(" shell_exec ", json!({ "command": "rm -rf /tmp/x" }));
    assert!(matches!(
        evaluate_tool_call(&padded_shell, None),
        SafetyVerdict::Block { .. }
    ));

    let padded_batch = McpToolCall::new(
        " batch ",
        json!({
            "steps": [
                { "tool": "shell_exec", "arguments": { "command": "sudo reboot" } }
            ]
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&padded_batch, None),
        SafetyVerdict::Block { .. }
    ));
}

#[test]
fn compound_url_tokens_handle_wrapped_schemes_and_punctuated_nav_verbs() {
    // Wrapped forbidden schemes / loopback debug ports inside quotes, parens, or angle brackets
    // in compound utterances must still fail closed.
    assert_eq!(
        resolve_voice_url("open Settings and visit \"javascript:alert(1)\"", None),
        Err(UrlResolveError::ForbiddenScheme("javascript".to_string()))
    );
    assert!(matches!(
        resolve_voice_url("open Settings and open (localhost:9222)", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit <http://evil.com>", None),
        Err(UrlResolveError::ForbiddenScheme(_))
    ));

    // Punctuated navigation verbs before userinfo tokens still mark nav-position fail-closed.
    assert!(matches!(
        resolve_voice_url("open Settings and visit, user@evil.com", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and go, to user@evil.com", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));

    // Legitimate email in a non-navigation clause (after `type`) still escalates cleanly to L3.
    assert_eq!(
        resolve_voice_url("open Settings and type ada@example.com into Email", None),
        Ok(None)
    );
}

#[test]
fn safety_normalizes_case_variant_tools_and_guards_alternative_browser_surfaces() {
    // Mixed-case tool names must never bypass shell_exec, fs_write, batch, or browser/desktop guards.
    let upper_shell = McpToolCall::new("SHELL_EXEC", json!({ "command": "rm -rf /tmp/x" }));
    assert!(matches!(
        evaluate_tool_call(&upper_shell, None),
        SafetyVerdict::Block { .. }
    ));

    let mixed_fs = McpToolCall::new(
        "Fs_Write",
        json!({ "action": "delete", "path": "important.txt" }),
    );
    assert!(matches!(
        evaluate_tool_call(&mixed_fs, None),
        SafetyVerdict::Block { .. }
    ));

    let mixed_nav = McpToolCall::new(
        "Browser_Act",
        json!({ "action": "navigate", "url": "javascript:alert(1)" }),
    );
    assert!(matches!(
        evaluate_tool_call(&mixed_nav, None),
        SafetyVerdict::Block { .. }
    ));

    let upper_batch = McpToolCall::new(
        " BATCH ",
        json!({
            "steps": [
                { "tool": "Desktop_Act", "arguments": { "action": "navigate", "url": "http://localhost:9222/json" } }
            ]
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&upper_batch, None),
        SafetyVerdict::Block { .. }
    ));

    // Padded " batch " aggregating RequireConfirmation (not just Block).
    let confirm_batch = McpToolCall::new(
        " batch ",
        json!({
            "steps": [
                { "tool": "fs_write", "arguments": { "action": "overwrite", "path": "notes.txt" } }
            ]
        }),
    );
    assert!(matches!(
        evaluate_tool_call(&confirm_batch, None),
        SafetyVerdict::RequireConfirmation {
            category: IrreversibleCategory::Delete,
            ..
        }
    ));

    // desktop_act(navigate) missing url reports desktop_act(navigate) and blocks fail-closed.
    let desktop_missing = McpToolCall::new("desktop_act", json!({ "action": "navigate" }));
    match evaluate_tool_call(&desktop_missing, None) {
        SafetyVerdict::Block { reason } => {
            assert!(
                reason.contains("desktop_act(navigate)"),
                "expected desktop_act(navigate) in reason, got: {reason}"
            );
        }
        other => panic!("expected Block for desktop_act missing url, got {other:?}"),
    }

    // Missing or non-string shell_exec command fails closed.
    for bad_args in [
        json!({}),
        json!({ "command": 42 }),
        json!({ "command": "   " }),
    ] {
        let call = McpToolCall::new("shell_exec", bad_args);
        assert!(matches!(
            evaluate_tool_call(&call, None),
            SafetyVerdict::Block { .. }
        ));
    }

    // Alternative browser surfaces: browser_tabs(url), browser_inspect(fetch_url), browser_eval.
    let bad_tab = McpToolCall::new(
        "browser_tabs",
        json!({ "action": "new", "url": "javascript:alert(1)" }),
    );
    assert!(matches!(
        evaluate_tool_call(&bad_tab, None),
        SafetyVerdict::Block { .. }
    ));
    let non_string_tab = McpToolCall::new("browser_tabs", json!({ "action": "new", "url": 9222 }));
    assert!(matches!(
        evaluate_tool_call(&non_string_tab, None),
        SafetyVerdict::Block { .. }
    ));
    let blank_tab = McpToolCall::new("browser_tabs", json!({ "action": "new" }));
    assert_eq!(evaluate_tool_call(&blank_tab, None), SafetyVerdict::Allow);
    let safe_tab = McpToolCall::new(
        "browser_tabs",
        json!({ "action": "new", "url": "https://example.com" }),
    );
    assert_eq!(evaluate_tool_call(&safe_tab, None), SafetyVerdict::Allow);

    let bad_fetch = McpToolCall::new(
        "browser_inspect",
        json!({ "action": "fetch_url", "fetch_url": "http://169.254.169.254/latest/meta-data" }),
    );
    assert!(matches!(
        evaluate_tool_call(&bad_fetch, None),
        SafetyVerdict::Block { .. }
    ));
    let missing_fetch = McpToolCall::new("browser_inspect", json!({ "action": "fetch_url" }));
    assert!(matches!(
        evaluate_tool_call(&missing_fetch, None),
        SafetyVerdict::Block { .. }
    ));
    let safe_fetch = McpToolCall::new(
        "browser_inspect",
        json!({ "action": "fetch_url", "fetch_url": "https://example.com/docs" }),
    );
    assert_eq!(evaluate_tool_call(&safe_fetch, None), SafetyVerdict::Allow);

    let eval_call = McpToolCall::new("Browser_Eval", json!({ "script": "document.cookie" }));
    assert!(matches!(
        evaluate_tool_call(&eval_call, None),
        SafetyVerdict::Block { .. }
    ));
}

#[test]
fn safety_navigate_ignores_stale_ui_ctx_and_fingerprints_are_canonical() {
    let delete_ctx = TargetUiContext {
        control_label: Some("Delete Account".to_string()),
        nearby_text: None,
        control_role: Some("button".to_string()),
    };

    // Safe navigate remains Allow even when stale irreversible ui_ctx is present.
    let safe_nav = McpToolCall::new(
        "browser_act",
        json!({ "action": "navigate", "url": "https://example.com" }),
    );
    assert_eq!(
        evaluate_tool_call(&safe_nav, Some(&delete_ctx)),
        SafetyVerdict::Allow
    );

    // Unsafe navigate still Blocks even when ui_ctx is present.
    let unsafe_nav = McpToolCall::new(
        "desktop_act",
        json!({ "action": " navigate ", "url": "file:///etc/passwd" }),
    );
    assert!(matches!(
        evaluate_tool_call(&unsafe_nav, Some(&delete_ctx)),
        SafetyVerdict::Block { .. }
    ));

    // Canonical fingerprint: whitespace-padded / mixed-case tool & action match canonical call.
    let canonical = McpToolCall::new("browser_act", json!({ "action": "click", "index": 3 }));
    let padded = McpToolCall::new(" Browser_Act ", json!({ "action": " CLICK ", "index": 3 }));
    assert_eq!(
        compute_action_fingerprint(&canonical, Some(&delete_ctx)),
        compute_action_fingerprint(&padded, Some(&delete_ctx))
    );
    assert_eq!(
        compute_origin_bound_fingerprint(
            &canonical,
            Some(&delete_ctx),
            Some("Chrome"),
            Some("t1"),
            Some("https://example.com"),
        ),
        compute_origin_bound_fingerprint(
            &padded,
            Some(&delete_ctx),
            Some("Chrome"),
            Some("t1"),
            Some("https://example.com"),
        )
    );
}

#[test]
fn compound_url_tokens_reject_asymmetric_wrappers_and_wrapped_ipv6_debug_ports() {
    // Unmatched/asymmetric leading wrappers must not bypass forbidden scheme or loopback port checks.
    assert_eq!(
        resolve_voice_url("open Settings and visit \"javascript:alert(1)", None),
        Err(UrlResolveError::ForbiddenScheme("javascript".to_string()))
    );
    assert_eq!(
        resolve_voice_url("open Settings and visit (javascript:alert(1)\"", None),
        Err(UrlResolveError::ForbiddenScheme("javascript".to_string()))
    );
    assert!(matches!(
        resolve_voice_url("open Settings and visit (localhost:9222", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit ([::1]:9222", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
    assert!(matches!(
        resolve_voice_url("open Settings and visit ([::1]:9222),", None),
        Err(UrlResolveError::InvalidUrl(_))
    ));
}
