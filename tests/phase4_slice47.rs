use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::ril::compile_ril;
use jarvis_context_router_mcp::safety::{
    IrreversibleCategory, SafetyVerdict, TargetUiContext, evaluate_tool_call, guard_tool_call,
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
