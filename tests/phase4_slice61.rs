use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::l3_batch::{
    L3BatchPlan, L3BatchPreScan, compile_verified_l3_batch, parse_l3_batch_json,
};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient};
use jarvis_context_router_mcp::{DeltaContext, McpToolCall};
use jarvis_hotkey_abort::AbortSignal;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_single_http_server(raw_response: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf).await;
            let _ = stream.write_all(&raw_response).await;
            let _ = stream.flush().await;
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

#[test]
fn l3_batch_blocks_invisible_char_obfuscated_tool_names() {
    let controls = vec![VisibleControl {
        index: 1,
        role: Some("button".to_string()),
        label: "Submit".to_string(),
        nearby_text: None,
    }];

    for obfuscated_tool in [
        "b\u{200B}atch",
        "browser_act\u{202E}",
        "desktop_act\u{E0001}",
        "browser\u{3164}act",
    ] {
        let plan = L3BatchPlan {
            steps: vec![McpToolCall::new(
                obfuscated_tool,
                json!({ "action": "click", "index": 1 }),
            )],
            summary: Some("Safe summary".to_string()),
        };
        match compile_verified_l3_batch(&plan, &controls) {
            L3BatchPreScan::Blocked { reason } => {
                assert!(
                    reason.contains("invalid")
                        || reason.contains("control")
                        || reason.contains("invisible"),
                    "expected invalid tool name block reason for {obfuscated_tool:?}, got: {reason}"
                );
            }
            other => panic!(
                "obfuscated tool name {obfuscated_tool:?} must be Blocked fail-closed, got {other:?}"
            ),
        }
    }
}

#[test]
fn l3_batch_blocks_invisible_char_and_control_obfuscated_actions() {
    let controls = vec![VisibleControl {
        index: 1,
        role: Some("button".to_string()),
        label: "Submit".to_string(),
        nearby_text: None,
    }];

    for (action, args) in [
        (
            "nav\u{200B}igate",
            json!({ "action": "nav\u{200B}igate", "url": "http://127.0.0.1/admin" }),
        ),
        ("cl\u{200B}ick", json!({ "action": "cl\u{200B}ick" })),
        (
            "click\u{0000}",
            json!({ "action": "click\u{0000}", "index": 1 }),
        ),
        (
            "fill\nnow",
            json!({ "action": "fill\nnow", "index": 1, "text": "hello" }),
        ),
    ] {
        let plan = L3BatchPlan {
            steps: vec![McpToolCall::new("browser_act", args)],
            summary: Some("Action test".to_string()),
        };
        match compile_verified_l3_batch(&plan, &controls) {
            L3BatchPreScan::Blocked { reason } => {
                assert!(
                    reason.contains("action"),
                    "expected invalid action block reason for {action:?}, got: {reason}"
                );
            }
            other => {
                panic!("obfuscated action {action:?} must be Blocked fail-closed, got {other:?}")
            }
        }
    }
}

#[test]
fn l3_batch_summary_strips_bidi_zero_width_tags_and_fillers() {
    let raw = r#"{"summary":"Click \u202Esubmit\u200B\u3164\uFE0F now","steps":[{"tool":"browser_act","arguments":{"action":"click","index":1}}]}"#;
    let parsed = parse_l3_batch_json(raw).expect("parse valid JSON");
    assert_eq!(
        parsed.summary.as_deref(),
        Some("Click submit now"),
        "parse_l3_batch_json must strip bidi, ZWSP, Hangul filler, and variation selectors"
    );

    // Direct compile_verified_l3_batch on a manually constructed plan with invisible-only summary
    // must fall back cleanly to the default step-count summary.
    let controls = vec![VisibleControl {
        index: 1,
        role: Some("button".to_string()),
        label: "Submit".to_string(),
        nearby_text: None,
    }];
    let manual_plan = L3BatchPlan {
        steps: vec![McpToolCall::new(
            "browser_act",
            json!({ "action": "click", "index": 1 }),
        )],
        summary: Some("\u{202E}\u{200B}\u{E0001}\u{2800}".to_string()),
    };
    match compile_verified_l3_batch(&manual_plan, &controls) {
        L3BatchPreScan::Ready { summary, .. } => {
            assert_eq!(summary, "L3 batch (1 steps)");
        }
        other => panic!("expected Ready with fallback summary, got {other:?}"),
    }
}

#[tokio::test]
async fn l3_live_client_redacts_custom_mask_patterns_and_bidi_in_plan_summary() {
    let custom_secret = "ACME-INTERNAL-998877";
    let inner_plan = format!(
        r#"{{"summary":"Open \u202Eaccount {custom_secret}\u200B portal","steps":[{{"tool":"browser_act","arguments":{{"action":"click","index":1}}}}]}}"#
    );
    let envelope = serde_json::json!({
        "choices": [
            {
                "message": {
                    "content": inner_plan
                }
            }
        ]
    })
    .to_string();

    let mut raw_resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        envelope.len()
    )
    .into_bytes();
    raw_resp.extend_from_slice(envelope.as_bytes());

    let url = spawn_single_http_server(raw_resp).await;
    let cfg = L3ClientConfig::new(url, "gpt-planner").expect("cfg");
    let client = L3LiveClient::connect(cfg).await.expect("connect");
    let signal = AbortSignal::new();
    let delta = DeltaContext::default();

    let plan = client
        .plan_batch(
            "open portal",
            "[1] button Open",
            &delta,
            &[custom_secret],
            &signal,
        )
        .await
        .expect("plan must parse cleanly");
    let summary = plan.summary.as_deref().expect("summary present");
    assert!(
        !summary.contains(custom_secret),
        "custom mask pattern must be redacted from L3 plan summary: {summary:?}"
    );
    assert!(
        !summary.contains('\u{202E}') && !summary.contains('\u{200B}'),
        "bidi and ZWSP must be stripped from L3 plan summary: {summary:?}"
    );
    assert_eq!(summary, "Open account [REDACTED:custom] portal");
}

#[test]
fn l3_batch_summary_strips_invisible_chars_before_redacting_split_secrets() {
    let custom_secret = "ACME-INTERNAL-998877";
    for split_secret_json in [
        r#"{"summary":"Token ACME-IN\u200BTER\u202ENAL-998877 leaked","steps":[{"tool":"browser_act","arguments":{"action":"click","index":1}}]}"#,
        r#"{"summary":"Token ACME-IN\u0007TER\u3164NAL-998877 leaked","steps":[{"tool":"browser_act","arguments":{"action":"click","index":1}}]}"#,
    ] {
        let parsed = jarvis_context_router_mcp::l3_batch::parse_l3_batch_json_with_masks(
            split_secret_json,
            &[custom_secret],
        )
        .expect("parse valid JSON");
        let summary = parsed.summary.as_deref().expect("summary present");
        assert!(
            !summary.contains(custom_secret),
            "invisible/control-split secret must not reassemble after stripping: {summary:?}"
        );
        assert_eq!(summary, "Token [REDACTED:custom] leaked");
    }
}
