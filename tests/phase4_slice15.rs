//! Phase 4 Slice 15 — Full 3-Layer (L1 + Live L2 + Live L3) `--bench-live`
//! Execution & Skydive Index Layer Telemetry.
//!
//! Strict RED -> GREEN TDD integration tests verifying:
//! 1. `parse_cli_args` parses `--no-l2` and `--no-l3` on `--bench-live`.
//! 2. `run_external_bench_suite_with_planners` executes L1, L2, and L3 tasks
//!    and reports exact `BenchLayerTelemetry` + `0` vision tokens.
//! 3. `run_external_bench_suite_live_3layer` connects live `rmcp` MCP +
//!    DNS-pinned `L2LiveClient` + DNS-pinned `L3LiveClient` end-to-end.
//! 4. `run_external_bench_suite_live_3layer` honors `no_l2`/`no_l3` flags and
//!    fails closed on SSRF endpoints when enabled.

use computer_use_jarvis::bench::{BenchCategory, BenchSuite, ExpectedBenchOutcome};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLivePlannerConfig, BenchPlanners, ExternalBenchTask,
    run_external_bench_suite_live_3layer, run_external_bench_suite_with_planners,
};
use computer_use_jarvis::daemon::{L2RilPlanner, L3BatchPlanner, PlannedL2Step};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use jarvis_context_router_mcp::l3_batch::L3BatchPlan;
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::{DeltaContext, McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::AbortSignal;
use serde_json::json;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct StubL2Planner;

impl L2RilPlanner for StubL2Planner {
    fn plan_ril<'a>(
        &'a self,
        utterance: &'a str,
        _redacted_snapshot: &'a str,
        _abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        let should_handle = utterance.contains("quick search");
        Box::pin(async move {
            if should_handle {
                Ok(vec![PlannedL2Step::compiled(McpToolCall::new(
                    "browser_act",
                    json!({ "action": "click", "index": 1 }),
                ))])
            } else {
                Ok(Vec::new())
            }
        })
    }
}

struct StubL3Planner;

impl L3BatchPlanner for StubL3Planner {
    fn plan_batch<'a>(
        &'a self,
        utterance: &'a str,
        _redacted_snapshot: &'a str,
        _delta: &'a DeltaContext,
        _abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Option<L3BatchPlan>, String>> + Send + 'a>> {
        let should_handle = utterance.contains("export filtered invoices");
        Box::pin(async move {
            if should_handle {
                Ok(Some(L3BatchPlan {
                    summary: Some("filter and export invoices".to_string()),
                    steps: vec![
                        McpToolCall::new(
                            "browser_act",
                            json!({ "action": "fill", "index": 1, "text": "Q4" }),
                        ),
                        McpToolCall::new("browser_act", json!({ "action": "click", "index": 2 })),
                    ],
                }))
            } else {
                Ok(None)
            }
        })
    }
}

struct LocalReplayTransport;

impl McpTransport for LocalReplayTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async move { Ok(vec!["browser_act".to_string(), "batch".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let tool = call.tool.clone();
        Box::pin(async move {
            Ok(McpToolOutput {
                text: format!("ok:{tool}"),
                is_error: false,
            })
        })
    }
}

async fn spawn_mock_mcp_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock MCP server");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 32 * 1024];
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let req = String::from_utf8_lossy(&buf[..n]);
                let body_start = req.find("\r\n\r\n").map(|i| i + 4).unwrap_or(req.len());
                let body = &req[body_start..];
                let parsed: serde_json::Value =
                    serde_json::from_str(body).unwrap_or_else(|_| json!({}));
                let method = parsed.get("method").and_then(|m| m.as_str()).unwrap_or("");
                let id = parsed.get("id").cloned().unwrap_or(json!(1));

                let (status, resp_body) = match method {
                    "initialize" => (
                        "200 OK",
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "mock-mcp", "version": "0.1.0" }
                            }
                        })
                        .to_string(),
                    ),
                    "notifications/initialized" => ("202 Accepted", String::new()),
                    "tools/list" => (
                        "200 OK",
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [
                                    { "name": "browser_act", "description": "browser", "inputSchema": { "type": "object" } },
                                    { "name": "batch", "description": "batch", "inputSchema": { "type": "object" } }
                                ]
                            }
                        })
                        .to_string(),
                    ),
                    "tools/call" => {
                        let tool_name = parsed
                            .pointer("/params/name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown");
                        (
                            "200 OK",
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": format!("ok:{tool_name}") }],
                                    "isError": false
                                }
                            })
                            .to_string(),
                        )
                    }
                    _ => (
                        "200 OK",
                        json!({ "jsonrpc": "2.0", "id": id, "result": {} }).to_string(),
                    ),
                };

                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    format!("http://{addr}/mcp")
}

async fn spawn_mock_l2_sse_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock L2 server");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16 * 1024];
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let sse_body = if req.contains("quick search") {
                    "data: {\"choices\":[{\"delta\":{\"content\":\"c 1\\n\"}}]}\n\ndata: [DONE]\n\n"
                } else {
                    "data: [DONE]\n\n"
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
                    sse_body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

async fn spawn_mock_l3_json_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock L3 server");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 32 * 1024];
                let _ = socket.read(&mut buf).await;
                let content = r#"{"summary":"live 3-layer batch","steps":[{"tool":"browser_act","arguments":{"action":"fill","index":1,"text":"Q4"}},{"tool":"browser_act","arguments":{"action":"click","index":2}}]}"#;
                let body = json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": content }
                    }]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

fn three_layer_tasks() -> Vec<ExternalBenchTask> {
    vec![
        ExternalBenchTask {
            id: "t-l1".to_string(),
            suite: BenchSuite::RealtimeBench15,
            category: BenchCategory::Work,
            utterance: "scroll down".to_string(),
            url: Some("https://example.test/home".to_string()),
            window_title: "Browser".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            raw_snapshot: "[1] Search\n[2] Apply".to_string(),
            controls: Vec::new(),
            target_rect: None,
            expected: ExpectedBenchOutcome::ExecutedTool("browser_act".to_string()),
            mid_task_steer: None,
            vision_tokens_used: 0,
        },
        ExternalBenchTask {
            id: "t-l2".to_string(),
            suite: BenchSuite::RealtimeBench15,
            category: BenchCategory::Form,
            utterance: "please run quick search now".to_string(),
            url: Some("https://example.test/home".to_string()),
            window_title: "Browser".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            raw_snapshot: "[1] Search\n[2] Apply".to_string(),
            controls: Vec::new(),
            target_rect: None,
            expected: ExpectedBenchOutcome::ExecutedTool("browser_act".to_string()),
            mid_task_steer: None,
            vision_tokens_used: 0,
        },
        ExternalBenchTask {
            id: "t-l3".to_string(),
            suite: BenchSuite::SkyBench,
            category: BenchCategory::Work,
            utterance: "export filtered invoices for Q4".to_string(),
            url: Some("https://example.test/invoices".to_string()),
            window_title: "Billing".to_string(),
            active_tab_id: Some("tab-2".to_string()),
            raw_snapshot: "[1] Search\n[2] Apply".to_string(),
            controls: Vec::new(),
            target_rect: None,
            expected: ExpectedBenchOutcome::ExecutedTool("batch".to_string()),
            mid_task_steer: None,
            vision_tokens_used: 0,
        },
    ]
}

#[test]
fn cli_parser_supports_bench_live_no_l2_and_no_l3_flags() {
    let args: Vec<String> = [
        "--bench-live",
        "suite.jsonl",
        "--live-mcp",
        "--trials",
        "2",
        "--no-l2",
        "--no-l3",
        "--json",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let cmd = parse_cli_args(&args).expect("parse --bench-live flags");
    match cmd {
        CliCommand::BenchLive(opts) => {
            assert_eq!(opts.suite_path, "suite.jsonl");
            assert_eq!(opts.trials, 2);
            assert_eq!(opts.execution_mode, Some(BenchExecutionMode::LiveMcp));
            assert!(opts.no_l2);
            assert!(opts.no_l3);
            assert!(opts.json_output);
        }
        other => panic!("expected BenchLive, got {other:?}"),
    }
}

#[tokio::test]
async fn bench_live_with_planners_tracks_3_layer_telemetry_and_zero_vision_tokens() {
    let tasks = three_layer_tasks();
    let planners = BenchPlanners {
        l2: Arc::new(StubL2Planner),
        l3: Arc::new(StubL3Planner),
        l2_enabled: true,
        l3_enabled: true,
    };
    let report = run_external_bench_suite_with_planners(
        "three-layer-stub",
        BenchExecutionMode::Replay,
        &tasks,
        2,
        || LocalReplayTransport,
        planners,
    )
    .await;

    assert_eq!(report.total_tasks, 3);
    assert_eq!(report.pass_at_1_count, 3);
    assert_eq!(report.pass_all_count, 3);
    assert_eq!(report.total_vision_tokens, 0);
    assert_eq!(report.transport_errors, 0);
    assert!(report.layer_telemetry.l2_enabled);
    assert!(report.layer_telemetry.l3_enabled);
    assert_eq!(report.layer_telemetry.l1_reflex_executed, 2);
    assert_eq!(report.layer_telemetry.l2_ril_executed, 2);
    assert_eq!(report.layer_telemetry.l3_batch_executed, 2);
    assert_eq!(report.layer_telemetry.escalated_l3_unhandled, 0);
}

#[tokio::test]
async fn bench_live_3layer_executes_live_over_rmcp_l2_sse_and_l3_json() {
    let mcp_url = spawn_mock_mcp_server().await;
    let l2_url = spawn_mock_l2_sse_server().await;
    let l3_url = spawn_mock_l3_json_server().await;

    let planner_cfg = BenchLivePlannerConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url),
            l2_endpoint: Some(l2_url),
            l2_model: "qwen3.5-9b-instruct".to_string(),
            l3_endpoint: Some(l3_url),
            l3_model: "gpt-6.3-astra-low".to_string(),
            ..McpEndpointConfig::default()
        },
        no_l2: false,
        no_l3: false,
    };

    let tasks = three_layer_tasks();
    let report = run_external_bench_suite_live_3layer("live-3layer", &tasks, 1, &planner_cfg)
        .await
        .expect("live 3-layer benchmark succeeds");

    assert_eq!(report.execution_mode, BenchExecutionMode::LiveMcp);
    assert_eq!(report.pass_at_1_count, 3);
    assert_eq!(report.pass_all_count, 3);
    assert_eq!(report.transport_errors, 0);
    assert!(report.layer_telemetry.l2_enabled);
    assert!(report.layer_telemetry.l3_enabled);
    assert_eq!(report.layer_telemetry.l1_reflex_executed, 1);
    assert_eq!(report.layer_telemetry.l2_ril_executed, 1);
    assert_eq!(report.layer_telemetry.l3_batch_executed, 1);
    assert_eq!(report.layer_telemetry.escalated_l3_unhandled, 0);
}

#[tokio::test]
async fn bench_live_3layer_honors_no_l2_no_l3_and_blocks_ssrf_when_enabled() {
    let mcp_url = spawn_mock_mcp_server().await;
    let tasks = vec![three_layer_tasks().pop().expect("l3 task")];

    // 1. SSRF L3 endpoint fails closed when no_l3 == false.
    let ssrf_cfg = BenchLivePlannerConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url.clone()),
            l3_endpoint: Some("http://169.254.169.254/v1/chat/completions".to_string()),
            l3_model: "gpt-6.3-astra-low".to_string(),
            ..McpEndpointConfig::default()
        },
        no_l2: true,
        no_l3: false,
    };
    assert!(
        run_external_bench_suite_live_3layer("ssrf-l3", &tasks, 1, &ssrf_cfg)
            .await
            .is_err()
    );

    // 2. With no_l2=true and no_l3=true, invalid L2/L3 endpoints are ignored and task escalates cleanly.
    let disabled_cfg = BenchLivePlannerConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url),
            l2_endpoint: Some("http://169.254.169.254/v1/chat/completions".to_string()),
            l3_endpoint: Some("http://169.254.169.254/v1/chat/completions".to_string()),
            ..McpEndpointConfig::default()
        },
        no_l2: true,
        no_l3: true,
    };
    let report = run_external_bench_suite_live_3layer("disabled-l2-l3", &tasks, 1, &disabled_cfg)
        .await
        .expect("disabled L2/L3 bypasses invalid endpoints");
    assert!(!report.layer_telemetry.l2_enabled);
    assert!(!report.layer_telemetry.l3_enabled);
    assert_eq!(report.layer_telemetry.escalated_l3_unhandled, 1);
    assert_eq!(report.layer_telemetry.l3_batch_executed, 0);
}
