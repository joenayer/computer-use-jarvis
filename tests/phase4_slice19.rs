use computer_use_jarvis::bench_diff::{BenchDiffError, RegressionThresholds};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLivePlannerConfig, BenchReportFormat,
};
use computer_use_jarvis::bench_pack::{
    BenchPackReport, compare_bench_pack_reports, export_bench_pack_report,
    export_bench_pack_report_with_diff, load_bench_pack_report_file,
    render_pack_baseline_diff_markdown, run_bench_pack_live_3layer, run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use jarvis_context_router_mcp::McpEndpointConfig;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis-slice19-{prefix}-{pid}-{seq}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_bench_pack_baseline_and_thresholds_and_rejects_duplicate_booleans() {
    let parsed = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--trials",
        "2",
        "--compare-baseline",
        "pack_base.json",
        "--fail-on-regression",
        "--max-pass-at-1-drop",
        "3.0",
        "--max-pass-all-drop",
        "4.0",
        "--max-p95-ratio",
        "1.75",
        "--max-vision-increase",
        "8",
        "--max-transport-errors",
        "2",
    ]))
    .expect("parse --bench-pack with baseline & thresholds");

    let CliCommand::BenchPack(opts) = parsed else {
        panic!("expected BenchPack");
    };
    assert_eq!(opts.compare_baseline.as_deref(), Some("pack_base.json"));
    assert!(opts.fail_on_regression);
    assert_eq!(
        opts.thresholds,
        RegressionThresholds {
            max_pass_at_1_drop_pp: 3.0,
            max_pass_all_drop_pp: 4.0,
            max_transport_error_increase: 2,
            max_vision_token_increase: 8,
            max_p95_latency_ratio: Some(1.75),
            max_category_pass_at_1_drop_pp: None,
            max_category_pass_all_drop_pp: None,
            max_category_p95_latency_ratio: None,
            max_category_vision_token_increase: None,
            fail_on_removed_category: false,
            fail_on_removed_suite: false,
            fail_on_removed_task: false,
        }
    );

    // Thresholds / --fail-on-regression require --compare-baseline on --bench-pack.
    assert!(parse_cli_args(&s(&["--bench-pack", "suites", "--fail-on-regression"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-pack", "suites", "--max-p95-ratio", "1.5"])).is_err());

    // Duplicate boolean/mode flags are rejected on both --bench-live and --bench-pack.
    for dup in [
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--json",
            "--json",
        ],
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--replay",
            "--replay",
        ],
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--no-l2",
            "--no-l2",
        ],
        vec!["--bench-pack", "suites", "--no-l3", "--no-l3"],
        vec!["--bench-pack", "suites", "--live-mcp", "--replay"],
        vec!["--bench-pack", "suites", "--json", "--format", "markdown"],
        vec!["--bench-pack", "suites", "--trials", "2", "--trials", "3"],
        vec![
            "--bench-pack",
            "suites",
            "--out",
            "a.json",
            "--out",
            "b.json",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--format",
            "json",
            "--format",
            "markdown",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "a.json",
            "--compare-baseline",
            "b.json",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-p95-ratio",
            "1.5",
            "--max-p95-ratio",
            "2.0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--fail-on-regression",
            "--fail-on-regression",
        ],
    ] {
        assert!(
            parse_cli_args(&s(&dup)).is_err(),
            "duplicate boolean/mode flag must fail: {dup:?}"
        );
    }
}

#[tokio::test]
async fn load_bench_pack_report_file_round_trips_and_fails_closed() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let tmp = unique_temp_dir("load-pack");
    let pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run pack");
    let json_path = tmp.join("pack_base.json");
    export_bench_pack_report(&pack, &json_path, BenchReportFormat::Json).expect("export pack");

    let loaded = load_bench_pack_report_file(&json_path).expect("load pack baseline");
    assert_eq!(loaded.total_tasks, 24);
    assert_eq!(loaded.suite_count, 2);

    // Reject traversal, missing file, bad JSON, corrupted invariants.
    assert!(load_bench_pack_report_file(Path::new("../pack_base.json")).is_err());
    assert!(load_bench_pack_report_file(&tmp.join("missing.json")).is_err());

    let bad_json = tmp.join("bad.json");
    std::fs::write(&bad_json, "{not json").expect("write bad json");
    assert!(load_bench_pack_report_file(&bad_json).is_err());

    let mut bad_pack = pack.clone();
    bad_pack.suite_count = 99;
    let bad_inv = tmp.join("bad_inv.json");
    std::fs::write(
        &bad_inv,
        serde_json::to_string_pretty(&bad_pack).expect("ser"),
    )
    .expect("write bad inv");
    assert!(load_bench_pack_report_file(&bad_inv).is_err());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym = tmp.join("pack_link.json");
        symlink(&json_path, &sym).expect("symlink");
        assert!(load_bench_pack_report_file(&sym).is_err());
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn compare_bench_pack_reports_tracks_regressions_suite_changes_and_sanitizes_markdown() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let base = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run base pack");

    // Identical pack passes with 0 regressions.
    let clean = compare_bench_pack_reports(&base, &base, &RegressionThresholds::default())
        .expect("clean pack diff");
    assert!(!clean.regressed);
    assert!(clean.regression_reasons.is_empty());
    assert!(clean.added_suites.is_empty());
    assert!(clean.removed_suites.is_empty());
    assert_eq!(clean.suite_diffs.len(), 2);

    // Trials mismatch fails closed.
    let mut wrong_trials = base.clone();
    wrong_trials.trials = 3;
    for suite in &mut wrong_trials.suites {
        suite.trials = 3;
    }
    assert!(
        compare_bench_pack_reports(&base, &wrong_trials, &RegressionThresholds::default()).is_err()
    );

    // Regressed pack triggers pass@1, p95 zero-baseline, vision tokens, transport errors, and added/removed suites.
    let mut regressed_base = base.clone();
    regressed_base.p50_latency_us = 0;
    regressed_base.p95_latency_us = 0;
    let mut current = base.clone();
    // Mutate underlying suite[0] results cleanly and recompute pack aggregates to preserve invariants.
    for task in current.suites[0].results.iter_mut().take(2) {
        task.pass_at_1 = false;
        task.pass_all = false;
        task.passed_trials = 0;
    }
    current.suites[0].pass_at_1_count = current.suites[0].pass_at_1_count.saturating_sub(2);
    current.suites[0].pass_all_count = current.suites[0]
        .pass_all_count
        .min(current.suites[0].pass_at_1_count);
    current.suites[0].pass_at_1_pct =
        (current.suites[0].pass_at_1_count as f64 / current.suites[0].total_tasks as f64) * 100.0;
    current.suites[0].pass_all_pct =
        (current.suites[0].pass_all_count as f64 / current.suites[0].total_tasks as f64) * 100.0;
    current.suites[0].total_vision_tokens = 12;
    current.suites[0].transport_errors = 1;
    current.overall_pass_at_1_count = current.suites.iter().map(|s| s.pass_at_1_count).sum();
    current.overall_pass_all_count = current.suites.iter().map(|s| s.pass_all_count).sum();
    current.overall_pass_at_1_pct =
        (current.overall_pass_at_1_count as f64 / current.total_tasks as f64) * 100.0;
    current.overall_pass_all_pct =
        (current.overall_pass_all_count as f64 / current.total_tasks as f64) * 100.0;
    current.p50_latency_us = 100;
    current.p95_latency_us = 250;
    current.total_vision_tokens = current.suites.iter().map(|s| s.total_vision_tokens).sum();
    current.total_transport_errors = current.suites.iter().map(|s| s.transport_errors).sum();
    current.suites[0].category_breakdown.clear();
    current.category_breakdown.clear();
    current.suites[1].suite_name = "new_suite|evil\x1b[31m<script>\u{202E}".to_string();

    let diff = compare_bench_pack_reports(
        &regressed_base,
        &current,
        &RegressionThresholds {
            max_p95_latency_ratio: Some(1.5),
            ..Default::default()
        },
    )
    .expect("regressed pack diff");
    assert!(diff.regressed);
    assert!(diff.regression_reasons.len() >= 4);
    assert_eq!(diff.added_suites.len(), 1);
    assert_eq!(diff.removed_suites.len(), 1);

    let md = render_pack_baseline_diff_markdown(&diff);
    assert!(md.contains("## Pack Baseline Regression Diff"));
    assert!(!md.contains('\x1b'));
    assert!(!md.contains('\u{202E}'));
    assert!(!md.contains("<script>"));
    assert!(!md.contains("new_suite|evil"));

    let tmp = unique_temp_dir("export-diff");
    let out_md = tmp.join("pack_with_diff.md");
    export_bench_pack_report_with_diff(&current, Some(&diff), &out_md, BenchReportFormat::Markdown)
        .expect("export pack markdown with diff");
    let disk = std::fs::read_to_string(&out_md).expect("read exported md");
    assert!(disk.contains("# Jarvis Skydive Index Multi-Suite Report"));
    assert!(disk.contains("## Pack Baseline Regression Diff"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn binary_bench_pack_compare_baseline_enforces_thresholds_and_exports_diff_markdown() {
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let tmp = unique_temp_dir("cli-pack-diff");
    let base_path = tmp.join("pack_base.json");

    let base_run = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--out",
            base_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("export pack baseline");
    assert!(
        base_run.status.success(),
        "pack baseline export failed: {}",
        String::from_utf8_lossy(&base_run.stderr)
    );

    // Mutate baseline p50/p95 to 1us so strict ratio fails and lenient passes.
    let mut base_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&base_path).expect("read base"))
            .expect("parse base");
    base_json["p50_latency_us"] = serde_json::json!(1);
    base_json["p95_latency_us"] = serde_json::json!(1);
    std::fs::write(
        &base_path,
        serde_json::to_string_pretty(&base_json).expect("ser"),
    )
    .expect("rewrite base");

    let diff_md_path = tmp.join("pack_diff.md");
    let lenient = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-p95-ratio",
            "1000000.0",
            "--fail-on-regression",
            "--out",
            diff_md_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run lenient pack diff");
    assert!(
        lenient.status.success(),
        "lenient pack diff should pass: stdout={} stderr={}",
        String::from_utf8_lossy(&lenient.stdout),
        String::from_utf8_lossy(&lenient.stderr)
    );
    let md = std::fs::read_to_string(&diff_md_path).expect("read pack_diff.md");
    assert!(md.contains("## Pack Baseline Regression Diff"));

    let strict = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-p95-ratio",
            "1.0",
            "--fail-on-regression",
        ])
        .output()
        .expect("run strict pack diff");
    assert!(!strict.status.success(), "strict pack p95 ratio must fail");
    assert!(
        String::from_utf8_lossy(&strict.stderr).contains("regression:"),
        "expected regression reason on stderr: {}",
        String::from_utf8_lossy(&strict.stderr)
    );

    // JSON mode keeps stdout pure JSON while routing pack-baseline-diff to stderr.
    let json_run = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--json",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-p95-ratio",
            "1000000.0",
        ])
        .output()
        .expect("run json pack diff");
    assert!(json_run.status.success(), "json pack diff should succeed");
    let parsed_stdout: BenchPackReport =
        serde_json::from_slice(&json_run.stdout).expect("stdout must parse cleanly as JSON");
    assert_eq!(parsed_stdout.suite_count, 2);
    assert!(
        String::from_utf8_lossy(&json_run.stderr).contains("pack-baseline-diff [PASS]:"),
        "expected pack-baseline-diff on stderr in JSON mode: {}",
        String::from_utf8_lossy(&json_run.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn pack_invariants_reject_inconsistent_counts_disjoint_packs_and_catch_masked_suite_regressions()
 {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let base = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run base pack");

    // p50 > p95 rejected in both pack and suite invariants.
    let mut bad_p50 = base.clone();
    bad_p50.p50_latency_us = bad_p50.p95_latency_us.saturating_add(10);
    assert!(matches!(
        compare_bench_pack_reports(&bad_p50, &base, &RegressionThresholds::default()),
        Err(BenchDiffError::InvalidReport(_))
    ));

    // overall_pass_all_count > overall_pass_at_1_count and suite-sum mismatch rejected.
    let mut bad_sum = base.clone();
    bad_sum.overall_pass_at_1_count = bad_sum.overall_pass_at_1_count.saturating_sub(1);
    bad_sum.overall_pass_at_1_pct =
        (bad_sum.overall_pass_at_1_count as f64 / bad_sum.total_tasks as f64) * 100.0;
    assert!(matches!(
        compare_bench_pack_reports(&base, &bad_sum, &RegressionThresholds::default()),
        Err(BenchDiffError::InvalidReport(_))
    ));

    // Disjoint packs (0 overlapping suites) fail closed with IncompatibleReports.
    let mut disjoint = base.clone();
    disjoint.suites[0].suite_name = "other_suite_a.jsonl".to_string();
    disjoint.suites[1].suite_name = "other_suite_b.jsonl".to_string();
    assert!(matches!(
        compare_bench_pack_reports(&base, &disjoint, &RegressionThresholds::default()),
        Err(BenchDiffError::IncompatibleReports(_))
    ));

    // Masked regression: Suite A drops pass@1 by 1 while Suite B improves by 1 -> net pack delta is 0,
    // yet per-suite regression propagation must still flag regressed = true.
    let mut masked_base = base.clone();
    masked_base.suites[1].results[0].pass_at_1 = false;
    masked_base.suites[1].results[0].pass_all = false;
    masked_base.suites[1].results[0].passed_trials = 0;
    masked_base.suites[1].pass_at_1_count = masked_base.suites[1].pass_at_1_count.saturating_sub(1);
    masked_base.suites[1].pass_all_count = masked_base.suites[1]
        .pass_all_count
        .min(masked_base.suites[1].pass_at_1_count);
    masked_base.suites[1].pass_at_1_pct = (masked_base.suites[1].pass_at_1_count as f64
        / masked_base.suites[1].total_tasks as f64)
        * 100.0;
    masked_base.suites[1].pass_all_pct = (masked_base.suites[1].pass_all_count as f64
        / masked_base.suites[1].total_tasks as f64)
        * 100.0;
    masked_base.overall_pass_at_1_count =
        masked_base.suites.iter().map(|s| s.pass_at_1_count).sum();
    masked_base.overall_pass_all_count = masked_base.suites.iter().map(|s| s.pass_all_count).sum();
    masked_base.overall_pass_at_1_pct =
        (masked_base.overall_pass_at_1_count as f64 / masked_base.total_tasks as f64) * 100.0;
    masked_base.overall_pass_all_pct =
        (masked_base.overall_pass_all_count as f64 / masked_base.total_tasks as f64) * 100.0;
    masked_base.suites[1].category_breakdown.clear();
    masked_base.category_breakdown.clear();

    let mut masked_curr = base.clone();
    masked_curr.suites[0].results[0].pass_at_1 = false;
    masked_curr.suites[0].results[0].pass_all = false;
    masked_curr.suites[0].results[0].passed_trials = 0;
    masked_curr.suites[0].pass_at_1_count = masked_curr.suites[0].pass_at_1_count.saturating_sub(1);
    masked_curr.suites[0].pass_all_count = masked_curr.suites[0]
        .pass_all_count
        .min(masked_curr.suites[0].pass_at_1_count);
    masked_curr.suites[0].pass_at_1_pct = (masked_curr.suites[0].pass_at_1_count as f64
        / masked_curr.suites[0].total_tasks as f64)
        * 100.0;
    masked_curr.suites[0].pass_all_pct = (masked_curr.suites[0].pass_all_count as f64
        / masked_curr.suites[0].total_tasks as f64)
        * 100.0;
    masked_curr.overall_pass_at_1_count =
        masked_curr.suites.iter().map(|s| s.pass_at_1_count).sum();
    masked_curr.overall_pass_all_count = masked_curr.suites.iter().map(|s| s.pass_all_count).sum();
    masked_curr.overall_pass_at_1_pct =
        (masked_curr.overall_pass_at_1_count as f64 / masked_curr.total_tasks as f64) * 100.0;
    masked_curr.overall_pass_all_pct =
        (masked_curr.overall_pass_all_count as f64 / masked_curr.total_tasks as f64) * 100.0;
    masked_curr.suites[0].category_breakdown.clear();
    masked_curr.category_breakdown.clear();

    let masked_diff =
        compare_bench_pack_reports(&masked_base, &masked_curr, &RegressionThresholds::default())
            .expect("masked pack diff");
    assert!(masked_diff.pass_at_1_delta_pp.abs() < 1e-9);
    assert!(
        masked_diff.regressed,
        "per-suite regression must propagate even when overall pack delta is 0"
    );

    // Exact FLOAT_EPS boundary tolerance: ratio == max_p95_latency_ratio must pass.
    let mut eps_base = base.clone();
    eps_base.p50_latency_us = 100;
    eps_base.p95_latency_us = 100;
    let mut eps_curr = base.clone();
    eps_curr.p50_latency_us = 100;
    eps_curr.p95_latency_us = 150;
    let eps_diff = compare_bench_pack_reports(
        &eps_base,
        &eps_curr,
        &RegressionThresholds {
            max_p95_latency_ratio: Some(1.5),
            ..Default::default()
        },
    )
    .expect("eps pack diff");
    assert!(
        !eps_diff.regressed,
        "exact 1.5x ratio must pass within FLOAT_EPS"
    );
}

async fn spawn_counting_mock_mcp_server() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock MCP server");
    let addr = listener.local_addr().expect("local addr");
    let init_count = Arc::new(AtomicUsize::new(0));
    let init_clone = Arc::clone(&init_count);
    let seq = Arc::new(AtomicU64::new(0));
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let init_inner = Arc::clone(&init_clone);
            let seq_inner = Arc::clone(&seq);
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
                    "initialize" => {
                        init_inner.fetch_add(1, Ordering::SeqCst);
                        (
                            "200 OK",
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2025-03-26",
                                    "capabilities": { "tools": {} },
                                    "serverInfo": { "name": "mock-mcp-pool", "version": "0.1.0" }
                                }
                            })
                            .to_string(),
                        )
                    }
                    "notifications/initialized" => ("202 Accepted", String::new()),
                    "tools/list" => (
                        "200 OK",
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [
                                    { "name": "browser_act", "description": "browser", "inputSchema": { "type": "object" } },
                                    { "name": "browser_snapshot", "description": "snapshot", "inputSchema": { "type": "object" } },
                                    { "name": "desktop_observe", "description": "observe", "inputSchema": { "type": "object" } }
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
                        let text = match tool_name {
                            "desktop_observe" => json!({
                                "active_window": "Browser",
                                "url": "https://example.test/home",
                                "active_tab_id": "tab-1"
                            })
                            .to_string(),
                            "browser_snapshot" => {
                                let rev = seq_inner.fetch_add(1, Ordering::SeqCst) + 1;
                                json!({
                                    "snapshot": format!("[1] Search\n#rev={rev}"),
                                    "url": "https://example.test/home",
                                    "tab_id": "tab-1"
                                })
                                .to_string()
                            }
                            _ => format!("ok:{tool_name}"),
                        };
                        (
                            "200 OK",
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": text }],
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
    (format!("http://127.0.0.1:{}/mcp", addr.port()), init_count)
}

#[tokio::test]
async fn run_bench_pack_live_3layer_pools_single_mcp_session_across_suites() {
    let (mcp_url, init_count) = spawn_counting_mock_mcp_server().await;
    let tmp = unique_temp_dir("live-pool");
    let task_line = serde_json::json!({
        "id": "scroll-1",
        "suite": "SkyBench",
        "category": "Work",
        "utterance": "scroll down",
        "window_title": "Browser",
        "url": "https://example.test/home",
        "active_tab_id": "tab-1",
        "raw_snapshot": "[1] Search",
        "expected": { "ExecutedTool": "browser_act" }
    })
    .to_string();
    std::fs::write(tmp.join("suite_a.jsonl"), format!("{task_line}\n")).expect("write suite_a");
    std::fs::write(tmp.join("suite_b.jsonl"), format!("{task_line}\n")).expect("write suite_b");

    let cfg = BenchLivePlannerConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url),
            ..Default::default()
        },
        no_l2: true,
        no_l3: true,
        custom_mask_patterns: Vec::new(),
    };

    let pack = run_bench_pack_live_3layer(&tmp, 1, &cfg)
        .await
        .expect("run live pack with pooled session");

    assert_eq!(
        init_count.load(Ordering::SeqCst),
        1,
        "run_bench_pack_live_3layer must pool a single MCP initialize handshake across all suites"
    );
    assert_eq!(pack.execution_mode, BenchExecutionMode::LiveMcp);
    assert_eq!(pack.suite_count, 2);
    assert_eq!(pack.total_tasks, 2);
    assert_eq!(pack.overall_pass_at_1_count, 2);
    assert_eq!(pack.total_transport_errors, 0);
    assert_eq!(pack.suites[0].suite_name, "suite_a.jsonl");
    assert_eq!(pack.suites[1].suite_name, "suite_b.jsonl");
    assert_eq!(pack.suites[0].layer_telemetry.l1_reflex_executed, 1);
    assert_eq!(pack.suites[1].layer_telemetry.l1_reflex_executed, 1);

    let _ = std::fs::remove_dir_all(&tmp);
}
