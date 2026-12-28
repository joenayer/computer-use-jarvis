//! Phase 4 Slice 17 integration tests:
//! - Shipped official Skydive / Realtime-Bench 1.5 JSONL suites (`suites/`).
//! - Baseline JSON report loading (fail-closed path/symlink/size/invariant checks).
//! - Regression diff calculation (`compare_bench_reports`) & Markdown diff rendering.
//! - CLI flag parsing for `--compare-baseline` and `--fail-on-regression`.

use computer_use_jarvis::bench::{BenchCategory, BenchSuite, ExpectedBenchOutcome};
use computer_use_jarvis::bench_diff::{
    BenchDiffError, MAX_BASELINE_REPORT_BYTES, RegressionThresholds, compare_bench_reports,
    load_bench_report_file, render_baseline_diff_markdown,
};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLayerTelemetry, BenchPlanners, BenchReportFormat, ExternalBenchTask,
    LiveBenchReport, LiveBenchTaskResult, SkydiveBaselineComparison, export_bench_report,
    export_bench_report_with_diff, load_external_bench_file, run_external_bench_suite,
    run_external_bench_suite_with_planners,
};
use computer_use_jarvis::daemon::{L2RilPlanner, NoopL3BatchPlanner, PlannedL2Step};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_hotkey_abort::AbortSignal;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("jarvis-{prefix}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn sample_report(
    suite_name: &str,
    pass_at_1_pct: f64,
    pass_all_pct: f64,
    p95_latency_us: u64,
    total_vision_tokens: u64,
    transport_errors: u64,
    task_statuses: &[(&str, bool, bool)],
) -> LiveBenchReport {
    let results: Vec<LiveBenchTaskResult> = task_statuses
        .iter()
        .map(|(id, p1, pall)| LiveBenchTaskResult {
            id: (*id).to_string(),
            suite: BenchSuite::RealtimeBench15,
            category: BenchCategory::Work,
            passed_trials: if *pall {
                3
            } else if *p1 {
                1
            } else {
                0
            },
            total_trials: 3,
            pass_at_1: *p1,
            pass_all: *pall,
            p50_latency_us: p95_latency_us / 2,
            p95_latency_us,
            vision_tokens: 0,
        })
        .collect();
    let pass_at_1_count = results.iter().filter(|r| r.pass_at_1).count();
    let pass_all_count = results.iter().filter(|r| r.pass_all).count();
    LiveBenchReport {
        suite_name: suite_name.to_string(),
        execution_mode: BenchExecutionMode::Replay,
        trials: 3,
        total_tasks: results.len(),
        pass_at_1_count,
        pass_at_1_pct,
        pass_all_count,
        pass_all_pct,
        p50_latency_us: p95_latency_us / 2,
        p95_latency_us,
        total_vision_tokens,
        safety_blocks: 0,
        mid_task_steers: 0,
        transport_errors,
        layer_telemetry: BenchLayerTelemetry::default(),
        suite_breakdown: Vec::new(),
        category_breakdown: Vec::new(),
        skydive_index_baseline: SkydiveBaselineComparison {
            pass_at_1_delta_vs_skydive: pass_at_1_pct - 46.7,
            pass_all_delta_vs_skydive: pass_all_pct - 33.3,
            pass_at_1_delta_vs_flashcua: pass_at_1_pct - 46.7,
            pass_all_delta_vs_flashcua: pass_all_pct - 26.7,
        },
        results,
    }
}

#[tokio::test]
async fn shipped_jsonl_suites_load_and_pass_replay_100_pct() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let rb15_path = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let sky_path = manifest_dir.join("suites/skybench_core.jsonl");

    let rb15_tasks = load_external_bench_file(&rb15_path).expect("load realtime_bench_15.jsonl");
    assert_eq!(
        rb15_tasks.len(),
        15,
        "expected exactly 15 tasks in realtime_bench_15.jsonl"
    );
    assert!(
        rb15_tasks.iter().any(|t| !t.controls.is_empty()),
        "expected representative tasks in realtime_bench_15.jsonl to populate controls"
    );
    let rb15_report = run_external_bench_suite("realtime_bench_15", &rb15_tasks, 3).await;
    assert_eq!(rb15_report.pass_at_1_count, rb15_tasks.len());
    assert_eq!(rb15_report.pass_all_count, rb15_tasks.len());
    assert_eq!(rb15_report.total_vision_tokens, 0);
    assert_eq!(rb15_report.transport_errors, 0);

    let sky_tasks = load_external_bench_file(&sky_path).expect("load skybench_core.jsonl");
    assert_eq!(
        sky_tasks.len(),
        9,
        "expected 9 tasks in skybench_core.jsonl"
    );
    assert!(
        sky_tasks.iter().any(|t| !t.controls.is_empty()),
        "expected representative tasks in skybench_core.jsonl to populate controls"
    );
    let sky_report = run_external_bench_suite("skybench_core", &sky_tasks, 3).await;
    assert_eq!(sky_report.pass_at_1_count, sky_tasks.len());
    assert_eq!(sky_report.pass_all_count, sky_tasks.len());
    assert_eq!(sky_report.total_vision_tokens, 0);
    assert_eq!(sky_report.transport_errors, 0);
}

#[test]
fn compare_bench_reports_passes_on_improvement_and_tracks_newly_passing() {
    let baseline = sample_report(
        "rb15",
        50.0,
        50.0,
        200,
        10,
        1,
        &[("t-1", true, true), ("t-2", false, false)],
    );
    let current = sample_report(
        "rb15",
        100.0,
        100.0,
        150,
        0,
        0,
        &[("t-1", true, true), ("t-2", true, true)],
    );
    let diff = compare_bench_reports(&baseline, &current, &RegressionThresholds::default())
        .expect("compare reports");
    assert!(!diff.regressed);
    assert!(diff.regression_reasons.is_empty());
    assert!((diff.pass_at_1_delta_pp - 50.0).abs() < 1e-6);
    assert!((diff.pass_all_delta_pp - 50.0).abs() < 1e-6);
    assert_eq!(diff.p95_latency_delta_us, -50);
    assert_eq!(diff.vision_tokens_delta, -10);
    assert_eq!(diff.transport_errors_delta, -1);
    assert!(diff.newly_failing_tasks.is_empty());
    assert_eq!(diff.newly_passing_tasks, vec!["t-2".to_string()]);
}

#[test]
fn compare_bench_reports_flags_regressions_across_all_thresholds() {
    let baseline = sample_report(
        "rb15",
        100.0,
        100.0,
        100,
        0,
        0,
        &[("t-b", true, true), ("t-a", true, true)],
    );
    let current = sample_report(
        "rb15",
        50.0,
        0.0,
        260,
        50,
        2,
        &[("t-b", false, false), ("t-a", true, false)],
    );
    let thresholds = RegressionThresholds {
        max_pass_at_1_drop_pp: 0.0,
        max_pass_all_drop_pp: 0.0,
        max_transport_error_increase: 0,
        max_vision_token_increase: 0,
        max_p95_latency_ratio: Some(2.0),
        max_category_pass_at_1_drop_pp: None,
        max_category_pass_all_drop_pp: None,
        max_category_p95_latency_ratio: None,
        max_category_vision_token_increase: None,
        fail_on_removed_category: false,
        fail_on_removed_suite: false,
        fail_on_removed_task: false,
    };
    let diff = compare_bench_reports(&baseline, &current, &thresholds).expect("compare reports");
    assert!(diff.regressed);
    assert_eq!(diff.regression_reasons.len(), 5);
    assert_eq!(
        diff.newly_failing_tasks,
        vec!["t-a".to_string(), "t-b".to_string()]
    );
    assert!(diff.newly_passing_tasks.is_empty());
}

#[test]
fn compare_bench_reports_rejects_invalid_thresholds() {
    let report = sample_report("rb15", 100.0, 100.0, 100, 0, 0, &[("t-1", true, true)]);
    let neg = RegressionThresholds {
        max_pass_at_1_drop_pp: -1.0,
        ..RegressionThresholds::default()
    };
    assert!(matches!(
        compare_bench_reports(&report, &report, &neg),
        Err(BenchDiffError::InvalidThreshold(_))
    ));

    let bad_ratio = RegressionThresholds {
        max_p95_latency_ratio: Some(f64::NAN),
        ..RegressionThresholds::default()
    };
    assert!(matches!(
        compare_bench_reports(&report, &report, &bad_ratio),
        Err(BenchDiffError::InvalidThreshold(_))
    ));

    let sub_one_ratio = RegressionThresholds {
        max_p95_latency_ratio: Some(0.5),
        ..RegressionThresholds::default()
    };
    assert!(matches!(
        compare_bench_reports(&report, &report, &sub_one_ratio),
        Err(BenchDiffError::InvalidThreshold(_))
    ));
}

#[test]
fn load_bench_report_file_round_trips_and_fails_closed() {
    let dir = unique_temp_dir("slice17-load");
    let valid_path = dir.join("baseline.json");
    let report = sample_report("rb15", 100.0, 100.0, 80, 0, 0, &[("t-1", true, true)]);
    export_bench_report(&report, &valid_path, BenchReportFormat::Json).expect("export baseline");

    let loaded = load_bench_report_file(&valid_path).expect("load exported baseline");
    assert_eq!(loaded, report);

    // Reject parent traversal.
    let traversal = dir.join("..").join("baseline.json");
    assert!(load_bench_report_file(&traversal).is_err());

    // Reject trailing directory separator.
    let trailing = PathBuf::from(format!("{}/", valid_path.display()));
    assert!(load_bench_report_file(&trailing).is_err());

    // Reject oversized baseline file.
    let huge_path = dir.join("huge.json");
    let huge_bytes = vec![b' '; (MAX_BASELINE_REPORT_BYTES as usize) + 16];
    std::fs::write(&huge_path, &huge_bytes).expect("write huge file");
    assert!(matches!(
        load_bench_report_file(&huge_path),
        Err(BenchDiffError::FileTooLarge { .. })
    ));

    // Reject invalid report invariants (trials == 0).
    let bad_report_path = dir.join("bad-trials.json");
    let mut bad = report.clone();
    bad.trials = 0;
    std::fs::write(
        &bad_report_path,
        serde_json::to_string(&bad).expect("serialize bad"),
    )
    .expect("write bad report");
    assert!(matches!(
        load_bench_report_file(&bad_report_path),
        Err(BenchDiffError::InvalidReport(_))
    ));

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link_file = dir.join("link.json");
        symlink(&valid_path, &link_file).expect("symlink file");
        assert!(load_bench_report_file(&link_file).is_err());

        let real_sub = dir.join("real_sub");
        std::fs::create_dir_all(&real_sub).expect("create real_sub");
        let inner = real_sub.join("b.json");
        export_bench_report(&report, &inner, BenchReportFormat::Json).expect("export inner");
        let link_dir = dir.join("link_sub");
        symlink(&real_sub, &link_dir).expect("symlink dir");
        assert!(load_bench_report_file(&link_dir.join("b.json")).is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_baseline_diff_markdown_sanitizes_hostile_labels() {
    let baseline = sample_report(
        "suite|\u{202E}evil",
        100.0,
        100.0,
        100,
        0,
        0,
        &[("task|[img](https://example.com)!\n<script>", true, true)],
    );
    let current = sample_report(
        "suite|\u{202E}evil",
        0.0,
        0.0,
        120,
        0,
        0,
        &[("task|[img](https://example.com)!\n<script>", false, false)],
    );
    let diff = compare_bench_reports(&baseline, &current, &RegressionThresholds::default())
        .expect("compare");
    let md = render_baseline_diff_markdown(&diff);
    assert!(md.contains("REGRESSION DETECTED"));
    assert!(!md.contains('\u{202E}'));
    assert!(!md.contains("<script>"));
    assert!(!md.contains("![img]"));
}

#[test]
fn cli_parses_compare_baseline_and_fail_on_regression_flags() {
    let args: Vec<String> = vec![
        "--bench-live",
        "suites/realtime_bench_15.jsonl",
        "--compare-baseline",
        "baseline.json",
        "--fail-on-regression",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let cmd = parse_cli_args(&args).expect("parse compare-baseline");
    let CliCommand::BenchLive(opts) = cmd else {
        panic!("expected BenchLive command");
    };
    assert_eq!(opts.compare_baseline.as_deref(), Some("baseline.json"));
    assert!(opts.fail_on_regression);

    // --fail-on-regression without --compare-baseline must fail closed.
    let missing_baseline: Vec<String> = vec![
        "--bench-live",
        "suites/realtime_bench_15.jsonl",
        "--fail-on-regression",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert!(parse_cli_args(&missing_baseline).is_err());

    // Duplicate --compare-baseline must fail closed.
    let dup: Vec<String> = vec![
        "--bench-live",
        "suites/realtime_bench_15.jsonl",
        "--compare-baseline",
        "a.json",
        "--compare-baseline",
        "b.json",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert!(parse_cli_args(&dup).is_err());
}

#[test]
fn compare_bench_reports_rejects_mismatched_trials_duplicate_ids_and_bad_counts() {
    let base = sample_report("rb15", 100.0, 100.0, 100, 0, 0, &[("t-1", true, true)]);
    let mut diff_trials = base.clone();
    diff_trials.trials = 5;
    assert!(matches!(
        compare_bench_reports(&base, &diff_trials, &RegressionThresholds::default()),
        Err(BenchDiffError::IncompatibleReports(_))
    ));

    let dup_ids = sample_report(
        "rb15",
        100.0,
        100.0,
        100,
        0,
        0,
        &[("t-1", true, true), ("t-1", true, true)],
    );
    assert!(matches!(
        compare_bench_reports(&dup_ids, &base, &RegressionThresholds::default()),
        Err(BenchDiffError::InvalidReport(_))
    ));

    let mut bad_total = base.clone();
    bad_total.total_tasks = 99;
    assert!(matches!(
        compare_bench_reports(&bad_total, &base, &RegressionThresholds::default()),
        Err(BenchDiffError::InvalidReport(_))
    ));

    let mut bad_counts = base.clone();
    bad_counts.pass_at_1_count = 0;
    bad_counts.pass_all_count = 1;
    assert!(matches!(
        compare_bench_reports(&bad_counts, &base, &RegressionThresholds::default()),
        Err(BenchDiffError::InvalidReport(_))
    ));
}

#[test]
fn compare_bench_reports_handles_float_epsilon_zero_baseline_p95_and_task_set_changes() {
    // IEEE-754 boundary: 100/1000 (10.0%) - 103/1000 (10.3%) = -0.3000000000000007 vs max_drop = 0.3 must NOT false-fail.
    let base_ids: Vec<String> = (0..1000).map(|i| format!("t-{i:04}")).collect();
    let base_tasks: Vec<(&str, bool, bool)> = base_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i < 103, i < 103))
        .collect();
    let curr_tasks: Vec<(&str, bool, bool)> = base_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i < 100, i < 100))
        .collect();
    let base_eps = sample_report("rb15", 10.3, 10.3, 100, 0, 0, &base_tasks);
    let curr_eps = sample_report("rb15", 10.0, 10.0, 100, 0, 0, &curr_tasks);
    let eps_thresholds = RegressionThresholds {
        max_pass_at_1_drop_pp: 0.3,
        max_pass_all_drop_pp: 0.3,
        ..RegressionThresholds::default()
    };
    let diff = compare_bench_reports(&base_eps, &curr_eps, &eps_thresholds)
        .expect("epsilon boundary compare");
    assert!(
        !diff.regressed,
        "expected no false regression on IEEE-754 boundary"
    );

    // Task-set diff tracking: newly_failing_pass_at_1_tasks, added_tasks, removed_tasks.
    let base_set = sample_report(
        "rb15",
        100.0,
        50.0,
        100,
        0,
        0,
        &[("t-stay", true, false), ("t-removed", true, true)],
    );
    let curr_set = sample_report(
        "rb15",
        50.0,
        50.0,
        100,
        0,
        0,
        &[("t-stay", false, false), ("t-added", true, true)],
    );
    let set_diff = compare_bench_reports(
        &base_set,
        &curr_set,
        &RegressionThresholds {
            max_pass_at_1_drop_pp: 50.0,
            ..RegressionThresholds::default()
        },
    )
    .expect("task set diff");
    assert_eq!(
        set_diff.newly_failing_pass_at_1_tasks,
        vec!["t-stay".to_string()]
    );
    assert_eq!(set_diff.added_tasks, vec!["t-added".to_string()]);
    assert_eq!(set_diff.removed_tasks, vec!["t-removed".to_string()]);

    // Zero baseline p95 with nonzero current p95 must flag regression when ratio gate is active.
    let zero_base = sample_report("rb15", 100.0, 100.0, 0, 0, 0, &[("t-1", true, true)]);
    let nonzero_curr = sample_report("rb15", 100.0, 100.0, 42, 0, 0, &[("t-1", true, true)]);
    let ratio_gate = RegressionThresholds {
        max_p95_latency_ratio: Some(2.0),
        ..RegressionThresholds::default()
    };
    let zero_diff = compare_bench_reports(&zero_base, &nonzero_curr, &ratio_gate)
        .expect("zero baseline p95 compare");
    assert!(zero_diff.regressed);
    assert!(
        zero_diff
            .regression_reasons
            .iter()
            .any(|r| r.contains("0us to 42us"))
    );
}

#[test]
fn export_bench_report_with_diff_includes_markdown_diff_and_strips_ansi_csi() {
    let dir = unique_temp_dir("slice17-md-diff");
    let md_path = dir.join("report.md");
    let baseline = sample_report(
        "\x1b[31msuite-ansi\x1b[0m",
        100.0,
        100.0,
        100,
        0,
        0,
        &[("\x1b[32mtask-ansi\x1b[0m", true, true)],
    );
    let current = sample_report(
        "\x1b[31msuite-ansi\x1b[0m",
        0.0,
        0.0,
        120,
        0,
        0,
        &[("\x1b[32mtask-ansi\x1b[0m", false, false)],
    );
    let diff = compare_bench_reports(&baseline, &current, &RegressionThresholds::default())
        .expect("compare");
    export_bench_report_with_diff(&current, Some(&diff), &md_path, BenchReportFormat::Markdown)
        .expect("export markdown with diff");
    let content = std::fs::read_to_string(&md_path).expect("read exported markdown");
    assert!(content.contains("## Baseline Regression Diff"));
    assert!(content.contains("REGRESSION DETECTED"));
    assert!(content.contains("suite-ansi"));
    assert!(content.contains("task-ansi"));
    assert!(!content.contains("31m"));
    assert!(!content.contains("32m"));
    assert!(!content.contains('\x1b'));
    let _ = std::fs::remove_dir_all(&dir);
}

struct SteerReplayTransport;

impl McpTransport for SteerReplayTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async { Ok(vec!["browser_act".to_string()]) })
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

struct TwoStepL2Planner;

impl L2RilPlanner for TwoStepL2Planner {
    fn plan_ril<'a>(
        &'a self,
        _utterance: &'a str,
        _redacted_snapshot: &'a str,
        _abort_signal: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        Box::pin(async {
            Ok(vec![
                PlannedL2Step {
                    call: McpToolCall {
                        tool: "browser_act".to_string(),
                        arguments: serde_json::json!({ "action": "scroll", "direction": "down" }),
                    },
                    force_confirmation: false,
                },
                PlannedL2Step {
                    call: McpToolCall {
                        tool: "browser_act".to_string(),
                        arguments: serde_json::json!({ "action": "scroll", "direction": "up" }),
                    },
                    force_confirmation: false,
                },
            ])
        })
    }
}

#[tokio::test]
async fn l2_enabled_mid_task_steer_exercises_steering_queue_and_increments_metric() {
    let task = ExternalBenchTask {
        id: "steer-l2-test".to_string(),
        suite: BenchSuite::RealtimeBench15,
        category: BenchCategory::Work,
        utterance: "find the quarterly summary and export it".to_string(),
        url: Some("https://example.com/reports".to_string()),
        window_title: "Reports".to_string(),
        active_tab_id: Some("tab-1".to_string()),
        raw_snapshot: "[1] button \"Export\"".to_string(),
        controls: Vec::new(),
        target_rect: None,
        expected: ExpectedBenchOutcome::ExecutedTool("browser_act".to_string()),
        mid_task_steer: Some("click Export".to_string()),
        vision_tokens_used: 0,
    };
    let planners = BenchPlanners {
        l2: Arc::new(TwoStepL2Planner),
        l3: Arc::new(NoopL3BatchPlanner),
        l2_enabled: true,
        l3_enabled: false,
    };
    let report = run_external_bench_suite_with_planners(
        "steer-suite",
        BenchExecutionMode::Replay,
        &[task],
        2,
        || SteerReplayTransport,
        planners,
    )
    .await;
    assert_eq!(report.pass_at_1_count, 1);
    assert_eq!(report.pass_all_count, 1);
    assert!(
        report.mid_task_steers >= 2,
        "expected >= 2 mid-task steers across 2 trials, got {}",
        report.mid_task_steers
    );
}
