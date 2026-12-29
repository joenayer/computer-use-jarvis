//! Phase 4 Slice 33 tests: structural coverage-loss tracking (`removed_suites`,
//! `removed_categories`, `removed_tasks`), coverage-loss trend gates
//! (`--fail-on-removed-suite`, `--fail-on-removed-category`, `--fail-on-removed-task`),
//! and per-suite transport-error increase gate (`--max-suite-transport-errors-increase`).

use computer_use_jarvis::bench::{BenchCategory, BenchSuite};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport, LiveBenchTaskResult,
    SkydiveBaselineComparison,
};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendPoint, BenchTrendReport, TrendArtifactKind, TrendGateThresholds, TrendSuiteSummary,
    analyze_bench_trend_files, evaluate_bench_trend_gates, load_trend_gate_thresholds_file,
    render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jarvis-p4s33-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn make_task(
    id: &str,
    category: BenchCategory,
    pass_at_1: bool,
    pass_all: bool,
    latency_us: u64,
    vision_tokens: u32,
) -> LiveBenchTaskResult {
    LiveBenchTaskResult {
        id: id.to_string(),
        suite: BenchSuite::RealtimeBench15,
        category,
        total_trials: 2,
        passed_trials: if pass_all {
            2
        } else if pass_at_1 {
            1
        } else {
            0
        },
        pass_at_1,
        pass_all,
        p50_latency_us: latency_us,
        p95_latency_us: latency_us,
        vision_tokens,
    }
}

fn make_suite_report(
    suite_name: &str,
    tasks: Vec<LiveBenchTaskResult>,
    p50_latency_us: u64,
    p95_latency_us: u64,
    transport_errors: u64,
) -> LiveBenchReport {
    let total_tasks = tasks.len();
    let pass_at_1_count = tasks.iter().filter(|t| t.pass_at_1).count();
    let pass_all_count = tasks.iter().filter(|t| t.pass_all).count();
    let pass_at_1_pct = if total_tasks == 0 {
        0.0
    } else {
        (pass_at_1_count as f64 / total_tasks as f64) * 100.0
    };
    let pass_all_pct = if total_tasks == 0 {
        0.0
    } else {
        (pass_all_count as f64 / total_tasks as f64) * 100.0
    };
    let total_vision_tokens: u64 = tasks
        .iter()
        .map(|t| u64::from(t.vision_tokens).saturating_mul(2))
        .sum();
    LiveBenchReport {
        suite_name: suite_name.to_string(),
        execution_mode: BenchExecutionMode::Replay,
        trials: 2,
        total_tasks,
        pass_at_1_count,
        pass_at_1_pct,
        pass_all_count,
        pass_all_pct,
        p50_latency_us,
        p95_latency_us,
        total_vision_tokens,
        safety_blocks: 0,
        mid_task_steers: 0,
        transport_errors,
        layer_telemetry: BenchLayerTelemetry::default(),
        suite_breakdown: Vec::new(),
        category_breakdown: Vec::new(),
        skydive_index_baseline: SkydiveBaselineComparison {
            pass_at_1_delta_vs_skydive: 0.0,
            pass_all_delta_vs_skydive: 0.0,
            pass_at_1_delta_vs_flashcua: 0.0,
            pass_all_delta_vs_flashcua: 0.0,
        },
        results: tasks,
    }
}

fn make_pack_report(suites: Vec<LiveBenchReport>) -> BenchPackReport {
    let suite_count = suites.len();
    let total_tasks: usize = suites.iter().map(|s| s.total_tasks).sum();
    let overall_pass_at_1_count: usize = suites.iter().map(|s| s.pass_at_1_count).sum();
    let overall_pass_all_count: usize = suites.iter().map(|s| s.pass_all_count).sum();
    let overall_pass_at_1_pct = if total_tasks == 0 {
        0.0
    } else {
        (overall_pass_at_1_count as f64 / total_tasks as f64) * 100.0
    };
    let overall_pass_all_pct = if total_tasks == 0 {
        0.0
    } else {
        (overall_pass_all_count as f64 / total_tasks as f64) * 100.0
    };
    let p50_latency_us = suites.iter().map(|s| s.p50_latency_us).max().unwrap_or(0);
    let p95_latency_us = suites.iter().map(|s| s.p95_latency_us).max().unwrap_or(0);
    let total_vision_tokens: u64 = suites.iter().map(|s| s.total_vision_tokens).sum();
    let total_transport_errors: u64 = suites.iter().map(|s| s.transport_errors).sum();
    BenchPackReport {
        pack_name: "skydive_pack".to_string(),
        execution_mode: BenchExecutionMode::Replay,
        trials: 2,
        suite_count,
        total_tasks,
        overall_pass_at_1_count,
        overall_pass_at_1_pct,
        overall_pass_all_count,
        overall_pass_all_pct,
        p50_latency_us,
        p95_latency_us,
        total_vision_tokens,
        total_safety_blocks: 0,
        total_mid_task_steers: 0,
        total_transport_errors,
        layer_telemetry: BenchLayerTelemetry::default(),
        category_breakdown: Vec::new(),
        suites,
    }
}

#[test]
fn cli_parses_coverage_loss_and_suite_transport_flags_and_rejects_invalid() {
    let args: Vec<String> = [
        "--bench-trend",
        "r1.json",
        "r2.json",
        "--max-suite-transport-errors-increase",
        "2",
        "--fail-on-removed-suite",
        "--fail-on-removed-category",
        "--fail-on-removed-task",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&args).expect("parse --bench-trend slice33 flags") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_suite_transport_errors_increase, Some(2));
            assert_eq!(opts.gates.fail_on_removed_suite, Some(true));
            assert_eq!(opts.gates.fail_on_removed_category, Some(true));
            assert_eq!(opts.gates.fail_on_removed_task, Some(true));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    let dir_args: Vec<String> = [
        "--bench-trend-dir",
        "runs",
        "--max-suite-transport-errors-increase",
        "0",
        "--fail-on-removed-suite",
        "--fail-on-removed-category",
        "--fail-on-removed-task",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&dir_args).expect("parse --bench-trend-dir slice33 flags") {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.max_suite_transport_errors_increase, Some(0));
            assert_eq!(opts.gates.fail_on_removed_suite, Some(true));
            assert_eq!(opts.gates.fail_on_removed_category, Some(true));
            assert_eq!(opts.gates.fail_on_removed_task, Some(true));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    let invalid_cases: &[&[&str]] = &[
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-transport-errors-increase",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-transport-errors-increase",
            "-1",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-transport-errors-increase",
            "1",
            "--max-suite-transport-errors-increase",
            "2",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--fail-on-removed-suite",
            "--fail-on-removed-suite",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--fail-on-removed-category",
            "--fail-on-removed-category",
        ],
        &[
            "--bench-trend-dir",
            "runs",
            "--fail-on-removed-task",
            "--fail-on-removed-task",
        ],
    ];
    for case in invalid_cases {
        let argv: Vec<String> = case.iter().map(|s| (*s).to_string()).collect();
        assert!(
            parse_cli_args(&argv).is_err(),
            "expected error for invalid args: {case:?}"
        );
    }
}

#[test]
fn trend_detects_removed_suites_categories_and_tasks_and_renders_sanitized_markdown() {
    let dir = unique_temp_dir("coverage-loss");

    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 100, 10),
                make_task("a2", BenchCategory::Life, true, true, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b|drop",
            vec![make_task("b1", BenchCategory::Form, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let p2 = make_pack_report(vec![make_suite_report(
        "suite_a",
        vec![make_task("a1", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    )]);
    let f1 = dir.join("r1.json");
    let f2 = dir.join("r2.json");
    fs::write(&f1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&f2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let report = analyze_bench_trend_files(&[f1.as_path(), f2.as_path()]).expect("pack trend");
    assert_eq!(report.removed_suites, vec!["suite_b|drop"]);
    assert_eq!(report.removed_categories, vec!["Form", "Life"]);
    assert_eq!(
        report.removed_tasks,
        vec!["suite_a::a2", "suite_b|drop::b1"]
    );

    let md = render_bench_trend_markdown(&report);
    assert!(md.contains("### Coverage Loss"), "md: {md}");
    assert!(md.contains("suite_b/drop"), "sanitized suite name: {md}");
    assert!(md.contains("Form"), "removed category: {md}");
    assert!(md.contains("suite_a::a2"), "removed task: {md}");

    // Restoring in run 3 means first -> latest has zero coverage loss
    let f3 = dir.join("r3.json");
    fs::write(&f3, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    let restored = analyze_bench_trend_files(&[f1.as_path(), f2.as_path(), f3.as_path()])
        .expect("restored trend");
    assert!(restored.removed_suites.is_empty());
    assert!(restored.removed_categories.is_empty());
    assert!(restored.removed_tasks.is_empty());
    assert!(!render_bench_trend_markdown(&restored).contains("### Coverage Loss"));

    // Single-suite trend tracks removed categories & tasks (bare task ID) and leaves removed_suites empty
    let s1 = make_suite_report(
        "single",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 10),
            make_task("t2", BenchCategory::Safety, true, true, 100, 10),
        ],
        100,
        100,
        0,
    );
    let s2 = make_suite_report(
        "single",
        vec![make_task("t1", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    );
    let sf1 = dir.join("s1.json");
    let sf2 = dir.join("s2.json");
    fs::write(&sf1, serde_json::to_string_pretty(&s1).unwrap()).unwrap();
    fs::write(&sf2, serde_json::to_string_pretty(&s2).unwrap()).unwrap();
    let suite_trend =
        analyze_bench_trend_files(&[sf1.as_path(), sf2.as_path()]).expect("suite trend");
    assert!(suite_trend.removed_suites.is_empty());
    assert_eq!(suite_trend.removed_categories, vec!["Safety"]);
    assert_eq!(suite_trend.removed_tasks, vec!["t2"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_trend_gates_enforces_coverage_loss_and_suite_transport_gates() {
    let report = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 2,
        trials: 2,
        points: vec![
            BenchTrendPoint {
                index: 0,
                label: "r1".to_string(),
                total_tasks: 2,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 5,
            },
            BenchTrendPoint {
                index: 1,
                label: "r2".to_string(),
                total_tasks: 2,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 5,
            },
        ],
        pass_at_1_delta_pp: 0.0,
        pass_all_delta_pp: 0.0,
        p50_latency_delta_us: 0,
        p95_latency_delta_us: 0,
        vision_tokens_delta: 0,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 100.0,
        max_pass_at_1_pct: 100.0,
        min_p95_latency_us: 100,
        max_p95_latency_us: 100,
        peak_pass_at_1_drop_pp: 0.0,
        peak_pass_all_drop_pp: 0.0,
        consecutive_pass_at_1_drops: 0,
        consecutive_pass_all_drops: 0,
        consecutive_p95_latency_increases: 0,
        consecutive_vision_tokens_increases: 0,
        consecutive_p50_latency_increases: 0,
        consecutive_transport_errors_increases: 0,
        flaky_tasks: Vec::new(),
        category_trends: Vec::new(),
        suite_trends: vec![
            TrendSuiteSummary {
                suite_name: "core".to_string(),
                runs_observed: 2,
                first_transport_errors: 1,
                latest_transport_errors: 4, // +3 increase
                transport_errors_delta: 3,
                ..Default::default()
            },
            TrendSuiteSummary {
                suite_name: "improved".to_string(),
                runs_observed: 2,
                first_transport_errors: 5,
                latest_transport_errors: 2, // -3 decrease
                transport_errors_delta: -3,
                ..Default::default()
            },
            TrendSuiteSummary {
                suite_name: "single_obs".to_string(),
                runs_observed: 1,
                first_transport_errors: 0,
                latest_transport_errors: 99,
                transport_errors_delta: 99,
                ..Default::default()
            },
        ],
        removed_suites: vec!["dropped_suite".to_string()],
        removed_categories: vec!["Safety".to_string()],
        removed_tasks: vec!["dropped_suite::t9".to_string()],
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };

    let strict = TrendGateThresholds {
        max_suite_transport_errors_increase: Some(2),
        fail_on_removed_suite: Some(true),
        fail_on_removed_category: Some(true),
        fail_on_removed_task: Some(true),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &strict).expect("strict gates");
    assert_eq!(violations.len(), 4, "got {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'core' transport errors"))
    );
    assert!(violations.iter().any(|v| v.contains("removed suite")));
    assert!(violations.iter().any(|v| v.contains("removed categor")));
    assert!(violations.iter().any(|v| v.contains("removed task")));
    assert!(!violations.iter().any(|v| v.contains("improved")));
    assert!(!violations.iter().any(|v| v.contains("single_obs")));

    // Exact boundary + disabled boolean gates pass
    let relaxed = TrendGateThresholds {
        max_suite_transport_errors_increase: Some(3),
        fail_on_removed_suite: Some(false),
        fail_on_removed_category: Some(false),
        fail_on_removed_task: Some(false),
        ..Default::default()
    };
    let relaxed_v = evaluate_bench_trend_gates(&report, &relaxed).expect("relaxed gates");
    assert!(relaxed_v.is_empty(), "got {relaxed_v:?}");

    // Extreme u64 suite transport errors increase fails safely without i64 overflow
    let mut extreme = report.clone();
    extreme.suite_trends[0].first_transport_errors = 0;
    extreme.suite_trends[0].latest_transport_errors = u64::MAX;
    let ext_gates = TrendGateThresholds {
        max_suite_transport_errors_increase: Some(i64::MAX as u64),
        ..Default::default()
    };
    let ext_v = evaluate_bench_trend_gates(&extreme, &ext_gates).expect("extreme gates");
    assert_eq!(ext_v.len(), 1, "got {ext_v:?}");
}

#[test]
fn trend_policy_includes_coverage_loss_and_suite_transport_gates_with_layering() {
    let policy =
        load_trend_gate_thresholds_file(std::path::Path::new("baselines/trend_policy.json"))
            .expect("load checked-in trend_policy.json");
    assert_eq!(policy.max_suite_transport_errors_increase, Some(0));
    assert_eq!(policy.fail_on_removed_suite, Some(true));
    assert_eq!(policy.fail_on_removed_category, Some(true));
    assert_eq!(policy.fail_on_removed_task, Some(true));

    let cli = TrendGateThresholds {
        max_suite_transport_errors_increase: Some(2),
        fail_on_removed_suite: Some(false),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&policy), &cli).expect("layer overrides");
    assert_eq!(effective.max_suite_transport_errors_increase, Some(2));
    assert_eq!(effective.fail_on_removed_suite, Some(false));
    assert_eq!(effective.fail_on_removed_category, Some(true));
    assert_eq!(effective.fail_on_removed_task, Some(true));
}

#[test]
fn binary_cli_enforces_coverage_loss_and_suite_transport_gates() {
    let dir = unique_temp_dir("bin-coverage");
    let runs_dir = dir.join("runs");
    fs::create_dir_all(&runs_dir).unwrap();

    // Run 1 -> Run 2: overall transport_errors stay 2 -> 2 (suite_a 2->0, suite_b 0->2),
    // while suite_c is dropped. Overall transport gate passes, but suite_b transport (+2)
    // and coverage loss (suite_c + Safety + suite_c::c1) fail checked-in policy!
    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![make_task("a1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            2,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Form, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_c",
            vec![make_task("c1", BenchCategory::Safety, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![make_task("a1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Form, true, true, 100, 10)],
            100,
            100,
            2,
        ),
    ]);
    let r1 = runs_dir.join("01.json");
    let r2 = runs_dir.join("02.json");
    fs::write(&r1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&r2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let fail = Command::new(bin)
        .args([
            "--bench-trend-dir",
            runs_dir.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
        ])
        .output()
        .expect("run failing trend-dir");
    assert!(!fail.status.success(), "expected failure");
    let stderr = String::from_utf8_lossy(&fail.stderr);
    assert!(
        stderr.contains("suite 'suite_b' transport errors"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("removed suite"), "stderr: {stderr}");
    assert!(stderr.contains("removed categor"), "stderr: {stderr}");
    assert!(stderr.contains("removed task"), "stderr: {stderr}");

    // Non-removed run with suite_b transport +2 passes when --max-suite-transport-errors-increase 2 is supplied
    let p2_full = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![make_task("a1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Form, true, true, 100, 10)],
            100,
            100,
            2,
        ),
        make_suite_report(
            "suite_c",
            vec![make_task("c1", BenchCategory::Safety, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let r2_full = dir.join("02_full.json");
    fs::write(&r2_full, serde_json::to_string_pretty(&p2_full).unwrap()).unwrap();
    let pass = Command::new(bin)
        .args([
            "--bench-trend",
            r1.to_str().unwrap(),
            r2_full.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
            "--max-suite-transport-errors-increase",
            "2",
            "--max-latest-transport-errors",
            "2",
            "--max-suite-latest-transport-errors",
            "2",
            "--max-latest-vision-tokens",
            "100",
            "--max-category-latest-vision-tokens",
            "100",
            "--max-suite-latest-vision-tokens",
            "100",
            "--max-consecutive-transport-errors-increases",
            "1",
            "--max-suite-consecutive-transport-errors-increases",
            "1",
        ])
        .output()
        .expect("run relaxed --bench-trend");
    assert!(
        pass.status.success(),
        "expected pass, stderr: {}",
        String::from_utf8_lossy(&pass.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn coverage_loss_preview_truncates_more_than_five_items() {
    let report = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 2,
        trials: 2,
        points: vec![
            BenchTrendPoint {
                index: 0,
                label: "r1".to_string(),
                total_tasks: 7,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 0,
            },
            BenchTrendPoint {
                index: 1,
                label: "r2".to_string(),
                total_tasks: 1,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 0,
            },
        ],
        pass_at_1_delta_pp: 0.0,
        pass_all_delta_pp: 0.0,
        p50_latency_delta_us: 0,
        p95_latency_delta_us: 0,
        vision_tokens_delta: 0,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 100.0,
        max_pass_at_1_pct: 100.0,
        min_p95_latency_us: 100,
        max_p95_latency_us: 100,
        peak_pass_at_1_drop_pp: 0.0,
        peak_pass_all_drop_pp: 0.0,
        consecutive_pass_at_1_drops: 0,
        consecutive_pass_all_drops: 0,
        consecutive_p95_latency_increases: 0,
        consecutive_vision_tokens_increases: 0,
        consecutive_p50_latency_increases: 0,
        consecutive_transport_errors_increases: 0,
        flaky_tasks: Vec::new(),
        category_trends: Vec::new(),
        suite_trends: Vec::new(),
        removed_suites: Vec::new(),
        removed_categories: Vec::new(),
        removed_tasks: vec![
            "s::t1".to_string(),
            "s::t2".to_string(),
            "s::t3".to_string(),
            "s::t4".to_string(),
            "s::t5".to_string(),
            "s::t6".to_string(),
            "s::t7".to_string(),
        ],
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };

    let gates = TrendGateThresholds {
        fail_on_removed_task: Some(true),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &gates).expect("evaluate gates");
    assert_eq!(violations.len(), 1, "got {violations:?}");
    let msg = &violations[0];
    for id in ["s::t1", "s::t2", "s::t3", "s::t4", "s::t5"] {
        assert!(msg.contains(id), "expected {id} in {msg}");
    }
    assert!(!msg.contains("s::t6"), "unexpected s::t6 in {msg}");
    assert!(msg.contains("(+2 more)"), "expected (+2 more) in {msg}");
}

#[test]
fn coverage_loss_sanitizes_backticks_and_control_chars_in_markdown_and_gates() {
    let dir = unique_temp_dir("sanitize-ctrl");
    let dirty_suite = "suite`bad\n\x1b[31m";
    let dirty_task = "task`1\r\x1b[0m";

    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_ok",
            vec![make_task("ok1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report(
            dirty_suite,
            vec![make_task(
                dirty_task,
                BenchCategory::Safety,
                true,
                true,
                100,
                10,
            )],
            100,
            100,
            0,
        ),
    ]);
    let p2 = make_pack_report(vec![make_suite_report(
        "suite_ok",
        vec![make_task("ok1", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    )]);

    let f1 = dir.join("r1.json");
    let f2 = dir.join("r2.json");
    fs::write(&f1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&f2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let report = analyze_bench_trend_files(&[f1.as_path(), f2.as_path()]).expect("trend");
    let md = render_bench_trend_markdown(&report);
    assert!(md.contains("### Coverage Loss"), "md: {md}");
    assert!(!md.contains('\x1b'), "escape sequence leaked in md: {md:?}");
    assert!(
        md.contains("suite'bad"),
        "expected backtick mapped to apostrophe in md: {md}"
    );
    assert!(
        md.contains("task'1"),
        "expected task backtick mapped to apostrophe in md: {md}"
    );

    let gates = TrendGateThresholds {
        fail_on_removed_suite: Some(true),
        fail_on_removed_task: Some(true),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &gates).expect("gates");
    assert_eq!(violations.len(), 2, "got {violations:?}");
    for v in &violations {
        assert!(!v.contains('\x1b'), "escape leaked in violation: {v:?}");
        assert!(!v.contains('\n'), "newline leaked in violation: {v:?}");
        assert!(!v.contains('\r'), "cr leaked in violation: {v:?}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn zero_task_suite_in_run1_is_excluded_from_removed_suites_and_task_keys_avoid_separator_collision()
{
    let dir = unique_temp_dir("zero-suite-and-sep");

    // Zero-task suite in run1 absent in run2 must NOT be flagged as removed.
    // Also check tuple task keys: (Some("a"), "b::c") vs (Some("a::b"), "c") do not collide.
    let p1 = make_pack_report(vec![
        make_suite_report(
            "a",
            vec![make_task("b::c", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report("empty_suite", vec![], 0, 0, 0),
    ]);
    let p2 = make_pack_report(vec![make_suite_report(
        "a::b",
        vec![make_task("c", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    )]);

    let f1 = dir.join("r1.json");
    let f2 = dir.join("r2.json");
    fs::write(&f1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&f2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let report = analyze_bench_trend_files(&[f1.as_path(), f2.as_path()]).expect("trend");
    assert_eq!(
        report.removed_suites,
        vec!["a"],
        "empty_suite must not be flagged as removed: {:?}",
        report.removed_suites
    );
    assert_eq!(
        report.removed_tasks,
        vec!["a::b::c"],
        "distinct (suite, id) pair must be detected as removed"
    );

    // Pure zero-task suite drop only -> zero removed_suites, fail_on_removed_suite passes
    let p1_only_empty_drop = make_pack_report(vec![
        make_suite_report(
            "core",
            vec![make_task("t1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report("empty_suite", vec![], 0, 0, 0),
    ]);
    let p2_only_core = make_pack_report(vec![make_suite_report(
        "core",
        vec![make_task("t1", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    )]);
    let f3 = dir.join("r3.json");
    let f4 = dir.join("r4.json");
    fs::write(
        &f3,
        serde_json::to_string_pretty(&p1_only_empty_drop).unwrap(),
    )
    .unwrap();
    fs::write(&f4, serde_json::to_string_pretty(&p2_only_core).unwrap()).unwrap();

    let report2 = analyze_bench_trend_files(&[f3.as_path(), f4.as_path()]).expect("trend2");
    assert!(report2.removed_suites.is_empty());
    let gates = TrendGateThresholds {
        fail_on_removed_suite: Some(true),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report2, &gates).expect("gates2");
    assert!(violations.is_empty(), "got {violations:?}");

    let _ = fs::remove_dir_all(&dir);
}
