//! Phase 4 Slice 32 tests: per-suite trend breakdown (`TrendSuiteSummary`),
//! overall transport-error increase gate, and per-suite drift gates.

use computer_use_jarvis::bench::{BenchCategory, BenchSuite};
use computer_use_jarvis::bench_diff::BenchDiffError;
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport, LiveBenchTaskResult,
    SkydiveBaselineComparison,
};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendPoint, BenchTrendReport, MAX_TREND_SUITES, TrendArtifactKind, TrendGateThresholds,
    TrendSuiteSummary, analyze_bench_trend_files, evaluate_bench_trend_gates,
    load_trend_gate_thresholds_file, render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jarvis-p4s32-{tag}-{}-{n}", std::process::id()));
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
fn cli_parses_suite_trend_and_transport_error_flags_and_rejects_invalid() {
    let args = vec![
        "--bench-trend".to_string(),
        "r1.json".to_string(),
        "r2.json".to_string(),
        "--max-transport-errors-increase".to_string(),
        "3".to_string(),
        "--max-suite-pass-at-1-drop".to_string(),
        "5.5".to_string(),
        "--max-suite-pass-all-drop".to_string(),
        "10.0".to_string(),
        "--max-suite-p95-ratio".to_string(),
        "1.75".to_string(),
        "--max-suite-vision-increase".to_string(),
        "250".to_string(),
    ];
    match parse_cli_args(&args).expect("parse --bench-trend suite/transport flags") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_transport_errors_increase, Some(3));
            assert_eq!(opts.gates.max_suite_pass_at_1_drop_pp, Some(5.5));
            assert_eq!(opts.gates.max_suite_pass_all_drop_pp, Some(10.0));
            assert_eq!(opts.gates.max_suite_p95_ratio, Some(1.75));
            assert_eq!(opts.gates.max_suite_vision_tokens_increase, Some(250));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    let dir_args = vec![
        "--bench-trend-dir".to_string(),
        "runs".to_string(),
        "--max-transport-errors-increase".to_string(),
        "0".to_string(),
        "--max-suite-pass-at-1-drop".to_string(),
        "0.0".to_string(),
        "--max-suite-pass-all-drop".to_string(),
        "2.5".to_string(),
        "--max-suite-p95-ratio".to_string(),
        "2.0".to_string(),
        "--max-suite-vision-increase".to_string(),
        "0".to_string(),
    ];
    match parse_cli_args(&dir_args).expect("parse --bench-trend-dir suite/transport flags") {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.max_transport_errors_increase, Some(0));
            assert_eq!(opts.gates.max_suite_pass_at_1_drop_pp, Some(0.0));
            assert_eq!(opts.gates.max_suite_pass_all_drop_pp, Some(2.5));
            assert_eq!(opts.gates.max_suite_p95_ratio, Some(2.0));
            assert_eq!(opts.gates.max_suite_vision_tokens_increase, Some(0));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    let invalid_cases: &[&[&str]] = &[
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-transport-errors-increase",
            "-1",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-transport-errors-increase",
            "1",
            "--max-transport-errors-increase",
            "2",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-pass-at-1-drop",
            "-0.1",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-pass-at-1-drop",
            "100.1",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-pass-at-1-drop",
            "NaN",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-pass-all-drop",
            "-1.0",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-pass-all-drop",
            "105.0",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-p95-ratio",
            "0.99",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-p95-ratio",
            "inf",
        ],
        &[
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-vision-increase",
            "-5",
        ],
        &[
            "--bench-trend-dir",
            "runs",
            "--max-suite-vision-increase",
            "1",
            "--max-suite-vision-increase",
            "2",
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
fn pack_trend_tracks_suite_trends_and_renders_sanitized_markdown() {
    const { assert!(MAX_TREND_SUITES >= 64) };
    let dir = unique_temp_dir("suite-trends");

    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_b|pipe",
            vec![make_task("b1", BenchCategory::Form, true, true, 100, 10)],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 200, 20),
                make_task("a2", BenchCategory::Work, true, true, 220, 20),
            ],
            200,
            220,
            1,
        ),
    ]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "suite_b|pipe",
            vec![make_task("b1", BenchCategory::Form, true, true, 150, 15)],
            150,
            150,
            2,
        ),
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 180, 18),
                make_task("a2", BenchCategory::Work, false, false, 260, 32),
            ],
            180,
            260,
            1,
        ),
    ]);
    let f1 = dir.join("run1.json");
    let f2 = dir.join("run2.json");
    fs::write(&f1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&f2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let report = analyze_bench_trend_files(&[f1.as_path(), f2.as_path()]).expect("pack trend");
    assert_eq!(report.artifact_kind, TrendArtifactKind::Pack);
    assert_eq!(report.suite_trends.len(), 2);

    // Deterministic ascending order by suite_name
    let sa = &report.suite_trends[0];
    assert_eq!(sa.suite_name, "suite_a");
    assert_eq!(sa.runs_observed, 2);
    assert!((sa.first_pass_at_1_pct - 100.0).abs() < 1e-6);
    assert!((sa.latest_pass_at_1_pct - 50.0).abs() < 1e-6);
    assert!((sa.pass_at_1_delta_pp - (-50.0)).abs() < 1e-6);
    assert!((sa.pass_all_delta_pp - (-50.0)).abs() < 1e-6);
    assert_eq!(sa.first_p95_latency_us, 220);
    assert_eq!(sa.latest_p95_latency_us, 260);
    assert_eq!(sa.p95_latency_delta_us, 40);
    assert_eq!(sa.first_vision_tokens, 80);
    assert_eq!(sa.latest_vision_tokens, 100);
    assert_eq!(sa.vision_tokens_delta, 20);
    assert_eq!(sa.first_transport_errors, 1);
    assert_eq!(sa.latest_transport_errors, 1);
    assert_eq!(sa.transport_errors_delta, 0);

    let sb = &report.suite_trends[1];
    assert_eq!(sb.suite_name, "suite_b|pipe");
    assert_eq!(sb.p95_latency_delta_us, 50);
    assert_eq!(sb.vision_tokens_delta, 10);
    assert_eq!(sb.transport_errors_delta, 2);

    let md = render_bench_trend_markdown(&report);
    assert!(md.contains("### Suite Trends"));
    assert!(md.contains("suite_b/pipe"), "pipe must be sanitized: {md}");
    assert!(md.contains("+40us"));
    assert!(md.contains("+20"));

    // Single-suite trends omit Suite Trends
    let s1 = make_suite_report(
        "only",
        vec![make_task("t1", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    );
    let s2 = make_suite_report(
        "only",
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
    assert!(suite_trend.suite_trends.is_empty());
    let suite_md = render_bench_trend_markdown(&suite_trend);
    assert!(!suite_md.contains("### Suite Trends"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_trend_gates_enforces_transport_and_per_suite_gates() {
    let base_point = BenchTrendPoint {
        index: 0,
        label: "run1".to_string(),
        total_tasks: 2,
        pass_at_1_pct: 100.0,
        pass_all_pct: 100.0,
        p50_latency_us: 100,
        p95_latency_us: 100,
        total_vision_tokens: 100,
        total_transport_errors: 2,
    };
    let next_point = BenchTrendPoint {
        index: 1,
        label: "run2".to_string(),
        total_tasks: 2,
        pass_at_1_pct: 100.0,
        pass_all_pct: 100.0,
        p50_latency_us: 100,
        p95_latency_us: 100,
        total_vision_tokens: 100,
        total_transport_errors: 5, // +3 increase
    };

    let report = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 2,
        trials: 2,
        points: vec![base_point, next_point],
        pass_at_1_delta_pp: 0.0,
        pass_all_delta_pp: 0.0,
        p50_latency_delta_us: 0,
        p95_latency_delta_us: 0,
        vision_tokens_delta: 0,
        transport_errors_delta: 3,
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
                first_pass_at_1_pct: 100.0,
                latest_pass_at_1_pct: 80.0,
                pass_at_1_delta_pp: -20.0,
                first_pass_all_pct: 100.0,
                latest_pass_all_pct: 70.0,
                pass_all_delta_pp: -30.0,
                min_pass_at_1_pct: 80.0,
                max_pass_at_1_pct: 100.0,
                first_p95_latency_us: 100,
                latest_p95_latency_us: 250,
                p95_latency_delta_us: 150,
                first_vision_tokens: 50,
                latest_vision_tokens: 90,
                vision_tokens_delta: 40,
                first_transport_errors: 0,
                latest_transport_errors: 3,
                transport_errors_delta: 3,
                ..Default::default()
            },
            // Single-observation suite must be skipped by drift gates
            TrendSuiteSummary {
                suite_name: "new_suite".to_string(),
                runs_observed: 1,
                first_pass_at_1_pct: 100.0,
                latest_pass_at_1_pct: 0.0,
                pass_at_1_delta_pp: -100.0,
                first_pass_all_pct: 100.0,
                latest_pass_all_pct: 0.0,
                pass_all_delta_pp: -100.0,
                min_pass_at_1_pct: 0.0,
                max_pass_at_1_pct: 100.0,
                first_p95_latency_us: 0,
                latest_p95_latency_us: 999,
                p95_latency_delta_us: 999,
                first_vision_tokens: 0,
                latest_vision_tokens: 999,
                vision_tokens_delta: 999,
                first_transport_errors: 0,
                latest_transport_errors: 9,
                transport_errors_delta: 9,
                ..Default::default()
            },
            // 0us -> 0us latency must pass cleanly
            TrendSuiteSummary {
                suite_name: "zero_lat".to_string(),
                runs_observed: 2,
                first_pass_at_1_pct: 100.0,
                latest_pass_at_1_pct: 100.0,
                pass_at_1_delta_pp: 0.0,
                first_pass_all_pct: 100.0,
                latest_pass_all_pct: 100.0,
                pass_all_delta_pp: 0.0,
                min_pass_at_1_pct: 100.0,
                max_pass_at_1_pct: 100.0,
                first_p95_latency_us: 0,
                latest_p95_latency_us: 0,
                p95_latency_delta_us: 0,
                first_vision_tokens: 20,
                latest_vision_tokens: 10,
                vision_tokens_delta: -10,
                first_transport_errors: 0,
                latest_transport_errors: 0,
                transport_errors_delta: 0,
                ..Default::default()
            },
        ],
        removed_suites: Vec::new(),
        removed_categories: Vec::new(),
        removed_tasks: Vec::new(),
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };

    let strict = TrendGateThresholds {
        max_transport_errors_increase: Some(2),
        max_suite_pass_at_1_drop_pp: Some(10.0),
        max_suite_pass_all_drop_pp: Some(10.0),
        max_suite_p95_ratio: Some(2.0),
        max_suite_vision_tokens_increase: Some(30),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &strict).expect("evaluate strict gates");
    assert_eq!(
        violations.len(),
        5,
        "expected 5 violations, got {violations:?}"
    );
    assert!(violations.iter().any(|v| v.contains("transport errors")));
    assert!(violations.iter().any(|v| v.contains("suite 'core' Pass@1")));
    assert!(violations.iter().any(|v| v.contains("suite 'core' Pass^2")));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'core' p95 latency"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'core' vision tokens"))
    );
    assert!(!violations.iter().any(|v| v.contains("new_suite")));
    assert!(!violations.iter().any(|v| v.contains("zero_lat")));

    // Exact boundary passes
    let exact = TrendGateThresholds {
        max_transport_errors_increase: Some(3),
        max_suite_pass_at_1_drop_pp: Some(20.0),
        max_suite_pass_all_drop_pp: Some(30.0),
        max_suite_p95_ratio: Some(2.5),
        max_suite_vision_tokens_increase: Some(40),
        ..Default::default()
    };
    let exact_violations = evaluate_bench_trend_gates(&report, &exact).expect("exact bounds");
    assert!(exact_violations.is_empty(), "got {exact_violations:?}");

    // 0us -> >0us suite p95 triggers violation; extreme u64 transport/vision increase fails safely
    let mut extreme = report.clone();
    extreme.points[0].total_transport_errors = 0;
    extreme.points[1].total_transport_errors = u64::MAX;
    extreme.suite_trends[2].latest_p95_latency_us = 10;
    extreme.suite_trends[2].first_vision_tokens = 0;
    extreme.suite_trends[2].latest_vision_tokens = u64::MAX;
    let ext_gates = TrendGateThresholds {
        max_transport_errors_increase: Some(i64::MAX as u64),
        max_suite_p95_ratio: Some(1.5),
        max_suite_vision_tokens_increase: Some(i64::MAX as u64),
        ..Default::default()
    };
    let ext_violations = evaluate_bench_trend_gates(&extreme, &ext_gates).expect("extreme bounds");
    assert_eq!(ext_violations.len(), 4, "got {ext_violations:?}");

    // Validation rejects out-of-range thresholds
    assert!(matches!(
        TrendGateThresholds {
            max_suite_pass_at_1_drop_pp: Some(-0.1),
            ..Default::default()
        }
        .validate(),
        Err(BenchDiffError::InvalidThreshold(_))
    ));
    assert!(matches!(
        TrendGateThresholds {
            max_suite_pass_all_drop_pp: Some(100.1),
            ..Default::default()
        }
        .validate(),
        Err(BenchDiffError::InvalidThreshold(_))
    ));
    assert!(matches!(
        TrendGateThresholds {
            max_suite_p95_ratio: Some(0.5),
            ..Default::default()
        }
        .validate(),
        Err(BenchDiffError::InvalidThreshold(_))
    ));
}

#[test]
fn trend_policy_includes_suite_and_transport_gates_with_cli_override_layering() {
    let policy =
        load_trend_gate_thresholds_file(std::path::Path::new("baselines/trend_policy.json"))
            .expect("load checked-in trend_policy.json");
    assert_eq!(policy.max_transport_errors_increase, Some(0));
    assert_eq!(policy.max_suite_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(policy.max_suite_pass_all_drop_pp, Some(0.0));
    assert_eq!(policy.max_suite_p95_ratio, Some(1.5));
    assert_eq!(policy.max_suite_vision_tokens_increase, Some(0));

    let cli = TrendGateThresholds {
        max_transport_errors_increase: Some(2),
        max_suite_p95_ratio: Some(2.5),
        max_suite_vision_tokens_increase: Some(50),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&policy), &cli).expect("layer overrides");
    assert_eq!(effective.max_transport_errors_increase, Some(2));
    assert_eq!(effective.max_suite_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(effective.max_suite_pass_all_drop_pp, Some(0.0));
    assert_eq!(effective.max_suite_p95_ratio, Some(2.5));
    assert_eq!(effective.max_suite_vision_tokens_increase, Some(50));
}

#[test]
fn binary_bench_trend_and_trend_dir_enforce_suite_and_transport_gates() {
    let dir = unique_temp_dir("bin-suite-gates");
    let runs_dir = dir.join("runs");
    fs::create_dir_all(&runs_dir).unwrap();

    // Run 1 & Run 2: overall p95 stays 200us, but suite_b p95 jumps 100us -> 200us (2.0x > 1.5x)
    // and transport errors increase 0 -> 1.
    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![make_task("a1", BenchCategory::Work, true, true, 200, 10)],
            200,
            200,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Form, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![make_task("a1", BenchCategory::Work, true, true, 200, 10)],
            200,
            200,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Form, true, true, 200, 15)],
            200,
            200,
            1,
        ),
    ]);
    let r1 = runs_dir.join("01_run.json");
    let r2 = runs_dir.join("02_run.json");
    fs::write(&r1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&r2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    // 1) --bench-trend-dir with checked-in policy fails on transport errors + suite p95 + suite vision
    let fail_out = Command::new(bin)
        .args([
            "--bench-trend-dir",
            runs_dir.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
        ])
        .output()
        .expect("run --bench-trend-dir");
    assert!(!fail_out.status.success(), "expected policy failure");
    let stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(stderr.contains("transport errors"), "stderr: {stderr}");
    assert!(
        stderr.contains("suite 'suite_b' p95 latency"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("suite 'suite_b' vision tokens"),
        "stderr: {stderr}"
    );

    // 2) Positional --bench-trend with CLI overrides relaxes gates and renders ### Suite Trends
    let md_out = dir.join("trend.md");
    let pass_out = Command::new(bin)
        .args([
            "--bench-trend",
            r1.to_str().unwrap(),
            r2.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
            "--max-transport-errors-increase",
            "1",
            "--max-vision-increase",
            "10",
            "--max-category-p95-ratio",
            "2.0",
            "--max-category-vision-increase",
            "10",
            "--max-suite-p95-ratio",
            "2.0",
            "--max-suite-vision-increase",
            "10",
            "--max-suite-transport-errors-increase",
            "1",
            "--max-latest-transport-errors",
            "1",
            "--max-suite-latest-transport-errors",
            "1",
            "--max-latest-vision-tokens",
            "100",
            "--max-category-latest-vision-tokens",
            "100",
            "--max-suite-latest-vision-tokens",
            "100",
            "--max-consecutive-vision-tokens-increases",
            "1",
            "--max-consecutive-transport-errors-increases",
            "1",
            "--max-category-consecutive-vision-tokens-increases",
            "1",
            "--max-suite-consecutive-vision-tokens-increases",
            "1",
            "--max-suite-consecutive-transport-errors-increases",
            "1",
            "--format",
            "markdown",
            "--out",
            md_out.to_str().unwrap(),
        ])
        .output()
        .expect("run --bench-trend relaxed");
    assert!(
        pass_out.status.success(),
        "expected pass, stderr: {}",
        String::from_utf8_lossy(&pass_out.stderr)
    );
    let md = fs::read_to_string(&md_out).unwrap();
    assert!(md.contains("### Suite Trends"), "md: {md}");
    assert!(md.contains("suite_b"), "md: {md}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn suite_trend_edge_cases_cap_overflow_single_obs_zero_tasks_and_transport_decrease() {
    let dir = unique_temp_dir("suite-edges");

    // 1. End-to-end runs_observed == 1 skip + total_tasks == 0 suite skipped cleanly
    //    + transport-error decrease (5 -> 2) passes max_transport_errors_increase: Some(0)
    let p1 = make_pack_report(vec![
        make_suite_report(
            "stable_suite",
            vec![make_task("s1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            5,
        ),
        make_suite_report("empty_suite", Vec::new(), 0, 0, 0),
    ]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "stable_suite",
            vec![make_task("s1", BenchCategory::Work, true, true, 100, 10)],
            100,
            100,
            2,
        ),
        make_suite_report(
            "only_in_run2",
            vec![make_task("n1", BenchCategory::Form, false, false, 500, 99)],
            500,
            500,
            0,
        ),
    ]);
    let f1 = dir.join("e1.json");
    let f2 = dir.join("e2.json");
    fs::write(&f1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&f2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();

    let trend = analyze_bench_trend_files(&[f1.as_path(), f2.as_path()]).expect("analyze edges");
    assert_eq!(trend.transport_errors_delta, -3);
    assert!(
        !trend
            .suite_trends
            .iter()
            .any(|s| s.suite_name == "empty_suite"),
        "zero-task suite must be skipped"
    );
    let only_r2 = trend
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "only_in_run2")
        .expect("only_in_run2 present");
    assert_eq!(only_r2.runs_observed, 1);

    let strict_zero = TrendGateThresholds {
        max_transport_errors_increase: Some(0),
        max_suite_pass_at_1_drop_pp: Some(0.0),
        max_suite_pass_all_drop_pp: Some(0.0),
        max_suite_p95_ratio: Some(1.0),
        max_suite_vision_tokens_increase: Some(0),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&trend, &strict_zero).expect("evaluate strict");
    assert!(
        violations.is_empty(),
        "transport decrease + single-obs suite should pass, got {violations:?}"
    );

    // 2. Exceeding MAX_TREND_SUITES (256) across pack runs fails closed
    //    Use 9 packs x 30 unique suites = 270 > 256 (each pack stays <= MAX_PACK_SUITES = 32)
    let mut cap_paths = Vec::new();
    for run_idx in 0..9usize {
        let suites: Vec<LiveBenchReport> = (0..30usize)
            .map(|i| {
                let name = format!("s_{run_idx}_{i}");
                make_suite_report(
                    &name,
                    vec![make_task("t1", BenchCategory::Work, true, true, 100, 10)],
                    100,
                    100,
                    0,
                )
            })
            .collect();
        let pack = make_pack_report(suites);
        let p = dir.join(format!("cap_{run_idx}.json"));
        fs::write(&p, serde_json::to_string_pretty(&pack).unwrap()).unwrap();
        cap_paths.push(p);
    }
    let refs: Vec<&std::path::Path> = cap_paths.iter().map(PathBuf::as_path).collect();
    assert!(matches!(
        analyze_bench_trend_files(&refs),
        Err(BenchDiffError::IncompatibleReports(msg)) if msg.contains("suite cap")
    ));

    let _ = fs::remove_dir_all(&dir);
}
