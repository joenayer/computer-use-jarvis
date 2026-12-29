//! Phase 4 Slice 36: Absolute latency & vision-token ceilings (overall, per-category,
//! per-suite) plus trailing consecutive-regression streak detection and gates,
//! plus Slice 35 Round 2 P2 hardening (point 0..=100 range checks & `present_in_latest`
//! skipping for intermediate-only categories/suites).

use computer_use_jarvis::bench::{BenchCategory, BenchSuite};
use computer_use_jarvis::bench_diff::BenchDiffError;
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport, LiveBenchTaskResult,
    SkydiveBaselineComparison,
};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendPoint, BenchTrendReport, TREND_FLOAT_EPS, TrendArtifactKind, TrendCategorySummary,
    TrendGateThresholds, TrendSuiteSummary, analyze_bench_trend_files, evaluate_bench_trend_gates,
    load_trend_gate_thresholds_file, render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jarvis_slice36_{prefix}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_json<T: serde::Serialize>(path: &Path, value: &T) {
    let json = serde_json::to_string_pretty(value).expect("serialize json");
    fs::write(path, json).expect("write json");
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
        p50_latency_us: latency_us / 2,
        p95_latency_us: latency_us,
        vision_tokens,
    }
}

fn make_suite_report(suite_name: &str, tasks: Vec<LiveBenchTaskResult>) -> LiveBenchReport {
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
    let p95_latency_us = tasks.iter().map(|t| t.p95_latency_us).max().unwrap_or(0);
    let p50_latency_us = p95_latency_us / 2;
    let total_vision_tokens: u64 = tasks
        .iter()
        .map(|t| u64::from(t.vision_tokens) * u64::from(t.total_trials))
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
        transport_errors: 0,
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
    let total_pass_at_1: usize = suites.iter().map(|s| s.pass_at_1_count).sum();
    let total_pass_all: usize = suites.iter().map(|s| s.pass_all_count).sum();
    let overall_pass_at_1_pct = if total_tasks == 0 {
        0.0
    } else {
        (total_pass_at_1 as f64 / total_tasks as f64) * 100.0
    };
    let overall_pass_all_pct = if total_tasks == 0 {
        0.0
    } else {
        (total_pass_all as f64 / total_tasks as f64) * 100.0
    };
    let p50_latency_us = suites.iter().map(|s| s.p50_latency_us).max().unwrap_or(0);
    let p95_latency_us = suites.iter().map(|s| s.p95_latency_us).max().unwrap_or(0);
    let total_vision_tokens: u64 = suites.iter().map(|s| s.total_vision_tokens).sum();
    let total_transport_errors: u64 = suites.iter().map(|s| s.transport_errors).sum();
    BenchPackReport {
        pack_name: "suites".to_string(),
        execution_mode: BenchExecutionMode::Replay,
        trials: 2,
        suite_count,
        total_tasks,
        overall_pass_at_1_count: total_pass_at_1,
        overall_pass_all_count: total_pass_all,
        overall_pass_at_1_pct,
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
fn cli_parses_all_eight_slice36_flags_for_both_trend_commands() {
    let args = vec![
        "--bench-trend".to_string(),
        "r1.json".to_string(),
        "r2.json".to_string(),
        "--max-latest-p95-latency-us".to_string(),
        "250000".to_string(),
        "--max-latest-vision-tokens".to_string(),
        "12".to_string(),
        "--max-category-latest-p95-latency-us".to_string(),
        "300000".to_string(),
        "--max-category-latest-vision-tokens".to_string(),
        "8".to_string(),
        "--max-suite-latest-p95-latency-us".to_string(),
        "400000".to_string(),
        "--max-suite-latest-vision-tokens".to_string(),
        "5".to_string(),
        "--max-consecutive-pass-at-1-drops".to_string(),
        "1".to_string(),
        "--max-consecutive-pass-all-drops".to_string(),
        "2".to_string(),
    ];
    let cmd = parse_cli_args(&args).expect("parse bench-trend slice 36 flags");
    match cmd {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_latest_p95_latency_us, Some(250_000));
            assert_eq!(opts.gates.max_latest_vision_tokens, Some(12));
            assert_eq!(opts.gates.max_category_latest_p95_latency_us, Some(300_000));
            assert_eq!(opts.gates.max_category_latest_vision_tokens, Some(8));
            assert_eq!(opts.gates.max_suite_latest_p95_latency_us, Some(400_000));
            assert_eq!(opts.gates.max_suite_latest_vision_tokens, Some(5));
            assert_eq!(opts.gates.max_consecutive_pass_at_1_drops, Some(1));
            assert_eq!(opts.gates.max_consecutive_pass_all_drops, Some(2));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    let dir_args = vec![
        "--bench-trend-dir".to_string(),
        "runs".to_string(),
        "--max-latest-p95-latency-us".to_string(),
        "100000".to_string(),
        "--max-latest-vision-tokens".to_string(),
        "0".to_string(),
        "--max-category-latest-p95-latency-us".to_string(),
        "150000".to_string(),
        "--max-category-latest-vision-tokens".to_string(),
        "0".to_string(),
        "--max-suite-latest-p95-latency-us".to_string(),
        "200000".to_string(),
        "--max-suite-latest-vision-tokens".to_string(),
        "0".to_string(),
        "--max-consecutive-pass-at-1-drops".to_string(),
        "0".to_string(),
        "--max-consecutive-pass-all-drops".to_string(),
        "0".to_string(),
    ];
    let dir_cmd = parse_cli_args(&dir_args).expect("parse bench-trend-dir slice 36 flags");
    match dir_cmd {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.max_latest_p95_latency_us, Some(100_000));
            assert_eq!(opts.gates.max_latest_vision_tokens, Some(0));
            assert_eq!(opts.gates.max_category_latest_p95_latency_us, Some(150_000));
            assert_eq!(opts.gates.max_category_latest_vision_tokens, Some(0));
            assert_eq!(opts.gates.max_suite_latest_p95_latency_us, Some(200_000));
            assert_eq!(opts.gates.max_suite_latest_vision_tokens, Some(0));
            assert_eq!(opts.gates.max_consecutive_pass_at_1_drops, Some(0));
            assert_eq!(opts.gates.max_consecutive_pass_all_drops, Some(0));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    for flag in [
        "--max-latest-p95-latency-us",
        "--max-latest-vision-tokens",
        "--max-category-latest-p95-latency-us",
        "--max-category-latest-vision-tokens",
        "--max-suite-latest-p95-latency-us",
        "--max-suite-latest-vision-tokens",
        "--max-consecutive-pass-at-1-drops",
        "--max-consecutive-pass-all-drops",
    ] {
        let dup = vec![
            "--bench-trend".to_string(),
            "a.json".to_string(),
            "b.json".to_string(),
            flag.to_string(),
            "1".to_string(),
            flag.to_string(),
            "2".to_string(),
        ];
        assert!(
            parse_cli_args(&dup).is_err(),
            "expected duplicate error for {flag}"
        );

        for bad_val in ["-1", "abc", "", "99999999999999999999999999"] {
            let bad = vec![
                "--bench-trend".to_string(),
                "a.json".to_string(),
                "b.json".to_string(),
                flag.to_string(),
                bad_val.to_string(),
            ];
            assert!(
                parse_cli_args(&bad).is_err(),
                "expected invalid value error for {flag}={bad_val:?}"
            );
        }

        let missing = vec![
            "--bench-trend".to_string(),
            "a.json".to_string(),
            "b.json".to_string(),
            flag.to_string(),
        ];
        assert!(
            parse_cli_args(&missing).is_err(),
            "expected missing value error for {flag}"
        );

        let dup_dir = vec![
            "--bench-trend-dir".to_string(),
            "runs".to_string(),
            flag.to_string(),
            "1".to_string(),
            flag.to_string(),
            "2".to_string(),
        ];
        assert!(
            parse_cli_args(&dup_dir).is_err(),
            "expected --bench-trend-dir duplicate error for {flag}"
        );

        let bad_dir = vec![
            "--bench-trend-dir".to_string(),
            "runs".to_string(),
            flag.to_string(),
            "not-a-number".to_string(),
        ];
        assert!(
            parse_cli_args(&bad_dir).is_err(),
            "expected --bench-trend-dir invalid value error for {flag}"
        );
    }
}

#[test]
fn consecutive_regression_streaks_computed_with_eps_and_rendered_in_markdown() {
    let dir = unique_temp_dir("streaks");
    let r0 = make_suite_report(
        "s",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 0),
            make_task("t2", BenchCategory::Work, true, true, 100, 0),
            make_task("t3", BenchCategory::Work, true, true, 100, 0),
            make_task("t4", BenchCategory::Work, true, true, 100, 0),
        ],
    );
    let r1 = make_suite_report(
        "s",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 0),
            make_task("t2", BenchCategory::Work, true, true, 100, 0),
            make_task("t3", BenchCategory::Work, true, true, 100, 0),
            make_task("t4", BenchCategory::Work, false, false, 100, 0),
        ],
    );
    let r2 = make_suite_report(
        "s",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 0),
            make_task("t2", BenchCategory::Work, true, true, 100, 0),
            make_task("t3", BenchCategory::Work, false, false, 100, 0),
            make_task("t4", BenchCategory::Work, false, false, 100, 0),
        ],
    );
    let r3 = make_suite_report(
        "s",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 0),
            make_task("t2", BenchCategory::Work, false, false, 100, 0),
            make_task("t3", BenchCategory::Work, false, false, 100, 0),
            make_task("t4", BenchCategory::Work, false, false, 100, 0),
        ],
    );

    let paths: Vec<PathBuf> = [r0, r1, r2, r3]
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let p = dir.join(format!("r{i}.json"));
            write_json(&p, r);
            p
        })
        .collect();

    let path_refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let trend = analyze_bench_trend_files(&path_refs).expect("analyze 4 runs");
    assert_eq!(trend.consecutive_pass_at_1_drops, 3);
    assert_eq!(trend.consecutive_pass_all_drops, 3);

    let md = render_bench_trend_markdown(&trend);
    assert!(
        md.contains("Trailing Drop Streak:")
            && md.contains("Pass@1 `3`")
            && md.contains("Pass^2 `3`"),
        "expected trailing drop streak telemetry in markdown:\n{md}"
    );

    // Run 4 recovers Pass@1 to 50% and keeps Pass^2 flat at 25% -> both streaks reset to 0
    let r4 = make_suite_report(
        "s",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 0),
            make_task("t2", BenchCategory::Work, true, false, 100, 0),
            make_task("t3", BenchCategory::Work, false, false, 100, 0),
            make_task("t4", BenchCategory::Work, false, false, 100, 0),
        ],
    );
    let p4 = dir.join("r4.json");
    write_json(&p4, &r4);
    let mut paths5 = paths.clone();
    paths5.push(p4);
    let path_refs5: Vec<&Path> = paths5.iter().map(PathBuf::as_path).collect();
    let trend5 = analyze_bench_trend_files(&path_refs5).expect("analyze 5 runs");
    assert_eq!(trend5.consecutive_pass_at_1_drops, 0);
    assert_eq!(trend5.consecutive_pass_all_drops, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_gates_enforces_overall_ceilings_streaks_eps_and_rejects_out_of_range_points() {
    let base_report = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Suite,
        run_count: 3,
        trials: 2,
        points: vec![
            BenchTrendPoint {
                index: 0,
                label: "r0".to_string(),
                total_tasks: 10,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 100,
                p95_latency_us: 200,
                total_vision_tokens: 0,
                total_transport_errors: 0,
            },
            BenchTrendPoint {
                index: 1,
                label: "r1".to_string(),
                total_tasks: 10,
                pass_at_1_pct: 95.0,
                pass_all_pct: 90.0,
                p50_latency_us: 150,
                p95_latency_us: 300,
                total_vision_tokens: 4,
                total_transport_errors: 0,
            },
            BenchTrendPoint {
                index: 2,
                label: "r2".to_string(),
                total_tasks: 10,
                pass_at_1_pct: 90.0,
                pass_all_pct: 80.0,
                p50_latency_us: 200,
                p95_latency_us: 500,
                total_vision_tokens: 10,
                total_transport_errors: 0,
            },
        ],
        pass_at_1_delta_pp: -10.0,
        pass_all_delta_pp: -20.0,
        p50_latency_delta_us: 100,
        p95_latency_delta_us: 300,
        vision_tokens_delta: 10,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 90.0,
        max_pass_at_1_pct: 100.0,
        min_p95_latency_us: 200,
        max_p95_latency_us: 500,
        peak_pass_at_1_drop_pp: 10.0,
        peak_pass_all_drop_pp: 20.0,
        consecutive_pass_at_1_drops: 0, // tampered; real streak from points is 2
        consecutive_pass_all_drops: 0,  // tampered; real streak from points is 2
        consecutive_p95_latency_increases: 0,
        consecutive_vision_tokens_increases: 0,
        consecutive_p50_latency_increases: 0,
        consecutive_transport_errors_increases: 0,
        flaky_tasks: Vec::new(),
        category_trends: Vec::new(),
        suite_trends: Vec::new(),
        removed_suites: Vec::new(),
        removed_categories: Vec::new(),
        removed_tasks: Vec::new(),
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };

    let strict_gates = TrendGateThresholds {
        max_latest_p95_latency_us: Some(400),
        max_latest_vision_tokens: Some(5),
        max_consecutive_pass_at_1_drops: Some(1),
        max_consecutive_pass_all_drops: Some(1),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&base_report, &strict_gates).expect("evaluate");
    assert_eq!(
        violations.len(),
        4,
        "expected 4 violations, got {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_latest_p95_latency_us"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_latest_vision_tokens"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_consecutive_pass_at_1_drops"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_consecutive_pass_all_drops"))
    );

    // Exact boundary passes
    let boundary_gates = TrendGateThresholds {
        max_latest_p95_latency_us: Some(500),
        max_latest_vision_tokens: Some(10),
        max_consecutive_pass_at_1_drops: Some(2),
        max_consecutive_pass_all_drops: Some(2),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&base_report, &boundary_gates)
            .expect("boundary")
            .is_empty()
    );

    // Within TREND_FLOAT_EPS drop does NOT count as a consecutive drop
    let mut eps_report = base_report.clone();
    eps_report.points[1].pass_at_1_pct = 100.0 - 0.5 * TREND_FLOAT_EPS;
    eps_report.points[2].pass_at_1_pct = 100.0 - 0.9 * TREND_FLOAT_EPS;
    eps_report.points[1].pass_all_pct = 100.0 - 0.5 * TREND_FLOAT_EPS;
    eps_report.points[2].pass_all_pct = 100.0 - 0.9 * TREND_FLOAT_EPS;
    let zero_streak = TrendGateThresholds {
        max_consecutive_pass_at_1_drops: Some(0),
        max_consecutive_pass_all_drops: Some(0),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&eps_report, &zero_streak)
            .expect("within eps")
            .is_empty()
    );

    // Beyond TREND_FLOAT_EPS drop DOES count
    eps_report.points[2].pass_at_1_pct = eps_report.points[1].pass_at_1_pct - 2.0 * TREND_FLOAT_EPS;
    let eps_v = evaluate_bench_trend_gates(&eps_report, &zero_streak).expect("beyond eps");
    assert_eq!(eps_v.len(), 1);
    assert!(eps_v[0].contains("max_consecutive_pass_at_1_drops"));

    // Out-of-range report.points percentages fail closed
    for bad_val in [-0.1, 100.1, f64::NAN, f64::INFINITY] {
        let mut bad_p1 = base_report.clone();
        bad_p1.points[1].pass_at_1_pct = bad_val;
        assert!(matches!(
            evaluate_bench_trend_gates(&bad_p1, &TrendGateThresholds::default()),
            Err(BenchDiffError::IncompatibleReports(_))
        ));

        let mut bad_pa = base_report.clone();
        bad_pa.points[2].pass_all_pct = bad_val;
        assert!(matches!(
            evaluate_bench_trend_gates(&bad_pa, &TrendGateThresholds::default()),
            Err(BenchDiffError::IncompatibleReports(_))
        ));
    }
}

#[test]
fn scoped_latency_vision_ceilings_skip_removed_and_intermediate_only_entries() {
    let dir = unique_temp_dir("scoped_ceilings");
    // Run 0: suite_keep (Work: 100us, 0 vis), suite_removed (Safety: 900us, 50*2=100 vis)
    // Run 1: suite_keep (Work: 120us, 0 vis), suite_mid_only (Play: 888us, 40*2=80 vis)
    // Run 2: suite_keep (Work: 500us, 3*2=6 vis)
    let p0 = make_pack_report(vec![
        make_suite_report(
            "suite_keep",
            vec![make_task("k1", BenchCategory::Work, true, true, 100, 0)],
        ),
        make_suite_report(
            "suite_removed",
            vec![make_task("r1", BenchCategory::Safety, true, true, 900, 50)],
        ),
    ]);
    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_keep",
            vec![make_task("k1", BenchCategory::Work, true, true, 120, 0)],
        ),
        make_suite_report(
            "suite_mid_only",
            vec![make_task("m1", BenchCategory::Play, true, true, 888, 40)],
        ),
    ]);
    let p2 = make_pack_report(vec![make_suite_report(
        "suite_keep",
        vec![make_task("k1", BenchCategory::Work, true, true, 500, 3)],
    )]);

    let paths: Vec<PathBuf> = [p0, p1, p2]
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let p = dir.join(format!("pack_{i}.json"));
            write_json(&p, r);
            p
        })
        .collect();

    let path_refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let trend = analyze_bench_trend_files(&path_refs).expect("analyze pack trend");

    let play_cat = trend
        .category_trends
        .iter()
        .find(|c| c.category == "Play")
        .expect("Play category present in history");
    assert!(!play_cat.present_in_latest);

    let mid_suite = trend
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "suite_mid_only")
        .expect("suite_mid_only present in history");
    assert!(!mid_suite.present_in_latest);

    let keep_suite = trend
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "suite_keep")
        .expect("suite_keep present");
    assert!(keep_suite.present_in_latest);

    // Ceilings at 600us / 10 vis pass because suite_keep/Work is 500us / 6 vis,
    // and both suite_removed/Safety and suite_mid_only/Play are skipped!
    let pass_gates = TrendGateThresholds {
        max_category_latest_p95_latency_us: Some(600),
        max_category_latest_vision_tokens: Some(10),
        max_suite_latest_p95_latency_us: Some(600),
        max_suite_latest_vision_tokens: Some(10),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&trend, &pass_gates)
            .expect("skip removed and intermediate-only")
            .is_empty()
    );

    // Tightening ceilings below suite_keep/Work (500us, 6 vis) flags ONLY suite_keep & Work (4 violations)
    let fail_gates = TrendGateThresholds {
        max_category_latest_p95_latency_us: Some(400),
        max_category_latest_vision_tokens: Some(5),
        max_suite_latest_p95_latency_us: Some(400),
        max_suite_latest_vision_tokens: Some(5),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&trend, &fail_gates).expect("fail active ceilings");
    assert_eq!(
        violations.len(),
        4,
        "expected 4 active violations, got {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("category 'Work'")
                && v.contains("max_category_latest_p95_latency_us"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("category 'Work'")
                && v.contains("max_category_latest_vision_tokens"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_keep'")
                && v.contains("max_suite_latest_p95_latency_us"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_keep'")
                && v.contains("max_suite_latest_vision_tokens"))
    );
    assert!(!violations.iter().any(|v| {
        v.contains("Play")
            || v.contains("suite_mid_only")
            || v.contains("Safety")
            || v.contains("suite_removed")
    }));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn trend_policy_file_loads_40_fields_and_partial_cli_overrides_take_precedence() {
    let policy_path = Path::new("baselines/trend_policy.json");
    let raw = fs::read_to_string(policy_path).expect("read trend_policy.json");
    let json_obj: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&raw).expect("parse policy json object");
    assert_eq!(
        json_obj.len(),
        54,
        "baselines/trend_policy.json must have all 54 policy fields (47 from Slice 37 + 7 from Slice 38)"
    );

    let policy = load_trend_gate_thresholds_file(policy_path).expect("load trend policy");
    assert_eq!(policy.max_latest_p95_latency_us, Some(5_000_000));
    assert_eq!(policy.max_latest_vision_tokens, Some(0));
    assert_eq!(policy.max_category_latest_p95_latency_us, Some(5_000_000));
    assert_eq!(policy.max_category_latest_vision_tokens, Some(0));
    assert_eq!(policy.max_suite_latest_p95_latency_us, Some(5_000_000));
    assert_eq!(policy.max_suite_latest_vision_tokens, Some(0));
    assert_eq!(policy.max_consecutive_pass_at_1_drops, Some(0));
    assert_eq!(policy.max_consecutive_pass_all_drops, Some(0));

    let cli = TrendGateThresholds {
        max_latest_vision_tokens: Some(42),
        max_consecutive_pass_at_1_drops: Some(3),
        ..Default::default()
    };
    let merged = resolve_effective_trend_gates(Some(&policy), &cli).expect("merge gates");
    assert_eq!(merged.max_latest_vision_tokens, Some(42));
    assert_eq!(merged.max_consecutive_pass_at_1_drops, Some(3));
    assert_eq!(merged.max_latest_p95_latency_us, Some(5_000_000));
    assert_eq!(merged.max_category_latest_p95_latency_us, Some(5_000_000));
    assert_eq!(merged.max_category_latest_vision_tokens, Some(0));
    assert_eq!(merged.max_suite_latest_p95_latency_us, Some(5_000_000));
    assert_eq!(merged.max_suite_latest_vision_tokens, Some(0));
    assert_eq!(merged.max_consecutive_pass_all_drops, Some(0));
}

#[test]
fn backward_compatible_deserialization_defaults_slice36_fields() {
    let legacy_thresholds: TrendGateThresholds =
        serde_json::from_str(r#"{"max_flaky_tasks": 0}"#).expect("legacy thresholds");
    assert_eq!(legacy_thresholds.max_latest_p95_latency_us, None);
    assert_eq!(legacy_thresholds.max_latest_vision_tokens, None);
    assert_eq!(legacy_thresholds.max_category_latest_p95_latency_us, None);
    assert_eq!(legacy_thresholds.max_category_latest_vision_tokens, None);
    assert_eq!(legacy_thresholds.max_suite_latest_p95_latency_us, None);
    assert_eq!(legacy_thresholds.max_suite_latest_vision_tokens, None);
    assert_eq!(legacy_thresholds.max_consecutive_pass_at_1_drops, None);
    assert_eq!(legacy_thresholds.max_consecutive_pass_all_drops, None);

    let legacy_cat: TrendCategorySummary = serde_json::from_str(
        r#"{
            "category": "Work",
            "runs_observed": 2,
            "first_pass_at_1_pct": 100.0,
            "latest_pass_at_1_pct": 100.0,
            "pass_at_1_delta_pp": 0.0,
            "first_pass_all_pct": 100.0,
            "latest_pass_all_pct": 100.0,
            "pass_all_delta_pp": 0.0,
            "min_pass_at_1_pct": 100.0,
            "max_pass_at_1_pct": 100.0
        }"#,
    )
    .expect("legacy category summary");
    assert!(legacy_cat.present_in_latest);

    let legacy_suite: TrendSuiteSummary = serde_json::from_str(
        r#"{
            "suite_name": "s1",
            "runs_observed": 2,
            "first_pass_at_1_pct": 100.0,
            "latest_pass_at_1_pct": 100.0,
            "pass_at_1_delta_pp": 0.0,
            "first_pass_all_pct": 100.0,
            "latest_pass_all_pct": 100.0,
            "pass_all_delta_pp": 0.0,
            "min_pass_at_1_pct": 100.0,
            "max_pass_at_1_pct": 100.0
        }"#,
    )
    .expect("legacy suite summary");
    assert!(legacy_suite.present_in_latest);

    let legacy_report: BenchTrendReport = serde_json::from_str(
        r#"{
            "artifact_kind": "suite",
            "run_count": 2,
            "trials": 2,
            "points": [
                {
                    "index": 0,
                    "label": "r1",
                    "total_tasks": 1,
                    "pass_at_1_pct": 100.0,
                    "pass_all_pct": 100.0,
                    "p50_latency_us": 50,
                    "p95_latency_us": 100,
                    "total_vision_tokens": 0,
                    "total_transport_errors": 0
                },
                {
                    "index": 1,
                    "label": "r2",
                    "total_tasks": 1,
                    "pass_at_1_pct": 100.0,
                    "pass_all_pct": 100.0,
                    "p50_latency_us": 50,
                    "p95_latency_us": 100,
                    "total_vision_tokens": 0,
                    "total_transport_errors": 0
                }
            ],
            "pass_at_1_delta_pp": 0.0,
            "pass_all_delta_pp": 0.0,
            "p50_latency_delta_us": 0,
            "p95_latency_delta_us": 0,
            "vision_tokens_delta": 0,
            "transport_errors_delta": 0,
            "min_pass_at_1_pct": 100.0,
            "max_pass_at_1_pct": 100.0,
            "min_p95_latency_us": 100,
            "max_p95_latency_us": 100,
            "flaky_tasks": []
        }"#,
    )
    .expect("legacy bench trend report");
    assert_eq!(legacy_report.consecutive_pass_at_1_drops, 0);
    assert_eq!(legacy_report.consecutive_pass_all_drops, 0);

    assert!(
        serde_json::from_str::<TrendGateThresholds>(r#"{"max_latest_p95_latency_ms": 100}"#)
            .is_err(),
        "unknown Slice 36 policy key must be rejected"
    );
}

#[test]
fn evaluate_gates_rejects_tampered_present_in_latest_run_count_and_top_level_deltas() {
    let base_points = vec![
        BenchTrendPoint {
            index: 0,
            label: "r1".to_string(),
            total_tasks: 2,
            pass_at_1_pct: 100.0,
            pass_all_pct: 100.0,
            p50_latency_us: 50,
            p95_latency_us: 100,
            total_vision_tokens: 0,
            total_transport_errors: 0,
        },
        BenchTrendPoint {
            index: 1,
            label: "r2".to_string(),
            total_tasks: 2,
            pass_at_1_pct: 50.0,
            pass_all_pct: 50.0,
            p50_latency_us: 50,
            p95_latency_us: 100,
            total_vision_tokens: 0,
            total_transport_errors: 0,
        },
    ];
    let make_base = || BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 2,
        trials: 2,
        points: base_points.clone(),
        pass_at_1_delta_pp: -50.0,
        pass_all_delta_pp: -50.0,
        p50_latency_delta_us: 0,
        p95_latency_delta_us: 0,
        vision_tokens_delta: 0,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 50.0,
        max_pass_at_1_pct: 100.0,
        min_p95_latency_us: 100,
        max_p95_latency_us: 100,
        flaky_tasks: Vec::new(),
        category_trends: Vec::new(),
        suite_trends: Vec::new(),
        removed_suites: Vec::new(),
        removed_categories: Vec::new(),
        removed_tasks: Vec::new(),
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
        peak_pass_at_1_drop_pp: 50.0,
        peak_pass_all_drop_pp: 50.0,
        consecutive_pass_at_1_drops: 1,
        consecutive_pass_all_drops: 1,
        consecutive_p95_latency_increases: 0,
        consecutive_vision_tokens_increases: 0,
        consecutive_p50_latency_increases: 0,
        consecutive_transport_errors_increases: 0,
    };

    // 1. Spoofed present_in_latest=false when runs_observed == points.len() must fail closed
    let mut spoofed_cat = make_base();
    spoofed_cat.category_trends.push(TrendCategorySummary {
        category: "Work".to_string(),
        runs_observed: 2,
        present_in_latest: false,
        ..Default::default()
    });
    assert!(
        evaluate_bench_trend_gates(&spoofed_cat, &TrendGateThresholds::default()).is_err(),
        "runs_observed == points.len() with present_in_latest=false must fail closed"
    );

    // 2. Spoofed present_in_latest=true when listed in removed_suites must fail closed
    let mut removed_present_suite = make_base();
    removed_present_suite.removed_suites.push("s1".to_string());
    removed_present_suite.suite_trends.push(TrendSuiteSummary {
        suite_name: "s1".to_string(),
        runs_observed: 1,
        present_in_latest: true,
        ..Default::default()
    });
    assert!(
        evaluate_bench_trend_gates(&removed_present_suite, &TrendGateThresholds::default())
            .is_err(),
        "removed suite with present_in_latest=true must fail closed"
    );

    // 3. runs_observed == 0 or > points.len() must fail closed
    let mut zero_obs = make_base();
    zero_obs.suite_trends.push(TrendSuiteSummary {
        suite_name: "s1".to_string(),
        runs_observed: 0,
        ..Default::default()
    });
    assert!(evaluate_bench_trend_gates(&zero_obs, &TrendGateThresholds::default()).is_err());

    let mut over_obs = make_base();
    over_obs.category_trends.push(TrendCategorySummary {
        category: "Work".to_string(),
        runs_observed: 3,
        ..Default::default()
    });
    assert!(evaluate_bench_trend_gates(&over_obs, &TrendGateThresholds::default()).is_err());

    // 4. run_count != points.len() must fail closed
    let mut bad_run_count = make_base();
    bad_run_count.run_count = 99;
    assert!(evaluate_bench_trend_gates(&bad_run_count, &TrendGateThresholds::default()).is_err());

    // 5. Non-finite top-level delta must fail closed
    let mut nan_delta = make_base();
    nan_delta.pass_at_1_delta_pp = f64::NAN;
    assert!(evaluate_bench_trend_gates(&nan_delta, &TrendGateThresholds::default()).is_err());

    // 6. Tampered top-level delta (0.0 despite 100 -> 50 drop in points) cannot bypass drop gates
    let mut tampered_delta = make_base();
    tampered_delta.pass_at_1_delta_pp = 0.0;
    tampered_delta.pass_all_delta_pp = 0.0;
    let delta_gates = TrendGateThresholds {
        max_pass_at_1_drop_pp: Some(10.0),
        max_pass_all_drop_pp: Some(10.0),
        ..Default::default()
    };
    let violations =
        evaluate_bench_trend_gates(&tampered_delta, &delta_gates).expect("evaluate tampered delta");
    assert_eq!(violations.len(), 2, "violations: {violations:?}");
}

#[test]
fn binary_cli_enforces_slice36_ceilings_and_streaks_for_bench_trend_and_bench_trend_dir() {
    let dir = unique_temp_dir("bin_cli");
    let p0 = dir.join("01_run.json");
    let p1 = dir.join("02_run.json");
    let p2 = dir.join("03_run.json");

    write_json(
        &p0,
        &make_suite_report(
            "s",
            vec![
                make_task("t1", BenchCategory::Work, true, true, 100, 0),
                make_task("t2", BenchCategory::Work, true, true, 100, 0),
                make_task("t3", BenchCategory::Work, true, true, 100, 0),
            ],
        ),
    );
    write_json(
        &p1,
        &make_suite_report(
            "s",
            vec![
                make_task("t1", BenchCategory::Work, true, true, 150, 1),
                make_task("t2", BenchCategory::Work, true, true, 150, 1),
                make_task("t3", BenchCategory::Work, false, false, 150, 1),
            ],
        ),
    );
    // Run 2: 3 tasks * 5 vision_tokens * 2 trials = 30 total vision tokens; p95 = 900us
    write_json(
        &p2,
        &make_suite_report(
            "s",
            vec![
                make_task("t1", BenchCategory::Work, true, true, 900, 5),
                make_task("t2", BenchCategory::Work, false, false, 900, 5),
                make_task("t3", BenchCategory::Work, false, false, 900, 5),
            ],
        ),
    );

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let fail_trend = Command::new(bin)
        .args([
            "--bench-trend",
            p0.to_str().unwrap(),
            p1.to_str().unwrap(),
            p2.to_str().unwrap(),
            "--max-latest-p95-latency-us",
            "500",
            "--max-consecutive-pass-at-1-drops",
            "1",
        ])
        .output()
        .expect("run --bench-trend");
    assert!(!fail_trend.status.success());
    let stderr = String::from_utf8_lossy(&fail_trend.stderr);
    assert!(
        stderr.contains("max_latest_p95_latency_us"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("max_consecutive_pass_at_1_drops"),
        "stderr: {stderr}"
    );

    let fail_dir = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--max-category-latest-vision-tokens",
            "10",
        ])
        .output()
        .expect("run --bench-trend-dir");
    assert!(!fail_dir.status.success());
    let dir_stderr = String::from_utf8_lossy(&fail_dir.stderr);
    assert!(
        dir_stderr.contains("max_category_latest_vision_tokens"),
        "dir_stderr: {dir_stderr}"
    );

    let ok_dir = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--max-latest-p95-latency-us",
            "1000",
            "--max-latest-vision-tokens",
            "30",
            "--max-category-latest-p95-latency-us",
            "1000",
            "--max-category-latest-vision-tokens",
            "30",
            "--max-consecutive-pass-at-1-drops",
            "2",
            "--max-consecutive-pass-all-drops",
            "2",
        ])
        .output()
        .expect("run relaxed --bench-trend-dir");
    assert!(
        ok_dir.status.success(),
        "expected exit 0, stderr: {}",
        String::from_utf8_lossy(&ok_dir.stderr)
    );

    // Pack-report binary CLI failure-path for --max-suite-latest-p95-latency-us and --max-suite-latest-vision-tokens
    let pack_dir = unique_temp_dir("bin_cli_pack");
    let pk0 = pack_dir.join("01_pack.json");
    let pk1 = pack_dir.join("02_pack.json");
    write_json(
        &pk0,
        &make_pack_report(vec![
            make_suite_report(
                "fast",
                vec![make_task("f1", BenchCategory::Work, true, true, 100, 0)],
            ),
            make_suite_report(
                "slow",
                vec![make_task("s1", BenchCategory::Work, true, true, 200, 0)],
            ),
        ]),
    );
    write_json(
        &pk1,
        &make_pack_report(vec![
            make_suite_report(
                "fast",
                vec![make_task("f1", BenchCategory::Work, true, true, 100, 0)],
            ),
            make_suite_report(
                "slow",
                vec![make_task("s1", BenchCategory::Work, true, true, 1200, 6)],
            ),
        ]),
    );
    let fail_pack = Command::new(bin)
        .args([
            "--bench-trend",
            pk0.to_str().unwrap(),
            pk1.to_str().unwrap(),
            "--max-suite-latest-p95-latency-us",
            "500",
            "--max-suite-latest-vision-tokens",
            "5",
        ])
        .output()
        .expect("run pack --bench-trend");
    assert!(!fail_pack.status.success());
    let pack_stderr = String::from_utf8_lossy(&fail_pack.stderr);
    assert!(
        pack_stderr.contains("max_suite_latest_p95_latency_us"),
        "pack_stderr: {pack_stderr}"
    );
    assert!(
        pack_stderr.contains("max_suite_latest_vision_tokens"),
        "pack_stderr: {pack_stderr}"
    );
    let _ = fs::remove_dir_all(&pack_dir);

    let help = Command::new(bin)
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    for flag in [
        "--max-latest-p95-latency-us",
        "--max-latest-vision-tokens",
        "--max-category-latest-p95-latency-us",
        "--max-category-latest-vision-tokens",
        "--max-suite-latest-p95-latency-us",
        "--max-suite-latest-vision-tokens",
        "--max-consecutive-pass-at-1-drops",
        "--max-consecutive-pass-all-drops",
    ] {
        assert!(help_out.contains(flag), "--help missing {flag}");
    }

    let _ = fs::remove_dir_all(&dir);
}
