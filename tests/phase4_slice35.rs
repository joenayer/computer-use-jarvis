//! Phase 4 Slice 35 integration tests: per-category and per-suite absolute floor,
//! peak-drawdown, and latest transport-error trend gates
//! (`--min-category-latest-pass-at-1`, `--min-category-latest-pass-all`,
//! `--max-category-peak-pass-at-1-drop`, `--max-category-peak-pass-all-drop`,
//! `--min-suite-latest-pass-at-1`, `--min-suite-latest-pass-all`,
//! `--max-suite-peak-pass-at-1-drop`, `--max-suite-peak-pass-all-drop`,
//! `--max-suite-latest-transport-errors`) plus `peak_pass_at_1_drop_pp` /
//! `peak_pass_all_drop_pp` on `TrendCategorySummary` and `TrendSuiteSummary`.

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
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jarvis-p4s35-{tag}-{}-{n}", std::process::id()));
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

fn write_json<T: serde::Serialize>(dir: &std::path::Path, name: &str, value: &T) -> PathBuf {
    let path = dir.join(name);
    let bytes = serde_json::to_vec_pretty(value).expect("serialize json");
    fs::write(&path, bytes).expect("write json");
    path
}

#[test]
fn cli_parses_all_nine_scoped_floor_and_peak_flags_for_both_trend_commands() {
    let args = vec![
        "--bench-trend".to_string(),
        "r1.json".to_string(),
        "r2.json".to_string(),
        "--min-category-latest-pass-at-1".to_string(),
        "85.5".to_string(),
        "--min-category-latest-pass-all".to_string(),
        "80.0".to_string(),
        "--max-category-peak-pass-at-1-drop".to_string(),
        "5.0".to_string(),
        "--max-category-peak-pass-all-drop".to_string(),
        "7.5".to_string(),
        "--min-suite-latest-pass-at-1".to_string(),
        "90.0".to_string(),
        "--min-suite-latest-pass-all".to_string(),
        "88.0".to_string(),
        "--max-suite-peak-pass-at-1-drop".to_string(),
        "2.5".to_string(),
        "--max-suite-peak-pass-all-drop".to_string(),
        "3.5".to_string(),
        "--max-suite-latest-transport-errors".to_string(),
        "1".to_string(),
    ];
    let cmd = parse_cli_args(&args).expect("parse --bench-trend with 9 scoped flags");
    match cmd {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.min_category_latest_pass_at_1_pct, Some(85.5));
            assert_eq!(opts.gates.min_category_latest_pass_all_pct, Some(80.0));
            assert_eq!(opts.gates.max_category_peak_pass_at_1_drop_pp, Some(5.0));
            assert_eq!(opts.gates.max_category_peak_pass_all_drop_pp, Some(7.5));
            assert_eq!(opts.gates.min_suite_latest_pass_at_1_pct, Some(90.0));
            assert_eq!(opts.gates.min_suite_latest_pass_all_pct, Some(88.0));
            assert_eq!(opts.gates.max_suite_peak_pass_at_1_drop_pp, Some(2.5));
            assert_eq!(opts.gates.max_suite_peak_pass_all_drop_pp, Some(3.5));
            assert_eq!(opts.gates.max_suite_latest_transport_errors, Some(1));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    let dir_args = vec![
        "--bench-trend-dir".to_string(),
        "runs".to_string(),
        "--min-category-latest-pass-at-1".to_string(),
        "75".to_string(),
        "--min-category-latest-pass-all".to_string(),
        "70".to_string(),
        "--max-category-peak-pass-at-1-drop".to_string(),
        "4".to_string(),
        "--max-category-peak-pass-all-drop".to_string(),
        "6".to_string(),
        "--min-suite-latest-pass-at-1".to_string(),
        "80".to_string(),
        "--min-suite-latest-pass-all".to_string(),
        "78".to_string(),
        "--max-suite-peak-pass-at-1-drop".to_string(),
        "1.5".to_string(),
        "--max-suite-peak-pass-all-drop".to_string(),
        "2.0".to_string(),
        "--max-suite-latest-transport-errors".to_string(),
        "0".to_string(),
    ];
    let dir_cmd = parse_cli_args(&dir_args).expect("parse --bench-trend-dir with 9 scoped flags");
    match dir_cmd {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.min_category_latest_pass_at_1_pct, Some(75.0));
            assert_eq!(opts.gates.min_category_latest_pass_all_pct, Some(70.0));
            assert_eq!(opts.gates.max_category_peak_pass_at_1_drop_pp, Some(4.0));
            assert_eq!(opts.gates.max_category_peak_pass_all_drop_pp, Some(6.0));
            assert_eq!(opts.gates.min_suite_latest_pass_at_1_pct, Some(80.0));
            assert_eq!(opts.gates.min_suite_latest_pass_all_pct, Some(78.0));
            assert_eq!(opts.gates.max_suite_peak_pass_at_1_drop_pp, Some(1.5));
            assert_eq!(opts.gates.max_suite_peak_pass_all_drop_pp, Some(2.0));
            assert_eq!(opts.gates.max_suite_latest_transport_errors, Some(0));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    // Reject duplicates, missing values, non-numeric, out-of-range, and non-finite inputs
    let float_flags = [
        "--min-category-latest-pass-at-1",
        "--min-category-latest-pass-all",
        "--max-category-peak-pass-at-1-drop",
        "--max-category-peak-pass-all-drop",
        "--min-suite-latest-pass-at-1",
        "--min-suite-latest-pass-all",
        "--max-suite-peak-pass-at-1-drop",
        "--max-suite-peak-pass-all-drop",
    ];
    for flag in float_flags {
        // duplicate
        let dup = vec![
            "--bench-trend".into(),
            "a.json".into(),
            "b.json".into(),
            flag.into(),
            "10".into(),
            flag.into(),
            "20".into(),
        ];
        assert!(parse_cli_args(&dup).is_err(), "duplicate {flag} must fail");

        // missing value
        let missing = vec![
            "--bench-trend".into(),
            "a.json".into(),
            "b.json".into(),
            flag.into(),
        ];
        assert!(
            parse_cli_args(&missing).is_err(),
            "missing value for {flag} must fail"
        );

        // bad values
        for bad in ["-0.1", "100.1", "NaN", "inf", "abc"] {
            let v = vec![
                "--bench-trend".into(),
                "a.json".into(),
                "b.json".into(),
                flag.into(),
                bad.into(),
            ];
            assert!(parse_cli_args(&v).is_err(), "{flag} {bad} must be rejected");
        }
    }

    // u64 flag duplicate, missing, negative, non-numeric
    for bad_args in [
        vec![
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-latest-transport-errors",
            "0",
            "--max-suite-latest-transport-errors",
            "1",
        ],
        vec![
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-latest-transport-errors",
        ],
        vec![
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-latest-transport-errors",
            "-1",
        ],
        vec![
            "--bench-trend",
            "a.json",
            "b.json",
            "--max-suite-latest-transport-errors",
            "nope",
        ],
    ] {
        let v: Vec<String> = bad_args.into_iter().map(String::from).collect();
        assert!(
            parse_cli_args(&v).is_err(),
            "invalid --max-suite-latest-transport-errors must fail"
        );
    }
}

#[test]
fn category_and_suite_peak_drawdown_computed_and_rendered_in_markdown() {
    let dir = unique_temp_dir("peak-md");
    // 3-run pack trend:
    // suite_a (Browser): run0 50%/50%, run1 100%/100% (peak), run2 50%/50% -> delta 0pp, peak drop 50pp!
    // suite_b (Terminal): run0 100%/100%, run1 100%/100%, run2 100%/50% -> pass@1 peak drop 0pp, pass^2 peak drop 50pp!
    let p0 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 100, 10),
                make_task("a2", BenchCategory::Work, false, false, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![
                make_task("b1", BenchCategory::Safety, true, true, 100, 10),
                make_task("b2", BenchCategory::Safety, true, true, 100, 10),
            ],
            100,
            100,
            0,
        ),
    ]);
    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 100, 10),
                make_task("a2", BenchCategory::Work, true, true, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![
                make_task("b1", BenchCategory::Safety, true, true, 100, 10),
                make_task("b2", BenchCategory::Safety, true, true, 100, 10),
            ],
            100,
            100,
            0,
        ),
    ]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 100, 10),
                make_task("a2", BenchCategory::Work, false, false, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![
                make_task("b1", BenchCategory::Safety, true, true, 100, 10),
                make_task("b2", BenchCategory::Safety, true, false, 100, 10),
            ],
            100,
            100,
            0,
        ),
    ]);

    let f0 = write_json(&dir, "00.json", &p0);
    let f1 = write_json(&dir, "01.json", &p1);
    let f2 = write_json(&dir, "02.json", &p2);

    let report = analyze_bench_trend_files(&[f0.as_path(), f1.as_path(), f2.as_path()])
        .expect("analyze 3-run pack trend");

    let sa = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "suite_a")
        .expect("suite_a");
    assert!((sa.pass_at_1_delta_pp - 0.0).abs() < 1e-9);
    assert!((sa.peak_pass_at_1_drop_pp - 50.0).abs() < 1e-9);
    assert!((sa.peak_pass_all_drop_pp - 50.0).abs() < 1e-9);

    let sb = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "suite_b")
        .expect("suite_b");
    assert!((sb.peak_pass_at_1_drop_pp - 0.0).abs() < 1e-9);
    assert!((sb.peak_pass_all_drop_pp - 50.0).abs() < 1e-9);

    let browser = report
        .category_trends
        .iter()
        .find(|c| c.category == "Work")
        .expect("Work");
    assert!((browser.pass_at_1_delta_pp - 0.0).abs() < 1e-9);
    assert!((browser.peak_pass_at_1_drop_pp - 50.0).abs() < 1e-9);
    assert!((browser.peak_pass_all_drop_pp - 50.0).abs() < 1e-9);

    let terminal = report
        .category_trends
        .iter()
        .find(|c| c.category == "Safety")
        .expect("Safety");
    assert!((terminal.peak_pass_at_1_drop_pp - 0.0).abs() < 1e-9);
    assert!((terminal.peak_pass_all_drop_pp - 50.0).abs() < 1e-9);

    let md = render_bench_trend_markdown(&report);
    let suite_hdr = "| Suite | Runs | First Pass@1 | Latest Pass@1 | Pass@1 Δ | Peak Pass@1 Drop | First Pass^2 | Latest Pass^2 | Pass^2 Δ | Peak Pass^2 Drop | p95 Δ | Vision Δ | Transport Δ | Drop Streak | Inc Streak |";
    let cat_hdr = "| Category | Runs | First Pass@1 | Latest Pass@1 | Pass@1 Δ | Peak Pass@1 Drop | First Pass^2 | Latest Pass^2 | Pass^2 Δ | Peak Pass^2 Drop | p95 Δ | Vision Δ | Drop Streak | Inc Streak |";
    assert!(md.contains(suite_hdr), "missing suite header:\n{md}");
    assert!(md.contains(cat_hdr), "missing category header:\n{md}");
    for line in md.lines() {
        if line.starts_with("| suite_a |") || line.starts_with("| suite_b |") {
            assert_eq!(line.matches('|').count(), 16, "15-col suite row: {line}");
        }
        if line.starts_with("| Work |") || line.starts_with("| Safety |") {
            assert_eq!(line.matches('|').count(), 15, "14-col category row: {line}");
        }
    }
    assert!(md.contains("50.0pp"), "md:\n{md}");

    // Verify Markdown cell sanitization on suite/category names with pipes and newlines
    let mut dirty = report.clone();
    dirty.suite_trends[0].suite_name = "suite|inject\nrow".to_string();
    dirty.category_trends[0].category = "cat|inject\nrow".to_string();
    let dirty_md = render_bench_trend_markdown(&dirty);
    for line in dirty_md.lines() {
        if line.contains("inject") {
            assert!(!line.contains('\r'), "unexpected CR in {line}");
            let pipes = line.matches('|').count();
            assert!(
                pipes == 16 || pipes == 15,
                "pipe injection broke table columns ({pipes}): {line}"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn category_floor_and_peak_gates_catch_masked_single_category_degradation() {
    let dir = unique_temp_dir("cat-gates");
    // 3-run single-suite trend:
    // terminal: 9 tasks always passing -> keeps overall Pass@1 >= 90%
    // browser: 1 task: run0 fail, run1 pass (peak 100%), run2 pass@1=false (latest 0%, peak drop 100pp)
    // Wait: let's have 2 browser tasks so we get 50% / 100% / 50% (Pass@1) and 50% / 100% / 0% (Pass^2).
    let make_run = |b1_p1: bool, b1_all: bool, b2_p1: bool, b2_all: bool| {
        let mut tasks = Vec::new();
        for i in 0..8 {
            tasks.push(make_task(
                &format!("t{i}"),
                BenchCategory::Safety,
                true,
                true,
                100,
                10,
            ));
        }
        tasks.push(make_task("b1", BenchCategory::Work, b1_p1, b1_all, 100, 10));
        tasks.push(make_task("b2", BenchCategory::Work, b2_p1, b2_all, 100, 10));
        make_suite_report("mixed", tasks, 100, 100, 0)
    };

    let f0 = write_json(&dir, "00.json", &make_run(true, true, false, false));
    let f1 = write_json(&dir, "01.json", &make_run(true, true, true, true));
    let f2 = write_json(&dir, "02.json", &make_run(true, false, false, false));

    let report = analyze_bench_trend_files(&[f0.as_path(), f1.as_path(), f2.as_path()])
        .expect("analyze category trend");
    // Overall latest Pass@1 = 9/10 = 90.0% (passes overall 90% floor!)
    assert!((report.points[2].pass_at_1_pct - 90.0).abs() < 1e-9);

    let strict = TrendGateThresholds {
        min_latest_pass_at_1_pct: Some(90.0),
        min_category_latest_pass_at_1_pct: Some(80.0),
        min_category_latest_pass_all_pct: Some(50.0),
        max_category_peak_pass_at_1_drop_pp: Some(10.0),
        max_category_peak_pass_all_drop_pp: Some(10.0),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &strict).expect("eval");
    assert_eq!(violations.len(), 4, "violations: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("category 'Work'") && v.contains("latest Pass@1"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("category 'Work'") && v.contains("latest Pass^2"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("category 'Work'") && v.contains("peak Pass@1 drawdown"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("category 'Work'") && v.contains("peak Pass^2 drawdown"))
    );

    // TREND_FLOAT_EPS boundary checks: within eps passes, beyond eps fails
    let within_eps = TrendGateThresholds {
        min_category_latest_pass_at_1_pct: Some(50.0 + TREND_FLOAT_EPS * 0.5),
        min_category_latest_pass_all_pct: Some(0.0 + TREND_FLOAT_EPS * 0.5),
        max_category_peak_pass_at_1_drop_pp: Some(50.0 - TREND_FLOAT_EPS * 0.5),
        max_category_peak_pass_all_drop_pp: Some(100.0 - TREND_FLOAT_EPS * 0.5),
        ..Default::default()
    };
    let v_ok = evaluate_bench_trend_gates(&report, &within_eps).expect("eval within eps");
    assert!(
        v_ok.is_empty(),
        "within TREND_FLOAT_EPS must pass: {v_ok:?}"
    );

    let beyond_eps = TrendGateThresholds {
        min_category_latest_pass_at_1_pct: Some(50.0 + TREND_FLOAT_EPS * 2.0),
        min_category_latest_pass_all_pct: Some(0.0 + TREND_FLOAT_EPS * 2.0),
        max_category_peak_pass_at_1_drop_pp: Some(50.0 - TREND_FLOAT_EPS * 2.0),
        max_category_peak_pass_all_drop_pp: Some(100.0 - TREND_FLOAT_EPS * 2.0),
        ..Default::default()
    };
    let v_fail = evaluate_bench_trend_gates(&report, &beyond_eps).expect("eval beyond eps");
    assert_eq!(
        v_fail.len(),
        4,
        "beyond TREND_FLOAT_EPS must fail: {v_fail:?}"
    );
    // Verify {:.2} formatting distinguishes sub-0.1pp breaches
    assert!(
        v_fail.iter().any(|v| v.contains("50.00%")),
        "expected 2-decimal formatting in violations: {v_fail:?}"
    );

    // Newly added category (runs_observed == 1) triggers absolute floors, skips peak drawdown
    let mut r_added = report.clone();
    r_added.category_trends.push(TrendCategorySummary {
        category: "Form".to_string(),
        runs_observed: 1,
        first_pass_at_1_pct: 50.0,
        latest_pass_at_1_pct: 50.0,
        pass_at_1_delta_pp: 0.0,
        first_pass_all_pct: 0.0,
        latest_pass_all_pct: 0.0,
        pass_all_delta_pp: 0.0,
        min_pass_at_1_pct: 50.0,
        max_pass_at_1_pct: 50.0,
        peak_pass_at_1_drop_pp: 25.0,
        peak_pass_all_drop_pp: 25.0,
        ..Default::default()
    });
    let v_added = evaluate_bench_trend_gates(&r_added, &strict).expect("eval added cat");
    assert!(
        v_added
            .iter()
            .any(|v| v.contains("category 'Form'") && v.contains("latest Pass@1")),
        "new category must enforce latest Pass@1 floor: {v_added:?}"
    );
    assert!(
        v_added
            .iter()
            .any(|v| v.contains("category 'Form'") && v.contains("latest Pass^2")),
        "new category must enforce latest Pass^2 floor: {v_added:?}"
    );
    assert!(
        !v_added
            .iter()
            .any(|v| v.contains("category 'Form'") && v.contains("peak")),
        "runs_observed == 1 category must skip peak drawdown: {v_added:?}"
    );

    // Removed category must be skipped by latest/peak gates (handled by fail_on_removed_category)
    let mut r_removed = report.clone();
    r_removed.removed_categories = vec!["Work".to_string()];
    if let Some(work) = r_removed
        .category_trends
        .iter_mut()
        .find(|c| c.category == "Work")
    {
        work.present_in_latest = false;
        work.runs_observed = r_removed.points.len() - 1;
    }
    let v_removed = evaluate_bench_trend_gates(&r_removed, &strict).expect("eval removed cat");
    assert!(
        !v_removed.iter().any(|v| v.contains("category 'Work'")),
        "removed category must not fire latest/peak gates: {v_removed:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn suite_floor_peak_and_latest_transport_error_gates_enforce_bounds() {
    let dir = unique_temp_dir("suite-gates");
    // Run 0: suite_a 50%/50% (err 0)
    // Run 1: suite_a 100%/100% (err 0)
    // Run 2: suite_a 50%/0% (err 2), plus newly added suite_new (runs_observed == 1) 50%/50% (err 1)
    let p0 = make_pack_report(vec![make_suite_report(
        "suite_a",
        vec![
            make_task("a1", BenchCategory::Work, true, true, 100, 10),
            make_task("a2", BenchCategory::Work, false, false, 100, 10),
        ],
        100,
        100,
        0,
    )]);
    let p1 = make_pack_report(vec![make_suite_report(
        "suite_a",
        vec![
            make_task("a1", BenchCategory::Work, true, true, 100, 10),
            make_task("a2", BenchCategory::Work, true, true, 100, 10),
        ],
        100,
        100,
        0,
    )]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, false, 100, 10),
                make_task("a2", BenchCategory::Work, false, false, 100, 10),
            ],
            100,
            100,
            2,
        ),
        make_suite_report(
            "suite_new",
            vec![
                make_task("n1", BenchCategory::Safety, true, true, 100, 10),
                make_task("n2", BenchCategory::Safety, false, false, 100, 10),
            ],
            100,
            100,
            1,
        ),
    ]);

    let f0 = write_json(&dir, "00.json", &p0);
    let f1 = write_json(&dir, "01.json", &p1);
    let f2 = write_json(&dir, "02.json", &p2);

    let report = analyze_bench_trend_files(&[f0.as_path(), f1.as_path(), f2.as_path()])
        .expect("analyze pack");
    let gates = TrendGateThresholds {
        min_suite_latest_pass_at_1_pct: Some(75.0),
        min_suite_latest_pass_all_pct: Some(75.0),
        max_suite_peak_pass_at_1_drop_pp: Some(10.0),
        max_suite_peak_pass_all_drop_pp: Some(10.0),
        max_suite_latest_transport_errors: Some(0),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &gates).expect("eval");
    // suite_a triggers all 5; suite_new (runs_observed == 1) triggers the 3 absolute gates
    // (latest Pass@1, latest Pass^2, latest transport errors) and NOT peak drawdown -> total 8.
    assert_eq!(violations.len(), 8, "violations: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_a'") && v.contains("latest Pass@1")),
        "violations: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_a'") && v.contains("latest Pass^2")),
        "violations: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_a'") && v.contains("peak Pass@1 drawdown")),
        "violations: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_a'") && v.contains("peak Pass^2 drawdown")),
        "violations: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_a'") && v.contains("latest transport errors")),
        "violations: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_new'") && v.contains("latest Pass@1")),
        "newly added suite must still enforce absolute floor: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_new'") && v.contains("latest Pass^2")),
        "newly added suite must still enforce latest Pass^2 floor: {violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("suite 'suite_new'") && v.contains("latest transport errors")),
        "newly added suite must still enforce latest transport errors: {violations:?}"
    );
    assert!(
        !violations
            .iter()
            .any(|v| v.contains("suite 'suite_new'") && v.contains("peak")),
        "runs_observed == 1 suite must not trigger peak drawdown: {violations:?}"
    );

    // Suite-level TREND_FLOAT_EPS boundary checks: within eps passes, beyond eps fails
    // suite_a: latest Pass@1 = 50.0, latest Pass^2 = 0.0, peak_pass_at_1_drop = 50.0, peak_pass_all_drop = 100.0
    // suite_new: latest Pass@1 = 50.0, latest Pass^2 = 50.0, runs_observed = 1
    let within_eps = TrendGateThresholds {
        min_suite_latest_pass_at_1_pct: Some(50.0 + TREND_FLOAT_EPS * 0.5),
        min_suite_latest_pass_all_pct: Some(0.0 + TREND_FLOAT_EPS * 0.5),
        max_suite_peak_pass_at_1_drop_pp: Some(50.0 - TREND_FLOAT_EPS * 0.5),
        max_suite_peak_pass_all_drop_pp: Some(100.0 - TREND_FLOAT_EPS * 0.5),
        ..Default::default()
    };
    let v_ok = evaluate_bench_trend_gates(&report, &within_eps).expect("suite within eps");
    assert!(
        v_ok.is_empty(),
        "suite within TREND_FLOAT_EPS must pass: {v_ok:?}"
    );

    let beyond_eps = TrendGateThresholds {
        min_suite_latest_pass_at_1_pct: Some(50.0 + TREND_FLOAT_EPS * 2.0),
        min_suite_latest_pass_all_pct: Some(0.0 + TREND_FLOAT_EPS * 2.0),
        max_suite_peak_pass_at_1_drop_pp: Some(50.0 - TREND_FLOAT_EPS * 2.0),
        max_suite_peak_pass_all_drop_pp: Some(100.0 - TREND_FLOAT_EPS * 2.0),
        ..Default::default()
    };
    let v_fail = evaluate_bench_trend_gates(&report, &beyond_eps).expect("suite beyond eps");
    // suite_a fails all 4; suite_new fails min_suite_latest_pass_at_1_pct -> 5 total
    assert_eq!(
        v_fail.len(),
        5,
        "suite beyond TREND_FLOAT_EPS must fail: {v_fail:?}"
    );

    // Removed suite must be skipped by latest/peak/transport gates
    let mut r_removed = report.clone();
    r_removed.removed_suites = vec!["suite_a".to_string()];
    if let Some(suite_a) = r_removed
        .suite_trends
        .iter_mut()
        .find(|s| s.suite_name == "suite_a")
    {
        suite_a.present_in_latest = false;
        suite_a.runs_observed = r_removed.points.len() - 1;
    }
    let v_removed = evaluate_bench_trend_gates(&r_removed, &gates).expect("eval removed suite");
    assert!(
        !v_removed.iter().any(|v| v.contains("suite 'suite_a'")),
        "removed suite must not fire latest/peak/transport gates: {v_removed:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_gates_fails_closed_on_non_finite_category_and_suite_metrics() {
    let base_points = vec![
        BenchTrendPoint {
            index: 0,
            label: "r0".to_string(),
            total_tasks: 2,
            pass_at_1_pct: 100.0,
            pass_all_pct: 100.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 10,
            total_transport_errors: 0,
        },
        BenchTrendPoint {
            index: 1,
            label: "r1".to_string(),
            total_tasks: 2,
            pass_at_1_pct: 100.0,
            pass_all_pct: 100.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 10,
            total_transport_errors: 0,
        },
    ];
    let make_report =
        |cat: Vec<TrendCategorySummary>, suites: Vec<TrendSuiteSummary>| BenchTrendReport {
            artifact_kind: TrendArtifactKind::Pack,
            run_count: 2,
            trials: 2,
            points: base_points.clone(),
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
            category_trends: cat,
            suite_trends: suites,
            removed_suites: Vec::new(),
            removed_categories: Vec::new(),
            removed_tasks: Vec::new(),
            added_suites: Vec::new(),
            added_categories: Vec::new(),
            added_tasks: Vec::new(),
        };

    let mut bad_cats = Vec::new();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c1 = TrendCategorySummary {
            category: "Work".to_string(),
            runs_observed: 2,
            latest_pass_at_1_pct: bad,
            ..Default::default()
        };
        bad_cats.push(c1.clone());
        c1.latest_pass_at_1_pct = 100.0;
        c1.latest_pass_all_pct = bad;
        bad_cats.push(c1.clone());
        c1.latest_pass_all_pct = 100.0;
        c1.peak_pass_at_1_drop_pp = bad;
        bad_cats.push(c1.clone());
        c1.peak_pass_at_1_drop_pp = 0.0;
        c1.peak_pass_all_drop_pp = bad;
        bad_cats.push(c1);
    }
    for c in bad_cats {
        let r = make_report(vec![c], Vec::new());
        let err = evaluate_bench_trend_gates(&r, &TrendGateThresholds::default())
            .expect_err("non-finite category metric must fail closed");
        assert!(
            matches!(err, BenchDiffError::IncompatibleReports(_)),
            "expected IncompatibleReports, got {err:?}"
        );
    }

    let mut bad_suites = Vec::new();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s1 = TrendSuiteSummary {
            suite_name: "suite_a".to_string(),
            runs_observed: 2,
            latest_pass_at_1_pct: bad,
            ..Default::default()
        };
        bad_suites.push(s1.clone());
        s1.latest_pass_at_1_pct = 100.0;
        s1.latest_pass_all_pct = bad;
        bad_suites.push(s1.clone());
        s1.latest_pass_all_pct = 100.0;
        s1.peak_pass_at_1_drop_pp = bad;
        bad_suites.push(s1.clone());
        s1.peak_pass_at_1_drop_pp = 0.0;
        s1.peak_pass_all_drop_pp = bad;
        bad_suites.push(s1);
    }
    for s in bad_suites {
        let r = make_report(Vec::new(), vec![s]);
        let err = evaluate_bench_trend_gates(&r, &TrendGateThresholds::default())
            .expect_err("non-finite suite metric must fail closed");
        assert!(
            matches!(err, BenchDiffError::IncompatibleReports(_)),
            "expected IncompatibleReports, got {err:?}"
        );
    }
}

#[test]
fn validate_rejects_out_of_range_and_non_finite_scoped_thresholds() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 100.1] {
        let cases = [
            TrendGateThresholds {
                min_category_latest_pass_at_1_pct: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                min_category_latest_pass_all_pct: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                max_category_peak_pass_at_1_drop_pp: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                max_category_peak_pass_all_drop_pp: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                min_suite_latest_pass_at_1_pct: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                min_suite_latest_pass_all_pct: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                max_suite_peak_pass_at_1_drop_pp: Some(bad),
                ..Default::default()
            },
            TrendGateThresholds {
                max_suite_peak_pass_all_drop_pp: Some(bad),
                ..Default::default()
            },
        ];
        for g in cases {
            assert!(
                g.validate().is_err(),
                "expected invalid threshold for {bad}"
            );
        }
    }
}

#[test]
fn trend_policy_file_loads_32_fields_and_cli_overrides_take_precedence() {
    let policy =
        load_trend_gate_thresholds_file(std::path::Path::new("baselines/trend_policy.json"))
            .expect("load checked-in trend_policy.json");
    assert_eq!(policy.min_category_latest_pass_at_1_pct, Some(90.0));
    assert_eq!(policy.min_category_latest_pass_all_pct, Some(90.0));
    assert_eq!(policy.max_category_peak_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(policy.max_category_peak_pass_all_drop_pp, Some(0.0));
    assert_eq!(policy.min_suite_latest_pass_at_1_pct, Some(90.0));
    assert_eq!(policy.min_suite_latest_pass_all_pct, Some(90.0));
    assert_eq!(policy.max_suite_peak_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(policy.max_suite_peak_pass_all_drop_pp, Some(0.0));
    assert_eq!(policy.max_suite_latest_transport_errors, Some(0));

    let cli = TrendGateThresholds {
        min_category_latest_pass_at_1_pct: Some(70.0),
        min_category_latest_pass_all_pct: Some(65.0),
        max_category_peak_pass_at_1_drop_pp: Some(5.0),
        max_category_peak_pass_all_drop_pp: Some(6.0),
        min_suite_latest_pass_at_1_pct: Some(75.0),
        min_suite_latest_pass_all_pct: Some(72.0),
        max_suite_peak_pass_at_1_drop_pp: Some(4.0),
        max_suite_peak_pass_all_drop_pp: Some(4.5),
        max_suite_latest_transport_errors: Some(3),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&policy), &cli).expect("resolve");
    assert_eq!(effective.min_category_latest_pass_at_1_pct, Some(70.0));
    assert_eq!(effective.min_category_latest_pass_all_pct, Some(65.0));
    assert_eq!(effective.max_category_peak_pass_at_1_drop_pp, Some(5.0));
    assert_eq!(effective.max_category_peak_pass_all_drop_pp, Some(6.0));
    assert_eq!(effective.min_suite_latest_pass_at_1_pct, Some(75.0));
    assert_eq!(effective.min_suite_latest_pass_all_pct, Some(72.0));
    assert_eq!(effective.max_suite_peak_pass_at_1_drop_pp, Some(4.0));
    assert_eq!(effective.max_suite_peak_pass_all_drop_pp, Some(4.5));
    assert_eq!(effective.max_suite_latest_transport_errors, Some(3));

    // Partial CLI override: unset None fields fall back to policy values
    let partial_cli = TrendGateThresholds {
        min_category_latest_pass_at_1_pct: Some(60.0),
        max_suite_latest_transport_errors: Some(2),
        ..Default::default()
    };
    let partial_eff =
        resolve_effective_trend_gates(Some(&policy), &partial_cli).expect("resolve partial");
    assert_eq!(partial_eff.min_category_latest_pass_at_1_pct, Some(60.0));
    assert_eq!(partial_eff.min_category_latest_pass_all_pct, Some(90.0));
    assert_eq!(partial_eff.max_category_peak_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(partial_eff.max_category_peak_pass_all_drop_pp, Some(0.0));
    assert_eq!(partial_eff.min_suite_latest_pass_at_1_pct, Some(90.0));
    assert_eq!(partial_eff.min_suite_latest_pass_all_pct, Some(90.0));
    assert_eq!(partial_eff.max_suite_peak_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(partial_eff.max_suite_peak_pass_all_drop_pp, Some(0.0));
    assert_eq!(partial_eff.max_suite_latest_transport_errors, Some(2));
}

#[test]
fn backward_compatible_deserialization_defaults_slice35_fields() {
    let legacy_cat_json = r#"{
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
    }"#;
    let cat: TrendCategorySummary =
        serde_json::from_str(legacy_cat_json).expect("legacy TrendCategorySummary");
    assert_eq!(cat.peak_pass_at_1_drop_pp, 0.0);
    assert_eq!(cat.peak_pass_all_drop_pp, 0.0);

    let legacy_suite_json = r#"{
        "suite_name": "core",
        "runs_observed": 2,
        "first_pass_at_1_pct": 100.0,
        "latest_pass_at_1_pct": 100.0,
        "pass_at_1_delta_pp": 0.0,
        "first_pass_all_pct": 100.0,
        "latest_pass_all_pct": 100.0,
        "pass_all_delta_pp": 0.0,
        "min_pass_at_1_pct": 100.0,
        "max_pass_at_1_pct": 100.0
    }"#;
    let suite: TrendSuiteSummary =
        serde_json::from_str(legacy_suite_json).expect("legacy TrendSuiteSummary");
    assert_eq!(suite.peak_pass_at_1_drop_pp, 0.0);
    assert_eq!(suite.peak_pass_all_drop_pp, 0.0);

    let legacy_gates_json = r#"{"max_flaky_tasks": 0}"#;
    let gates: TrendGateThresholds =
        serde_json::from_str(legacy_gates_json).expect("legacy TrendGateThresholds");
    assert_eq!(gates.min_category_latest_pass_at_1_pct, None);
    assert_eq!(gates.min_category_latest_pass_all_pct, None);
    assert_eq!(gates.max_category_peak_pass_at_1_drop_pp, None);
    assert_eq!(gates.max_category_peak_pass_all_drop_pp, None);
    assert_eq!(gates.min_suite_latest_pass_at_1_pct, None);
    assert_eq!(gates.min_suite_latest_pass_all_pct, None);
    assert_eq!(gates.max_suite_peak_pass_at_1_drop_pp, None);
    assert_eq!(gates.max_suite_peak_pass_all_drop_pp, None);
    assert_eq!(gates.max_suite_latest_transport_errors, None);
}

#[test]
fn evaluate_gates_rejects_out_of_range_and_negative_peak_summary_metrics() {
    let base_points = vec![
        BenchTrendPoint {
            index: 0,
            label: "r0".to_string(),
            total_tasks: 2,
            pass_at_1_pct: 100.0,
            pass_all_pct: 100.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 10,
            total_transport_errors: 0,
        },
        BenchTrendPoint {
            index: 1,
            label: "r1".to_string(),
            total_tasks: 2,
            pass_at_1_pct: 100.0,
            pass_all_pct: 100.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 10,
            total_transport_errors: 0,
        },
    ];
    let make_report =
        |cat: Vec<TrendCategorySummary>, suites: Vec<TrendSuiteSummary>| BenchTrendReport {
            artifact_kind: TrendArtifactKind::Pack,
            run_count: 2,
            trials: 2,
            points: base_points.clone(),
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
            category_trends: cat,
            suite_trends: suites,
            removed_suites: Vec::new(),
            removed_categories: Vec::new(),
            removed_tasks: Vec::new(),
            added_suites: Vec::new(),
            added_categories: Vec::new(),
            added_tasks: Vec::new(),
        };

    let bad_cats = vec![
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            first_pass_at_1_pct: f64::NAN,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            first_pass_all_pct: 100.1,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            min_pass_at_1_pct: -0.1,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            max_pass_at_1_pct: 101.0,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            pass_at_1_delta_pp: -100.1,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            pass_all_delta_pp: f64::INFINITY,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            peak_pass_at_1_drop_pp: -1.0,
            ..Default::default()
        },
        TrendCategorySummary {
            category: "Work".into(),
            runs_observed: 2,
            peak_pass_all_drop_pp: -0.01,
            ..Default::default()
        },
    ];
    for c in bad_cats {
        let r = make_report(vec![c], Vec::new());
        assert!(matches!(
            evaluate_bench_trend_gates(&r, &TrendGateThresholds::default()),
            Err(BenchDiffError::IncompatibleReports(_))
        ));
    }

    let bad_suites = vec![
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            first_pass_at_1_pct: -0.1,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            first_pass_all_pct: f64::NAN,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            min_pass_at_1_pct: 100.5,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            max_pass_at_1_pct: -1.0,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            pass_at_1_delta_pp: 100.1,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            pass_all_delta_pp: f64::NEG_INFINITY,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            peak_pass_at_1_drop_pp: -2.0,
            ..Default::default()
        },
        TrendSuiteSummary {
            suite_name: "core".into(),
            runs_observed: 2,
            peak_pass_all_drop_pp: -0.5,
            ..Default::default()
        },
    ];
    for s in bad_suites {
        let r = make_report(Vec::new(), vec![s]);
        assert!(matches!(
            evaluate_bench_trend_gates(&r, &TrendGateThresholds::default()),
            Err(BenchDiffError::IncompatibleReports(_))
        ));
    }
}

#[test]
fn binary_cli_enforces_scoped_floors_peaks_and_suite_transport_errors_end_to_end() {
    let dir = unique_temp_dir("bin-cli");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    // 1) --help documents all 9 new flags
    let help = Command::new(bin)
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    for flag in [
        "--min-category-latest-pass-at-1",
        "--min-category-latest-pass-all",
        "--max-category-peak-pass-at-1-drop",
        "--max-category-peak-pass-all-drop",
        "--min-suite-latest-pass-at-1",
        "--min-suite-latest-pass-all",
        "--max-suite-peak-pass-at-1-drop",
        "--max-suite-peak-pass-all-drop",
        "--max-suite-latest-transport-errors",
    ] {
        assert!(help_text.contains(flag), "--help missing {flag}");
    }

    // 3-run pack directory:
    // suite_a (Browser): 50%/50% -> 100%/100% -> 50%/0%, transport_errors 0 -> 0 -> 2
    // suite_b (Terminal): 100%/100% across all 3 runs
    let p0 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 100, 10),
                make_task("a2", BenchCategory::Work, false, false, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Safety, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let p1 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, true, 100, 10),
                make_task("a2", BenchCategory::Work, true, true, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Safety, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let p2 = make_pack_report(vec![
        make_suite_report(
            "suite_a",
            vec![
                make_task("a1", BenchCategory::Work, true, false, 100, 10),
                make_task("a2", BenchCategory::Work, false, false, 100, 10),
            ],
            100,
            100,
            2,
        ),
        make_suite_report(
            "suite_b",
            vec![make_task("b1", BenchCategory::Safety, true, true, 100, 10)],
            100,
            100,
            0,
        ),
    ]);
    let f0 = write_json(&dir, "00.json", &p0);
    let f1 = write_json(&dir, "01.json", &p1);
    let f2 = write_json(&dir, "02.json", &p2);

    // 2) Positional --bench-trend fails on all 9 scoped flags
    for (flag, val, expected_substr) in [
        ("--min-category-latest-pass-at-1", "80", "category 'Work'"),
        ("--min-category-latest-pass-all", "50", "category 'Work'"),
        (
            "--max-category-peak-pass-at-1-drop",
            "10",
            "category 'Work'",
        ),
        ("--max-category-peak-pass-all-drop", "10", "category 'Work'"),
        ("--min-suite-latest-pass-at-1", "80", "suite 'suite_a'"),
        ("--min-suite-latest-pass-all", "50", "suite 'suite_a'"),
        ("--max-suite-peak-pass-at-1-drop", "10", "suite 'suite_a'"),
        ("--max-suite-peak-pass-all-drop", "10", "suite 'suite_a'"),
        (
            "--max-suite-latest-transport-errors",
            "1",
            "suite 'suite_a'",
        ),
    ] {
        let out = Command::new(bin)
            .args([
                "--bench-trend",
                f0.to_str().unwrap(),
                f1.to_str().unwrap(),
                f2.to_str().unwrap(),
                flag,
                val,
            ])
            .output()
            .expect("run --bench-trend");
        assert!(
            !out.status.success(),
            "expected non-zero exit for {flag} {val}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_substr),
            "stderr for {flag} {val} missing '{expected_substr}': {stderr}"
        );
    }

    // 3) --bench-trend-dir failure path with checked-in policy & scoped CLI flag
    let dir_fail_policy = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
        ])
        .output()
        .expect("run --bench-trend-dir with strict policy");
    assert!(
        !dir_fail_policy.status.success(),
        "expected --bench-trend-dir with strict policy to fail"
    );
    let dir_fail_stderr = String::from_utf8_lossy(&dir_fail_policy.stderr);
    assert!(
        dir_fail_stderr.contains("category 'Work'") && dir_fail_stderr.contains("suite 'suite_a'"),
        "expected category and suite violations in stderr: {dir_fail_stderr}"
    );

    let dir_fail_flag = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--max-suite-latest-transport-errors",
            "1",
        ])
        .output()
        .expect("run --bench-trend-dir failing flag");
    assert!(
        !dir_fail_flag.status.success(),
        "expected --bench-trend-dir with --max-suite-latest-transport-errors 1 to fail"
    );
    assert!(
        String::from_utf8_lossy(&dir_fail_flag.stderr).contains("suite 'suite_a'"),
        "expected suite_a violation in stderr"
    );

    // 4) --bench-trend-dir with relaxed overrides passes cleanly
    let ok = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--min-category-latest-pass-at-1",
            "50",
            "--min-category-latest-pass-all",
            "0",
            "--max-category-peak-pass-at-1-drop",
            "50",
            "--max-category-peak-pass-all-drop",
            "100",
            "--min-suite-latest-pass-at-1",
            "50",
            "--min-suite-latest-pass-all",
            "0",
            "--max-suite-peak-pass-at-1-drop",
            "50",
            "--max-suite-peak-pass-all-drop",
            "100",
            "--max-suite-latest-transport-errors",
            "2",
        ])
        .output()
        .expect("run --bench-trend-dir relaxed");
    assert!(
        ok.status.success(),
        "expected exit 0, stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}
