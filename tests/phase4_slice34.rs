//! Phase 4 Slice 34 integration tests: absolute floor & peak-drawdown trend gates
//! (`--min-latest-pass-at-1`, `--min-latest-pass-all`, `--max-peak-pass-at-1-drop`,
//! `--max-peak-pass-all-drop`, `--max-latest-transport-errors`) and symmetric
//! coverage-addition visibility (`added_suites`, `added_categories`, `added_tasks`,
//! `peak_pass_at_1_drop_pp`, `peak_pass_all_drop_pp`).

use computer_use_jarvis::bench::{BenchCategory, BenchSuite};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport, LiveBenchTaskResult,
    SkydiveBaselineComparison,
};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendPoint, BenchTrendReport, TrendArtifactKind, TrendGateThresholds,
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
    let dir = std::env::temp_dir().join(format!("jarvis-p4s34-{tag}-{}-{n}", std::process::id()));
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
fn cli_parses_absolute_floor_and_peak_drawdown_flags_and_rejects_invalid() {
    let cmd = parse_cli_args(&[
        "--bench-trend".to_string(),
        "r1.json".to_string(),
        "r2.json".to_string(),
        "--min-latest-pass-at-1".to_string(),
        "85.5".to_string(),
        "--min-latest-pass-all".to_string(),
        "80.0".to_string(),
        "--max-peak-pass-at-1-drop".to_string(),
        "5.0".to_string(),
        "--max-peak-pass-all-drop".to_string(),
        "7.5".to_string(),
        "--max-latest-transport-errors".to_string(),
        "2".to_string(),
    ])
    .expect("parse --bench-trend floor & peak flags");

    match cmd {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.min_latest_pass_at_1_pct, Some(85.5));
            assert_eq!(opts.gates.min_latest_pass_all_pct, Some(80.0));
            assert_eq!(opts.gates.max_peak_pass_at_1_drop_pp, Some(5.0));
            assert_eq!(opts.gates.max_peak_pass_all_drop_pp, Some(7.5));
            assert_eq!(opts.gates.max_latest_transport_errors, Some(2));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let dir_cmd = parse_cli_args(&[
        "--bench-trend-dir".to_string(),
        "runs".to_string(),
        "--min-latest-pass-at-1".to_string(),
        "90".to_string(),
        "--min-latest-pass-all".to_string(),
        "88".to_string(),
        "--max-peak-pass-at-1-drop".to_string(),
        "0".to_string(),
        "--max-peak-pass-all-drop".to_string(),
        "1".to_string(),
        "--max-latest-transport-errors".to_string(),
        "0".to_string(),
    ])
    .expect("parse --bench-trend-dir floor & peak flags");

    match dir_cmd {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.min_latest_pass_at_1_pct, Some(90.0));
            assert_eq!(opts.gates.min_latest_pass_all_pct, Some(88.0));
            assert_eq!(opts.gates.max_peak_pass_at_1_drop_pp, Some(0.0));
            assert_eq!(opts.gates.max_peak_pass_all_drop_pp, Some(1.0));
            assert_eq!(opts.gates.max_latest_transport_errors, Some(0));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // Duplicate & out-of-range rejections
    for bad in [
        vec!["--min-latest-pass-at-1", "-0.1"],
        vec!["--min-latest-pass-at-1", "100.1"],
        vec!["--min-latest-pass-at-1", "NaN"],
        vec![
            "--min-latest-pass-at-1",
            "90",
            "--min-latest-pass-at-1",
            "95",
        ],
        vec!["--min-latest-pass-all", "101"],
        vec!["--min-latest-pass-all", "80", "--min-latest-pass-all", "85"],
        vec!["--max-peak-pass-at-1-drop", "-1"],
        vec!["--max-peak-pass-at-1-drop", "inf"],
        vec![
            "--max-peak-pass-at-1-drop",
            "5",
            "--max-peak-pass-at-1-drop",
            "6",
        ],
        vec!["--max-peak-pass-all-drop", "105"],
        vec![
            "--max-peak-pass-all-drop",
            "5",
            "--max-peak-pass-all-drop",
            "6",
        ],
        vec!["--max-latest-transport-errors", "-1"],
        vec![
            "--max-latest-transport-errors",
            "0",
            "--max-latest-transport-errors",
            "1",
        ],
    ] {
        let mut argv = vec![
            "--bench-trend".to_string(),
            "r1.json".to_string(),
            "r2.json".to_string(),
        ];
        argv.extend(bad.iter().map(|s| (*s).to_string()));
        assert!(
            parse_cli_args(&argv).is_err(),
            "expected error for args {bad:?}"
        );
    }
}

#[test]
fn trend_tracks_peak_drawdown_and_coverage_additions_with_sanitized_markdown() {
    let dir = unique_temp_dir("peak-and-additions");

    // Run 1: 50% (1/2)
    let p1 = make_pack_report(vec![make_suite_report(
        "suite_a",
        vec![
            make_task("a1", BenchCategory::Work, true, true, 100, 10),
            make_task("a2", BenchCategory::Work, false, false, 100, 10),
        ],
        100,
        100,
        0,
    )]);
    // Run 2: 100% (2/2) -> peak!
    let p2 = make_pack_report(vec![make_suite_report(
        "suite_a",
        vec![
            make_task("a1", BenchCategory::Work, true, true, 100, 10),
            make_task("a2", BenchCategory::Work, true, true, 100, 10),
        ],
        100,
        100,
        0,
    )]);
    // Run 3: 75% (3/4) with added suite (containing pipe, backtick, ANSI), added category,
    // added task, and a zero-task suite that must be excluded from added_suites.
    let dirty_suite = "suite_new|add`1\x1b[31m";
    let p3 = make_pack_report(vec![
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
            dirty_suite,
            vec![
                make_task("n1", BenchCategory::Safety, true, true, 100, 10),
                make_task("n2", BenchCategory::Safety, true, true, 100, 10),
            ],
            100,
            100,
            0,
        ),
        make_suite_report("empty_added", vec![], 0, 0, 0),
    ]);

    let f1 = dir.join("r1.json");
    let f2 = dir.join("r2.json");
    let f3 = dir.join("r3.json");
    fs::write(&f1, serde_json::to_string_pretty(&p1).unwrap()).unwrap();
    fs::write(&f2, serde_json::to_string_pretty(&p2).unwrap()).unwrap();
    fs::write(&f3, serde_json::to_string_pretty(&p3).unwrap()).unwrap();

    let report =
        analyze_bench_trend_files(&[f1.as_path(), f2.as_path(), f3.as_path()]).expect("trend");
    assert!((report.pass_at_1_delta_pp - 25.0).abs() < 1e-6);
    assert!((report.peak_pass_at_1_drop_pp - 25.0).abs() < 1e-6);
    assert!((report.peak_pass_all_drop_pp - 25.0).abs() < 1e-6);
    assert_eq!(report.added_suites, vec![dirty_suite]);
    assert_eq!(report.added_categories, vec!["Safety"]);
    assert_eq!(
        report.added_tasks,
        vec![format!("{dirty_suite}::n1"), format!("{dirty_suite}::n2")]
    );

    let md = render_bench_trend_markdown(&report);
    assert!(md.contains("Peak Pass@1 Drawdown"), "md: {md}");
    assert!(md.contains("Peak Pass^2 Drawdown"), "md: {md}");
    assert!(md.contains("### Coverage Additions"), "md: {md}");
    assert!(!md.contains('\x1b'), "escape leaked in md: {md:?}");
    assert!(
        md.contains("suite_new/add'1"),
        "expected sanitized suite in md: {md}"
    );
    assert!(md.contains("Safety"), "expected added category in md: {md}");

    // Tuple separator collision check on added_tasks: (Some("a"), "b::c") vs (Some("a::b"), "c")
    let c1 = make_pack_report(vec![make_suite_report(
        "a",
        vec![make_task("b::c", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    )]);
    let c2 = make_pack_report(vec![make_suite_report(
        "a::b",
        vec![make_task("c", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    )]);
    let cf1 = dir.join("c1.json");
    let cf2 = dir.join("c2.json");
    fs::write(&cf1, serde_json::to_string_pretty(&c1).unwrap()).unwrap();
    fs::write(&cf2, serde_json::to_string_pretty(&c2).unwrap()).unwrap();
    let sep_report = analyze_bench_trend_files(&[cf1.as_path(), cf2.as_path()]).expect("sep");
    assert_eq!(sep_report.added_suites, vec!["a::b"]);
    assert_eq!(sep_report.added_tasks, vec!["a::b::c"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_trend_gates_enforces_absolute_floors_peak_drawdown_and_latest_transport() {
    // Flat-bad series: 40% -> 40%, transport 3 -> 3.
    // All first->latest drift gates pass, but absolute floor & latest transport gates catch it!
    let flat_bad = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 2,
        trials: 2,
        points: vec![
            BenchTrendPoint {
                index: 0,
                label: "r1".to_string(),
                total_tasks: 5,
                pass_at_1_pct: 40.0,
                pass_all_pct: 40.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 3,
            },
            BenchTrendPoint {
                index: 1,
                label: "r2".to_string(),
                total_tasks: 5,
                pass_at_1_pct: 40.0,
                pass_all_pct: 40.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 3,
            },
        ],
        pass_at_1_delta_pp: 0.0,
        pass_all_delta_pp: 0.0,
        p50_latency_delta_us: 0,
        p95_latency_delta_us: 0,
        vision_tokens_delta: 0,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 40.0,
        max_pass_at_1_pct: 40.0,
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
        removed_tasks: Vec::new(),
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };

    let floor_gates = TrendGateThresholds {
        max_pass_at_1_drop_pp: Some(0.0),
        max_pass_all_drop_pp: Some(0.0),
        max_transport_errors_increase: Some(0),
        min_latest_pass_at_1_pct: Some(50.0),
        min_latest_pass_all_pct: Some(45.0),
        max_latest_transport_errors: Some(2),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&flat_bad, &floor_gates).expect("floor eval");
    assert_eq!(violations.len(), 3, "got {violations:?}");
    assert!(violations.iter().any(|v| v.contains("latest Pass@1")));
    assert!(violations.iter().any(|v| v.contains("latest Pass^2")));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("latest transport errors"))
    );

    // Exact boundary passes
    let boundary = TrendGateThresholds {
        min_latest_pass_at_1_pct: Some(40.0),
        min_latest_pass_all_pct: Some(40.0),
        max_latest_transport_errors: Some(3),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&flat_bad, &boundary)
            .expect("boundary")
            .is_empty()
    );

    // Mid-window peak drawdown: 50% -> 100% -> 75% (first->latest is +25pp, peak drawdown is 25pp)
    let mut peak_drop = flat_bad.clone();
    peak_drop.run_count = 3;
    peak_drop.points = vec![
        BenchTrendPoint {
            index: 0,
            label: "r1".to_string(),
            total_tasks: 4,
            pass_at_1_pct: 50.0,
            pass_all_pct: 50.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 40,
            total_transport_errors: 0,
        },
        BenchTrendPoint {
            index: 1,
            label: "r2".to_string(),
            total_tasks: 4,
            pass_at_1_pct: 100.0,
            pass_all_pct: 100.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 40,
            total_transport_errors: 0,
        },
        BenchTrendPoint {
            index: 2,
            label: "r3".to_string(),
            total_tasks: 4,
            pass_at_1_pct: 75.0,
            pass_all_pct: 75.0,
            p50_latency_us: 100,
            p95_latency_us: 100,
            total_vision_tokens: 40,
            total_transport_errors: 0,
        },
    ];
    peak_drop.pass_at_1_delta_pp = 25.0;
    peak_drop.pass_all_delta_pp = 25.0;
    peak_drop.min_pass_at_1_pct = 50.0;
    peak_drop.max_pass_at_1_pct = 100.0;
    peak_drop.peak_pass_at_1_drop_pp = 25.0;
    peak_drop.peak_pass_all_drop_pp = 25.0;

    let peak_gates = TrendGateThresholds {
        max_pass_at_1_drop_pp: Some(0.0),
        max_pass_all_drop_pp: Some(0.0),
        max_peak_pass_at_1_drop_pp: Some(10.0),
        max_peak_pass_all_drop_pp: Some(15.0),
        ..Default::default()
    };
    let peak_v = evaluate_bench_trend_gates(&peak_drop, &peak_gates).expect("peak eval");
    assert_eq!(peak_v.len(), 2, "got {peak_v:?}");
    assert!(peak_v.iter().any(|v| v.contains("peak Pass@1 drawdown")));
    assert!(peak_v.iter().any(|v| v.contains("peak Pass^2 drawdown")));

    // Invalid thresholds rejected
    for bad in [
        TrendGateThresholds {
            min_latest_pass_at_1_pct: Some(f64::NAN),
            ..Default::default()
        },
        TrendGateThresholds {
            min_latest_pass_all_pct: Some(100.1),
            ..Default::default()
        },
        TrendGateThresholds {
            max_peak_pass_at_1_drop_pp: Some(-0.5),
            ..Default::default()
        },
        TrendGateThresholds {
            max_peak_pass_all_drop_pp: Some(f64::INFINITY),
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err(), "expected invalid: {bad:?}");
    }
}

#[test]
fn trend_policy_includes_floor_and_peak_gates_with_cli_layering() {
    let policy =
        load_trend_gate_thresholds_file(std::path::Path::new("baselines/trend_policy.json"))
            .expect("load checked-in trend_policy.json");
    assert_eq!(policy.min_latest_pass_at_1_pct, Some(90.0));
    assert_eq!(policy.min_latest_pass_all_pct, Some(90.0));
    assert_eq!(policy.max_peak_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(policy.max_peak_pass_all_drop_pp, Some(0.0));
    assert_eq!(policy.max_latest_transport_errors, Some(0));

    let cli = TrendGateThresholds {
        min_latest_pass_at_1_pct: Some(75.0),
        max_peak_pass_at_1_drop_pp: Some(5.0),
        max_latest_transport_errors: Some(1),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&policy), &cli).expect("layer");
    assert_eq!(effective.min_latest_pass_at_1_pct, Some(75.0));
    assert_eq!(effective.min_latest_pass_all_pct, Some(90.0));
    assert_eq!(effective.max_peak_pass_at_1_drop_pp, Some(5.0));
    assert_eq!(effective.max_peak_pass_all_drop_pp, Some(0.0));
    assert_eq!(effective.max_latest_transport_errors, Some(1));

    // Legacy BenchTrendReport JSON without Slice 34 fields deserializes with defaults
    let legacy_json = r#"{
        "artifact_kind": "pack",
        "run_count": 2,
        "trials": 2,
        "points": [],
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
    }"#;
    let decoded: BenchTrendReport = serde_json::from_str(legacy_json).expect("legacy decode");
    assert_eq!(decoded.peak_pass_at_1_drop_pp, 0.0);
    assert_eq!(decoded.peak_pass_all_drop_pp, 0.0);
    assert!(decoded.added_suites.is_empty());
    assert!(decoded.added_categories.is_empty());
    assert!(decoded.added_tasks.is_empty());
}

#[test]
fn binary_cli_enforces_absolute_floor_peak_drawdown_and_latest_transport_gates() {
    let dir = unique_temp_dir("bin-floors-peak");
    let runs_dir = dir.join("runs");
    fs::create_dir_all(&runs_dir).unwrap();

    // Flat-bad 50% -> 50% with 1 transport error in both runs
    let bad = make_pack_report(vec![make_suite_report(
        "core",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 10),
            make_task("t2", BenchCategory::Work, false, false, 100, 10),
        ],
        100,
        100,
        1,
    )]);
    let r1 = runs_dir.join("01.json");
    let r2 = runs_dir.join("02.json");
    fs::write(&r1, serde_json::to_string_pretty(&bad).unwrap()).unwrap();
    fs::write(&r2, serde_json::to_string_pretty(&bad).unwrap()).unwrap();

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let fail = Command::new(bin)
        .args([
            "--bench-trend-dir",
            runs_dir.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
        ])
        .output()
        .expect("run failing floor policy");
    assert!(!fail.status.success(), "expected failure on flat-bad runs");
    let stderr = String::from_utf8_lossy(&fail.stderr);
    assert!(stderr.contains("latest Pass@1"), "stderr: {stderr}");
    assert!(stderr.contains("latest Pass^2"), "stderr: {stderr}");
    assert!(
        stderr.contains("latest transport errors"),
        "stderr: {stderr}"
    );

    // Relaxing floors & latest transport via CLI passes
    let pass = Command::new(bin)
        .args([
            "--bench-trend-dir",
            runs_dir.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
            "--min-latest-pass-at-1",
            "50",
            "--min-latest-pass-all",
            "50",
            "--max-latest-transport-errors",
            "1",
            "--min-category-latest-pass-at-1",
            "50",
            "--min-category-latest-pass-all",
            "50",
            "--min-suite-latest-pass-at-1",
            "50",
            "--min-suite-latest-pass-all",
            "50",
            "--max-suite-latest-transport-errors",
            "1",
            "--max-latest-vision-tokens",
            "100",
            "--max-category-latest-vision-tokens",
            "100",
            "--max-suite-latest-vision-tokens",
            "100",
        ])
        .output()
        .expect("run relaxed floor policy");
    assert!(
        pass.status.success(),
        "expected pass, stderr: {}",
        String::from_utf8_lossy(&pass.stderr)
    );

    // Mid-window peak drawdown via --bench-trend fails --max-peak-pass-at-1-drop 10
    let p_peak = make_pack_report(vec![make_suite_report(
        "core",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 10),
            make_task("t2", BenchCategory::Work, true, true, 100, 10),
        ],
        100,
        100,
        0,
    )]);
    let p_mid = make_pack_report(vec![make_suite_report(
        "core",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 10),
            make_task("t2", BenchCategory::Work, true, true, 100, 10),
            make_task("t3", BenchCategory::Work, true, true, 100, 10),
            make_task("t4", BenchCategory::Work, false, false, 100, 10),
        ],
        100,
        100,
        0,
    )]);
    let f_peak = dir.join("peak.json");
    let f_mid = dir.join("mid.json");
    fs::write(&f_peak, serde_json::to_string_pretty(&p_peak).unwrap()).unwrap();
    fs::write(&f_mid, serde_json::to_string_pretty(&p_mid).unwrap()).unwrap();

    let peak_fail = Command::new(bin)
        .args([
            "--bench-trend",
            r1.to_str().unwrap(),
            f_peak.to_str().unwrap(),
            f_mid.to_str().unwrap(),
            "--max-peak-pass-at-1-drop",
            "10",
        ])
        .output()
        .expect("run peak drawdown fail");
    assert!(
        !peak_fail.status.success(),
        "expected peak drawdown failure"
    );
    let peak_stderr = String::from_utf8_lossy(&peak_fail.stderr);
    assert!(
        peak_stderr.contains("peak Pass@1 drawdown"),
        "stderr: {peak_stderr}"
    );

    // Binary CLI --max-peak-pass-all-drop fails on 25pp drawdown with limit 10 and passes with limit 25
    let peak_all_fail = Command::new(bin)
        .args([
            "--bench-trend",
            r1.to_str().unwrap(),
            f_peak.to_str().unwrap(),
            f_mid.to_str().unwrap(),
            "--max-peak-pass-all-drop",
            "10",
        ])
        .output()
        .expect("run peak pass-all drawdown fail");
    assert!(
        !peak_all_fail.status.success(),
        "expected peak Pass^2 drawdown failure"
    );
    let peak_all_stderr = String::from_utf8_lossy(&peak_all_fail.stderr);
    assert!(
        peak_all_stderr.contains("peak Pass^2 drawdown"),
        "stderr: {peak_all_stderr}"
    );
    let peak_all_pass = Command::new(bin)
        .args([
            "--bench-trend",
            r1.to_str().unwrap(),
            f_peak.to_str().unwrap(),
            f_mid.to_str().unwrap(),
            "--max-peak-pass-all-drop",
            "25",
        ])
        .output()
        .expect("run peak pass-all drawdown pass");
    assert!(
        peak_all_pass.status.success(),
        "expected peak Pass^2 drawdown pass, stderr: {}",
        String::from_utf8_lossy(&peak_all_pass.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn single_suite_additions_eps_boundaries_and_non_finite_points_fail_closed() {
    let dir = unique_temp_dir("suite-eps-nan");

    // 1. Single-suite LiveBenchReport: added_tasks emits bare task IDs and added_suites is empty
    let s1 = make_suite_report(
        "single",
        vec![make_task("t1", BenchCategory::Work, true, true, 100, 10)],
        100,
        100,
        0,
    );
    let s2 = make_suite_report(
        "single",
        vec![
            make_task("t1", BenchCategory::Work, true, true, 100, 10),
            make_task("t2", BenchCategory::Safety, true, true, 100, 10),
        ],
        100,
        100,
        0,
    );
    let sf1 = dir.join("s1.json");
    let sf2 = dir.join("s2.json");
    fs::write(&sf1, serde_json::to_string_pretty(&s1).unwrap()).unwrap();
    fs::write(&sf2, serde_json::to_string_pretty(&s2).unwrap()).unwrap();
    let suite_report =
        analyze_bench_trend_files(&[sf1.as_path(), sf2.as_path()]).expect("suite trend");
    assert!(suite_report.added_suites.is_empty());
    assert_eq!(suite_report.added_categories, vec!["Safety"]);
    assert_eq!(suite_report.added_tasks, vec!["t2"]);

    // 2. TREND_FLOAT_EPS (1e-6) boundary checks for all 4 floor & peak gates
    let eps_report = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 3,
        trials: 2,
        points: vec![
            BenchTrendPoint {
                index: 0,
                label: "r1".to_string(),
                total_tasks: 4,
                pass_at_1_pct: 50.0,
                pass_all_pct: 50.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 0,
            },
            BenchTrendPoint {
                index: 1,
                label: "r2".to_string(),
                total_tasks: 4,
                pass_at_1_pct: 90.0,
                pass_all_pct: 90.0,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 0,
            },
            BenchTrendPoint {
                index: 2,
                label: "r3".to_string(),
                total_tasks: 4,
                pass_at_1_pct: 80.0 - 5e-7,
                pass_all_pct: 80.0 - 5e-7,
                p50_latency_us: 100,
                p95_latency_us: 100,
                total_vision_tokens: 40,
                total_transport_errors: 0,
            },
        ],
        pass_at_1_delta_pp: 30.0,
        pass_all_delta_pp: 30.0,
        p50_latency_delta_us: 0,
        p95_latency_delta_us: 0,
        vision_tokens_delta: 0,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 50.0,
        max_pass_at_1_pct: 90.0,
        min_p95_latency_us: 100,
        max_p95_latency_us: 100,
        peak_pass_at_1_drop_pp: 10.0 + 5e-7,
        peak_pass_all_drop_pp: 10.0 + 5e-7,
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
        removed_tasks: Vec::new(),
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };
    let eps_gates = TrendGateThresholds {
        min_latest_pass_at_1_pct: Some(80.0),
        min_latest_pass_all_pct: Some(80.0),
        max_peak_pass_at_1_drop_pp: Some(10.0),
        max_peak_pass_all_drop_pp: Some(10.0),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&eps_report, &eps_gates)
            .expect("within eps")
            .is_empty()
    );

    let mut beyond_eps = eps_report.clone();
    beyond_eps.points[2].pass_at_1_pct = 80.0 - 2e-6;
    beyond_eps.points[2].pass_all_pct = 80.0 - 2e-6;
    let beyond_v = evaluate_bench_trend_gates(&beyond_eps, &eps_gates).expect("beyond eps");
    assert_eq!(
        beyond_v.len(),
        4,
        "expected 4 eps breaches, got {beyond_v:?}"
    );

    // 3. Non-finite pass percentages in report.points fail closed with Err
    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_latest = eps_report.clone();
        bad_latest.points[2].pass_at_1_pct = bad_val;
        assert!(
            evaluate_bench_trend_gates(&bad_latest, &eps_gates).is_err(),
            "expected fail-closed Err for latest pass_at_1_pct={bad_val}"
        );

        let mut bad_mid = eps_report.clone();
        bad_mid.points[1].pass_all_pct = bad_val;
        assert!(
            evaluate_bench_trend_gates(&bad_mid, &eps_gates).is_err(),
            "expected fail-closed Err for mid pass_all_pct={bad_val}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
