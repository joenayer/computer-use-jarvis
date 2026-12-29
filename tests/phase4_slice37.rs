use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use computer_use_jarvis::bench::{BenchCategory, BenchSuite};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport, LiveBenchTaskResult,
    SkydiveBaselineComparison,
};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendPoint, BenchTrendReport, TrendArtifactKind, TrendCategorySummary,
    TrendGateThresholds, TrendSuiteSummary, analyze_bench_trend_files, evaluate_bench_trend_gates,
    load_trend_gate_thresholds_file, render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jarvis-p4s37-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_json<T: serde::Serialize>(path: &Path, value: &T) {
    let text = serde_json::to_string_pretty(value).expect("serialize json");
    fs::write(path, text).expect("write json");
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
    let mut lats: Vec<u64> = tasks.iter().map(|t| t.p50_latency_us).collect();
    lats.sort_unstable();
    let p50_latency_us = lats.get(lats.len() / 2).copied().unwrap_or(0);
    let p95_latency_us = tasks.iter().map(|t| t.p95_latency_us).max().unwrap_or(0);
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
fn cli_parses_all_seven_slice37_flags_and_rejects_invalid_on_both_commands() {
    let args: Vec<String> = [
        "--bench-trend",
        "r1.json",
        "r2.json",
        "--max-latest-p50-latency-us",
        "2500000",
        "--max-consecutive-p95-latency-increases",
        "3",
        "--max-consecutive-vision-tokens-increases",
        "0",
        "--max-category-consecutive-pass-at-1-drops",
        "1",
        "--max-category-consecutive-pass-all-drops",
        "2",
        "--max-suite-consecutive-pass-at-1-drops",
        "1",
        "--max-suite-consecutive-pass-all-drops",
        "2",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();

    match parse_cli_args(&args).expect("parse --bench-trend") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_latest_p50_latency_us, Some(2_500_000));
            assert_eq!(opts.gates.max_consecutive_p95_latency_increases, Some(3));
            assert_eq!(opts.gates.max_consecutive_vision_tokens_increases, Some(0));
            assert_eq!(opts.gates.max_category_consecutive_pass_at_1_drops, Some(1));
            assert_eq!(opts.gates.max_category_consecutive_pass_all_drops, Some(2));
            assert_eq!(opts.gates.max_suite_consecutive_pass_at_1_drops, Some(1));
            assert_eq!(opts.gates.max_suite_consecutive_pass_all_drops, Some(2));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    let dir_args: Vec<String> = [
        "--bench-trend-dir",
        "runs",
        "--max-latest-p50-latency-us",
        "500",
        "--max-consecutive-p95-latency-increases",
        "2",
        "--max-consecutive-vision-tokens-increases",
        "1",
        "--max-category-consecutive-pass-at-1-drops",
        "0",
        "--max-category-consecutive-pass-all-drops",
        "0",
        "--max-suite-consecutive-pass-at-1-drops",
        "0",
        "--max-suite-consecutive-pass-all-drops",
        "0",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();

    match parse_cli_args(&dir_args).expect("parse --bench-trend-dir") {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.max_latest_p50_latency_us, Some(500));
            assert_eq!(opts.gates.max_consecutive_p95_latency_increases, Some(2));
            assert_eq!(opts.gates.max_consecutive_vision_tokens_increases, Some(1));
            assert_eq!(opts.gates.max_category_consecutive_pass_at_1_drops, Some(0));
            assert_eq!(opts.gates.max_category_consecutive_pass_all_drops, Some(0));
            assert_eq!(opts.gates.max_suite_consecutive_pass_at_1_drops, Some(0));
            assert_eq!(opts.gates.max_suite_consecutive_pass_all_drops, Some(0));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    for flag in [
        "--max-latest-p50-latency-us",
        "--max-consecutive-p95-latency-increases",
        "--max-consecutive-vision-tokens-increases",
        "--max-category-consecutive-pass-at-1-drops",
        "--max-category-consecutive-pass-all-drops",
        "--max-suite-consecutive-pass-at-1-drops",
        "--max-suite-consecutive-pass-all-drops",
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
        assert!(parse_cli_args(&dup).is_err(), "duplicate {flag}");

        for bad_val in ["-1", "abc", "", "99999999999999999999999999"] {
            let bad = vec![
                "--bench-trend".to_string(),
                "a.json".to_string(),
                "b.json".to_string(),
                flag.to_string(),
                bad_val.to_string(),
            ];
            assert!(parse_cli_args(&bad).is_err(), "invalid {flag}={bad_val:?}");
        }

        let missing = vec![
            "--bench-trend".to_string(),
            "a.json".to_string(),
            "b.json".to_string(),
            flag.to_string(),
        ];
        assert!(parse_cli_args(&missing).is_err(), "missing {flag}");

        let dup_dir = vec![
            "--bench-trend-dir".to_string(),
            "runs".to_string(),
            flag.to_string(),
            "1".to_string(),
            flag.to_string(),
            "2".to_string(),
        ];
        assert!(parse_cli_args(&dup_dir).is_err(), "dir duplicate {flag}");

        for bad_val in ["-1", "abc", "", "99999999999999999999999999"] {
            let bad_dir = vec![
                "--bench-trend-dir".to_string(),
                "runs".to_string(),
                flag.to_string(),
                bad_val.to_string(),
            ];
            assert!(
                parse_cli_args(&bad_dir).is_err(),
                "dir invalid {flag}={bad_val:?}"
            );
        }

        let missing_dir = vec![
            "--bench-trend-dir".to_string(),
            "runs".to_string(),
            flag.to_string(),
        ];
        assert!(parse_cli_args(&missing_dir).is_err(), "dir missing {flag}");
    }
}

#[test]
fn latency_vision_streaks_and_scoped_streaks_computed_and_rendered_in_markdown() {
    let dir = unique_temp_dir("streaks");
    // 4-run pack:
    // - p95 rises 100 -> 150 -> 200 -> 300 => consecutive_p95_latency_increases = 3
    // - vision tokens flat 0 -> 0 -> 2 -> 6 => consecutive_vision_tokens_increases = 2
    // - suite_a (Work): 100% -> 75% -> 50% -> 25% => suite & category Pass@1 & Pass^2 drop streak = 3
    // - suite_b (Navigation): 50% -> 100% -> 100% -> 100% => drop streak = 0 (masks overall streak? overall still drops or stays flat)
    let mk_work = |pass_n: usize, lat: u64, vis: u32| {
        make_suite_report(
            "suite_a",
            (0..4)
                .map(|i| {
                    make_task(
                        &format!("w{i}"),
                        BenchCategory::Work,
                        i < pass_n,
                        i < pass_n,
                        lat,
                        vis,
                    )
                })
                .collect(),
        )
    };
    let mk_nav = |pass_n: usize| {
        make_suite_report(
            "suite_b",
            (0..2)
                .map(|i| {
                    make_task(
                        &format!("n{i}"),
                        BenchCategory::Form,
                        i < pass_n,
                        i < pass_n,
                        50,
                        0,
                    )
                })
                .collect(),
        )
    };

    let files = [
        dir.join("01.json"),
        dir.join("02.json"),
        dir.join("03.json"),
        dir.join("04.json"),
    ];
    write_json(
        &files[0],
        &make_pack_report(vec![mk_work(4, 100, 0), mk_nav(1)]),
    );
    write_json(
        &files[1],
        &make_pack_report(vec![mk_work(3, 150, 0), mk_nav(2)]),
    );
    write_json(
        &files[2],
        &make_pack_report(vec![mk_work(2, 200, 1), mk_nav(2)]),
    );
    write_json(
        &files[3],
        &make_pack_report(vec![mk_work(1, 300, 3), mk_nav(2)]),
    );

    let file_refs: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
    let report = analyze_bench_trend_files(&file_refs).expect("analyze pack trend");
    assert_eq!(report.consecutive_p95_latency_increases, 3);
    assert_eq!(report.consecutive_vision_tokens_increases, 2);

    let work = report
        .category_trends
        .iter()
        .find(|c| c.category == "Work")
        .expect("Work category");
    assert_eq!(work.consecutive_pass_at_1_drops, 3);
    assert_eq!(work.consecutive_pass_all_drops, 3);

    let form = report
        .category_trends
        .iter()
        .find(|c| c.category == "Form")
        .expect("Form category");
    assert_eq!(form.consecutive_pass_at_1_drops, 0);
    assert_eq!(form.consecutive_pass_all_drops, 0);

    let sa = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "suite_a")
        .expect("suite_a");
    assert_eq!(sa.consecutive_pass_at_1_drops, 3);
    assert_eq!(sa.consecutive_pass_all_drops, 3);

    let sb = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "suite_b")
        .expect("suite_b");
    assert_eq!(sb.consecutive_pass_at_1_drops, 0);
    assert_eq!(sb.consecutive_pass_all_drops, 0);

    let md = render_bench_trend_markdown(&report);
    assert!(
        md.contains("Increase Streak:") && md.contains("p95 `3`") && md.contains("Vision `2`"),
        "md: {md}"
    );
    assert!(md.contains("| Drop Streak |"), "md: {md}");
    assert!(md.contains("| 3/3 |"), "md: {md}");

    // Verify exact Markdown table column counts for Suite Trends (14) and Category Trends (13)
    let mut in_suite_table = false;
    let mut in_cat_table = false;
    let mut suite_rows = 0usize;
    let mut cat_rows = 0usize;
    for line in md.lines() {
        if line == "### Suite Trends" {
            in_suite_table = true;
            in_cat_table = false;
            continue;
        }
        if line == "### Category Trends" {
            in_cat_table = true;
            in_suite_table = false;
            continue;
        }
        if line.starts_with("### ") {
            in_suite_table = false;
            in_cat_table = false;
            continue;
        }
        if in_suite_table && line.starts_with('|') {
            let cols = line.matches('|').count() - 1;
            assert_eq!(cols, 15, "Suite Trends column mismatch: {line}");
            suite_rows += 1;
        }
        if in_cat_table && line.starts_with('|') {
            let cols = line.matches('|').count() - 1;
            assert_eq!(cols, 14, "Category Trends column mismatch: {line}");
            cat_rows += 1;
        }
    }
    assert!(
        suite_rows >= 4,
        "expected suite table rows, got {suite_rows}"
    );
    assert!(
        cat_rows >= 4,
        "expected category table rows, got {cat_rows}"
    );

    // Verify Markdown cell sanitization keeps column counts intact on pipe/newline names
    let mut dirty = report.clone();
    dirty.suite_trends[0].suite_name = "suite|inject\nrow".to_string();
    dirty.category_trends[0].category = "cat|inject\nrow".to_string();
    let dirty_md = render_bench_trend_markdown(&dirty);
    for line in dirty_md.lines() {
        if line.contains("inject") {
            let cols = line.matches('|').count() - 1;
            assert!(
                cols == 15 || cols == 14,
                "pipe/newline broke table columns ({cols}): {line}"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn single_suite_gap_and_runs_observed_one_scoped_streaks() {
    let dir = unique_temp_dir("single_suite_gap");

    // 1. Single-suite (non-pack) 3-run trend: Work drops 100% -> 50% -> 0% (streak 2),
    //    p95 increases 100 -> 200 -> 300 (streak 2), vision increases 0 -> 2 -> 6 (streak 2),
    //    and Form has a gap (present in run 0 at 100%, absent in run 1, present in run 2 at 0% => streak 1),
    //    while Safety appears only in run 2 (runs_observed == 1 => streak 0).
    let s0 = dir.join("01_suite.json");
    let s1 = dir.join("02_suite.json");
    let s2 = dir.join("03_suite.json");
    write_json(
        &s0,
        &make_suite_report(
            "single",
            vec![
                make_task("w1", BenchCategory::Work, true, true, 100, 0),
                make_task("w2", BenchCategory::Work, true, true, 100, 0),
                make_task("f1", BenchCategory::Form, true, true, 100, 0),
            ],
        ),
    );
    write_json(
        &s1,
        &make_suite_report(
            "single",
            vec![
                make_task("w1", BenchCategory::Work, true, true, 200, 1),
                make_task("w2", BenchCategory::Work, false, false, 200, 0),
            ],
        ),
    );
    write_json(
        &s2,
        &make_suite_report(
            "single",
            vec![
                make_task("w1", BenchCategory::Work, false, false, 300, 2),
                make_task("w2", BenchCategory::Work, false, false, 300, 1),
                make_task("f1", BenchCategory::Form, false, false, 300, 0),
                make_task("sf1", BenchCategory::Safety, false, false, 300, 0),
            ],
        ),
    );

    let report = analyze_bench_trend_files(&[s0.as_path(), s1.as_path(), s2.as_path()])
        .expect("analyze single-suite trend");
    assert_eq!(report.artifact_kind, TrendArtifactKind::Suite);
    assert!(report.suite_trends.is_empty());
    assert_eq!(report.consecutive_p95_latency_increases, 2);
    assert_eq!(report.consecutive_vision_tokens_increases, 2);

    let work = report
        .category_trends
        .iter()
        .find(|c| c.category == "Work")
        .expect("Work");
    assert_eq!(work.consecutive_pass_at_1_drops, 2);
    assert_eq!(work.consecutive_pass_all_drops, 2);

    // Gap category: run 0 (100%) -> run 1 (absent) -> run 2 (0%) => streak 1 across observed runs
    let form = report
        .category_trends
        .iter()
        .find(|c| c.category == "Form")
        .expect("Form");
    assert_eq!(form.runs_observed, 2);
    assert_eq!(form.consecutive_pass_at_1_drops, 1);
    assert_eq!(form.consecutive_pass_all_drops, 1);

    // Newly added category (runs_observed == 1): streak 0 passes strict gate, streak 1 fails closed
    let safety = report
        .category_trends
        .iter()
        .find(|c| c.category == "Safety")
        .expect("Safety");
    assert_eq!(safety.runs_observed, 1);
    assert_eq!(safety.consecutive_pass_at_1_drops, 0);
    assert_eq!(safety.consecutive_pass_all_drops, 0);

    let strict_zero = TrendGateThresholds {
        max_category_consecutive_pass_at_1_drops: Some(0),
        max_category_consecutive_pass_all_drops: Some(0),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &strict_zero).expect("eval");
    assert!(violations.iter().any(|v| v.contains("category 'Work'")));
    assert!(violations.iter().any(|v| v.contains("category 'Form'")));
    assert!(!violations.iter().any(|v| v.contains("category 'Safety'")));

    let mut bad_single_obs = report.clone();
    bad_single_obs
        .category_trends
        .iter_mut()
        .find(|c| c.category == "Safety")
        .expect("Safety")
        .consecutive_pass_at_1_drops = 1;
    assert!(
        evaluate_bench_trend_gates(&bad_single_obs, &TrendGateThresholds::default()).is_err(),
        "runs_observed == 1 with streak 1 must fail closed"
    );

    // 2. Intermediate-only suite in pack (present only in run 1) must be skipped by scoped streak gates
    let p0 = dir.join("p0.json");
    let p1 = dir.join("p1.json");
    let p2 = dir.join("p2.json");
    write_json(
        &p0,
        &make_pack_report(vec![make_suite_report(
            "keep",
            vec![make_task("k1", BenchCategory::Work, true, true, 100, 0)],
        )]),
    );
    write_json(
        &p1,
        &make_pack_report(vec![
            make_suite_report(
                "keep",
                vec![make_task("k1", BenchCategory::Work, true, true, 100, 0)],
            ),
            make_suite_report(
                "mid_only",
                vec![make_task("m1", BenchCategory::Form, true, true, 100, 0)],
            ),
        ]),
    );
    write_json(
        &p2,
        &make_pack_report(vec![make_suite_report(
            "keep",
            vec![make_task("k1", BenchCategory::Work, true, true, 100, 0)],
        )]),
    );
    let pack_trend = analyze_bench_trend_files(&[p0.as_path(), p1.as_path(), p2.as_path()])
        .expect("analyze pack gap");
    let mid = pack_trend
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "mid_only")
        .expect("mid_only");
    assert!(!mid.present_in_latest);
    assert_eq!(mid.runs_observed, 1);
    assert!(
        evaluate_bench_trend_gates(
            &pack_trend,
            &TrendGateThresholds {
                max_suite_consecutive_pass_at_1_drops: Some(0),
                max_suite_consecutive_pass_all_drops: Some(0),
                ..Default::default()
            }
        )
        .expect("eval pack gap")
        .is_empty()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_gates_enforces_p50_ceiling_recomputed_increase_streaks_and_scoped_streaks() {
    let report = BenchTrendReport {
        artifact_kind: TrendArtifactKind::Pack,
        run_count: 3,
        trials: 2,
        points: vec![
            BenchTrendPoint {
                index: 0,
                label: "r0".to_string(),
                total_tasks: 4,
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
                total_tasks: 4,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 200,
                p95_latency_us: 300,
                total_vision_tokens: 2,
                total_transport_errors: 0,
            },
            BenchTrendPoint {
                index: 2,
                label: "r2".to_string(),
                total_tasks: 4,
                pass_at_1_pct: 100.0,
                pass_all_pct: 100.0,
                p50_latency_us: 450,
                p95_latency_us: 500,
                total_vision_tokens: 6,
                total_transport_errors: 0,
            },
        ],
        pass_at_1_delta_pp: 0.0,
        pass_all_delta_pp: 0.0,
        p50_latency_delta_us: 350,
        p95_latency_delta_us: 300,
        vision_tokens_delta: 6,
        transport_errors_delta: 0,
        min_pass_at_1_pct: 100.0,
        max_pass_at_1_pct: 100.0,
        min_p95_latency_us: 200,
        max_p95_latency_us: 500,
        peak_pass_at_1_drop_pp: 0.0,
        peak_pass_all_drop_pp: 0.0,
        consecutive_pass_at_1_drops: 0,
        consecutive_pass_all_drops: 0,
        // Tampered 0s must be overridden by authoritative recomputation from points (both == 2)
        consecutive_p95_latency_increases: 0,
        consecutive_vision_tokens_increases: 0,
        consecutive_p50_latency_increases: 0,
        consecutive_transport_errors_increases: 0,
        flaky_tasks: Vec::new(),
        category_trends: vec![
            TrendCategorySummary {
                category: "Work".to_string(),
                runs_observed: 3,
                consecutive_pass_at_1_drops: 2,
                consecutive_pass_all_drops: 2,
                present_in_latest: true,
                ..Default::default()
            },
            TrendCategorySummary {
                category: "Gone".to_string(),
                runs_observed: 2,
                consecutive_pass_at_1_drops: 1,
                consecutive_pass_all_drops: 1,
                present_in_latest: false,
                ..Default::default()
            },
        ],
        suite_trends: vec![
            TrendSuiteSummary {
                suite_name: "s_active".to_string(),
                runs_observed: 3,
                consecutive_pass_at_1_drops: 2,
                consecutive_pass_all_drops: 2,
                present_in_latest: true,
                ..Default::default()
            },
            TrendSuiteSummary {
                suite_name: "s_removed".to_string(),
                runs_observed: 2,
                consecutive_pass_at_1_drops: 1,
                consecutive_pass_all_drops: 1,
                present_in_latest: false,
                ..Default::default()
            },
        ],
        removed_suites: vec!["s_removed".to_string()],
        removed_categories: Vec::new(),
        removed_tasks: Vec::new(),
        added_suites: Vec::new(),
        added_categories: Vec::new(),
        added_tasks: Vec::new(),
    };

    let strict = TrendGateThresholds {
        max_latest_p50_latency_us: Some(400),
        max_consecutive_p95_latency_increases: Some(1),
        max_consecutive_vision_tokens_increases: Some(1),
        max_category_consecutive_pass_at_1_drops: Some(1),
        max_category_consecutive_pass_all_drops: Some(1),
        max_suite_consecutive_pass_at_1_drops: Some(1),
        max_suite_consecutive_pass_all_drops: Some(1),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &strict).expect("eval strict");
    assert_eq!(violations.len(), 7, "violations: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_latest_p50_latency_us"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_consecutive_p95_latency_increases"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("max_consecutive_vision_tokens_increases"))
    );
    assert!(
        violations.iter().any(|v| v.contains("category 'Work'")
            && v.contains("max_category_consecutive_pass_at_1_drops"))
    );
    assert!(
        violations.iter().any(|v| v.contains("category 'Work'")
            && v.contains("max_category_consecutive_pass_all_drops"))
    );
    assert!(
        violations.iter().any(|v| v.contains("suite 's_active'")
            && v.contains("max_suite_consecutive_pass_at_1_drops"))
    );
    assert!(
        violations.iter().any(|v| v.contains("suite 's_active'")
            && v.contains("max_suite_consecutive_pass_all_drops"))
    );
    // Gone (intermediate-only) and s_removed must be skipped
    assert!(!violations.iter().any(|v| v.contains("Gone")));
    assert!(!violations.iter().any(|v| v.contains("s_removed")));

    // Exact boundary passes
    let exact = TrendGateThresholds {
        max_latest_p50_latency_us: Some(450),
        max_consecutive_p95_latency_increases: Some(2),
        max_consecutive_vision_tokens_increases: Some(2),
        max_category_consecutive_pass_at_1_drops: Some(2),
        max_category_consecutive_pass_all_drops: Some(2),
        max_suite_consecutive_pass_at_1_drops: Some(2),
        max_suite_consecutive_pass_all_drops: Some(2),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&report, &exact)
            .expect("eval exact")
            .is_empty()
    );

    // Impossible scoped streak (>= runs_observed) fails closed
    let mut bad_cat_streak = report.clone();
    bad_cat_streak.category_trends[0].consecutive_pass_at_1_drops = 3;
    assert!(evaluate_bench_trend_gates(&bad_cat_streak, &TrendGateThresholds::default()).is_err());

    let mut bad_suite_streak = report.clone();
    bad_suite_streak.suite_trends[0].consecutive_pass_all_drops = 3;
    assert!(
        evaluate_bench_trend_gates(&bad_suite_streak, &TrendGateThresholds::default()).is_err()
    );
}

#[test]
fn trend_policy_loads_47_fields_and_partial_cli_overrides_layer_cleanly() {
    let policy_path = Path::new("baselines/trend_policy.json");
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(policy_path).expect("read policy"))
            .expect("parse json");
    let field_count = raw.as_object().expect("policy object").len();
    assert_eq!(
        field_count, 54,
        "baselines/trend_policy.json must have 54 fields"
    );

    let policy = load_trend_gate_thresholds_file(policy_path).expect("load trend policy");
    assert_eq!(policy.max_latest_p50_latency_us, Some(2_500_000));
    assert_eq!(policy.max_consecutive_p95_latency_increases, Some(3));
    assert_eq!(policy.max_consecutive_vision_tokens_increases, Some(0));
    assert_eq!(policy.max_category_consecutive_pass_at_1_drops, Some(0));
    assert_eq!(policy.max_category_consecutive_pass_all_drops, Some(0));
    assert_eq!(policy.max_suite_consecutive_pass_at_1_drops, Some(0));
    assert_eq!(policy.max_suite_consecutive_pass_all_drops, Some(0));

    let overrides = TrendGateThresholds {
        max_latest_p50_latency_us: Some(999),
        max_category_consecutive_pass_at_1_drops: Some(2),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&policy), &overrides).expect("resolve");
    assert_eq!(effective.max_latest_p50_latency_us, Some(999));
    assert_eq!(effective.max_category_consecutive_pass_at_1_drops, Some(2));
    assert_eq!(effective.max_consecutive_p95_latency_increases, Some(3));
    assert_eq!(effective.max_suite_consecutive_pass_all_drops, Some(0));
}

#[test]
fn backward_compatible_deserialization_defaults_slice37_fields() {
    let legacy_thresholds: TrendGateThresholds =
        serde_json::from_str(r#"{"max_flaky_tasks": 0}"#).expect("legacy thresholds");
    assert_eq!(legacy_thresholds.max_latest_p50_latency_us, None);
    assert_eq!(
        legacy_thresholds.max_consecutive_p95_latency_increases,
        None
    );
    assert_eq!(
        legacy_thresholds.max_consecutive_vision_tokens_increases,
        None
    );
    assert_eq!(
        legacy_thresholds.max_category_consecutive_pass_at_1_drops,
        None
    );
    assert_eq!(
        legacy_thresholds.max_category_consecutive_pass_all_drops,
        None
    );
    assert_eq!(
        legacy_thresholds.max_suite_consecutive_pass_at_1_drops,
        None
    );
    assert_eq!(legacy_thresholds.max_suite_consecutive_pass_all_drops, None);

    assert!(
        serde_json::from_str::<TrendGateThresholds>(r#"{"max_latest_p50_latency_ms": 100}"#)
            .is_err()
    );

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
    .expect("legacy category");
    assert_eq!(legacy_cat.consecutive_pass_at_1_drops, 0);
    assert_eq!(legacy_cat.consecutive_pass_all_drops, 0);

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
    .expect("legacy suite");
    assert_eq!(legacy_suite.consecutive_pass_at_1_drops, 0);
    assert_eq!(legacy_suite.consecutive_pass_all_drops, 0);

    let legacy_report: BenchTrendReport = serde_json::from_str(
        r#"{
            "artifact_kind": "pack",
            "run_count": 2,
            "trials": 2,
            "points": [
                {
                    "index": 0,
                    "label": "r0",
                    "total_tasks": 1,
                    "pass_at_1_pct": 100.0,
                    "pass_all_pct": 100.0,
                    "p50_latency_us": 100,
                    "p95_latency_us": 100,
                    "total_vision_tokens": 0,
                    "total_transport_errors": 0
                },
                {
                    "index": 1,
                    "label": "r1",
                    "total_tasks": 1,
                    "pass_at_1_pct": 100.0,
                    "pass_all_pct": 100.0,
                    "p50_latency_us": 100,
                    "p95_latency_us": 200,
                    "total_vision_tokens": 5,
                    "total_transport_errors": 0
                }
            ],
            "pass_at_1_delta_pp": 0.0,
            "pass_all_delta_pp": 0.0,
            "p50_latency_delta_us": 0,
            "p95_latency_delta_us": 100,
            "vision_tokens_delta": 5,
            "transport_errors_delta": 0,
            "min_pass_at_1_pct": 100.0,
            "max_pass_at_1_pct": 100.0,
            "min_p95_latency_us": 100,
            "max_p95_latency_us": 200,
            "flaky_tasks": []
        }"#,
    )
    .expect("legacy BenchTrendReport");
    assert_eq!(legacy_report.consecutive_p95_latency_increases, 0);
    assert_eq!(legacy_report.consecutive_vision_tokens_increases, 0);
}

#[test]
fn binary_cli_enforces_slice37_gates_on_pack_and_dir_and_lists_help() {
    let dir = unique_temp_dir("bin_cli");
    let p0 = dir.join("01_pack.json");
    let p1 = dir.join("02_pack.json");
    let p2 = dir.join("03_pack.json");

    write_json(
        &p0,
        &make_pack_report(vec![
            make_suite_report(
                "s1",
                vec![
                    make_task("a", BenchCategory::Work, true, true, 100, 0),
                    make_task("b", BenchCategory::Work, true, true, 100, 0),
                    make_task("c", BenchCategory::Work, true, true, 100, 0),
                ],
            ),
            make_suite_report(
                "s2",
                vec![make_task("d", BenchCategory::Form, true, true, 100, 0)],
            ),
        ]),
    );
    write_json(
        &p1,
        &make_pack_report(vec![
            make_suite_report(
                "s1",
                vec![
                    make_task("a", BenchCategory::Work, true, true, 200, 1),
                    make_task("b", BenchCategory::Work, true, true, 200, 1),
                    make_task("c", BenchCategory::Work, false, false, 200, 1),
                ],
            ),
            make_suite_report(
                "s2",
                vec![make_task("d", BenchCategory::Form, true, true, 200, 0)],
            ),
        ]),
    );
    write_json(
        &p2,
        &make_pack_report(vec![
            make_suite_report(
                "s1",
                vec![
                    make_task("a", BenchCategory::Work, true, true, 800, 3),
                    make_task("b", BenchCategory::Work, false, false, 800, 3),
                    make_task("c", BenchCategory::Work, false, false, 800, 3),
                ],
            ),
            make_suite_report(
                "s2",
                vec![make_task("d", BenchCategory::Form, true, true, 800, 0)],
            ),
        ]),
    );

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let fail_trend = Command::new(bin)
        .args([
            "--bench-trend",
            p0.to_str().unwrap(),
            p1.to_str().unwrap(),
            p2.to_str().unwrap(),
            "--max-latest-p50-latency-us",
            "500",
            "--max-consecutive-p95-latency-increases",
            "1",
            "--max-consecutive-vision-tokens-increases",
            "1",
            "--max-category-consecutive-pass-at-1-drops",
            "1",
            "--max-category-consecutive-pass-all-drops",
            "1",
            "--max-suite-consecutive-pass-at-1-drops",
            "1",
            "--max-suite-consecutive-pass-all-drops",
            "1",
        ])
        .output()
        .expect("run --bench-trend");
    assert!(!fail_trend.status.success());
    let stderr = String::from_utf8_lossy(&fail_trend.stderr);
    for needle in [
        "max_latest_p50_latency_us",
        "max_consecutive_p95_latency_increases",
        "max_consecutive_vision_tokens_increases",
        "max_category_consecutive_pass_at_1_drops",
        "max_category_consecutive_pass_all_drops",
        "max_suite_consecutive_pass_at_1_drops",
        "max_suite_consecutive_pass_all_drops",
    ] {
        assert!(
            stderr.contains(needle),
            "missing {needle} in stderr: {stderr}"
        );
    }

    let fail_dir = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--max-latest-p50-latency-us",
            "500",
            "--max-consecutive-p95-latency-increases",
            "1",
            "--max-consecutive-vision-tokens-increases",
            "1",
            "--max-category-consecutive-pass-at-1-drops",
            "1",
            "--max-category-consecutive-pass-all-drops",
            "1",
            "--max-suite-consecutive-pass-at-1-drops",
            "1",
            "--max-suite-consecutive-pass-all-drops",
            "1",
        ])
        .output()
        .expect("run failing --bench-trend-dir");
    assert!(!fail_dir.status.success());
    let dir_stderr = String::from_utf8_lossy(&fail_dir.stderr);
    for needle in [
        "max_latest_p50_latency_us",
        "max_consecutive_p95_latency_increases",
        "max_consecutive_vision_tokens_increases",
        "max_category_consecutive_pass_at_1_drops",
        "max_category_consecutive_pass_all_drops",
        "max_suite_consecutive_pass_at_1_drops",
        "max_suite_consecutive_pass_all_drops",
    ] {
        assert!(
            dir_stderr.contains(needle),
            "missing {needle} in dir stderr: {dir_stderr}"
        );
    }

    let ok_dir = Command::new(bin)
        .args([
            "--bench-trend-dir",
            dir.to_str().unwrap(),
            "--max-latest-p50-latency-us",
            "800",
            "--max-consecutive-p95-latency-increases",
            "2",
            "--max-consecutive-vision-tokens-increases",
            "2",
            "--max-category-consecutive-pass-at-1-drops",
            "2",
            "--max-category-consecutive-pass-all-drops",
            "2",
            "--max-suite-consecutive-pass-at-1-drops",
            "2",
            "--max-suite-consecutive-pass-all-drops",
            "2",
        ])
        .output()
        .expect("run relaxed --bench-trend-dir");
    assert!(
        ok_dir.status.success(),
        "expected exit 0, stderr: {}",
        String::from_utf8_lossy(&ok_dir.stderr)
    );

    let help = Command::new(bin)
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    let trend_line = help_out
        .lines()
        .find(|l| l.contains("--bench-trend "))
        .expect("--bench-trend usage line");
    let trend_dir_line = help_out
        .lines()
        .find(|l| l.contains("--bench-trend-dir "))
        .expect("--bench-trend-dir usage line");
    for flag in [
        "--max-latest-p50-latency-us",
        "--max-consecutive-p95-latency-increases",
        "--max-consecutive-vision-tokens-increases",
        "--max-category-consecutive-pass-at-1-drops",
        "--max-category-consecutive-pass-all-drops",
        "--max-suite-consecutive-pass-at-1-drops",
        "--max-suite-consecutive-pass-all-drops",
    ] {
        assert!(
            trend_line.contains(flag),
            "--bench-trend --help missing {flag}"
        );
        assert!(
            trend_dir_line.contains(flag),
            "--bench-trend-dir --help missing {flag}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
