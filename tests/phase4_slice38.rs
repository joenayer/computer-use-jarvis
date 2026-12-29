use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use computer_use_jarvis::bench::{BenchCategory, BenchSuite};
use computer_use_jarvis::bench_diff::BenchDiffError;
use computer_use_jarvis::bench_live::{
    BenchBreakdownRow, BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport,
    LiveBenchTaskResult, SkydiveBaselineComparison,
};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendReport, TrendGateThresholds, analyze_bench_trend_files, evaluate_bench_trend_gates,
    load_trend_gate_thresholds_file, render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jarvis-p4s38-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_json<T: serde::Serialize>(dir: &Path, name: &str, value: &T) -> PathBuf {
    let path = dir.join(name);
    let text = serde_json::to_string_pretty(value).expect("serialize json");
    fs::write(&path, text).expect("write json");
    path
}

struct SuiteSpec<'a> {
    name: &'a str,
    category: BenchCategory,
    cat_label: &'a str,
    p50_us: u64,
    p95_us: u64,
    vision_tokens: u32,
    transport_errors: u64,
}

fn make_suite_report(spec: &SuiteSpec<'_>) -> LiveBenchReport {
    let task = LiveBenchTaskResult {
        id: format!("{}_t1", spec.name),
        suite: BenchSuite::RealtimeBench15,
        category: spec.category,
        total_trials: 2,
        passed_trials: 2,
        pass_at_1: true,
        pass_all: true,
        p50_latency_us: spec.p50_us,
        p95_latency_us: spec.p95_us,
        vision_tokens: spec.vision_tokens,
    };
    let total_vision = u64::from(spec.vision_tokens) * 2;
    LiveBenchReport {
        suite_name: spec.name.to_string(),
        execution_mode: BenchExecutionMode::Replay,
        trials: 2,
        total_tasks: 1,
        pass_at_1_count: 1,
        pass_at_1_pct: 100.0,
        pass_all_count: 1,
        pass_all_pct: 100.0,
        p50_latency_us: spec.p50_us,
        p95_latency_us: spec.p95_us,
        total_vision_tokens: total_vision,
        safety_blocks: 0,
        mid_task_steers: 0,
        transport_errors: spec.transport_errors,
        layer_telemetry: BenchLayerTelemetry::default(),
        suite_breakdown: Vec::new(),
        category_breakdown: vec![BenchBreakdownRow {
            label: spec.cat_label.to_string(),
            total_tasks: 1,
            pass_at_1_count: 1,
            pass_at_1_pct: 100.0,
            pass_all_count: 1,
            pass_all_pct: 100.0,
            p50_latency_us: spec.p50_us,
            p95_latency_us: spec.p95_us,
            vision_tokens: total_vision,
        }],
        skydive_index_baseline: SkydiveBaselineComparison {
            pass_at_1_delta_vs_skydive: 0.0,
            pass_all_delta_vs_skydive: 0.0,
            pass_at_1_delta_vs_flashcua: 0.0,
            pass_all_delta_vs_flashcua: 0.0,
        },
        results: vec![task],
    }
}

fn make_pack_report(
    suites: Vec<LiveBenchReport>,
    top_p50_us: u64,
    top_p95_us: u64,
) -> BenchPackReport {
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
    let total_vision_tokens: u64 = suites.iter().map(|s| s.total_vision_tokens).sum();
    let total_transport_errors: u64 = suites.iter().map(|s| s.transport_errors).sum();
    let mut category_breakdown: Vec<BenchBreakdownRow> = Vec::new();
    for s in &suites {
        category_breakdown.extend(s.category_breakdown.iter().cloned());
    }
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
        p50_latency_us: top_p50_us,
        p95_latency_us: top_p95_us,
        total_vision_tokens,
        total_safety_blocks: 0,
        total_mid_task_steers: 0,
        total_transport_errors,
        layer_telemetry: BenchLayerTelemetry::default(),
        category_breakdown,
        suites,
    }
}

#[test]
fn top_level_p50_and_transport_increase_streaks_and_authoritative_recompute() {
    let dir = temp_dir("top_streaks");
    let mk = |p50, err| {
        make_pack_report(
            vec![make_suite_report(&SuiteSpec {
                name: "alpha",
                category: BenchCategory::Form,
                cat_label: "Form",
                p50_us: p50,
                p95_us: 200,
                vision_tokens: 5,
                transport_errors: err,
            })],
            p50,
            200,
        )
    };
    let p1 = write_json(&dir, "01.json", &mk(100, 0));
    let p2 = write_json(&dir, "02.json", &mk(120, 0));
    let p3 = write_json(&dir, "03.json", &mk(150, 1));
    let p4 = write_json(&dir, "04.json", &mk(200, 3));

    let report = analyze_bench_trend_files(&[&p1, &p2, &p3, &p4]).expect("analyze");
    assert_eq!(report.consecutive_p50_latency_increases, 3);
    assert_eq!(report.consecutive_transport_errors_increases, 2);

    let pass_gates = TrendGateThresholds {
        max_consecutive_p50_latency_increases: Some(3),
        max_consecutive_transport_errors_increases: Some(2),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&report, &pass_gates)
            .expect("eval")
            .is_empty()
    );

    let fail_gates = TrendGateThresholds {
        max_consecutive_p50_latency_increases: Some(2),
        max_consecutive_transport_errors_increases: Some(1),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &fail_gates).expect("eval");
    assert_eq!(violations.len(), 2, "violations: {violations:?}");
    assert!(violations[0].contains("max_consecutive_p50_latency_increases"));
    assert!(violations[1].contains("max_consecutive_transport_errors_increases"));

    // Spoofed 0 values on report struct cannot bypass authoritative recomputation from points
    let mut spoofed = report.clone();
    spoofed.consecutive_p50_latency_increases = 0;
    spoofed.consecutive_transport_errors_increases = 0;
    let spoofed_violations = evaluate_bench_trend_gates(&spoofed, &fail_gates).expect("eval");
    assert_eq!(spoofed_violations.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scoped_category_and_suite_increase_streaks_gates_gap_and_tamper_rejection() {
    let dir = temp_dir("scoped_inc");
    let r1 = make_pack_report(
        vec![
            make_suite_report(&SuiteSpec {
                name: "alpha",
                category: BenchCategory::Form,
                cat_label: "Form",
                p50_us: 50,
                p95_us: 100,
                vision_tokens: 5,
                transport_errors: 0,
            }),
            make_suite_report(&SuiteSpec {
                name: "beta",
                category: BenchCategory::Work,
                cat_label: "Work",
                p50_us: 50,
                p95_us: 100,
                vision_tokens: 10,
                transport_errors: 0,
            }),
            make_suite_report(&SuiteSpec {
                name: "gamma",
                category: BenchCategory::Life,
                cat_label: "Life",
                p50_us: 50,
                p95_us: 100,
                vision_tokens: 10,
                transport_errors: 0,
            }),
        ],
        50,
        100,
    );
    let r2 = make_pack_report(
        vec![
            make_suite_report(&SuiteSpec {
                name: "alpha",
                category: BenchCategory::Form,
                cat_label: "Form",
                p50_us: 50,
                p95_us: 150,
                vision_tokens: 5,
                transport_errors: 0,
            }),
            make_suite_report(&SuiteSpec {
                name: "gamma",
                category: BenchCategory::Life,
                cat_label: "Life",
                p50_us: 50,
                p95_us: 200,
                vision_tokens: 20,
                transport_errors: 1,
            }),
        ],
        50,
        200,
    );
    let r3 = make_pack_report(
        vec![
            make_suite_report(&SuiteSpec {
                name: "alpha",
                category: BenchCategory::Form,
                cat_label: "Form",
                p50_us: 50,
                p95_us: 200,
                vision_tokens: 8,
                transport_errors: 1,
            }),
            make_suite_report(&SuiteSpec {
                name: "beta",
                category: BenchCategory::Work,
                cat_label: "Work",
                p50_us: 50,
                p95_us: 120,
                vision_tokens: 10,
                transport_errors: 0,
            }),
        ],
        50,
        200,
    );
    let r4 = make_pack_report(
        vec![
            make_suite_report(&SuiteSpec {
                name: "alpha",
                category: BenchCategory::Form,
                cat_label: "Form",
                p50_us: 50,
                p95_us: 250,
                vision_tokens: 12,
                transport_errors: 2,
            }),
            make_suite_report(&SuiteSpec {
                name: "beta",
                category: BenchCategory::Work,
                cat_label: "Work",
                p50_us: 50,
                p95_us: 140,
                vision_tokens: 10,
                transport_errors: 0,
            }),
            make_suite_report(&SuiteSpec {
                name: "delta",
                category: BenchCategory::Safety,
                cat_label: "Safety",
                p50_us: 50,
                p95_us: 500,
                vision_tokens: 100,
                transport_errors: 5,
            }),
        ],
        50,
        500,
    );
    let p1 = write_json(&dir, "01.json", &r1);
    let p2 = write_json(&dir, "02.json", &r2);
    let p3 = write_json(&dir, "03.json", &r3);
    let p4 = write_json(&dir, "04.json", &r4);

    let report = analyze_bench_trend_files(&[&p1, &p2, &p3, &p4]).expect("analyze");

    let alpha = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "alpha")
        .expect("alpha");
    assert_eq!(alpha.consecutive_p95_latency_increases, 3);
    assert_eq!(alpha.consecutive_vision_tokens_increases, 2);
    assert_eq!(alpha.consecutive_transport_errors_increases, 2);

    let beta = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "beta")
        .expect("beta");
    assert_eq!(beta.runs_observed, 3);
    assert_eq!(beta.consecutive_p95_latency_increases, 2);
    assert_eq!(beta.consecutive_vision_tokens_increases, 0);
    assert_eq!(beta.consecutive_transport_errors_increases, 0);

    let delta = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "delta")
        .expect("delta");
    assert_eq!(delta.runs_observed, 1);
    assert_eq!(delta.consecutive_p95_latency_increases, 0);
    assert_eq!(delta.consecutive_vision_tokens_increases, 0);
    assert_eq!(delta.consecutive_transport_errors_increases, 0);

    let gamma = report
        .suite_trends
        .iter()
        .find(|s| s.suite_name == "gamma")
        .expect("gamma");
    assert!(!gamma.present_in_latest);
    assert_eq!(gamma.consecutive_p95_latency_increases, 1);
    assert_eq!(gamma.consecutive_vision_tokens_increases, 1);
    assert_eq!(gamma.consecutive_transport_errors_increases, 1);

    let browser = report
        .category_trends
        .iter()
        .find(|c| c.category == "Form")
        .expect("Form");
    assert_eq!(browser.consecutive_p95_latency_increases, 3);
    assert_eq!(browser.consecutive_vision_tokens_increases, 2);

    let gates = TrendGateThresholds {
        max_category_consecutive_p95_latency_increases: Some(2),
        max_category_consecutive_vision_tokens_increases: Some(1),
        max_suite_consecutive_p95_latency_increases: Some(2),
        max_suite_consecutive_vision_tokens_increases: Some(1),
        max_suite_consecutive_transport_errors_increases: Some(1),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&report, &gates).expect("eval");
    assert_eq!(violations.len(), 5, "violations: {violations:?}");
    assert!(violations.iter().all(|v| !v.contains("gamma")));
    assert!(violations.iter().all(|v| !v.contains("Life")));
    assert!(violations.iter().all(|v| !v.contains("beta")));

    // Upfront fail-closed validation rejects tampered scoped increase streaks >= runs_observed
    for field in 0..5 {
        let mut tampered = report.clone();
        match field {
            0 => {
                tampered.category_trends[0].consecutive_p95_latency_increases =
                    tampered.category_trends[0].runs_observed;
            }
            1 => {
                tampered.category_trends[0].consecutive_vision_tokens_increases =
                    tampered.category_trends[0].runs_observed;
            }
            2 => {
                tampered.suite_trends[0].consecutive_p95_latency_increases =
                    tampered.suite_trends[0].runs_observed;
            }
            3 => {
                tampered.suite_trends[0].consecutive_vision_tokens_increases =
                    tampered.suite_trends[0].runs_observed;
            }
            4 => {
                tampered.suite_trends[0].consecutive_transport_errors_increases =
                    tampered.suite_trends[0].runs_observed;
            }
            _ => unreachable!(),
        }
        let err = evaluate_bench_trend_gates(&tampered, &TrendGateThresholds::default())
            .expect_err("tampered scoped increase streak must fail closed");
        assert!(matches!(err, BenchDiffError::IncompatibleReports(_)));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn single_suite_artifact_tracks_category_and_top_increase_streaks() {
    let dir = temp_dir("single_suite");
    let s1 = make_suite_report(&SuiteSpec {
        name: "solo",
        category: BenchCategory::Form,
        cat_label: "Form",
        p50_us: 100,
        p95_us: 200,
        vision_tokens: 5,
        transport_errors: 0,
    });
    let s2 = make_suite_report(&SuiteSpec {
        name: "solo",
        category: BenchCategory::Form,
        cat_label: "Form",
        p50_us: 150,
        p95_us: 250,
        vision_tokens: 10,
        transport_errors: 1,
    });
    let s3 = make_suite_report(&SuiteSpec {
        name: "solo",
        category: BenchCategory::Form,
        cat_label: "Form",
        p50_us: 200,
        p95_us: 300,
        vision_tokens: 15,
        transport_errors: 2,
    });
    let p1 = write_json(&dir, "01.json", &s1);
    let p2 = write_json(&dir, "02.json", &s2);
    let p3 = write_json(&dir, "03.json", &s3);

    let report = analyze_bench_trend_files(&[&p1, &p2, &p3]).expect("analyze");
    assert_eq!(report.consecutive_p50_latency_increases, 2);
    assert_eq!(report.consecutive_transport_errors_increases, 2);
    assert_eq!(
        report.category_trends[0].consecutive_p95_latency_increases,
        2
    );
    assert_eq!(
        report.category_trends[0].consecutive_vision_tokens_increases,
        2
    );
    assert!(report.suite_trends.is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn markdown_rendering_includes_top_and_scoped_increase_streaks_and_sanitizes() {
    let dir = temp_dir("md_render");
    let r1 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Form,
            cat_label: "Form",
            p50_us: 100,
            p95_us: 200,
            vision_tokens: 5,
            transport_errors: 0,
        })],
        100,
        200,
    );
    let r2 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Form,
            cat_label: "Form",
            p50_us: 150,
            p95_us: 250,
            vision_tokens: 10,
            transport_errors: 1,
        })],
        150,
        250,
    );
    let p1 = write_json(&dir, "01.json", &r1);
    let p2 = write_json(&dir, "02.json", &r2);
    let mut report = analyze_bench_trend_files(&[&p1, &p2]).expect("analyze");
    report.suite_trends[0].suite_name = "s|one\nbad".to_string();
    report.category_trends[0].category = "c|one\nbad".to_string();
    let md = render_bench_trend_markdown(&report);

    assert!(
        md.contains("**Increase Streak:** p50 `1`, p95 `1`, Vision `1`, Transport `1`"),
        "md: {md}"
    );
    assert!(md.contains("| Drop Streak | Inc Streak |"), "md: {md}");
    assert!(md.contains("| 0/0 | 1/1/1 |"), "md: {md}");
    assert!(md.contains("| 0/0 | 1/1 |"), "md: {md}");
    assert!(!md.contains("s|one\nbad"), "unsanitized suite name");
    assert!(!md.contains("c|one\nbad"), "unsanitized category name");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn policy_file_all_54_fields_and_legacy_report_deserialization() {
    let raw_policy = fs::read_to_string("baselines/trend_policy.json")
        .expect("read checked-in trend_policy.json");
    let raw_map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&raw_policy).expect("trend_policy.json is a JSON object");
    assert_eq!(
        raw_map.len(),
        54,
        "baselines/trend_policy.json must define exactly 54 keys"
    );

    let policy = load_trend_gate_thresholds_file(Path::new("baselines/trend_policy.json"))
        .expect("load checked-in trend_policy.json");
    assert!(policy.max_consecutive_p50_latency_increases.is_some());
    assert!(policy.max_consecutive_transport_errors_increases.is_some());
    assert!(
        policy
            .max_category_consecutive_p95_latency_increases
            .is_some()
    );
    assert!(
        policy
            .max_category_consecutive_vision_tokens_increases
            .is_some()
    );
    assert!(policy.max_suite_consecutive_p95_latency_increases.is_some());
    assert!(
        policy
            .max_suite_consecutive_vision_tokens_increases
            .is_some()
    );
    assert!(
        policy
            .max_suite_consecutive_transport_errors_increases
            .is_some()
    );

    let cli = TrendGateThresholds {
        max_consecutive_p50_latency_increases: Some(9),
        max_consecutive_transport_errors_increases: Some(8),
        max_category_consecutive_p95_latency_increases: Some(7),
        max_category_consecutive_vision_tokens_increases: Some(6),
        max_suite_consecutive_p95_latency_increases: Some(5),
        max_suite_consecutive_vision_tokens_increases: Some(4),
        max_suite_consecutive_transport_errors_increases: Some(3),
        ..Default::default()
    };
    let eff = resolve_effective_trend_gates(Some(&policy), &cli).expect("resolve");
    assert_eq!(eff.max_consecutive_p50_latency_increases, Some(9));
    assert_eq!(eff.max_consecutive_transport_errors_increases, Some(8));
    assert_eq!(eff.max_category_consecutive_p95_latency_increases, Some(7));
    assert_eq!(
        eff.max_category_consecutive_vision_tokens_increases,
        Some(6)
    );
    assert_eq!(eff.max_suite_consecutive_p95_latency_increases, Some(5));
    assert_eq!(eff.max_suite_consecutive_vision_tokens_increases, Some(4));
    assert_eq!(
        eff.max_suite_consecutive_transport_errors_increases,
        Some(3)
    );

    let bad: Result<TrendGateThresholds, _> = serde_json::from_str(r#"{"unknown_s38": 1}"#);
    assert!(bad.is_err());

    let legacy_json = r#"{
        "artifact_kind": "pack",
        "run_count": 2,
        "trials": 2,
        "points": [
            {"index":0,"label":"r1","total_tasks":1,"pass_at_1_pct":100.0,"pass_all_pct":100.0,"p50_latency_us":100,"p95_latency_us":200,"total_vision_tokens":10,"total_transport_errors":0},
            {"index":1,"label":"r2","total_tasks":1,"pass_at_1_pct":100.0,"pass_all_pct":100.0,"p50_latency_us":120,"p95_latency_us":220,"total_vision_tokens":12,"total_transport_errors":1}
        ],
        "pass_at_1_delta_pp": 0.0,
        "pass_all_delta_pp": 0.0,
        "p50_latency_delta_us": 20,
        "p95_latency_delta_us": 20,
        "vision_tokens_delta": 2,
        "transport_errors_delta": 1,
        "min_pass_at_1_pct": 100.0,
        "max_pass_at_1_pct": 100.0,
        "min_p95_latency_us": 200,
        "max_p95_latency_us": 220,
        "flaky_tasks": [],
        "category_trends": [{
            "category": "browser_form",
            "runs_observed": 2,
            "first_pass_at_1_pct": 100.0,
            "latest_pass_at_1_pct": 100.0,
            "pass_at_1_delta_pp": 0.0,
            "first_pass_all_pct": 100.0,
            "latest_pass_all_pct": 100.0,
            "pass_all_delta_pp": 0.0,
            "min_pass_at_1_pct": 100.0,
            "max_pass_at_1_pct": 100.0
        }],
        "suite_trends": [{
            "suite_name": "alpha",
            "runs_observed": 2,
            "first_pass_at_1_pct": 100.0,
            "latest_pass_at_1_pct": 100.0,
            "pass_at_1_delta_pp": 0.0,
            "first_pass_all_pct": 100.0,
            "latest_pass_all_pct": 100.0,
            "pass_all_delta_pp": 0.0,
            "min_pass_at_1_pct": 100.0,
            "max_pass_at_1_pct": 100.0
        }]
    }"#;
    let parsed: BenchTrendReport =
        serde_json::from_str(legacy_json).expect("legacy report deserializes");
    assert_eq!(parsed.consecutive_p50_latency_increases, 0);
    assert_eq!(parsed.consecutive_transport_errors_increases, 0);
    assert_eq!(
        parsed.category_trends[0].consecutive_p95_latency_increases,
        0
    );
    assert_eq!(
        parsed.category_trends[0].consecutive_vision_tokens_increases,
        0
    );
    assert_eq!(parsed.suite_trends[0].consecutive_p95_latency_increases, 0);
    assert_eq!(
        parsed.suite_trends[0].consecutive_vision_tokens_increases,
        0
    );
    assert_eq!(
        parsed.suite_trends[0].consecutive_transport_errors_increases,
        0
    );
    let v = evaluate_bench_trend_gates(
        &parsed,
        &TrendGateThresholds {
            max_consecutive_p50_latency_increases: Some(0),
            max_consecutive_transport_errors_increases: Some(0),
            ..Default::default()
        },
    )
    .expect("eval");
    assert_eq!(v.len(), 2);
}

#[test]
fn cli_parsing_invalid_matrix_help_and_binary_failure_paths() {
    let flags = [
        "--max-consecutive-p50-latency-increases",
        "--max-consecutive-transport-errors-increases",
        "--max-category-consecutive-p95-latency-increases",
        "--max-category-consecutive-vision-tokens-increases",
        "--max-suite-consecutive-p95-latency-increases",
        "--max-suite-consecutive-vision-tokens-increases",
        "--max-suite-consecutive-transport-errors-increases",
    ];

    let mut args_trend = vec![
        "--bench-trend".to_string(),
        "a.json".to_string(),
        "b.json".to_string(),
    ];
    let mut args_dir = vec!["--bench-trend-dir".to_string(), "runs".to_string()];
    for (i, f) in flags.iter().enumerate() {
        args_trend.push((*f).to_string());
        args_trend.push((i + 1).to_string());
        args_dir.push((*f).to_string());
        args_dir.push((i + 1).to_string());
    }
    match parse_cli_args(&args_trend).expect("parse --bench-trend") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_consecutive_p50_latency_increases, Some(1));
            assert_eq!(
                opts.gates.max_consecutive_transport_errors_increases,
                Some(2)
            );
            assert_eq!(
                opts.gates.max_category_consecutive_p95_latency_increases,
                Some(3)
            );
            assert_eq!(
                opts.gates.max_category_consecutive_vision_tokens_increases,
                Some(4)
            );
            assert_eq!(
                opts.gates.max_suite_consecutive_p95_latency_increases,
                Some(5)
            );
            assert_eq!(
                opts.gates.max_suite_consecutive_vision_tokens_increases,
                Some(6)
            );
            assert_eq!(
                opts.gates.max_suite_consecutive_transport_errors_increases,
                Some(7)
            );
        }
        other => panic!("unexpected command: {other:?}"),
    }
    match parse_cli_args(&args_dir).expect("parse --bench-trend-dir") {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.max_consecutive_p50_latency_increases, Some(1));
            assert_eq!(
                opts.gates.max_consecutive_transport_errors_increases,
                Some(2)
            );
            assert_eq!(
                opts.gates.max_category_consecutive_p95_latency_increases,
                Some(3)
            );
            assert_eq!(
                opts.gates.max_category_consecutive_vision_tokens_increases,
                Some(4)
            );
            assert_eq!(
                opts.gates.max_suite_consecutive_p95_latency_increases,
                Some(5)
            );
            assert_eq!(
                opts.gates.max_suite_consecutive_vision_tokens_increases,
                Some(6)
            );
            assert_eq!(
                opts.gates.max_suite_consecutive_transport_errors_increases,
                Some(7)
            );
        }
        other => panic!("unexpected command: {other:?}"),
    }

    for f in flags {
        for bad in ["-1", "abc", "99999999999999999999999999999999"] {
            assert!(
                parse_cli_args(&[
                    "--bench-trend".into(),
                    "a.json".into(),
                    "b.json".into(),
                    f.into(),
                    bad.into()
                ])
                .is_err(),
                "{f} {bad} must fail on --bench-trend"
            );
            assert!(
                parse_cli_args(&[
                    "--bench-trend-dir".into(),
                    "runs".into(),
                    f.into(),
                    bad.into()
                ])
                .is_err(),
                "{f} {bad} must fail on --bench-trend-dir"
            );
        }
        assert!(
            parse_cli_args(&[
                "--bench-trend".into(),
                "a.json".into(),
                "b.json".into(),
                f.into()
            ])
            .is_err(),
            "{f} missing value must fail on --bench-trend"
        );
        assert!(
            parse_cli_args(&["--bench-trend-dir".into(), "runs".into(), f.into()]).is_err(),
            "{f} missing value must fail on --bench-trend-dir"
        );
        assert!(
            parse_cli_args(&[
                "--bench-trend".into(),
                "a.json".into(),
                "b.json".into(),
                f.into(),
                "1".into(),
                f.into(),
                "2".into()
            ])
            .is_err(),
            "{f} duplicate flag must fail on --bench-trend"
        );
        assert!(
            parse_cli_args(&[
                "--bench-trend-dir".into(),
                "runs".into(),
                f.into(),
                "1".into(),
                f.into(),
                "2".into()
            ])
            .is_err(),
            "{f} duplicate flag must fail on --bench-trend-dir"
        );
    }

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let help_out = Command::new(bin)
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help_out.status.success());
    let help = String::from_utf8_lossy(&help_out.stdout);
    let trend_line = help
        .lines()
        .find(|l| l.contains("--bench-trend "))
        .expect("trend usage line");
    let dir_line = help
        .lines()
        .find(|l| l.contains("--bench-trend-dir "))
        .expect("trend-dir usage line");
    for f in flags {
        assert!(trend_line.contains(f), "missing {f} on --bench-trend help");
        assert!(
            dir_line.contains(f),
            "missing {f} on --bench-trend-dir help"
        );
    }

    let dir = temp_dir("bin_fail");
    let r1 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Form,
            cat_label: "Form",
            p50_us: 100,
            p95_us: 200,
            vision_tokens: 5,
            transport_errors: 0,
        })],
        100,
        200,
    );
    let r2 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Form,
            cat_label: "Form",
            p50_us: 200,
            p95_us: 300,
            vision_tokens: 10,
            transport_errors: 1,
        })],
        200,
        300,
    );
    let p1 = write_json(&dir, "01.json", &r1);
    let p2 = write_json(&dir, "02.json", &r2);

    let expected_violations = [
        "max_consecutive_p50_latency_increases",
        "max_consecutive_transport_errors_increases",
        "max_category_consecutive_p95_latency_increases",
        "max_category_consecutive_vision_tokens_increases",
        "max_suite_consecutive_p95_latency_increases",
        "max_suite_consecutive_vision_tokens_increases",
        "max_suite_consecutive_transport_errors_increases",
    ];

    let mut dir_cmd = Command::new(bin);
    dir_cmd.arg("--bench-trend-dir").arg(&dir);
    for f in flags {
        dir_cmd.arg(f).arg("0");
    }
    let dir_out = dir_cmd.output().expect("run --bench-trend-dir binary");
    assert!(
        !dir_out.status.success(),
        "expected --bench-trend-dir gate failure"
    );
    let dir_stderr = String::from_utf8_lossy(&dir_out.stderr);
    for expected in expected_violations {
        assert!(
            dir_stderr.contains(expected),
            "missing {expected} in --bench-trend-dir stderr: {dir_stderr}"
        );
    }

    let mut trend_cmd = Command::new(bin);
    trend_cmd.arg("--bench-trend").arg(&p1).arg(&p2);
    for f in flags {
        trend_cmd.arg(f).arg("0");
    }
    let trend_out = trend_cmd.output().expect("run --bench-trend binary");
    assert!(
        !trend_out.status.success(),
        "expected --bench-trend gate failure"
    );
    let trend_stderr = String::from_utf8_lossy(&trend_out.stderr);
    for expected in expected_violations {
        assert!(
            trend_stderr.contains(expected),
            "missing {expected} in --bench-trend stderr: {trend_stderr}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn increase_streaks_reset_on_decrease_and_restart_after_dip() {
    let dir = temp_dir("decrease_reset");
    let r1 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Work,
            cat_label: "Work",
            p50_us: 100,
            p95_us: 200,
            vision_tokens: 10,
            transport_errors: 1,
        })],
        100,
        200,
    );
    let r2 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Work,
            cat_label: "Work",
            p50_us: 200,
            p95_us: 300,
            vision_tokens: 20,
            transport_errors: 3,
        })],
        200,
        300,
    );
    let r3 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Work,
            cat_label: "Work",
            p50_us: 150,
            p95_us: 250,
            vision_tokens: 15,
            transport_errors: 2,
        })],
        150,
        250,
    );
    let r4 = make_pack_report(
        vec![make_suite_report(&SuiteSpec {
            name: "alpha",
            category: BenchCategory::Work,
            cat_label: "Work",
            p50_us: 180,
            p95_us: 280,
            vision_tokens: 18,
            transport_errors: 4,
        })],
        180,
        280,
    );

    let p1 = write_json(&dir, "01.json", &r1);
    let p2 = write_json(&dir, "02.json", &r2);
    let p3 = write_json(&dir, "03.json", &r3);
    let p4 = write_json(&dir, "04.json", &r4);

    // 100 -> 200 -> 150 (dip resets all 7 increase streaks to 0)
    let dip = analyze_bench_trend_files(&[p1.as_path(), p2.as_path(), p3.as_path()])
        .expect("analyze dip trend");
    assert_eq!(dip.consecutive_p50_latency_increases, 0);
    assert_eq!(dip.consecutive_transport_errors_increases, 0);
    assert_eq!(dip.category_trends[0].consecutive_p95_latency_increases, 0);
    assert_eq!(
        dip.category_trends[0].consecutive_vision_tokens_increases,
        0
    );
    assert_eq!(dip.suite_trends[0].consecutive_p95_latency_increases, 0);
    assert_eq!(dip.suite_trends[0].consecutive_vision_tokens_increases, 0);
    assert_eq!(
        dip.suite_trends[0].consecutive_transport_errors_increases,
        0
    );

    // 100 -> 200 -> 150 -> 180 (restarts from 0 to 1 after the dip)
    let restart =
        analyze_bench_trend_files(&[p1.as_path(), p2.as_path(), p3.as_path(), p4.as_path()])
            .expect("analyze restart trend");
    assert_eq!(restart.consecutive_p50_latency_increases, 1);
    assert_eq!(restart.consecutive_transport_errors_increases, 1);
    assert_eq!(
        restart.category_trends[0].consecutive_p95_latency_increases,
        1
    );
    assert_eq!(
        restart.category_trends[0].consecutive_vision_tokens_increases,
        1
    );
    assert_eq!(restart.suite_trends[0].consecutive_p95_latency_increases, 1);
    assert_eq!(
        restart.suite_trends[0].consecutive_vision_tokens_increases,
        1
    );
    assert_eq!(
        restart.suite_trends[0].consecutive_transport_errors_increases,
        1
    );

    let _ = fs::remove_dir_all(&dir);
}
