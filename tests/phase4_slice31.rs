use computer_use_jarvis::bench_diff::BenchDiffError;
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendReport, TREND_FLOAT_EPS, TrendCategorySummary, TrendGateThresholds,
    analyze_bench_trend_files, evaluate_bench_trend_gates, load_trend_gate_thresholds_file,
    render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis_s31_{prefix}_{pid}_{id}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_parses_trend_vision_and_category_latency_vision_flags_and_rejects_invalid() {
    let args: Vec<String> = [
        "--bench-trend-dir",
        "history",
        "--max-vision-increase",
        "0",
        "--max-category-p95-ratio",
        "1.75",
        "--max-category-vision-increase",
        "10",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&args).expect("valid --bench-trend-dir latency/vision flags") {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.gates.max_vision_tokens_increase, Some(0));
            assert_eq!(opts.gates.max_category_p95_ratio, Some(1.75));
            assert_eq!(opts.gates.max_category_vision_tokens_increase, Some(10));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    let trend_args: Vec<String> = [
        "--bench-trend",
        "r1.json",
        "r2.json",
        "--max-vision-increase",
        "5",
        "--max-category-p95-ratio",
        "2.0",
        "--max-category-vision-increase",
        "0",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&trend_args).expect("valid --bench-trend latency/vision flags") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_vision_tokens_increase, Some(5));
            assert_eq!(opts.gates.max_category_p95_ratio, Some(2.0));
            assert_eq!(opts.gates.max_category_vision_tokens_increase, Some(0));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    for bad in [
        vec!["--bench-trend-dir", "dir", "--max-vision-increase"],
        vec!["--bench-trend-dir", "dir", "--max-vision-increase", "-1"],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-vision-increase",
            "1",
            "--max-vision-increase",
            "2",
        ],
        vec!["--bench-trend-dir", "dir", "--max-category-p95-ratio"],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-p95-ratio",
            "0.5",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-p95-ratio",
            "NaN",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-p95-ratio",
            "inf",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-p95-ratio",
            "1.5",
            "--max-category-p95-ratio",
            "2.0",
        ],
        vec!["--bench-trend-dir", "dir", "--max-category-vision-increase"],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-vision-increase",
            "-5",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-vision-increase",
            "0",
            "--max-category-vision-increase",
            "1",
        ],
    ] {
        let argv: Vec<String> = bad.into_iter().map(String::from).collect();
        assert!(
            parse_cli_args(&argv).is_err(),
            "expected error for argv={argv:?}"
        );
    }
}

#[test]
fn trend_policy_loads_and_layers_vision_and_category_latency_vision_gates() {
    let checked_in =
        load_trend_gate_thresholds_file(std::path::Path::new("baselines/trend_policy.json"))
            .expect("load checked-in trend_policy.json");
    assert_eq!(checked_in.max_vision_tokens_increase, Some(0));
    assert_eq!(checked_in.max_category_p95_ratio, Some(1.5));
    assert_eq!(checked_in.max_category_vision_tokens_increase, Some(0));

    let overrides = TrendGateThresholds {
        max_vision_tokens_increase: Some(25),
        max_category_p95_ratio: Some(2.5),
        max_category_vision_tokens_increase: Some(10),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&checked_in), &overrides)
        .expect("resolve layered gates");
    assert_eq!(effective.max_vision_tokens_increase, Some(25));
    assert_eq!(effective.max_category_p95_ratio, Some(2.5));
    assert_eq!(effective.max_category_vision_tokens_increase, Some(10));
    assert_eq!(effective.max_flaky_tasks, Some(0));

    let dir = unique_temp_dir("policy_range");
    let bad_ratio = dir.join("bad_ratio.json");
    fs::write(&bad_ratio, r#"{"max_category_p95_ratio": 0.75}"#).unwrap();
    assert!(matches!(
        load_trend_gate_thresholds_file(&bad_ratio),
        Err(BenchDiffError::InvalidThreshold(_))
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn category_trends_track_p95_latency_and_vision_tokens_and_catch_masked_regressions() {
    let dir = unique_temp_dir("cat_lat_vis");
    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    let mut r1 = base_pack.clone();
    let target_cat = format!("{:?}", r1.suites[0].results[0].category);
    for suite in &mut r1.suites {
        for res in &mut suite.results {
            res.p95_latency_us = 100;
            res.vision_tokens = 0;
        }
        suite.p95_latency_us = 100;
        suite.total_vision_tokens = 0;
        for row in &mut suite.category_breakdown {
            row.p95_latency_us = 100;
            row.vision_tokens = 0;
        }
    }
    r1.p95_latency_us = 100;
    r1.total_vision_tokens = 0;
    for row in &mut r1.category_breakdown {
        row.p95_latency_us = 100;
        row.vision_tokens = 0;
    }

    let mut r2 = r1.clone();
    // Degrade latency & vision tokens in target_cat only; keep overall p95 at 120us (1.2x <= 2.0x)
    let mut added_vision = 0u64;
    for suite in &mut r2.suites {
        let mut suite_vision = 0u64;
        for res in &mut suite.results {
            if format!("{:?}", res.category) == target_cat {
                res.p95_latency_us = 300;
                res.vision_tokens = 25;
                suite_vision += u64::from(res.vision_tokens) * u64::from(res.total_trials);
            }
        }
        suite.total_vision_tokens = suite_vision;
        added_vision += suite_vision;
        for row in &mut suite.category_breakdown {
            if row.label == target_cat {
                row.p95_latency_us = 300;
                row.vision_tokens = suite_vision;
            }
        }
    }
    r2.p95_latency_us = 120;
    r2.total_vision_tokens = added_vision;
    for row in &mut r2.category_breakdown {
        if row.label == target_cat {
            row.p95_latency_us = 300;
            row.vision_tokens = added_vision;
        }
    }

    let p1 = dir.join("r1.json");
    let p2 = dir.join("r2.json");
    fs::write(&p1, serde_json::to_string_pretty(&r1).unwrap()).unwrap();
    fs::write(&p2, serde_json::to_string_pretty(&r2).unwrap()).unwrap();

    let trend = analyze_bench_trend_files(&[p1.as_path(), p2.as_path()])
        .expect("analyze latency/vision category trend");
    let cat_row = trend
        .category_trends
        .iter()
        .find(|c| c.category == target_cat)
        .expect("target category present");
    assert_eq!(cat_row.first_p95_latency_us, 100);
    assert_eq!(cat_row.latest_p95_latency_us, 300);
    assert_eq!(cat_row.p95_latency_delta_us, 200);
    assert_eq!(cat_row.first_vision_tokens, 0);
    assert_eq!(cat_row.latest_vision_tokens, added_vision);
    assert_eq!(cat_row.vision_tokens_delta, added_vision as i64);

    // Overall p95 gate relaxed (2.0x), overall vision gate strict (0), category gates strict (1.5x, 0)
    let gates = TrendGateThresholds {
        max_p95_ratio: Some(2.0),
        max_vision_tokens_increase: Some(0),
        max_category_p95_ratio: Some(1.5),
        max_category_vision_tokens_increase: Some(0),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&trend, &gates).expect("eval gates");
    assert_eq!(violations.len(), 3, "violations={violations:?}");
    assert!(violations.iter().any(|v| v.contains("vision tokens")));
    assert!(
        violations
            .iter()
            .any(|v| v.contains(&target_cat) && v.contains("p95 latency"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains(&target_cat) && v.contains("vision tokens"))
    );

    // Markdown includes p95 Δ and Vision Δ in Category Trends
    let md = render_bench_trend_markdown(&trend);
    assert!(md.contains("p95 Δ"), "md={md}");
    assert!(md.contains("Vision Δ"), "md={md}");
    assert!(md.contains("+200us"), "md={md}");

    // Legacy JSON lacking the 6 new TrendCategorySummary fields deserializes via #[serde(default)]
    let mut legacy_val = serde_json::to_value(&trend).unwrap();
    if let Some(arr) = legacy_val
        .get_mut("category_trends")
        .and_then(|v| v.as_array_mut())
    {
        for item in arr {
            if let Some(obj) = item.as_object_mut() {
                obj.remove("first_p95_latency_us");
                obj.remove("latest_p95_latency_us");
                obj.remove("p95_latency_delta_us");
                obj.remove("first_vision_tokens");
                obj.remove("latest_vision_tokens");
                obj.remove("vision_tokens_delta");
            }
        }
    }
    let legacy_report: BenchTrendReport =
        serde_json::from_value(legacy_val).expect("deserialize legacy category_trends");
    assert_eq!(legacy_report.category_trends[0].first_p95_latency_us, 0);
    assert_eq!(legacy_report.category_trends[0].latest_vision_tokens, 0);

    // Synthetic edge cases: 0us -> >0us fail-closed, single-run skip, TREND_FLOAT_EPS boundary
    let mut synth = trend.clone();
    synth.vision_tokens_delta = 0;
    synth.category_trends = vec![TrendCategorySummary {
        category: "ZeroBase".to_string(),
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
        latest_p95_latency_us: 5,
        p95_latency_delta_us: 5,
        first_vision_tokens: 0,
        latest_vision_tokens: 10,
        vision_tokens_delta: 10,
    }];
    let zero_v = evaluate_bench_trend_gates(
        &synth,
        &TrendGateThresholds {
            max_category_p95_ratio: Some(2.0),
            max_category_vision_tokens_increase: Some(0),
            ..Default::default()
        },
    )
    .expect("eval 0us->5us");
    assert_eq!(zero_v.len(), 2, "zero_v={zero_v:?}");

    // Single-run category ignored by latency/vision gates
    synth.category_trends[0].runs_observed = 1;
    assert!(
        evaluate_bench_trend_gates(
            &synth,
            &TrendGateThresholds {
                max_category_p95_ratio: Some(1.0),
                max_category_vision_tokens_increase: Some(0),
                ..Default::default()
            }
        )
        .expect("single-run skip")
        .is_empty()
    );

    // TREND_FLOAT_EPS boundary on max_category_p95_ratio (1_000_000 -> 1_500_000 = 1.5x)
    synth.category_trends[0].runs_observed = 2;
    synth.category_trends[0].first_p95_latency_us = 1_000_000;
    synth.category_trends[0].latest_p95_latency_us = 1_500_000;
    assert!(
        evaluate_bench_trend_gates(
            &synth,
            &TrendGateThresholds {
                max_category_p95_ratio: Some(1.5 - 0.5 * TREND_FLOAT_EPS),
                ..Default::default()
            }
        )
        .expect("within eps")
        .is_empty()
    );
    assert_eq!(
        evaluate_bench_trend_gates(
            &synth,
            &TrendGateThresholds {
                max_category_p95_ratio: Some(1.5 - 2.0 * TREND_FLOAT_EPS),
                ..Default::default()
            }
        )
        .expect("beyond eps")
        .len(),
        1
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_cli_enforces_trend_policy_vision_and_category_latency_gates_and_ci_has_trend_smoke() {
    let dir = unique_temp_dir("bin_lat_vis");
    let history = dir.join("history");
    fs::create_dir_all(&history).unwrap();
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    let mut r1 = base_pack.clone();
    let target_cat = format!("{:?}", r1.suites[0].results[0].category);
    for suite in &mut r1.suites {
        for res in &mut suite.results {
            res.p95_latency_us = 100;
            res.vision_tokens = 0;
        }
        suite.p95_latency_us = 100;
        suite.total_vision_tokens = 0;
        for row in &mut suite.category_breakdown {
            row.p95_latency_us = 100;
            row.vision_tokens = 0;
        }
    }
    r1.p95_latency_us = 100;
    r1.total_vision_tokens = 0;
    for row in &mut r1.category_breakdown {
        row.p95_latency_us = 100;
        row.vision_tokens = 0;
    }

    let mut r2 = r1.clone();
    let mut added_vision = 0u64;
    for suite in &mut r2.suites {
        let mut suite_vision = 0u64;
        for res in &mut suite.results {
            if format!("{:?}", res.category) == target_cat {
                res.p95_latency_us = 250; // 2.5x > 1.5x policy
                res.vision_tokens = 10;
                suite_vision += u64::from(res.vision_tokens) * u64::from(res.total_trials);
            }
        }
        suite.total_vision_tokens = suite_vision;
        added_vision += suite_vision;
        for row in &mut suite.category_breakdown {
            if row.label == target_cat {
                row.p95_latency_us = 250;
                row.vision_tokens = suite_vision;
            }
        }
    }
    r2.p95_latency_us = 110;
    r2.total_vision_tokens = added_vision;
    for row in &mut r2.category_breakdown {
        if row.label == target_cat {
            row.p95_latency_us = 250;
            row.vision_tokens = added_vision;
        }
    }

    fs::write(
        history.join("01.json"),
        serde_json::to_string_pretty(&r1).unwrap(),
    )
    .unwrap();
    fs::write(
        history.join("02.json"),
        serde_json::to_string_pretty(&r2).unwrap(),
    )
    .unwrap();

    // 1. Checked-in policy fails on masked category p95 + vision drift
    let fail = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
        ])
        .output()
        .expect("run failing trend policy");
    assert_eq!(fail.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&fail.stderr);
    assert!(stderr.contains("vision tokens"), "stderr={stderr}");
    assert!(stderr.contains("p95 latency"), "stderr={stderr}");

    // 2. CLI overrides relax all three gates and exit 0
    let pass = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
            "--max-vision-increase",
            &added_vision.to_string(),
            "--max-category-p95-ratio",
            "3.0",
            "--max-category-vision-increase",
            &added_vision.to_string(),
            "--json",
        ])
        .output()
        .expect("run relaxed trend policy");
    assert!(
        pass.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&pass.stderr)
    );
    let parsed: BenchTrendReport = serde_json::from_slice(&pass.stdout).expect("parse trend JSON");
    assert!(
        parsed
            .category_trends
            .iter()
            .any(|c| c.category == target_cat && c.p95_latency_delta_us == 150)
    );

    // 3. CI workflow actively exercises --bench-trend with --trend-policy baselines/trend_policy.json
    let ci_yml = fs::read_to_string(".github/workflows/ci.yml").expect("read ci.yml");
    assert!(
        ci_yml.contains("--bench-trend") && ci_yml.contains("baselines/trend_policy.json"),
        "ci.yml should enforce --trend-policy smoke gate"
    );

    let _ = fs::remove_dir_all(&dir);
}
