use computer_use_jarvis::bench_diff::{BenchDiffError, MAX_THRESHOLDS_FILE_BYTES};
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
    let dir = std::env::temp_dir().join(format!("jarvis_s30_{prefix}_{pid}_{id}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_parses_trend_policy_and_category_drop_flags_and_rejects_invalid() {
    let args: Vec<String> = [
        "--bench-trend-dir",
        "history",
        "--trend-policy",
        "baselines/trend_policy.json",
        "--max-category-pass-at-1-drop",
        "2.5",
        "--max-category-pass-all-drop",
        "5.0",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&args).expect("valid --bench-trend-dir with policy & cat gates") {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(
                opts.trend_policy_path.as_deref(),
                Some("baselines/trend_policy.json")
            );
            assert_eq!(opts.gates.max_category_pass_at_1_drop_pp, Some(2.5));
            assert_eq!(opts.gates.max_category_pass_all_drop_pp, Some(5.0));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    let trend_args: Vec<String> = [
        "--bench-trend",
        "r1.json",
        "r2.json",
        "--trend-policy",
        "baselines/trend_policy.json",
        "--max-category-pass-at-1-drop",
        "0.0",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&trend_args).expect("valid --bench-trend with policy") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(
                opts.trend_policy_path.as_deref(),
                Some("baselines/trend_policy.json")
            );
            assert_eq!(opts.gates.max_category_pass_at_1_drop_pp, Some(0.0));
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    for bad in [
        vec!["--bench-trend-dir", "dir", "--trend-policy"],
        vec!["--bench-trend-dir", "dir", "--trend-policy", ""],
        vec!["--bench-trend-dir", "dir", "--trend-policy", "--json"],
        vec![
            "--bench-trend-dir",
            "dir",
            "--trend-policy",
            "a.json",
            "--trend-policy",
            "b.json",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--trend-policy",
            "same.json",
            "--out",
            "same.json",
        ],
        vec![
            "--bench-trend",
            "r1.json",
            "r2.json",
            "--trend-policy",
            "same.json",
            "--out",
            "same.json",
        ],
        vec!["--bench-trend-dir", "dir", "--max-category-pass-at-1-drop"],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-pass-at-1-drop",
            "-0.5",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-pass-at-1-drop",
            "100.5",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-pass-at-1-drop",
            "NaN",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-pass-at-1-drop",
            "1",
            "--max-category-pass-at-1-drop",
            "2",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-pass-all-drop",
            "inf",
        ],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-category-pass-all-drop",
            "1",
            "--max-category-pass-all-drop",
            "2",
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
fn load_trend_policy_and_layer_cli_overrides_and_reject_unknown_fields() {
    let checked_in =
        load_trend_gate_thresholds_file(std::path::Path::new("baselines/trend_policy.json"))
            .expect("load checked-in trend_policy.json");
    assert_eq!(checked_in.max_flaky_tasks, Some(0));
    assert_eq!(checked_in.max_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(checked_in.max_pass_all_drop_pp, Some(0.0));
    assert_eq!(checked_in.max_p95_ratio, Some(1.5));
    assert_eq!(checked_in.max_category_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(checked_in.max_category_pass_all_drop_pp, Some(0.0));

    // CLI override layers selectively over policy file
    let overrides = TrendGateThresholds {
        max_flaky_tasks: Some(2),
        max_p95_ratio: Some(3.0),
        max_category_pass_at_1_drop_pp: Some(15.0),
        ..Default::default()
    };
    let effective = resolve_effective_trend_gates(Some(&checked_in), &overrides)
        .expect("resolve effective trend gates");
    assert_eq!(effective.max_flaky_tasks, Some(2));
    assert_eq!(effective.max_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(effective.max_pass_all_drop_pp, Some(0.0));
    assert_eq!(effective.max_p95_ratio, Some(3.0));
    assert_eq!(effective.max_category_pass_at_1_drop_pp, Some(15.0));
    assert_eq!(effective.max_category_pass_all_drop_pp, Some(0.0));

    // Unknown fields fail closed
    let dir = unique_temp_dir("policy");
    let bad_field = dir.join("bad_field.json");
    fs::write(&bad_field, r#"{"max_flaky_tasks": 0, "typo_gate": 1}"#).unwrap();
    assert!(matches!(
        load_trend_gate_thresholds_file(&bad_field),
        Err(BenchDiffError::InvalidJson(_))
    ));

    // Invalid threshold range fails closed
    let bad_range = dir.join("bad_range.json");
    fs::write(&bad_range, r#"{"max_category_pass_at_1_drop_pp": 120.0}"#).unwrap();
    assert!(matches!(
        load_trend_gate_thresholds_file(&bad_range),
        Err(BenchDiffError::InvalidThreshold(_))
    ));

    // Oversized policy file (> MAX_THRESHOLDS_FILE_BYTES = 64 KiB) fails closed
    let oversized = dir.join("oversized_policy.json");
    let mut big_json = String::from("{");
    big_json.push_str(&" ".repeat((MAX_THRESHOLDS_FILE_BYTES as usize) + 16));
    big_json.push('}');
    fs::write(&oversized, big_json).unwrap();
    assert!(matches!(
        load_trend_gate_thresholds_file(&oversized),
        Err(BenchDiffError::FileTooLarge {
            limit_bytes,
            ..
        }) if limit_bytes == MAX_THRESHOLDS_FILE_BYTES
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn category_trends_catch_masked_category_drift_and_render_sanitized_markdown() {
    let dir = unique_temp_dir("cat_drift");
    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    let r1 = base_pack.clone();
    let mut r2 = base_pack.clone();
    // Degrade 1 task in one category so overall drop is small (~4.2pp) while that category drops sharply
    let target_cat = format!("{:?}", r2.suites[0].results[0].category);
    r2.suites[0].results[0].pass_at_1 = false;
    r2.suites[0].results[0].pass_all = false;
    r2.suites[0].pass_at_1_count = r2.suites[0].pass_at_1_count.saturating_sub(1);
    r2.suites[0].pass_at_1_pct =
        (r2.suites[0].pass_at_1_count as f64 / r2.suites[0].total_tasks as f64) * 100.0;
    r2.suites[0].pass_all_count = r2.suites[0].pass_all_count.saturating_sub(1);
    r2.suites[0].pass_all_pct =
        (r2.suites[0].pass_all_count as f64 / r2.suites[0].total_tasks as f64) * 100.0;
    r2.suites[0].category_breakdown.clear();
    r2.overall_pass_at_1_count = r2.overall_pass_at_1_count.saturating_sub(1);
    r2.overall_pass_at_1_pct = (r2.overall_pass_at_1_count as f64 / r2.total_tasks as f64) * 100.0;
    r2.overall_pass_all_count = r2.overall_pass_all_count.saturating_sub(1);
    r2.overall_pass_all_pct = (r2.overall_pass_all_count as f64 / r2.total_tasks as f64) * 100.0;
    r2.category_breakdown.clear();

    let r1_path = dir.join("r1.json");
    let r2_path = dir.join("r2.json");
    fs::write(&r1_path, serde_json::to_string_pretty(&r1).unwrap()).unwrap();
    fs::write(&r2_path, serde_json::to_string_pretty(&r2).unwrap()).unwrap();

    let trend = analyze_bench_trend_files(&[r1_path.as_path(), r2_path.as_path()])
        .expect("analyze category trend");
    assert!(!trend.category_trends.is_empty());
    let cat_row = trend
        .category_trends
        .iter()
        .find(|c| c.category == target_cat)
        .expect("target category present");
    assert_eq!(cat_row.runs_observed, 2);
    assert!(cat_row.pass_at_1_delta_pp < -10.0, "row={cat_row:?}");
    assert!(cat_row.pass_all_delta_pp < -10.0, "row={cat_row:?}");

    // Overall gate relaxed (10pp), category gates strict (5pp) -> catches masked category drift!
    let masked_gates = TrendGateThresholds {
        max_pass_at_1_drop_pp: Some(10.0),
        max_pass_all_drop_pp: Some(10.0),
        max_category_pass_at_1_drop_pp: Some(5.0),
        max_category_pass_all_drop_pp: Some(5.0),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&trend, &masked_gates).expect("eval cat gates");
    assert_eq!(violations.len(), 2, "violations={violations:?}");
    assert!(violations.iter().all(|v| v.contains(&target_cat)));

    // Markdown includes sanitized Category Trends table
    let md = render_bench_trend_markdown(&trend);
    assert!(md.contains("### Category Trends"), "md={md}");
    assert!(md.contains(&target_cat), "md={md}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_bench_trend_policy_enforces_and_cli_override_relaxes_and_blocks_collision() {
    let dir = unique_temp_dir("bin_policy");
    let history = dir.join("history");
    fs::create_dir_all(&history).unwrap();
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    let mut r1 = base_pack.clone();
    r1.p95_latency_us = 100;
    let mut r2 = r1.clone();
    r2.p95_latency_us = 200; // 2.0x exceeds checked-in trend_policy.json (1.5x)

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

    // 1. Checked-in policy fails on 2.0x p95 latency ratio
    let fail_policy = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
        ])
        .output()
        .expect("run with checked-in trend policy");
    assert_eq!(fail_policy.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&fail_policy.stderr).contains("drift:"),
        "stderr={}",
        String::from_utf8_lossy(&fail_policy.stderr)
    );

    // 2. CLI override --max-p95-ratio 2.5 relaxes policy and exits 0 with JSON category_trends
    let relaxed = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--trend-policy",
            "baselines/trend_policy.json",
            "--max-p95-ratio",
            "2.5",
            "--json",
        ])
        .output()
        .expect("run with CLI override");
    assert!(
        relaxed.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&relaxed.stderr)
    );
    let parsed: BenchTrendReport =
        serde_json::from_slice(&relaxed.stdout).expect("parse trend JSON");
    assert!(!parsed.category_trends.is_empty());

    // 3. Collision between --out and --trend-policy fails closed without overwriting policy
    let custom_policy = dir.join("custom_policy.json");
    let policy_bytes = fs::read("baselines/trend_policy.json").unwrap();
    fs::write(&custom_policy, &policy_bytes).unwrap();
    let collide = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--trend-policy",
            custom_policy.to_str().unwrap(),
            "--out",
            custom_policy.to_str().unwrap(),
        ])
        .output()
        .expect("run colliding --out and --trend-policy");
    assert_eq!(collide.status.code(), Some(1));
    assert_eq!(fs::read(&custom_policy).unwrap(), policy_bytes);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn suite_three_run_category_trends_single_run_gate_skip_legacy_json_and_eps_boundary() {
    let dir = unique_temp_dir("suite_cat_edge");
    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    // 1. BenchArtifactKind::Suite 3-run non-monotonic trajectory (100% -> 0% -> 50% or similar)
    let base_suite = base_pack.suites[0].clone();
    let target_cat = format!("{:?}", base_suite.results[0].category);

    let mut s1 = base_suite.clone();
    s1.category_breakdown.clear();
    let mut s2 = base_suite.clone();
    for res in &mut s2.results {
        if format!("{:?}", res.category) == target_cat {
            res.pass_at_1 = false;
            res.pass_all = false;
        }
    }
    s2.pass_at_1_count = s2.results.iter().filter(|r| r.pass_at_1).count();
    s2.pass_at_1_pct = (s2.pass_at_1_count as f64 / s2.total_tasks as f64) * 100.0;
    s2.pass_all_count = s2.results.iter().filter(|r| r.pass_all).count();
    s2.pass_all_pct = (s2.pass_all_count as f64 / s2.total_tasks as f64) * 100.0;
    s2.category_breakdown.clear();

    let mut s3 = base_suite.clone();
    if let Some(first_in_cat) = s3
        .results
        .iter_mut()
        .find(|r| format!("{:?}", r.category) == target_cat)
    {
        first_in_cat.pass_at_1 = false;
        first_in_cat.pass_all = false;
    }
    s3.pass_at_1_count = s3.results.iter().filter(|r| r.pass_at_1).count();
    s3.pass_at_1_pct = (s3.pass_at_1_count as f64 / s3.total_tasks as f64) * 100.0;
    s3.pass_all_count = s3.results.iter().filter(|r| r.pass_all).count();
    s3.pass_all_pct = (s3.pass_all_count as f64 / s3.total_tasks as f64) * 100.0;
    s3.category_breakdown.clear();

    let p1 = dir.join("s1.json");
    let p2 = dir.join("s2.json");
    let p3 = dir.join("s3.json");
    fs::write(&p1, serde_json::to_string_pretty(&s1).unwrap()).unwrap();
    fs::write(&p2, serde_json::to_string_pretty(&s2).unwrap()).unwrap();
    fs::write(&p3, serde_json::to_string_pretty(&s3).unwrap()).unwrap();

    let trend = analyze_bench_trend_files(&[p1.as_path(), p2.as_path(), p3.as_path()])
        .expect("analyze 3-run suite trend");
    let cat_row = trend
        .category_trends
        .iter()
        .find(|c| c.category == target_cat)
        .expect("suite category trend present");
    assert_eq!(cat_row.runs_observed, 3);
    assert!((cat_row.min_pass_at_1_pct - 0.0).abs() < 1e-6);
    assert!((cat_row.max_pass_at_1_pct - 100.0).abs() < 1e-6);
    assert!(cat_row.latest_pass_at_1_pct > cat_row.min_pass_at_1_pct);
    assert!(cat_row.latest_pass_at_1_pct < cat_row.max_pass_at_1_pct);

    // 2. Legacy BenchTrendReport JSON lacking `category_trends` deserializes cleanly via #[serde(default)]
    let mut legacy_val = serde_json::to_value(&trend).unwrap();
    legacy_val
        .as_object_mut()
        .unwrap()
        .remove("category_trends");
    let legacy_trend: BenchTrendReport =
        serde_json::from_value(legacy_val).expect("deserialize legacy trend report");
    assert!(legacy_trend.category_trends.is_empty());

    // 3. Single-run category (runs_observed == 1) is ignored by category drop gates
    let mut synth = legacy_trend.clone();
    synth.category_trends = vec![TrendCategorySummary {
        category: "SingleRunOnly".to_string(),
        runs_observed: 1,
        first_pass_at_1_pct: 100.0,
        latest_pass_at_1_pct: 0.0,
        pass_at_1_delta_pp: -100.0,
        min_pass_at_1_pct: 0.0,
        max_pass_at_1_pct: 100.0,
        first_pass_all_pct: 100.0,
        latest_pass_all_pct: 0.0,
        pass_all_delta_pp: -100.0,
        ..Default::default()
    }];
    let strict_cat_gates = TrendGateThresholds {
        max_category_pass_at_1_drop_pp: Some(0.0),
        max_category_pass_all_drop_pp: Some(0.0),
        ..Default::default()
    };
    let single_run_violations =
        evaluate_bench_trend_gates(&synth, &strict_cat_gates).expect("eval single-run skip");
    assert!(
        single_run_violations.is_empty(),
        "single-run category should be skipped: {single_run_violations:?}"
    );

    // 4. Category gate TREND_FLOAT_EPS boundary (within 0.5*eps passes; beyond 2.0*eps fails)
    let limit = 5.0;
    let eps_gates = TrendGateThresholds {
        max_category_pass_at_1_drop_pp: Some(limit),
        max_category_pass_all_drop_pp: Some(limit),
        ..Default::default()
    };
    synth.category_trends[0].runs_observed = 2;
    synth.category_trends[0].pass_at_1_delta_pp = -(limit + 0.5 * TREND_FLOAT_EPS);
    synth.category_trends[0].pass_all_delta_pp = -(limit + 0.5 * TREND_FLOAT_EPS);
    assert!(
        evaluate_bench_trend_gates(&synth, &eps_gates)
            .expect("within eps")
            .is_empty()
    );

    synth.category_trends[0].pass_at_1_delta_pp = -(limit + 2.0 * TREND_FLOAT_EPS);
    synth.category_trends[0].pass_all_delta_pp = -(limit + 2.0 * TREND_FLOAT_EPS);
    let eps_violations = evaluate_bench_trend_gates(&synth, &eps_gates).expect("beyond eps");
    assert_eq!(eps_violations.len(), 2, "eps_violations={eps_violations:?}");

    let _ = fs::remove_dir_all(&dir);
}
