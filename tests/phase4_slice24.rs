use std::path::PathBuf;
use std::process::Command;

use computer_use_jarvis::bench_diff::{RegressionThresholds, compare_bench_reports};
use computer_use_jarvis::bench_live::{load_external_bench_file, run_external_bench_suite};
use computer_use_jarvis::bench_pack::{
    compare_bench_pack_reports, load_bench_pack_report_file, run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};

#[test]
fn cli_parses_category_p95_ratio_and_vision_increase_and_rejects_invalid() {
    let live = parse_cli_args(&[
        "--bench-live".to_string(),
        "suites/realtime_bench_15.jsonl".to_string(),
        "--compare-baseline".to_string(),
        "base.json".to_string(),
        "--max-category-p95-ratio".to_string(),
        "2.5".to_string(),
        "--max-category-vision-increase".to_string(),
        "10".to_string(),
    ])
    .expect("live flags");
    match live {
        CliCommand::BenchLive(opts) => {
            assert_eq!(opts.thresholds.max_category_p95_latency_ratio, Some(2.5));
            assert_eq!(opts.thresholds.max_category_vision_token_increase, Some(10));
        }
        other => panic!("expected BenchLive, got {other:?}"),
    }

    let pack = parse_cli_args(&[
        "--bench-pack".to_string(),
        "suites".to_string(),
        "--compare-baseline".to_string(),
        "baselines/replay_pack_t2.json".to_string(),
        "--max-category-p95-ratio".to_string(),
        "1.0".to_string(),
        "--max-category-vision-increase".to_string(),
        "0".to_string(),
    ])
    .expect("pack flags");
    match pack {
        CliCommand::BenchPack(opts) => {
            assert_eq!(opts.thresholds.max_category_p95_latency_ratio, Some(1.0));
            assert_eq!(opts.thresholds.max_category_vision_token_increase, Some(0));
        }
        other => panic!("expected BenchPack, got {other:?}"),
    }

    for bad in [
        vec!["--bench-pack", "suites", "--max-category-p95-ratio", "1.5"],
        vec![
            "--bench-pack",
            "suites",
            "--max-category-vision-increase",
            "0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-p95-ratio",
            "1.5",
            "--max-category-p95-ratio",
            "2.0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-vision-increase",
            "0",
            "--max-category-vision-increase",
            "1",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-p95-ratio",
            "0.99",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-p95-ratio",
            "NaN",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-p95-ratio",
            "inf",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-vision-increase",
            "-1",
        ],
    ] {
        let args: Vec<String> = bad.into_iter().map(str::to_string).collect();
        assert!(parse_cli_args(&args).is_err(), "should reject {args:?}");
    }

    for flag in ["--max-category-p95-ratio", "--max-category-vision-increase"] {
        let err = parse_cli_args(&[
            "--bench-pack".to_string(),
            "suites".to_string(),
            "--compare-baseline".to_string(),
            "b.json".to_string(),
            flag.to_string(),
            "bad\x1b[31m\u{202E}val".to_string(),
        ])
        .expect_err("non-numeric should fail");
        let msg = err.to_string();
        assert!(
            !msg.contains('\x1b') && !msg.contains('\u{202E}'),
            "unsanitized CliError for {flag}: {msg}"
        );
    }
}

#[tokio::test]
async fn category_p95_ratio_and_vision_increase_catch_masked_regressions_and_handle_zero_baseline()
{
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15_path = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15_path).expect("load rt15");
    let mut baseline = run_external_bench_suite("realtime_bench_15.jsonl", &tasks, 2).await;

    // Set deterministic Work p95 = 100us in baseline, 250us in current (2.5x ratio),
    // while overall suite p95 stays flat (1000us -> 1000us).
    baseline.p50_latency_us = 100;
    baseline.p95_latency_us = 1000;
    for row in &mut baseline.category_breakdown {
        row.p50_latency_us = 50;
        row.p95_latency_us = 100;
    }

    let mut regressed = baseline.clone();
    let work_row = regressed
        .category_breakdown
        .iter_mut()
        .find(|r| r.label == "Work")
        .expect("Work row");
    work_row.p95_latency_us = 250;

    let diff = compare_bench_reports(
        &baseline,
        &regressed,
        &RegressionThresholds {
            max_p95_latency_ratio: Some(2.0),
            max_category_p95_latency_ratio: Some(2.0),
            ..Default::default()
        },
    )
    .expect("category p95 compare");
    assert!(diff.regressed);
    assert!(
        diff.regression_reasons
            .iter()
            .any(|r| r.contains("category Work p95 latency ratio 2.500x")),
        "expected category Work p95 regression reason, got: {:?}",
        diff.regression_reasons
    );

    // Exact boundary ratio == 2.5x must pass within FLOAT_EPS.
    let boundary = compare_bench_reports(
        &baseline,
        &regressed,
        &RegressionThresholds {
            max_category_p95_latency_ratio: Some(2.5),
            ..Default::default()
        },
    )
    .expect("boundary p95 compare");
    assert!(
        !boundary.regressed,
        "exact boundary p95 ratio should pass: {:?}",
        boundary.regression_reasons
    );

    // Zero-baseline category p95 -> nonzero current p95 must fail closed.
    let mut zero_base = baseline.clone();
    for row in &mut zero_base.category_breakdown {
        if row.label == "Work" {
            row.p50_latency_us = 0;
            row.p95_latency_us = 0;
        }
    }
    let zero_diff = compare_bench_reports(
        &zero_base,
        &regressed,
        &RegressionThresholds {
            max_category_p95_latency_ratio: Some(2.0),
            ..Default::default()
        },
    )
    .expect("zero baseline p95 compare");
    assert!(zero_diff.regressed);
    assert!(
        zero_diff
            .regression_reasons
            .iter()
            .any(|r| r.contains("category Work p95 latency regressed from 0us to 250us")),
        "expected zero-baseline category p95 reason, got: {:?}",
        zero_diff.regression_reasons
    );

    // Masked vision_tokens increase: Work gains +40 tokens while overall allows +100.
    let mut vision_curr = baseline.clone();
    let work_task = vision_curr
        .results
        .iter_mut()
        .find(|r| format!("{:?}", r.category) == "Work")
        .expect("Work task");
    work_task.vision_tokens = 20; // 20 * 2 trials = 40 tokens
    vision_curr.total_vision_tokens += 40;
    vision_curr.category_breakdown.clear();

    let vdiff = compare_bench_reports(
        &baseline,
        &vision_curr,
        &RegressionThresholds {
            max_vision_token_increase: 100,
            max_category_vision_token_increase: Some(20),
            ..Default::default()
        },
    )
    .expect("category vision compare");
    assert!(vdiff.regressed);
    assert!(
        vdiff
            .regression_reasons
            .iter()
            .any(|r| r.contains("category Work vision_tokens increased by +40")),
        "expected category Work vision regression reason, got: {:?}",
        vdiff.regression_reasons
    );

    // Validation & legacy serde defaults.
    for bad in [
        Some(0.5),
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
    ] {
        let t = RegressionThresholds {
            max_category_p95_latency_ratio: bad,
            ..Default::default()
        };
        assert!(t.validate().is_err(), "should reject {bad:?}");
    }
    let legacy: RegressionThresholds = serde_json::from_str(
        r#"{"max_pass_at_1_drop_pp":0.0,"max_pass_all_drop_pp":0.0,"max_transport_error_increase":0,"max_vision_token_increase":0}"#,
    )
    .expect("legacy thresholds");
    assert!(legacy.max_category_p95_latency_ratio.is_none());
    assert!(legacy.max_category_vision_token_increase.is_none());
}

#[tokio::test]
async fn pack_removed_suite_counts_in_total_removed_tasks_and_dedupes_category_vision_gate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let full_pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run full pack");

    // Remove entire second suite: total_removed_tasks() must include all its tasks!
    let mut one_suite = full_pack.clone();
    let removed = one_suite.suites.pop().expect("second suite");
    let expected_removed_tasks = removed.results.len();
    one_suite.suite_count = one_suite.suites.len();
    one_suite.total_tasks = one_suite.suites.iter().map(|s| s.total_tasks).sum();
    one_suite.overall_pass_at_1_count = one_suite.suites.iter().map(|s| s.pass_at_1_count).sum();
    one_suite.overall_pass_all_count = one_suite.suites.iter().map(|s| s.pass_all_count).sum();
    one_suite.overall_pass_at_1_pct =
        (one_suite.overall_pass_at_1_count as f64 / one_suite.total_tasks as f64) * 100.0;
    one_suite.overall_pass_all_pct =
        (one_suite.overall_pass_all_count as f64 / one_suite.total_tasks as f64) * 100.0;
    one_suite.total_vision_tokens = one_suite.suites.iter().map(|s| s.total_vision_tokens).sum();
    one_suite.total_safety_blocks = one_suite.suites.iter().map(|s| s.safety_blocks).sum();
    one_suite.total_mid_task_steers = one_suite.suites.iter().map(|s| s.mid_task_steers).sum();
    one_suite.total_transport_errors = one_suite.suites.iter().map(|s| s.transport_errors).sum();
    one_suite.layer_telemetry = Default::default();
    one_suite.category_breakdown.clear();

    let diff = compare_bench_pack_reports(&full_pack, &one_suite, &RegressionThresholds::default())
        .expect("removed suite pack diff");
    assert_eq!(diff.removed_suite_task_count, expected_removed_tasks);
    assert_eq!(diff.total_removed_tasks(), expected_removed_tasks);

    // Pack-level max_category_vision_token_increase catches vision spike with exactly 1 reason in disjoint pack.
    let mut vpack = full_pack.clone();
    let rt15 = vpack
        .suites
        .iter_mut()
        .find(|s| s.suite_name == "realtime_bench_15.jsonl")
        .expect("rt15");
    let work_task = rt15
        .results
        .iter_mut()
        .find(|r| format!("{:?}", r.category) == "Work")
        .expect("Work");
    work_task.vision_tokens = 15; // 15 * 2 = 30
    rt15.total_vision_tokens += 30;
    rt15.category_breakdown.clear();
    vpack.total_vision_tokens += 30;
    vpack.category_breakdown.clear();

    let vdiff = compare_bench_pack_reports(
        &full_pack,
        &vpack,
        &RegressionThresholds {
            max_vision_token_increase: 100,
            max_category_vision_token_increase: Some(10),
            ..Default::default()
        },
    )
    .expect("pack category vision diff");
    assert!(vdiff.regressed);
    let reasons: Vec<&String> = vdiff
        .regression_reasons
        .iter()
        .filter(|r| r.contains("category Work vision_tokens increased"))
        .collect();
    assert_eq!(
        reasons.len(),
        1,
        "disjoint pack should emit exactly 1 category vision reason, got: {:?}",
        vdiff.regression_reasons
    );
}

#[test]
fn cli_and_ci_enforce_category_vision_increase_gate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let baseline_path = manifest_dir.join("baselines/replay_pack_t2.json");
    let suites_dir = manifest_dir.join("suites");
    let _baseline = load_bench_pack_report_file(&baseline_path).expect("load baseline");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let ok = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            baseline_path.to_str().expect("utf8"),
            "--max-category-vision-increase",
            "0",
            "--max-category-p95-ratio",
            "100.0",
            "--fail-on-regression",
        ])
        .output()
        .expect("run pack gate");
    assert!(
        ok.status.success(),
        "pack gate failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    let ci_yml = std::fs::read_to_string(manifest_dir.join(".github/workflows/ci.yml"))
        .expect("read ci.yml");
    let policy = computer_use_jarvis::bench_diff::load_regression_thresholds_file(
        &manifest_dir.join("baselines/replay_pack_policy.json"),
    )
    .expect("load checked-in CI replay pack policy");
    assert!(
        ci_yml.contains("--thresholds-file baselines/replay_pack_policy.json")
            && policy.max_category_vision_token_increase == Some(0),
        "ci.yml policy must enforce max_category_vision_token_increase=0"
    );
}
