use std::path::PathBuf;
use std::process::Command;

use computer_use_jarvis::bench_diff::{RegressionThresholds, compare_bench_reports};
use computer_use_jarvis::bench_live::{load_external_bench_file, run_external_bench_suite};
use computer_use_jarvis::bench_pack::{
    compare_bench_pack_reports, load_bench_pack_report_file, run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};

#[test]
fn cli_parses_category_pass_all_drop_and_fail_on_removed_task_and_rejects_invalid() {
    let live = parse_cli_args(&[
        "--bench-live".to_string(),
        "suites/realtime_bench_15.jsonl".to_string(),
        "--compare-baseline".to_string(),
        "base.json".to_string(),
        "--max-category-pass-all-drop".to_string(),
        "5.0".to_string(),
        "--fail-on-removed-task".to_string(),
    ])
    .expect("live flags");
    match live {
        CliCommand::BenchLive(opts) => {
            assert_eq!(opts.thresholds.max_category_pass_all_drop_pp, Some(5.0));
            assert!(opts.thresholds.fail_on_removed_task);
        }
        other => panic!("expected BenchLive, got {other:?}"),
    }

    let pack = parse_cli_args(&[
        "--bench-pack".to_string(),
        "suites".to_string(),
        "--compare-baseline".to_string(),
        "baselines/replay_pack_t2.json".to_string(),
        "--max-category-pass-all-drop".to_string(),
        "0.0".to_string(),
        "--fail-on-removed-task".to_string(),
    ])
    .expect("pack flags");
    match pack {
        CliCommand::BenchPack(opts) => {
            assert_eq!(opts.thresholds.max_category_pass_all_drop_pp, Some(0.0));
            assert!(opts.thresholds.fail_on_removed_task);
        }
        other => panic!("expected BenchPack, got {other:?}"),
    }

    // Duplicate & missing-baseline rejections.
    for bad in [
        vec![
            "--bench-pack",
            "suites",
            "--max-category-pass-all-drop",
            "0.0",
        ],
        vec!["--bench-pack", "suites", "--fail-on-removed-task"],
        vec![
            "--bench-live",
            "suites/realtime_bench_15.jsonl",
            "--fail-on-removed-task",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-pass-all-drop",
            "0.0",
            "--max-category-pass-all-drop",
            "1.0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--fail-on-removed-task",
            "--fail-on-removed-task",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-pass-all-drop",
            "-0.5",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-pass-all-drop",
            "100.5",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-pass-all-drop",
            "NaN",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-pass-all-drop",
            "inf",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "b.json",
            "--max-category-pass-all-drop",
            "-inf",
        ],
    ] {
        let args: Vec<String> = bad.into_iter().map(str::to_string).collect();
        assert!(parse_cli_args(&args).is_err(), "should reject {args:?}");
    }

    // Hostile non-numeric CLI values must be sanitized across all numeric threshold flags.
    for flag in [
        "--max-pass-at-1-drop",
        "--max-pass-all-drop",
        "--max-category-pass-at-1-drop",
        "--max-category-pass-all-drop",
        "--max-p95-ratio",
        "--max-vision-increase",
        "--max-transport-errors",
    ] {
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
async fn category_pass_all_drop_catches_masked_flakiness_and_respects_float_eps() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15_path = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15_path).expect("load rt15");
    let baseline = run_external_bench_suite("realtime_bench_15.jsonl", &tasks, 2).await;

    // Simulate a flaky Work task: trial 1 passes (pass@1 stays 100%) while trial 2 fails
    // (passed_all_trials = false -> Work pass^2 drops from 100% to 83.33% while overall pass^2 drops 6.67pp).
    let mut flaky = baseline.clone();
    let work_task = flaky
        .results
        .iter_mut()
        .find(|r| format!("{:?}", r.category) == "Work")
        .expect("Work task");
    work_task.pass_all = false;
    work_task.passed_trials = 1;
    flaky.pass_all_count -= 1;
    flaky.pass_all_pct = (flaky.pass_all_count as f64 / flaky.total_tasks as f64) * 100.0;
    flaky.category_breakdown.clear();

    // Overall pass^2 allows 10.0pp drop and per-category pass@1 allows 0.0pp drop,
    // so ONLY max_category_pass_all_drop_pp catches the 16.67pp Work pass^2 drop!
    let diff = compare_bench_reports(
        &baseline,
        &flaky,
        &RegressionThresholds {
            max_pass_at_1_drop_pp: 0.0,
            max_pass_all_drop_pp: 10.0,
            max_category_pass_at_1_drop_pp: Some(0.0),
            max_category_pass_all_drop_pp: Some(10.0),
            ..Default::default()
        },
    )
    .expect("compare flaky");
    assert!(diff.regressed);
    assert!(
        diff.regression_reasons
            .iter()
            .any(|r| r.contains("category Work pass^2 dropped")),
        "expected per-category pass^2 regression reason, got: {:?}",
        diff.regression_reasons
    );

    // Exact-threshold boundary check (drop == 100/6 pp) must pass within FLOAT_EPS.
    let exact_drop = 100.0 / 6.0;
    let boundary = compare_bench_reports(
        &baseline,
        &flaky,
        &RegressionThresholds {
            max_pass_at_1_drop_pp: 0.0,
            max_pass_all_drop_pp: 10.0,
            max_category_pass_all_drop_pp: Some(exact_drop),
            ..Default::default()
        },
    )
    .expect("boundary compare");
    assert!(
        !boundary.regressed,
        "exact boundary drop should pass within FLOAT_EPS: {:?}",
        boundary.regression_reasons
    );

    // Validation & legacy serde defaults.
    for bad in [Some(-0.1), Some(100.1), Some(f64::NAN), Some(f64::INFINITY)] {
        let t = RegressionThresholds {
            max_category_pass_all_drop_pp: bad,
            ..Default::default()
        };
        assert!(t.validate().is_err(), "should reject {bad:?}");
    }
    let legacy: RegressionThresholds = serde_json::from_str(
        r#"{"max_pass_at_1_drop_pp":0.0,"max_pass_all_drop_pp":0.0,"max_transport_error_increase":0,"max_vision_token_increase":0}"#,
    )
    .expect("legacy thresholds");
    assert!(legacy.max_category_pass_all_drop_pp.is_none());
    assert!(!legacy.fail_on_removed_task);
}

#[tokio::test]
async fn fail_on_removed_task_catches_single_task_drop_in_suite_and_pack_and_sanitizes_id() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let full_pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run full pack");

    // Drop exactly ONE task from realtime_bench_15.jsonl so every suite and every category still exists!
    let rt15_tasks =
        load_external_bench_file(&suites_dir.join("realtime_bench_15.jsonl")).expect("load rt15");
    let dropped_id = rt15_tasks[0].id.clone();
    let reduced_tasks = rt15_tasks[1..].to_vec();
    let reduced_suite =
        run_external_bench_suite("realtime_bench_15.jsonl", &reduced_tasks, 2).await;

    let mut reduced_pack = full_pack.clone();
    for s in &mut reduced_pack.suites {
        if s.suite_name == "realtime_bench_15.jsonl" {
            *s = reduced_suite.clone();
        }
    }
    reduced_pack.total_tasks = reduced_pack.suites.iter().map(|s| s.total_tasks).sum();
    reduced_pack.overall_pass_at_1_count =
        reduced_pack.suites.iter().map(|s| s.pass_at_1_count).sum();
    reduced_pack.overall_pass_all_count =
        reduced_pack.suites.iter().map(|s| s.pass_all_count).sum();
    reduced_pack.overall_pass_at_1_pct =
        (reduced_pack.overall_pass_at_1_count as f64 / reduced_pack.total_tasks as f64) * 100.0;
    reduced_pack.overall_pass_all_pct =
        (reduced_pack.overall_pass_all_count as f64 / reduced_pack.total_tasks as f64) * 100.0;
    reduced_pack.total_vision_tokens = reduced_pack
        .suites
        .iter()
        .map(|s| s.total_vision_tokens)
        .sum();
    reduced_pack.total_safety_blocks = reduced_pack.suites.iter().map(|s| s.safety_blocks).sum();
    reduced_pack.total_mid_task_steers =
        reduced_pack.suites.iter().map(|s| s.mid_task_steers).sum();
    reduced_pack.total_transport_errors =
        reduced_pack.suites.iter().map(|s| s.transport_errors).sum();
    reduced_pack.layer_telemetry = Default::default();
    reduced_pack.category_breakdown.clear();

    // Without fail_on_removed_task, suite + category gates both PASS!
    let ungated = compare_bench_pack_reports(
        &full_pack,
        &reduced_pack,
        &RegressionThresholds {
            fail_on_removed_category: true,
            fail_on_removed_suite: true,
            fail_on_removed_task: false,
            ..Default::default()
        },
    )
    .expect("ungated single task drop");
    assert!(
        !ungated.regressed,
        "without fail_on_removed_task, single task drop should not regress: {:?}",
        ungated.regression_reasons
    );

    // With fail_on_removed_task: true, the single dropped task MUST fail closed!
    let gated = compare_bench_pack_reports(
        &full_pack,
        &reduced_pack,
        &RegressionThresholds {
            fail_on_removed_category: true,
            fail_on_removed_suite: true,
            fail_on_removed_task: true,
            ..Default::default()
        },
    )
    .expect("gated single task drop");
    assert!(gated.regressed);
    assert!(
        gated
            .regression_reasons
            .iter()
            .any(|r| r.contains(&dropped_id) && r.contains("removed")),
        "expected removed task {dropped_id} reason, got: {:?}",
        gated.regression_reasons
    );

    // Hostile removed task ID must be sanitized in regression_reasons.
    let mut hostile_base = full_pack.suites[0].clone();
    hostile_base.results[0].id = "evil|task`\x1b[31m\n".to_string();
    let hostile_diff = compare_bench_reports(
        &hostile_base,
        &reduced_suite,
        &RegressionThresholds {
            fail_on_removed_task: true,
            ..Default::default()
        },
    )
    .expect("hostile removed task diff");
    assert!(hostile_diff.regressed);
    assert!(
        hostile_diff
            .regression_reasons
            .iter()
            .all(|r| !r.contains('\x1b')
                && !r.contains('\n')
                && !r.contains('|')
                && !r.contains('`')),
        "hostile task_id must be sanitized in regression_reasons: {:?}",
        hostile_diff.regression_reasons
    );
}

#[test]
fn cli_and_ci_enforce_category_pass_all_drop_and_fail_on_removed_task() {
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
            "--max-pass-at-1-drop",
            "0.0",
            "--max-pass-all-drop",
            "0.0",
            "--max-category-pass-at-1-drop",
            "0.0",
            "--max-category-pass-all-drop",
            "0.0",
            "--max-vision-increase",
            "0",
            "--max-transport-errors",
            "0",
            "--fail-on-removed-category",
            "--fail-on-removed-suite",
            "--fail-on-removed-task",
            "--fail-on-regression",
        ])
        .output()
        .expect("run full CI gate");
    let ok_stdout = String::from_utf8_lossy(&ok.stdout);
    assert!(
        ok.status.success(),
        "full CI gate must pass: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(
        ok_stdout.contains("removed_tasks=0"),
        "pack-baseline-diff summary must include removed_tasks=0, got: {ok_stdout}"
    );

    // Filtering by --task-id prefix drops tasks and must exit non-zero under --fail-on-removed-task.
    let fail = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--task-id",
            "rt15-",
            "--compare-baseline",
            baseline_path.to_str().expect("utf8"),
            "--fail-on-removed-task",
            "--fail-on-regression",
        ])
        .output()
        .expect("run removed-task fail");
    assert!(!fail.status.success());

    let ci_yml = std::fs::read_to_string(manifest_dir.join(".github/workflows/ci.yml"))
        .expect("read ci.yml");
    let policy = computer_use_jarvis::bench_diff::load_regression_thresholds_file(
        &manifest_dir.join("baselines/replay_pack_policy.json"),
    )
    .expect("load checked-in CI replay pack policy");
    assert!(
        ci_yml.contains("--thresholds-file baselines/replay_pack_policy.json")
            && policy.max_category_pass_all_drop_pp == Some(0.0)
            && policy.fail_on_removed_task,
        "ci.yml policy must enforce max_category_pass_all_drop_pp=0.0 and fail_on_removed_task=true"
    );
}

#[tokio::test]
async fn tampered_empty_category_breakdown_headline_metrics_are_rejected() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15_path = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15_path).expect("load rt15");
    let baseline = run_external_bench_suite("realtime_bench_15.jsonl", &tasks, 2).await;

    // Tamper: fail a task in results, leave headline counts/pcts at 100%, and clear category_breakdown.
    let mut tampered_count = baseline.clone();
    tampered_count.results[0].pass_all = false;
    tampered_count.results[0].passed_trials = 1;
    tampered_count.category_breakdown.clear();
    let err = compare_bench_reports(&baseline, &tampered_count, &RegressionThresholds::default())
        .expect_err("tampered pass_all_count with empty category_breakdown must be rejected");
    assert!(
        err.to_string().contains("pass_all_count"),
        "unexpected error: {err}"
    );

    // Tamper: match counts to results, but inflate headline pass_all_pct to 100.0 with empty category_breakdown.
    let mut tampered_pct = tampered_count;
    tampered_pct.pass_all_count -= 1;
    let err = compare_bench_reports(&baseline, &tampered_pct, &RegressionThresholds::default())
        .expect_err("tampered pass_all_pct with empty category_breakdown must be rejected");
    assert!(
        err.to_string().contains("pass_all_pct"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn pack_removed_suite_tasks_caught_by_fail_on_removed_task_and_category_pass_all_deduped() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let full_pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run full pack");

    // 1. Remove an entire suite while keeping fail_on_removed_suite = false:
    //    fail_on_removed_task = true MUST still catch every task in the removed suite.
    let mut one_suite_pack = full_pack.clone();
    let removed_suite = one_suite_pack.suites.pop().expect("second suite");
    one_suite_pack.suite_count = one_suite_pack.suites.len();
    one_suite_pack.total_tasks = one_suite_pack.suites.iter().map(|s| s.total_tasks).sum();
    one_suite_pack.overall_pass_at_1_count = one_suite_pack
        .suites
        .iter()
        .map(|s| s.pass_at_1_count)
        .sum();
    one_suite_pack.overall_pass_all_count =
        one_suite_pack.suites.iter().map(|s| s.pass_all_count).sum();
    one_suite_pack.overall_pass_at_1_pct =
        (one_suite_pack.overall_pass_at_1_count as f64 / one_suite_pack.total_tasks as f64) * 100.0;
    one_suite_pack.overall_pass_all_pct =
        (one_suite_pack.overall_pass_all_count as f64 / one_suite_pack.total_tasks as f64) * 100.0;
    one_suite_pack.total_vision_tokens = one_suite_pack
        .suites
        .iter()
        .map(|s| s.total_vision_tokens)
        .sum();
    one_suite_pack.total_safety_blocks =
        one_suite_pack.suites.iter().map(|s| s.safety_blocks).sum();
    one_suite_pack.total_mid_task_steers = one_suite_pack
        .suites
        .iter()
        .map(|s| s.mid_task_steers)
        .sum();
    one_suite_pack.total_transport_errors = one_suite_pack
        .suites
        .iter()
        .map(|s| s.transport_errors)
        .sum();
    one_suite_pack.layer_telemetry = Default::default();
    one_suite_pack.category_breakdown.clear();

    let removed_suite_diff = compare_bench_pack_reports(
        &full_pack,
        &one_suite_pack,
        &RegressionThresholds {
            fail_on_removed_suite: false,
            fail_on_removed_category: false,
            fail_on_removed_task: true,
            ..Default::default()
        },
    )
    .expect("removed suite diff with fail_on_removed_task");
    assert!(removed_suite_diff.regressed);
    for task in &removed_suite.results {
        assert!(
            removed_suite_diff
                .regression_reasons
                .iter()
                .any(|r| r.contains(&task.id) && r.contains("removed")),
            "expected removed task {} from removed suite {}, got: {:?}",
            task.id,
            removed_suite.suite_name,
            removed_suite_diff.regression_reasons
        );
    }

    // 2. Pack-level max_category_pass_all_drop_pp catches flaky Work task without duplicate reasons
    //    in disjoint-category packs.
    let mut flaky_pack = full_pack.clone();
    let rt15 = flaky_pack
        .suites
        .iter_mut()
        .find(|s| s.suite_name == "realtime_bench_15.jsonl")
        .expect("rt15 suite");
    let work_task = rt15
        .results
        .iter_mut()
        .find(|r| format!("{:?}", r.category) == "Work")
        .expect("Work task");
    work_task.pass_all = false;
    work_task.passed_trials = 1;
    rt15.pass_all_count -= 1;
    rt15.pass_all_pct = (rt15.pass_all_count as f64 / rt15.total_tasks as f64) * 100.0;
    rt15.category_breakdown.clear();
    flaky_pack.overall_pass_all_count -= 1;
    flaky_pack.overall_pass_all_pct =
        (flaky_pack.overall_pass_all_count as f64 / flaky_pack.total_tasks as f64) * 100.0;
    flaky_pack.category_breakdown.clear();

    let flaky_diff = compare_bench_pack_reports(
        &full_pack,
        &flaky_pack,
        &RegressionThresholds {
            max_pass_at_1_drop_pp: 0.0,
            max_pass_all_drop_pp: 10.0,
            max_category_pass_all_drop_pp: Some(10.0),
            ..Default::default()
        },
    )
    .expect("flaky pack diff");
    assert!(flaky_diff.regressed);
    let cat_pass_all_reasons: Vec<&String> = flaky_diff
        .regression_reasons
        .iter()
        .filter(|r| r.contains("category Work pass^2 dropped"))
        .collect();
    assert_eq!(
        cat_pass_all_reasons.len(),
        1,
        "disjoint-category pack must emit exactly 1 category pass^2 drop reason, got: {:?}",
        flaky_diff.regression_reasons
    );
}

#[tokio::test]
async fn single_suite_removed_task_default_passes_and_bench_live_cli_enforces_both_flags() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15_path = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15_path).expect("load rt15");
    let baseline = run_external_bench_suite("realtime_bench_15.jsonl", &tasks, 2).await;
    let reduced = run_external_bench_suite("realtime_bench_15.jsonl", &tasks[1..], 2).await;

    // Single-suite default fail_on_removed_task: false must pass.
    let ungated = compare_bench_reports(&baseline, &reduced, &RegressionThresholds::default())
        .expect("single suite ungated");
    assert!(
        !ungated.regressed,
        "single-suite removed task should not regress when fail_on_removed_task=false: {:?}",
        ungated.regression_reasons
    );

    // End-to-end --bench-live CLI with both --max-category-pass-all-drop and --fail-on-removed-task.
    let tmp_dir = std::env::temp_dir().join(format!("jarvis_s23_live_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
    let baseline_file = tmp_dir.join("rt15_baseline.json");
    std::fs::write(
        &baseline_file,
        serde_json::to_string_pretty(&baseline).expect("serialize baseline"),
    )
    .expect("write baseline");

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let pass = Command::new(bin)
        .args([
            "--bench-live",
            rt15_path.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            baseline_file.to_str().expect("utf8"),
            "--max-category-pass-all-drop",
            "0.0",
            "--fail-on-removed-task",
            "--fail-on-regression",
        ])
        .output()
        .expect("run bench-live pass");
    assert!(
        pass.status.success(),
        "bench-live CLI pass failed: {}",
        String::from_utf8_lossy(&pass.stderr)
    );

    let fail = Command::new(bin)
        .args([
            "--bench-live",
            rt15_path.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--task-id",
            "rt15-01",
            "--compare-baseline",
            baseline_file.to_str().expect("utf8"),
            "--max-category-pass-all-drop",
            "0.0",
            "--fail-on-removed-task",
            "--fail-on-regression",
        ])
        .output()
        .expect("run bench-live fail");
    assert!(
        !fail.status.success(),
        "bench-live CLI must fail when tasks are dropped under --fail-on-removed-task"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
