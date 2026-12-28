use computer_use_jarvis::bench_diff::{BenchDiffError, RegressionThresholds};
use computer_use_jarvis::bench_live::{
    LiveBenchReport, load_external_bench_file, run_external_bench_suite,
};
use computer_use_jarvis::bench_pack::{
    BenchPackBaselineDiff, BenchPackReport, OfflineBenchDiff, compare_bench_artifact_files,
};
use computer_use_jarvis::runtime::{BenchDiffCliOptions, CliCommand, parse_cli_args};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jarvis_p4_s27_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_bench_diff_flags_and_enforces_validation() {
    let parsed = parse_cli_args(&s(&[
        "--bench-diff",
        "base.json",
        "curr.json",
        "--thresholds-file",
        "policy.json",
        "--diff-out",
        "diff.md",
        "--max-p95-ratio",
        "2.5",
        "--fail-on-removed-suite",
        "--fail-on-regression",
    ]))
    .expect("parse valid --bench-diff");
    match parsed {
        CliCommand::BenchDiff(opts) => {
            assert_eq!(opts.baseline_path, "base.json");
            assert_eq!(opts.current_path, "curr.json");
            assert_eq!(opts.thresholds_file.as_deref(), Some("policy.json"));
            assert_eq!(opts.diff_out_path.as_deref(), Some("diff.md"));
            assert!(opts.fail_on_regression);
            assert_eq!(opts.threshold_overrides.max_p95_latency_ratio, Some(2.5));
            assert_eq!(opts.threshold_overrides.fail_on_removed_suite, Some(true));
        }
        other => panic!("expected BenchDiff, got {other:?}"),
    }

    // Missing baseline or current path
    assert!(parse_cli_args(&s(&["--bench-diff"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-diff", "base.json"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-diff", "-flag", "curr.json"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-diff", "base.json", "-flag"])).is_err());

    // Conflicting --json and --format markdown
    let err = parse_cli_args(&s(&[
        "--bench-diff",
        "base.json",
        "curr.json",
        "--json",
        "--format",
        "markdown",
    ]))
    .expect_err("cannot combine --json and --format markdown");
    assert!(err.0.contains("--json"), "err={}", err.0);

    // Lexical collision between --diff-out and baseline/current/thresholds-file
    for (flag_args, expected_label) in [
        (
            vec![
                "--bench-diff",
                "base.json",
                "curr.json",
                "--diff-out",
                "base.json",
            ],
            "baseline",
        ),
        (
            vec![
                "--bench-diff",
                "base.json",
                "curr.json",
                "--diff-out",
                "curr.json",
            ],
            "current",
        ),
        (
            vec![
                "--bench-diff",
                "base.json",
                "curr.json",
                "--thresholds-file",
                "pol.json",
                "--diff-out",
                "pol.json",
            ],
            "--thresholds-file",
        ),
    ] {
        let err = parse_cli_args(&s(&flag_args)).expect_err("colliding --diff-out must fail");
        assert!(
            err.0.contains(expected_label),
            "expected {expected_label} in err={}",
            err.0
        );
    }

    // Legacy / minimal serde(default) deserialization
    let minimal = r#"{"baseline_path":"a.json","current_path":"b.json"}"#;
    let opts: BenchDiffCliOptions = serde_json::from_str(minimal).expect("serde default");
    assert!(!opts.fail_on_regression);
    assert_eq!(opts.diff_out_path, None);
    assert!(opts.threshold_overrides.is_empty());
}

#[test]
fn compare_bench_artifact_files_auto_detects_suite_and_pack_and_rejects_mismatch() {
    let dir = unique_temp_dir("offline_detect");
    let tasks = load_external_bench_file(Path::new("suites/skybench_core.jsonl"))
        .expect("load skybench_core");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let suite_report = rt.block_on(run_external_bench_suite(
        "suites/skybench_core.jsonl",
        &tasks,
        2,
    ));
    let suite_a = dir.join("suite_a.json");
    let suite_b = dir.join("suite_b.json");
    let suite_json = serde_json::to_string_pretty(&suite_report).unwrap();
    fs::write(&suite_a, &suite_json).unwrap();
    fs::write(&suite_b, &suite_json).unwrap();

    // Suite vs Suite -> OfflineBenchDiff::Suite
    let diff = compare_bench_artifact_files(&suite_a, &suite_b, &RegressionThresholds::default())
        .expect("suite vs suite diff");
    match diff {
        OfflineBenchDiff::Suite(d) => {
            assert!(!d.regressed);
            assert_eq!(d.baseline_suite_name, suite_report.suite_name);
        }
        OfflineBenchDiff::Pack(_) => panic!("expected Suite diff"),
    }

    // Suite vs Suite with fail_on_removed_suite = true -> fail closed!
    let suite_strict = RegressionThresholds {
        fail_on_removed_suite: true,
        ..RegressionThresholds::default()
    };
    let err = compare_bench_artifact_files(&suite_a, &suite_b, &suite_strict)
        .expect_err("fail_on_removed_suite must fail closed on single-suite artifacts");
    assert!(
        matches!(err, BenchDiffError::InvalidThreshold(_)),
        "expected InvalidThreshold, got {err:?}"
    );

    // Pack vs Pack -> OfflineBenchDiff::Pack
    let pack_path = Path::new("baselines/replay_pack_t2.json");
    let pack_diff = compare_bench_artifact_files(pack_path, pack_path, &suite_strict)
        .expect("pack vs pack diff");
    match pack_diff {
        OfflineBenchDiff::Pack(d) => {
            assert!(!d.regressed);
            assert!(!d.suite_diffs.is_empty());
        }
        OfflineBenchDiff::Suite(_) => panic!("expected Pack diff"),
    }

    // Mismatched Suite vs Pack -> IncompatibleReports
    let err = compare_bench_artifact_files(&suite_a, pack_path, &RegressionThresholds::default())
        .expect_err("suite vs pack must fail");
    assert!(
        matches!(err, BenchDiffError::IncompatibleReports(_)),
        "expected IncompatibleReports, got {err:?}"
    );

    // Unrecognized JSON object -> InvalidJson
    let bogus = dir.join("bogus.json");
    fs::write(&bogus, r#"{"hello":"world"}"#).unwrap();
    let err = compare_bench_artifact_files(&bogus, &suite_b, &RegressionThresholds::default())
        .expect_err("bogus json must fail");
    assert!(
        matches!(err, BenchDiffError::InvalidJson(_)),
        "expected InvalidJson, got {err:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_bench_diff_handles_pack_and_suite_exports_json_md_and_regression_exit() {
    let dir = unique_temp_dir("bin_offline_diff");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    // 1. Pack vs Pack offline diff with --thresholds-file + --diff-out JSON + --fail-on-regression
    let pack_diff_out = dir.join("offline_pack_diff.json");
    let ok = Command::new(bin)
        .args([
            "--bench-diff",
            "baselines/replay_pack_t2.json",
            "baselines/replay_pack_t2.json",
            "--thresholds-file",
            "baselines/replay_pack_policy.json",
            "--diff-out",
            pack_diff_out.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run --bench-diff pack pass");
    assert!(
        ok.status.success(),
        "expected pack offline diff pass; stderr={}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let parsed_pack: BenchPackBaselineDiff =
        serde_json::from_str(&fs::read_to_string(&pack_diff_out).expect("read pack diff"))
            .expect("parse pack diff");
    assert!(!parsed_pack.regressed);

    // 2. Pack regression offline diff: modify current pack p95 latency, expect exit 1 AND diff-out written
    let mut slow_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack"),
    )
    .expect("parse pack");
    slow_pack.p95_latency_us = slow_pack.p95_latency_us.saturating_mul(10).max(50_000);
    let slow_pack_path = dir.join("slow_pack.json");
    fs::write(
        &slow_pack_path,
        serde_json::to_string_pretty(&slow_pack).unwrap(),
    )
    .unwrap();

    let reg_md = dir.join("offline_pack_reg.md");
    let fail = Command::new(bin)
        .args([
            "--bench-diff",
            "baselines/replay_pack_t2.json",
            slow_pack_path.to_str().unwrap(),
            "--max-p95-ratio",
            "1.5",
            "--diff-out",
            reg_md.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run --bench-diff pack regression");
    assert!(!fail.status.success(), "expected regression exit code");
    let md = fs::read_to_string(&reg_md).expect("read reg_md");
    assert!(md.starts_with("## Pack Baseline Regression Diff"));
    assert!(md.contains("REGRESSION"));

    // 3. Suite vs Suite offline diff with --json to stdout
    let suite_base = dir.join("suite_base.json");
    let base_run = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--out",
            suite_base.to_str().unwrap(),
        ])
        .output()
        .expect("generate suite report");
    assert!(base_run.status.success());

    let suite_json_out = Command::new(bin)
        .args([
            "--bench-diff",
            suite_base.to_str().unwrap(),
            suite_base.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run --bench-diff suite --json");
    assert!(suite_json_out.status.success());
    let stdout = String::from_utf8_lossy(&suite_json_out.stdout);
    let suite_diff: computer_use_jarvis::bench_diff::BenchBaselineDiff =
        serde_json::from_str(&stdout).expect("stdout must be valid BenchBaselineDiff JSON");
    assert!(!suite_diff.regressed);

    // 4. Canonical collision: --diff-out pointing to ./suite_base.json must fail without clobbering
    let orig_bytes = fs::read(&suite_base).unwrap();
    let dotted = dir.join(".").join("suite_base.json");
    let collide = Command::new(bin)
        .args([
            "--bench-diff",
            suite_base.to_str().unwrap(),
            suite_base.to_str().unwrap(),
            "--diff-out",
            dotted.to_str().unwrap(),
        ])
        .output()
        .expect("run colliding --bench-diff");
    assert!(!collide.status.success());
    assert_eq!(fs::read(&suite_base).unwrap(), orig_bytes);

    // 5. Suite vs Suite with --thresholds-file containing fail_on_removed_suite=true must fail closed
    let rejected = Command::new(bin)
        .args([
            "--bench-diff",
            suite_base.to_str().unwrap(),
            suite_base.to_str().unwrap(),
            "--thresholds-file",
            "baselines/replay_pack_policy.json",
        ])
        .output()
        .expect("run --bench-diff suite with pack policy");
    assert!(!rejected.status.success());
    assert!(
        String::from_utf8_lossy(&rejected.stderr).contains("fail_on_removed_suite"),
        "stderr={}",
        String::from_utf8_lossy(&rejected.stderr)
    );

    // Suppress unused import warning on LiveBenchReport if needed
    let _: LiveBenchReport = serde_json::from_slice(&orig_bytes).expect("valid LiveBenchReport");

    let _ = fs::remove_dir_all(&dir);
}
