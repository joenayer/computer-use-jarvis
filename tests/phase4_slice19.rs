use computer_use_jarvis::bench_diff::RegressionThresholds;
use computer_use_jarvis::bench_live::BenchReportFormat;
use computer_use_jarvis::bench_pack::{
    compare_bench_pack_reports, export_bench_pack_report, export_bench_pack_report_with_diff,
    load_bench_pack_report_file, render_pack_baseline_diff_markdown, run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis-slice19-{prefix}-{pid}-{seq}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_bench_pack_baseline_and_thresholds_and_rejects_duplicate_booleans() {
    let parsed = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--trials",
        "2",
        "--compare-baseline",
        "pack_base.json",
        "--fail-on-regression",
        "--max-pass-at-1-drop",
        "3.0",
        "--max-pass-all-drop",
        "4.0",
        "--max-p95-ratio",
        "1.75",
        "--max-vision-increase",
        "8",
        "--max-transport-errors",
        "2",
    ]))
    .expect("parse --bench-pack with baseline & thresholds");

    let CliCommand::BenchPack(opts) = parsed else {
        panic!("expected BenchPack");
    };
    assert_eq!(opts.compare_baseline.as_deref(), Some("pack_base.json"));
    assert!(opts.fail_on_regression);
    assert_eq!(
        opts.thresholds,
        RegressionThresholds {
            max_pass_at_1_drop_pp: 3.0,
            max_pass_all_drop_pp: 4.0,
            max_transport_error_increase: 2,
            max_vision_token_increase: 8,
            max_p95_latency_ratio: Some(1.75),
        }
    );

    // Thresholds / --fail-on-regression require --compare-baseline on --bench-pack.
    assert!(parse_cli_args(&s(&["--bench-pack", "suites", "--fail-on-regression"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-pack", "suites", "--max-p95-ratio", "1.5"])).is_err());

    // Duplicate boolean/mode flags are rejected on both --bench-live and --bench-pack.
    for dup in [
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--json",
            "--json",
        ],
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--replay",
            "--replay",
        ],
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--no-l2",
            "--no-l2",
        ],
        vec!["--bench-pack", "suites", "--no-l3", "--no-l3"],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--fail-on-regression",
            "--fail-on-regression",
        ],
    ] {
        assert!(
            parse_cli_args(&s(&dup)).is_err(),
            "duplicate boolean/mode flag must fail: {dup:?}"
        );
    }
}

#[tokio::test]
async fn load_bench_pack_report_file_round_trips_and_fails_closed() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let tmp = unique_temp_dir("load-pack");
    let pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run pack");
    let json_path = tmp.join("pack_base.json");
    export_bench_pack_report(&pack, &json_path, BenchReportFormat::Json).expect("export pack");

    let loaded = load_bench_pack_report_file(&json_path).expect("load pack baseline");
    assert_eq!(loaded.total_tasks, 24);
    assert_eq!(loaded.suite_count, 2);

    // Reject traversal, missing file, bad JSON, corrupted invariants.
    assert!(load_bench_pack_report_file(Path::new("../pack_base.json")).is_err());
    assert!(load_bench_pack_report_file(&tmp.join("missing.json")).is_err());

    let bad_json = tmp.join("bad.json");
    std::fs::write(&bad_json, "{not json").expect("write bad json");
    assert!(load_bench_pack_report_file(&bad_json).is_err());

    let mut bad_pack = pack.clone();
    bad_pack.suite_count = 99;
    let bad_inv = tmp.join("bad_inv.json");
    std::fs::write(
        &bad_inv,
        serde_json::to_string_pretty(&bad_pack).expect("ser"),
    )
    .expect("write bad inv");
    assert!(load_bench_pack_report_file(&bad_inv).is_err());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym = tmp.join("pack_link.json");
        symlink(&json_path, &sym).expect("symlink");
        assert!(load_bench_pack_report_file(&sym).is_err());
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn compare_bench_pack_reports_tracks_regressions_suite_changes_and_sanitizes_markdown() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let base = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run base pack");

    // Identical pack passes with 0 regressions.
    let clean = compare_bench_pack_reports(&base, &base, &RegressionThresholds::default())
        .expect("clean pack diff");
    assert!(!clean.regressed);
    assert!(clean.regression_reasons.is_empty());
    assert!(clean.added_suites.is_empty());
    assert!(clean.removed_suites.is_empty());
    assert_eq!(clean.suite_diffs.len(), 2);

    // Trials mismatch fails closed.
    let mut wrong_trials = base.clone();
    wrong_trials.trials = 3;
    for suite in &mut wrong_trials.suites {
        suite.trials = 3;
    }
    assert!(
        compare_bench_pack_reports(&base, &wrong_trials, &RegressionThresholds::default()).is_err()
    );

    // Regressed pack triggers pass@1, p95 zero-baseline, vision tokens, transport errors, and added/removed suites.
    let mut regressed_base = base.clone();
    regressed_base.p95_latency_us = 0;
    let mut current = base.clone();
    current.overall_pass_at_1_count = current.overall_pass_at_1_count.saturating_sub(2);
    current.overall_pass_at_1_pct =
        (current.overall_pass_at_1_count as f64 / current.total_tasks as f64) * 100.0;
    current.p95_latency_us = 250;
    current.total_vision_tokens = 12;
    current.total_transport_errors = 1;
    current.suites[1].suite_name = "new_suite|evil\x1b[31m<script>\u{202E}".to_string();

    let diff = compare_bench_pack_reports(
        &regressed_base,
        &current,
        &RegressionThresholds {
            max_p95_latency_ratio: Some(1.5),
            ..Default::default()
        },
    )
    .expect("regressed pack diff");
    assert!(diff.regressed);
    assert!(diff.regression_reasons.len() >= 4);
    assert_eq!(diff.added_suites.len(), 1);
    assert_eq!(diff.removed_suites.len(), 1);

    let md = render_pack_baseline_diff_markdown(&diff);
    assert!(md.contains("## Pack Baseline Regression Diff"));
    assert!(!md.contains('\x1b'));
    assert!(!md.contains('\u{202E}'));
    assert!(!md.contains("<script>"));
    assert!(!md.contains("new_suite|evil"));

    let tmp = unique_temp_dir("export-diff");
    let out_md = tmp.join("pack_with_diff.md");
    export_bench_pack_report_with_diff(&current, Some(&diff), &out_md, BenchReportFormat::Markdown)
        .expect("export pack markdown with diff");
    let disk = std::fs::read_to_string(&out_md).expect("read exported md");
    assert!(disk.contains("# Jarvis Skydive Index Multi-Suite Report"));
    assert!(disk.contains("## Pack Baseline Regression Diff"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn binary_bench_pack_compare_baseline_enforces_thresholds_and_exports_diff_markdown() {
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let tmp = unique_temp_dir("cli-pack-diff");
    let base_path = tmp.join("pack_base.json");

    let base_run = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--out",
            base_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("export pack baseline");
    assert!(
        base_run.status.success(),
        "pack baseline export failed: {}",
        String::from_utf8_lossy(&base_run.stderr)
    );

    // Mutate baseline p95_latency_us to 1us so strict ratio fails and lenient passes.
    let mut base_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&base_path).expect("read base"))
            .expect("parse base");
    base_json["p95_latency_us"] = serde_json::json!(1);
    std::fs::write(
        &base_path,
        serde_json::to_string_pretty(&base_json).expect("ser"),
    )
    .expect("rewrite base");

    let diff_md_path = tmp.join("pack_diff.md");
    let lenient = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-p95-ratio",
            "1000000.0",
            "--fail-on-regression",
            "--out",
            diff_md_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run lenient pack diff");
    assert!(
        lenient.status.success(),
        "lenient pack diff should pass: stdout={} stderr={}",
        String::from_utf8_lossy(&lenient.stdout),
        String::from_utf8_lossy(&lenient.stderr)
    );
    let md = std::fs::read_to_string(&diff_md_path).expect("read pack_diff.md");
    assert!(md.contains("## Pack Baseline Regression Diff"));

    let strict = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-p95-ratio",
            "1.0",
            "--fail-on-regression",
        ])
        .output()
        .expect("run strict pack diff");
    assert!(!strict.status.success(), "strict pack p95 ratio must fail");
    assert!(
        String::from_utf8_lossy(&strict.stderr).contains("regression:"),
        "expected regression reason on stderr: {}",
        String::from_utf8_lossy(&strict.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
