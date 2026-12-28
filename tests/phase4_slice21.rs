use computer_use_jarvis::bench_diff::{
    CategoryBaselineDiff, RegressionThresholds, compare_bench_reports,
    render_baseline_diff_markdown,
};
use computer_use_jarvis::bench_live::{
    BenchReportFormat, load_external_bench_file, run_external_bench_suite,
};
use computer_use_jarvis::bench_pack::{
    compare_bench_pack_reports, export_bench_pack_report, render_pack_baseline_diff_markdown,
    run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis-slice21-{prefix}-{pid}-{seq}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_max_category_drop_and_rejects_invalid_or_missing_baseline() {
    let live = parse_cli_args(&s(&[
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--compare-baseline",
        "base.json",
        "--max-category-pass-at-1-drop",
        "5.0",
    ]))
    .expect("parse --bench-live --max-category-pass-at-1-drop");
    let CliCommand::BenchLive(live_opts) = live else {
        panic!("expected BenchLive");
    };
    assert_eq!(
        live_opts.thresholds.max_category_pass_at_1_drop_pp,
        Some(5.0)
    );

    let pack = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "pack_base.json",
        "--max-category-pass-at-1-drop",
        "0.0",
        "--fail-on-regression",
    ]))
    .expect("parse --bench-pack --max-category-pass-at-1-drop");
    let CliCommand::BenchPack(pack_opts) = pack else {
        panic!("expected BenchPack");
    };
    assert_eq!(
        pack_opts.thresholds.max_category_pass_at_1_drop_pp,
        Some(0.0)
    );

    for bad in [
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--max-category-pass-at-1-drop",
            "5.0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-category-pass-at-1-drop",
            "5.0",
            "--max-category-pass-at-1-drop",
            "2.0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-category-pass-at-1-drop",
            "-1.0",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-category-pass-at-1-drop",
            "100.5",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-category-pass-at-1-drop",
            "NaN",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-category-pass-at-1-drop",
            "inf",
        ],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--max-category-pass-at-1-drop",
        ],
    ] {
        assert!(
            parse_cli_args(&s(&bad)).is_err(),
            "invalid --max-category-pass-at-1-drop must fail: {bad:?}"
        );
    }

    for invalid_val in [f64::NAN, f64::INFINITY, -0.1, 100.1] {
        let thr = RegressionThresholds {
            max_category_pass_at_1_drop_pp: Some(invalid_val),
            ..Default::default()
        };
        assert!(thr.validate().is_err());
    }
}

#[tokio::test]
async fn compare_bench_reports_computes_category_diffs_and_catches_masked_category_regression() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15 = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15).expect("load rt15");
    let base_report = run_external_bench_suite("realtime_bench_15", &tasks, 2).await;

    // Construct a baseline where 1 Work task failed, and a current run where
    // Work recovered (+1 task) while Life regressed (-1 task) so overall pass@1
    // delta is 0.0pp — a classic masked category regression.
    let mut baseline = base_report.clone();
    let work_idx = baseline
        .results
        .iter()
        .position(|r| format!("{:?}", r.category) == "Work")
        .expect("work task");
    baseline.results[work_idx].pass_at_1 = false;
    baseline.results[work_idx].pass_all = false;
    baseline.pass_at_1_count -= 1;
    baseline.pass_all_count -= 1;
    baseline.pass_at_1_pct =
        (baseline.pass_at_1_count as f64 / baseline.total_tasks as f64) * 100.0;
    baseline.pass_all_pct = (baseline.pass_all_count as f64 / baseline.total_tasks as f64) * 100.0;
    for row in &mut baseline.category_breakdown {
        if row.label == "Work" {
            row.pass_at_1_count -= 1;
            row.pass_all_count -= 1;
            row.pass_at_1_pct = (row.pass_at_1_count as f64 / row.total_tasks as f64) * 100.0;
            row.pass_all_pct = (row.pass_all_count as f64 / row.total_tasks as f64) * 100.0;
        }
    }

    let mut current = base_report.clone();
    let life_idx = current
        .results
        .iter()
        .position(|r| format!("{:?}", r.category) == "Life")
        .expect("life task");
    current.results[life_idx].pass_at_1 = false;
    current.results[life_idx].pass_all = false;
    current.pass_at_1_count -= 1;
    current.pass_all_count -= 1;
    current.pass_at_1_pct = (current.pass_at_1_count as f64 / current.total_tasks as f64) * 100.0;
    current.pass_all_pct = (current.pass_all_count as f64 / current.total_tasks as f64) * 100.0;
    for row in &mut current.category_breakdown {
        if row.label == "Life" {
            row.pass_at_1_count -= 1;
            row.pass_all_count -= 1;
            row.pass_at_1_pct = (row.pass_at_1_count as f64 / row.total_tasks as f64) * 100.0;
            row.pass_all_pct = (row.pass_all_count as f64 / row.total_tasks as f64) * 100.0;
        }
    }

    let diff = compare_bench_reports(
        &baseline,
        &current,
        &RegressionThresholds {
            max_category_pass_at_1_drop_pp: Some(5.0),
            ..Default::default()
        },
    )
    .expect("compare with category threshold");
    assert!(diff.pass_at_1_delta_pp.abs() < 1e-9);
    assert!(
        diff.regressed,
        "masked Life category drop must trigger regression"
    );
    assert!(
        diff.regression_reasons
            .iter()
            .any(|r| r.contains("Life") && r.contains("pass@1")),
        "expected Life category regression reason, got: {:?}",
        diff.regression_reasons
    );
    let life_diff: &CategoryBaselineDiff = diff
        .category_diffs
        .iter()
        .find(|c| c.category == "Life")
        .expect("Life category diff");
    assert!(life_diff.pass_at_1_delta_pp < -10.0);

    let md = render_baseline_diff_markdown(&diff);
    assert!(md.contains("### Per-Category Deltas"));
    assert!(md.contains("| Life |"));
}

#[tokio::test]
async fn compare_bench_pack_reports_computes_pack_category_diffs_and_renders_markdown() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let base = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run base pack");

    let diff = compare_bench_pack_reports(
        &base,
        &base,
        &RegressionThresholds {
            max_category_pass_at_1_drop_pp: Some(0.0),
            ..Default::default()
        },
    )
    .expect("compare identical packs");
    assert!(!diff.regressed);
    assert!(diff.category_diffs.len() >= 4);
    assert!(
        diff.category_diffs
            .iter()
            .all(|c| c.pass_at_1_delta_pp.abs() < 1e-9)
    );

    let md = render_pack_baseline_diff_markdown(&diff);
    assert!(md.contains("### Per-Category Deltas"));
    assert!(md.contains("| Safety |"));
}

#[tokio::test]
async fn binary_cli_enforces_max_category_pass_at_1_drop_and_ci_has_pack_gate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run pack");

    let tmp = unique_temp_dir("cat-gate");
    let base_path = tmp.join("pack_base.json");
    export_bench_pack_report(&pack, &base_path, BenchReportFormat::Json).expect("export base");

    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let ok_out = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-category-pass-at-1-drop",
            "0.0",
            "--fail-on-regression",
        ])
        .output()
        .expect("run pack with category gate");
    assert!(
        ok_out.status.success(),
        "identical pack must pass category gate: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // Mechanical CI guardrail: .github/workflows/ci.yml must run --bench-pack replay gate.
    let ci_yml = std::fs::read_to_string(manifest_dir.join(".github/workflows/ci.yml"))
        .expect("read ci.yml");
    assert!(
        ci_yml.contains("--bench-pack suites --trials 2 --replay"),
        "ci.yml must include mechanical --bench-pack replay gate"
    );
}

#[tokio::test]
async fn tampered_report_category_breakdown_fails_closed_and_legacy_empty_derives_from_results() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15 = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15).expect("load rt15");
    let base = run_external_bench_suite("realtime_bench_15", &tasks, 2).await;

    // Legacy report with empty category_breakdown still derives category_diffs from results.
    let mut legacy = base.clone();
    legacy.category_breakdown.clear();
    let diff = compare_bench_reports(&legacy, &base, &RegressionThresholds::default())
        .expect("legacy empty category_breakdown derives rows from results");
    assert!(!diff.regressed);
    assert!(diff.category_diffs.len() >= 3);

    // Tampered category_breakdown percentage fails closed.
    let mut tampered_pct = base.clone();
    tampered_pct.category_breakdown[0].pass_at_1_pct = 12.3;
    assert!(compare_bench_reports(&tampered_pct, &base, &RegressionThresholds::default()).is_err());

    // Tampered category_breakdown with BiDi/control characters in label fails closed.
    let mut tampered_label = base.clone();
    tampered_label.category_breakdown[0].label = "Work\u{202E}Evil".to_string();
    assert!(
        compare_bench_reports(&tampered_label, &base, &RegressionThresholds::default()).is_err()
    );

    // Tampered category_breakdown with mismatched task sum fails closed.
    let mut tampered_sum = base.clone();
    tampered_sum.category_breakdown.pop();
    assert!(compare_bench_reports(&tampered_sum, &base, &RegressionThresholds::default()).is_err());
}
