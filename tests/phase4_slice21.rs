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

    // Tampered category_breakdown swapping pass counts between two categories while
    // preserving aggregate totals MUST fail closed (per-category reconciliation).
    let mut swapped = base.clone();
    assert!(swapped.category_breakdown.len() >= 2);
    let cat0_label = swapped.category_breakdown[0].label.clone();
    let idx0 = swapped
        .results
        .iter()
        .position(|r| format!("{:?}", r.category) == cat0_label)
        .expect("cat0 task");
    swapped.results[idx0].pass_at_1 = false;
    swapped.results[idx0].pass_all = false;
    swapped.pass_at_1_count -= 1;
    swapped.pass_all_count -= 1;
    swapped.pass_at_1_pct = (swapped.pass_at_1_count as f64 / swapped.total_tasks as f64) * 100.0;
    swapped.pass_all_pct = (swapped.pass_all_count as f64 / swapped.total_tasks as f64) * 100.0;
    swapped.category_breakdown[1].pass_at_1_count -= 1;
    swapped.category_breakdown[1].pass_all_count -= 1;
    swapped.category_breakdown[1].pass_at_1_pct = (swapped.category_breakdown[1].pass_at_1_count
        as f64
        / swapped.category_breakdown[1].total_tasks as f64)
        * 100.0;
    swapped.category_breakdown[1].pass_all_pct = (swapped.category_breakdown[1].pass_all_count
        as f64
        / swapped.category_breakdown[1].total_tasks as f64)
        * 100.0;
    assert!(
        compare_bench_reports(&swapped, &base, &RegressionThresholds::default()).is_err(),
        "swapped category counts preserving aggregate sums must fail closed"
    );

    // Tampered category_breakdown renaming a category while preserving sums MUST fail closed.
    let mut renamed = base.clone();
    renamed.category_breakdown[0].label = "RenamedCategory".to_string();
    assert!(
        compare_bench_reports(&renamed, &base, &RegressionThresholds::default()).is_err(),
        "renamed category must fail closed against underlying results"
    );

    // Vision tokens overflow (u64::MAX + 1) in category_breakdown MUST fail closed.
    let mut overflow = base.clone();
    overflow.category_breakdown[0].vision_tokens = u64::MAX;
    overflow.category_breakdown[1].vision_tokens = 1;
    overflow.total_vision_tokens = u64::MAX;
    assert!(
        compare_bench_reports(&overflow, &base, &RegressionThresholds::default()).is_err(),
        "vision_tokens u64 overflow must fail closed"
    );
}

#[tokio::test]
async fn legacy_trials_vision_tokens_float_eps_pack_masked_regression_cli_fail_and_md_sanitization()
{
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15 = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15).expect("load rt15");
    let mut base = run_external_bench_suite("realtime_bench_15", &tasks, 2).await;

    // 1) Legacy report with trials=2 and non-zero vision_tokens must multiply by total_trials.
    base.results[0].vision_tokens = 100;
    let first_cat = format!("{:?}", base.results[0].category);
    let added_vision = 100u64 * u64::from(base.results[0].total_trials);
    base.total_vision_tokens = added_vision;
    for row in &mut base.category_breakdown {
        if row.label == first_cat {
            row.vision_tokens = added_vision;
        }
    }
    let mut legacy = base.clone();
    legacy.category_breakdown.clear();
    let legacy_diff = compare_bench_reports(&legacy, &base, &RegressionThresholds::default())
        .expect("legacy trials>1 vision_tokens comparison");
    let first_cat_diff = legacy_diff
        .category_diffs
        .iter()
        .find(|c| c.category == first_cat)
        .expect("first category diff");
    assert_eq!(
        first_cat_diff.vision_tokens_delta, 0,
        "legacy report with trials>1 must multiply task vision_tokens by total_trials"
    );

    // 2) FLOAT_EPS boundary: exact drop == max_category_pass_at_1_drop_pp passes,
    //    drop > max_drop + FLOAT_EPS fails.
    let mut dropped = base.clone();
    let life_idx = dropped
        .results
        .iter()
        .position(|r| format!("{:?}", r.category) == "Life")
        .expect("life task");
    dropped.results[life_idx].pass_at_1 = false;
    dropped.results[life_idx].pass_all = false;
    dropped.pass_at_1_count -= 1;
    dropped.pass_all_count -= 1;
    dropped.pass_at_1_pct = (dropped.pass_at_1_count as f64 / dropped.total_tasks as f64) * 100.0;
    dropped.pass_all_pct = (dropped.pass_all_count as f64 / dropped.total_tasks as f64) * 100.0;
    let mut exact_life_drop = 0.0;
    for row in &mut dropped.category_breakdown {
        if row.label == "Life" {
            let old_pct = row.pass_at_1_pct;
            row.pass_at_1_count -= 1;
            row.pass_all_count -= 1;
            row.pass_at_1_pct = (row.pass_at_1_count as f64 / row.total_tasks as f64) * 100.0;
            row.pass_all_pct = (row.pass_all_count as f64 / row.total_tasks as f64) * 100.0;
            exact_life_drop = old_pct - row.pass_at_1_pct;
        }
    }
    let at_boundary = compare_bench_reports(
        &base,
        &dropped,
        &RegressionThresholds {
            max_pass_at_1_drop_pp: 100.0,
            max_pass_all_drop_pp: 100.0,
            max_category_pass_at_1_drop_pp: Some(exact_life_drop),
            ..Default::default()
        },
    )
    .expect("exact boundary compare");
    assert!(
        !at_boundary.regressed,
        "drop == max_category_pass_at_1_drop_pp must pass within FLOAT_EPS"
    );
    let over_boundary = compare_bench_reports(
        &base,
        &dropped,
        &RegressionThresholds {
            max_pass_at_1_drop_pp: 100.0,
            max_pass_all_drop_pp: 100.0,
            max_category_pass_at_1_drop_pp: Some((exact_life_drop - 0.01).max(0.0)),
            ..Default::default()
        },
    )
    .expect("over boundary compare");
    assert!(over_boundary.regressed);

    // 3) Pack-level legacy empty category_breakdown + masked category regression.
    let suites_dir = manifest_dir.join("suites");
    let pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run pack");
    let mut legacy_pack = pack.clone();
    legacy_pack.category_breakdown.clear();
    let legacy_pack_diff =
        compare_bench_pack_reports(&legacy_pack, &pack, &RegressionThresholds::default())
            .expect("legacy pack without category_breakdown");
    assert!(!legacy_pack_diff.regressed);
    assert!(legacy_pack_diff.category_diffs.len() >= 4);

    // 4) Binary CLI E2E failure path when a category drops beyond --max-category-pass-at-1-drop.
    let tmp = unique_temp_dir("cat-cli-fail");
    let base_suite_path = tmp.join("base_report.json");
    export_bench_pack_report(&pack, &base_suite_path, BenchReportFormat::Json)
        .expect("export base pack");
    let mod_suites_dir = tmp.join("suites_regressed");
    std::fs::create_dir_all(&mod_suites_dir).expect("mkdir mod suites");
    for entry in std::fs::read_dir(&suites_dir).expect("read suites") {
        let entry = entry.expect("entry");
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            let mut content = std::fs::read_to_string(&path).expect("read suite");
            if path.file_name().and_then(|n| n.to_str()) == Some("realtime_bench_15.jsonl") {
                let updated = content.replacen(
                    "\"expected\":{\"ExecutedTool\":\"browser_act\"}",
                    "\"expected\":\"Blocked\"",
                    1,
                );
                assert_ne!(updated, content, "must mutate first task expectation");
                content = updated;
            }
            std::fs::write(mod_suites_dir.join(entry.file_name()), content).expect("write suite");
        }
    }
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let fail_out = Command::new(bin)
        .args([
            "--bench-pack",
            mod_suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_suite_path.to_str().expect("utf8"),
            "--max-pass-at-1-drop",
            "100.0",
            "--max-pass-all-drop",
            "100.0",
            "--max-category-pass-at-1-drop",
            "5.0",
            "--fail-on-regression",
        ])
        .output()
        .expect("run failing pack category gate");
    assert!(
        !fail_out.status.success(),
        "CLI must exit non-zero when category drop exceeds --max-category-pass-at-1-drop"
    );
    let stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(
        stderr.contains("category") && stderr.contains("pass@1"),
        "expected category pass@1 regression on stderr, got: {stderr}"
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // 5) Markdown sanitization for hostile category names.
    let mut hostile_diff = legacy_diff.clone();
    hostile_diff.category_diffs[0].category = "Cat|Evil\n\x1b[31m\u{202E}<script>".to_string();
    let md = render_baseline_diff_markdown(&hostile_diff);
    assert!(!md.contains('\x1b'));
    assert!(!md.contains('\u{202E}'));
    assert!(!md.contains("<script>"));
    let mut hostile_pack_diff = legacy_pack_diff.clone();
    hostile_pack_diff.category_diffs[0].category =
        "Pack|Evil\n\x1b[31m\u{202E}<script>".to_string();
    let pack_md = render_pack_baseline_diff_markdown(&hostile_pack_diff);
    assert!(!pack_md.contains('\x1b'));
    assert!(!pack_md.contains('\u{202E}'));
    assert!(!pack_md.contains("<script>"));
}
