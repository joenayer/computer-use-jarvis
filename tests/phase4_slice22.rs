use computer_use_jarvis::bench_diff::{
    RegressionThresholds, compare_bench_reports, render_baseline_diff_markdown,
};
use computer_use_jarvis::bench_live::{load_external_bench_file, run_external_bench_suite};
use computer_use_jarvis::bench_pack::{
    compare_bench_pack_reports, load_bench_pack_report_file, render_pack_baseline_diff_markdown,
    run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::path::PathBuf;
use std::process::Command;

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_fail_on_removed_category_and_rejects_duplicate_or_missing_baseline() {
    let live = parse_cli_args(&s(&[
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--compare-baseline",
        "base.json",
        "--fail-on-removed-category",
    ]))
    .expect("parse --bench-live --fail-on-removed-category");
    let CliCommand::BenchLive(live_opts) = live else {
        panic!("expected BenchLive");
    };
    assert!(live_opts.thresholds.fail_on_removed_category);

    let pack = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "baselines/replay_pack_t2.json",
        "--fail-on-removed-category",
        "--fail-on-regression",
    ]))
    .expect("parse --bench-pack --fail-on-removed-category");
    let CliCommand::BenchPack(pack_opts) = pack else {
        panic!("expected BenchPack");
    };
    assert!(pack_opts.thresholds.fail_on_removed_category);

    for bad in [
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--fail-on-removed-category",
        ],
        vec!["--bench-pack", "suites", "--fail-on-removed-category"],
        vec![
            "--bench-pack",
            "suites",
            "--compare-baseline",
            "base.json",
            "--fail-on-removed-category",
            "--fail-on-removed-category",
        ],
    ] {
        assert!(
            parse_cli_args(&s(&bad)).is_err(),
            "invalid --fail-on-removed-category must fail: {bad:?}"
        );
    }
}

#[tokio::test]
async fn compare_reports_tracks_added_and_removed_categories_and_enforces_removed_gate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15 = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15).expect("load rt15");
    let full = run_external_bench_suite("realtime_bench_15", &tasks, 2).await;

    let without_life: Vec<_> = tasks
        .iter()
        .filter(|t| format!("{:?}", t.category) != "Life")
        .cloned()
        .collect();
    let subset = run_external_bench_suite("realtime_bench_15", &without_life, 2).await;

    // Default (fail_on_removed_category = false): reports removed_categories without failing.
    let diff_default = compare_bench_reports(&full, &subset, &RegressionThresholds::default())
        .expect("compare full -> subset default");
    assert!(!diff_default.regressed);
    assert_eq!(diff_default.removed_categories, vec!["Life".to_string()]);
    assert!(diff_default.added_categories.is_empty());

    // Strict (fail_on_removed_category = true): fails closed on removed category even at 100% pass@1.
    let diff_strict = compare_bench_reports(
        &full,
        &subset,
        &RegressionThresholds {
            fail_on_removed_category: true,
            ..Default::default()
        },
    )
    .expect("compare full -> subset strict");
    assert!(diff_strict.regressed);
    assert!(
        diff_strict
            .regression_reasons
            .iter()
            .any(|r| r.contains("Life") && r.contains("removed")),
        "expected removed category reason, got: {:?}",
        diff_strict.regression_reasons
    );

    // Reverse direction (subset -> full): tracks added_categories cleanly.
    let diff_added = compare_bench_reports(
        &subset,
        &full,
        &RegressionThresholds {
            fail_on_removed_category: true,
            ..Default::default()
        },
    )
    .expect("compare subset -> full");
    assert!(!diff_added.regressed);
    assert_eq!(diff_added.added_categories, vec!["Life".to_string()]);
    assert!(diff_added.removed_categories.is_empty());

    let md_removed = render_baseline_diff_markdown(&diff_strict);
    assert!(md_removed.contains("### Removed Categories"));
    assert!(md_removed.contains("- `Life`"));

    let md_added = render_baseline_diff_markdown(&diff_added);
    assert!(md_added.contains("### Added Categories"));
    assert!(md_added.contains("- `Life`"));

    // Markdown sanitization of hostile added/removed category labels.
    let mut hostile = diff_strict.clone();
    hostile.removed_categories = vec!["Life|Evil\n\x1b[31m\u{202E}<script>".to_string()];
    hostile.added_categories = vec!["Add|Evil\x1b[31m\u{202E}<script>".to_string()];
    let hostile_md = render_baseline_diff_markdown(&hostile);
    assert!(!hostile_md.contains('\x1b'));
    assert!(!hostile_md.contains('\u{202E}'));
    assert!(!hostile_md.contains("<script>"));
}

#[tokio::test]
async fn pack_diff_tracks_added_removed_categories_and_renders_sanitized_markdown() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let full_pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run full pack");

    // Build a pack where every suite drops the Life category.
    let mut subset_pack = full_pack.clone();
    for suite_file in ["realtime_bench_15.jsonl", "skybench_core.jsonl"] {
        let path = suites_dir.join(suite_file);
        let tasks = load_external_bench_file(&path).expect("load suite");
        let without_life: Vec<_> = tasks
            .iter()
            .filter(|t| format!("{:?}", t.category) != "Life")
            .cloned()
            .collect();
        let subset_suite = run_external_bench_suite(suite_file, &without_life, 2).await;
        for suite in &mut subset_pack.suites {
            if suite.suite_name == suite_file {
                *suite = subset_suite.clone();
            }
        }
    }
    subset_pack.total_tasks = subset_pack.suites.iter().map(|s| s.total_tasks).sum();
    subset_pack.overall_pass_at_1_count =
        subset_pack.suites.iter().map(|s| s.pass_at_1_count).sum();
    subset_pack.overall_pass_all_count = subset_pack.suites.iter().map(|s| s.pass_all_count).sum();
    subset_pack.overall_pass_at_1_pct =
        (subset_pack.overall_pass_at_1_count as f64 / subset_pack.total_tasks as f64) * 100.0;
    subset_pack.overall_pass_all_pct =
        (subset_pack.overall_pass_all_count as f64 / subset_pack.total_tasks as f64) * 100.0;
    subset_pack.total_vision_tokens = subset_pack
        .suites
        .iter()
        .map(|s| s.total_vision_tokens)
        .sum();
    subset_pack.total_safety_blocks = subset_pack.suites.iter().map(|s| s.safety_blocks).sum();
    subset_pack.total_mid_task_steers = subset_pack.suites.iter().map(|s| s.mid_task_steers).sum();
    subset_pack.total_transport_errors =
        subset_pack.suites.iter().map(|s| s.transport_errors).sum();
    subset_pack.layer_telemetry = Default::default();
    subset_pack.category_breakdown.clear();

    let diff = compare_bench_pack_reports(
        &full_pack,
        &subset_pack,
        &RegressionThresholds {
            fail_on_removed_category: true,
            ..Default::default()
        },
    )
    .expect("compare pack with removed category");
    assert!(diff.regressed);
    assert_eq!(diff.removed_categories, vec!["Life".to_string()]);
    assert!(diff.added_categories.is_empty());
    let md = render_pack_baseline_diff_markdown(&diff);
    assert!(md.contains("### Removed Categories"));
    assert!(md.contains("- `Life`"));

    // Reverse comparison: subset -> full reports Life as an added category without regressing.
    let added_diff = compare_bench_pack_reports(
        &subset_pack,
        &full_pack,
        &RegressionThresholds {
            fail_on_removed_category: true,
            ..Default::default()
        },
    )
    .expect("compare pack with added category");
    assert!(!added_diff.regressed);
    assert_eq!(added_diff.added_categories, vec!["Life".to_string()]);
    assert!(added_diff.removed_categories.is_empty());
    let added_md = render_pack_baseline_diff_markdown(&added_diff);
    assert!(added_md.contains("### Added Categories"));
    assert!(added_md.contains("- `Life`"));
}

#[test]
fn checked_in_baseline_passes_active_cli_gate_fails_on_removed_category_and_matches_ci() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let baseline_path = manifest_dir.join("baselines/replay_pack_t2.json");
    let suites_dir = manifest_dir.join("suites");

    let baseline = load_bench_pack_report_file(&baseline_path)
        .expect("checked-in baselines/replay_pack_t2.json must pass strict invariants");
    assert_eq!(baseline.trials, 2);
    assert_eq!(baseline.suite_count, 2);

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
            "--max-vision-increase",
            "0",
            "--max-transport-errors",
            "0",
            "--fail-on-removed-category",
            "--fail-on-regression",
        ])
        .output()
        .expect("run active baseline gate");
    assert!(
        ok.status.success(),
        "checked-in baseline gate must pass: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    // Filtering to --category work drops other categories and MUST fail with --fail-on-removed-category.
    let fail = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--category",
            "work",
            "--compare-baseline",
            baseline_path.to_str().expect("utf8"),
            "--fail-on-removed-category",
            "--fail-on-regression",
        ])
        .output()
        .expect("run removed-category failure gate");
    assert!(
        !fail.status.success(),
        "dropping categories with --fail-on-removed-category must exit non-zero"
    );
    let stderr = String::from_utf8_lossy(&fail.stderr);
    assert!(
        stderr.contains("removed"),
        "expected removed-category regression on stderr, got: {stderr}"
    );

    // Mechanical CI guardrail: .github/workflows/ci.yml must enforce active baseline diff gate.
    let ci_yml = std::fs::read_to_string(manifest_dir.join(".github/workflows/ci.yml"))
        .expect("read ci.yml");
    assert!(
        ci_yml.contains("--compare-baseline baselines/replay_pack_t2.json")
            && ci_yml.contains("--fail-on-removed-category")
            && ci_yml.contains("--fail-on-regression"),
        "ci.yml must enforce active baseline diff gate against baselines/replay_pack_t2.json"
    );
}
