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
            "--fail-on-removed-suite",
            "--fail-on-regression",
        ])
        .output()
        .expect("run active baseline gate");
    assert!(
        ok.status.success(),
        "checked-in baseline gate must pass: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let ok_stdout = String::from_utf8_lossy(&ok.stdout);
    assert!(
        ok_stdout.contains("added_cats=0 removed_cats=0"),
        "pack-baseline-diff summary must include added_cats/removed_cats: {ok_stdout}"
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

    // Mechanical CI guardrail: .github/workflows/ci.yml must enforce active baseline diff gate
    // on both ubuntu-latest and windows-latest (no ubuntu-only if: guard on the replay gate).
    let ci_yml = std::fs::read_to_string(manifest_dir.join(".github/workflows/ci.yml"))
        .expect("read ci.yml");
    let policy = computer_use_jarvis::bench_diff::load_regression_thresholds_file(
        &manifest_dir.join("baselines/replay_pack_policy.json"),
    )
    .expect("load checked-in CI replay pack policy");
    assert!(
        ci_yml.contains("--compare-baseline baselines/replay_pack_t2.json")
            && ci_yml.contains("--thresholds-file baselines/replay_pack_policy.json")
            && ci_yml.contains("--fail-on-regression")
            && policy.fail_on_removed_category
            && policy.fail_on_removed_suite,
        "ci.yml and baselines/replay_pack_policy.json must enforce active baseline diff gate"
    );
    let gate_section = ci_yml
        .split("Benchmark Pack Replay Gate")
        .nth(1)
        .expect("Benchmark Pack Replay Gate step must exist");
    assert!(
        !gate_section.contains("if: matrix.os"),
        "Benchmark Pack Replay Gate must run on both ubuntu-latest and windows-latest"
    );
}

#[tokio::test]
async fn p2_polish_removed_suite_gate_pack_default_false_cross_suite_move_cli_live_sanitization_and_serde()
 {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let full_pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run full pack");

    // 1. CLI parsing for --fail-on-removed-suite: valid on --bench-pack, rejected on --bench-live,
    //    rejected on duplicate or missing --compare-baseline.
    let parsed_pack = parse_cli_args(&[
        "--bench-pack".to_string(),
        "suites".to_string(),
        "--compare-baseline".to_string(),
        "baselines/replay_pack_t2.json".to_string(),
        "--fail-on-removed-suite".to_string(),
    ])
    .expect("pack --fail-on-removed-suite");
    match parsed_pack {
        CliCommand::BenchPack(opts) => assert!(opts.thresholds.fail_on_removed_suite),
        other => panic!("expected BenchPack, got {other:?}"),
    }
    assert!(
        parse_cli_args(&[
            "--bench-live".to_string(),
            "suites/realtime_bench_15.jsonl".to_string(),
            "--compare-baseline".to_string(),
            "base.json".to_string(),
            "--fail-on-removed-suite".to_string(),
        ])
        .is_err(),
        "--fail-on-removed-suite must be rejected on --bench-live"
    );
    assert!(
        parse_cli_args(&[
            "--bench-pack".to_string(),
            "suites".to_string(),
            "--compare-baseline".to_string(),
            "base.json".to_string(),
            "--fail-on-removed-suite".to_string(),
            "--fail-on-removed-suite".to_string(),
        ])
        .is_err(),
        "duplicate --fail-on-removed-suite must be rejected"
    );
    assert!(
        parse_cli_args(&[
            "--bench-pack".to_string(),
            "suites".to_string(),
            "--fail-on-removed-suite".to_string(),
        ])
        .is_err(),
        "--fail-on-removed-suite without --compare-baseline must be rejected"
    );

    // 2. Pack with one suite removed: default fail_on_removed_suite=false & fail_on_removed_category=false
    //    does NOT mark pack as regressed; fail_on_removed_suite=true DOES regress on removed suite.
    let mut one_suite_pack = full_pack.clone();
    one_suite_pack
        .suites
        .retain(|s| s.suite_name == "realtime_bench_15.jsonl");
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

    let default_diff = compare_bench_pack_reports(
        &full_pack,
        &one_suite_pack,
        &RegressionThresholds::default(),
    )
    .expect("pack diff with default thresholds");
    assert!(
        !default_diff.regressed,
        "default thresholds must not regress on removed category/suite"
    );

    let suite_gated = compare_bench_pack_reports(
        &full_pack,
        &one_suite_pack,
        &RegressionThresholds {
            fail_on_removed_suite: true,
            ..Default::default()
        },
    )
    .expect("pack diff with fail_on_removed_suite");
    assert!(suite_gated.regressed);
    assert!(
        suite_gated
            .regression_reasons
            .iter()
            .any(|r| r.contains("skybench_core.jsonl") && r.contains("removed")),
        "expected removed suite reason, got: {:?}",
        suite_gated.regression_reasons
    );

    // 3. Partial-suite removal: when two suites share category Work and suite A drops Work while
    //    suite B retains Work, pack-level category coverage stays intact under fail_on_removed_category.
    let mut shared_base = full_pack.clone();
    let rt15_tasks =
        load_external_bench_file(&suites_dir.join("realtime_bench_15.jsonl")).expect("load rt15");
    let rt15_work_only: Vec<_> = rt15_tasks
        .iter()
        .filter(|t| format!("{:?}", t.category) == "Work")
        .cloned()
        .collect();
    let sky_suite_with_work =
        run_external_bench_suite("skybench_core.jsonl", &rt15_work_only, 2).await;
    for s in &mut shared_base.suites {
        if s.suite_name == "skybench_core.jsonl" {
            *s = sky_suite_with_work.clone();
        }
    }
    shared_base.total_tasks = shared_base.suites.iter().map(|s| s.total_tasks).sum();
    shared_base.overall_pass_at_1_count =
        shared_base.suites.iter().map(|s| s.pass_at_1_count).sum();
    shared_base.overall_pass_all_count = shared_base.suites.iter().map(|s| s.pass_all_count).sum();
    shared_base.overall_pass_at_1_pct =
        (shared_base.overall_pass_at_1_count as f64 / shared_base.total_tasks as f64) * 100.0;
    shared_base.overall_pass_all_pct =
        (shared_base.overall_pass_all_count as f64 / shared_base.total_tasks as f64) * 100.0;
    shared_base.total_vision_tokens = shared_base
        .suites
        .iter()
        .map(|s| s.total_vision_tokens)
        .sum();
    shared_base.total_safety_blocks = shared_base.suites.iter().map(|s| s.safety_blocks).sum();
    shared_base.total_mid_task_steers = shared_base.suites.iter().map(|s| s.mid_task_steers).sum();
    shared_base.total_transport_errors =
        shared_base.suites.iter().map(|s| s.transport_errors).sum();
    shared_base.layer_telemetry = Default::default();
    shared_base.category_breakdown.clear();

    let mut partial_pack = shared_base.clone();
    let rt15_no_work: Vec<_> = rt15_tasks
        .iter()
        .filter(|t| format!("{:?}", t.category) != "Work")
        .cloned()
        .collect();
    let rt15_subset = run_external_bench_suite("realtime_bench_15.jsonl", &rt15_no_work, 2).await;
    for s in &mut partial_pack.suites {
        if s.suite_name == "realtime_bench_15.jsonl" {
            *s = rt15_subset.clone();
        }
    }
    partial_pack.total_tasks = partial_pack.suites.iter().map(|s| s.total_tasks).sum();
    partial_pack.overall_pass_at_1_count =
        partial_pack.suites.iter().map(|s| s.pass_at_1_count).sum();
    partial_pack.overall_pass_all_count =
        partial_pack.suites.iter().map(|s| s.pass_all_count).sum();
    partial_pack.overall_pass_at_1_pct =
        (partial_pack.overall_pass_at_1_count as f64 / partial_pack.total_tasks as f64) * 100.0;
    partial_pack.overall_pass_all_pct =
        (partial_pack.overall_pass_all_count as f64 / partial_pack.total_tasks as f64) * 100.0;
    partial_pack.total_vision_tokens = partial_pack
        .suites
        .iter()
        .map(|s| s.total_vision_tokens)
        .sum();
    partial_pack.total_safety_blocks = partial_pack.suites.iter().map(|s| s.safety_blocks).sum();
    partial_pack.total_mid_task_steers =
        partial_pack.suites.iter().map(|s| s.mid_task_steers).sum();
    partial_pack.total_transport_errors =
        partial_pack.suites.iter().map(|s| s.transport_errors).sum();
    partial_pack.layer_telemetry = Default::default();
    partial_pack.category_breakdown.clear();

    let partial_diff = compare_bench_pack_reports(
        &shared_base,
        &partial_pack,
        &RegressionThresholds {
            fail_on_removed_category: true,
            ..Default::default()
        },
    )
    .expect("partial-suite category removal diff");
    assert!(
        !partial_diff.regressed,
        "pack-level category coverage is still intact when Work remains in skybench_core.jsonl: {:?}",
        partial_diff.regression_reasons
    );
    assert!(partial_diff.removed_categories.is_empty());

    // 4. End-to-end --bench-live CLI with --fail-on-removed-category and added_cats/removed_cats summary.
    let tmp_dir = std::env::temp_dir().join(format!("jarvis_s22_live_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
    let live_base = tmp_dir.join("rt15_base.json");
    let rt15_path = suites_dir.join("realtime_bench_15.jsonl");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let gen_out = Command::new(bin)
        .args([
            "--bench-live",
            rt15_path.to_str().expect("utf8"),
            "--trials",
            "1",
            "--replay",
            "--out",
            live_base.to_str().expect("utf8"),
            "--format",
            "json",
        ])
        .output()
        .expect("generate live baseline");
    assert!(gen_out.status.success(), "live baseline generation failed");

    let live_pass = Command::new(bin)
        .args([
            "--bench-live",
            rt15_path.to_str().expect("utf8"),
            "--trials",
            "1",
            "--replay",
            "--compare-baseline",
            live_base.to_str().expect("utf8"),
            "--fail-on-removed-category",
            "--fail-on-regression",
        ])
        .output()
        .expect("live pass");
    assert!(live_pass.status.success());
    let live_stdout = String::from_utf8_lossy(&live_pass.stdout);
    assert!(
        live_stdout.contains("added_cats=0 removed_cats=0"),
        "baseline-diff summary must include added_cats/removed_cats: {live_stdout}"
    );

    let live_fail = Command::new(bin)
        .args([
            "--bench-live",
            rt15_path.to_str().expect("utf8"),
            "--trials",
            "1",
            "--replay",
            "--category",
            "work",
            "--compare-baseline",
            live_base.to_str().expect("utf8"),
            "--fail-on-removed-category",
            "--fail-on-regression",
        ])
        .output()
        .expect("live fail");
    assert!(!live_fail.status.success());
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 5. Serde backward compatibility: legacy JSON missing new Slice 21/22 fields deserializes cleanly.
    let legacy_thresholds: RegressionThresholds = serde_json::from_str(
        r#"{"max_pass_at_1_drop_pp":0.0,"max_pass_all_drop_pp":0.0,"max_transport_error_increase":0,"max_vision_token_increase":0}"#,
    )
    .expect("legacy RegressionThresholds JSON");
    assert!(!legacy_thresholds.fail_on_removed_category);
    assert!(!legacy_thresholds.fail_on_removed_suite);
    assert!(legacy_thresholds.max_category_pass_at_1_drop_pp.is_none());

    let legacy_diff: computer_use_jarvis::bench_diff::BenchBaselineDiff = serde_json::from_str(
        r#"{
            "baseline_suite_name":"b","current_suite_name":"c",
            "baseline_trials":1,"current_trials":1,
            "pass_at_1_delta_pp":0.0,"pass_all_delta_pp":0.0,
            "p50_latency_delta_us":0,"p95_latency_delta_us":0,
            "vision_tokens_delta":0,"safety_blocks_delta":0,"transport_errors_delta":0,
            "newly_failing_tasks":[],"newly_passing_tasks":[],
            "regressed":false,"regression_reasons":[]
        }"#,
    )
    .expect("legacy BenchBaselineDiff JSON");
    assert!(legacy_diff.category_diffs.is_empty());
    assert!(legacy_diff.added_categories.is_empty());
    assert!(legacy_diff.removed_categories.is_empty());

    // 6. Hostile suite name in removed_suites is sanitized inside regression_reasons.
    let mut hostile_base = full_pack.clone();
    hostile_base.suites[1].suite_name = "evil|suite`\x1b[31m\n".to_string();
    let hostile_diff = compare_bench_pack_reports(
        &hostile_base,
        &one_suite_pack,
        &RegressionThresholds {
            fail_on_removed_suite: true,
            ..Default::default()
        },
    )
    .expect("hostile removed suite diff");
    assert!(hostile_diff.regressed);
    assert!(
        hostile_diff
            .regression_reasons
            .iter()
            .all(|r| !r.contains('\x1b')
                && !r.contains('\n')
                && !r.contains('|')
                && !r.contains('`')),
        "hostile suite name must be sanitized in regression_reasons: {:?}",
        hostile_diff.regression_reasons
    );
}
