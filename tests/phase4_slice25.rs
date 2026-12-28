use computer_use_jarvis::bench_diff::{
    BenchDiffError, CategoryBaselineDiff, MAX_THRESHOLDS_FILE_BYTES, RegressionThresholds,
    ThresholdOverrides, load_regression_thresholds_file, resolve_effective_thresholds,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::Path;
use std::process::Command;

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("jarvis_p4_s25_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_parses_thresholds_file_tracks_overrides_and_rejects_invalid_or_missing_baseline() {
    let args: Vec<String> = [
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "baselines/replay_pack_t2.json",
        "--thresholds-file",
        "baselines/replay_pack_policy.json",
        "--max-p95-ratio",
        "1.75",
        "--fail-on-removed-task",
        "--fail-on-regression",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let cmd = parse_cli_args(&args).expect("parse bench-pack with thresholds-file");
    let CliCommand::BenchPack(opts) = cmd else {
        panic!("expected BenchPack command");
    };
    assert_eq!(
        opts.thresholds_file.as_deref(),
        Some("baselines/replay_pack_policy.json")
    );
    assert_eq!(opts.threshold_overrides.max_p95_latency_ratio, Some(1.75));
    assert_eq!(opts.threshold_overrides.fail_on_removed_task, Some(true));
    assert_eq!(opts.threshold_overrides.max_pass_at_1_drop_pp, None);
    assert_eq!(opts.threshold_overrides.fail_on_removed_category, None);

    // Also valid on --bench-live
    let live_args: Vec<String> = [
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--compare-baseline",
        "base.json",
        "--thresholds-file",
        "policy.json",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let CliCommand::BenchLive(live_opts) =
        parse_cli_args(&live_args).expect("parse bench-live with thresholds-file")
    else {
        panic!("expected BenchLive command");
    };
    assert_eq!(live_opts.thresholds_file.as_deref(), Some("policy.json"));
    assert!(live_opts.threshold_overrides.is_empty());

    // Missing --compare-baseline fails closed
    let missing_base: Vec<String> = [
        "--bench-pack",
        "suites",
        "--thresholds-file",
        "baselines/replay_pack_policy.json",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let err = parse_cli_args(&missing_base).unwrap_err();
    assert!(err.to_string().contains("--compare-baseline"));

    // Duplicate --thresholds-file fails closed
    let dup: Vec<String> = [
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--thresholds-file",
        "a.json",
        "--thresholds-file",
        "b.json",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let err = parse_cli_args(&dup).unwrap_err();
    assert!(err.to_string().contains("duplicate --thresholds-file"));

    // Flag-like or hostile value fails closed with ANSI sanitization
    let hostile: Vec<String> = [
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--thresholds-file",
        "-\x1b[31mflag",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let err = parse_cli_args(&hostile).unwrap_err().to_string();
    assert!(err.contains("invalid --thresholds-file path"));
    assert!(!err.contains('\x1b'));
}

#[test]
fn load_regression_thresholds_file_round_trips_and_fails_closed() {
    let dir = temp_dir("load_policy");

    // Partial policy file uses safe defaults for omitted fields
    let partial_path = dir.join("partial.json");
    fs::write(
        &partial_path,
        r#"{
            "max_category_p95_latency_ratio": 1.5,
            "fail_on_removed_category": true,
            "fail_on_removed_task": true
        }"#,
    )
    .unwrap();
    let loaded = load_regression_thresholds_file(&partial_path).expect("load partial policy");
    assert_eq!(loaded.max_pass_at_1_drop_pp, 0.0);
    assert_eq!(loaded.max_vision_token_increase, 0);
    assert_eq!(loaded.max_category_p95_latency_ratio, Some(1.5));
    assert!(loaded.fail_on_removed_category);
    assert!(!loaded.fail_on_removed_suite);
    assert!(loaded.fail_on_removed_task);

    // Unknown/misspelled field MUST fail closed (deny_unknown_fields)
    let typo_path = dir.join("typo.json");
    fs::write(&typo_path, r#"{"max_vison_token_increase": 0}"#).unwrap();
    let err = load_regression_thresholds_file(&typo_path).unwrap_err();
    assert!(
        matches!(err, BenchDiffError::InvalidJson(_)),
        "expected InvalidJson for unknown field, got {err:?}"
    );

    // Out-of-bounds threshold MUST fail closed
    let bad_bounds = dir.join("bad_bounds.json");
    fs::write(&bad_bounds, r#"{"max_p95_latency_ratio": 0.5}"#).unwrap();
    let err = load_regression_thresholds_file(&bad_bounds).unwrap_err();
    assert!(matches!(err, BenchDiffError::InvalidThreshold(_)));

    // Path traversal fails closed
    let err = load_regression_thresholds_file(Path::new("../escape.json")).unwrap_err();
    assert!(matches!(err, BenchDiffError::InvalidPath(_)));

    // Oversized policy file (> MAX_THRESHOLDS_FILE_BYTES) fails closed
    let huge_path = dir.join("huge.json");
    let huge_body = format!(
        "{{\"max_vision_token_increase\": 0{}}}",
        " ".repeat(MAX_THRESHOLDS_FILE_BYTES as usize + 64)
    );
    fs::write(&huge_path, huge_body).unwrap();
    let err = load_regression_thresholds_file(&huge_path).unwrap_err();
    assert!(matches!(err, BenchDiffError::FileTooLarge { .. }));

    // Symlink target fails closed on Unix
    #[cfg(unix)]
    {
        let link_path = dir.join("link.json");
        std::os::unix::fs::symlink(&partial_path, &link_path).unwrap();
        let err = load_regression_thresholds_file(&link_path).unwrap_err();
        assert!(matches!(err, BenchDiffError::InvalidPath(_)));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resolve_effective_thresholds_layers_cli_overrides_over_policy_file() {
    let dir = temp_dir("layering");
    let policy_path = dir.join("strict.json");
    fs::write(
        &policy_path,
        r#"{
            "max_pass_at_1_drop_pp": 0.0,
            "max_pass_all_drop_pp": 0.0,
            "max_transport_error_increase": 0,
            "max_vision_token_increase": 0,
            "max_category_pass_at_1_drop_pp": 0.0,
            "max_category_pass_all_drop_pp": 0.0,
            "max_category_vision_token_increase": 0,
            "fail_on_removed_category": true,
            "fail_on_removed_suite": true,
            "fail_on_removed_task": false
        }"#,
    )
    .unwrap();

    let overrides = ThresholdOverrides {
        max_p95_latency_ratio: Some(2.0),
        max_vision_token_increase: Some(25),
        fail_on_removed_task: Some(true),
        ..ThresholdOverrides::default()
    };
    let effective = resolve_effective_thresholds(
        Some(&policy_path),
        &RegressionThresholds::default(),
        &overrides,
    )
    .expect("resolve layered thresholds");

    assert_eq!(effective.max_p95_latency_ratio, Some(2.0));
    assert_eq!(effective.max_vision_token_increase, 25);
    assert!(effective.fail_on_removed_task);
    // Preserved from policy file even though not set on CLI:
    assert!(effective.fail_on_removed_category);
    assert!(effective.fail_on_removed_suite);
    assert_eq!(effective.max_category_pass_at_1_drop_pp, Some(0.0));
    assert_eq!(effective.max_category_vision_token_increase, Some(0));

    // CategoryBaselineDiff::p95_latency_ratio helper edge cases
    let cdiff_normal = CategoryBaselineDiff {
        category: "Work".to_string(),
        baseline_tasks: 2,
        current_tasks: 2,
        pass_at_1_delta_pp: 0.0,
        pass_all_delta_pp: 0.0,
        p50_latency_delta_us: 0,
        baseline_p95_latency_us: 100,
        current_p95_latency_us: 250,
        p95_latency_delta_us: 150,
        vision_tokens_delta: 0,
    };
    assert_eq!(cdiff_normal.p95_latency_ratio(), Some(2.5));

    let cdiff_zero_zero = CategoryBaselineDiff {
        baseline_p95_latency_us: 0,
        current_p95_latency_us: 0,
        p95_latency_delta_us: 0,
        ..cdiff_normal.clone()
    };
    assert_eq!(cdiff_zero_zero.p95_latency_ratio(), Some(1.0));

    let cdiff_zero_pos = CategoryBaselineDiff {
        baseline_p95_latency_us: 0,
        current_p95_latency_us: 40,
        p95_latency_delta_us: 40,
        ..cdiff_normal
    };
    assert_eq!(cdiff_zero_pos.p95_latency_ratio(), None);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_cli_enforces_checked_in_policy_file_and_ci_uses_thresholds_file() {
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    // 1. Checked-in policy file passes against checked-in replay baseline
    let ok = Command::new(bin)
        .args([
            "--bench-pack",
            "suites",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            "baselines/replay_pack_t2.json",
            "--thresholds-file",
            "baselines/replay_pack_policy.json",
            "--fail-on-regression",
        ])
        .output()
        .expect("run binary with checked-in policy");
    assert!(
        ok.status.success(),
        "expected checked-in policy to pass; stderr={}",
        String::from_utf8_lossy(&ok.stderr)
    );

    // 2. Checked-in policy file rejects a removed task when filtering by --task-id
    let regressed = Command::new(bin)
        .args([
            "--bench-pack",
            "suites",
            "--trials",
            "2",
            "--replay",
            "--task-id",
            "rb15-",
            "--compare-baseline",
            "baselines/replay_pack_t2.json",
            "--thresholds-file",
            "baselines/replay_pack_policy.json",
            "--fail-on-regression",
        ])
        .output()
        .expect("run binary with filtered pack against policy");
    assert!(
        !regressed.status.success(),
        "expected checked-in policy to fail on removed suite/tasks"
    );

    // 3. Unknown field in policy file fails fast with non-zero exit
    let dir = temp_dir("cli_bad_policy");
    let bad_policy = dir.join("bad.json");
    fs::write(&bad_policy, r#"{"unknown_key": true}"#).unwrap();
    let bad = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            "baselines/replay_pack_t2.json",
            "--thresholds-file",
            bad_policy.to_str().unwrap(),
        ])
        .output()
        .expect("run binary with invalid policy file");
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("thresholds policy") || stderr.contains("invalid baseline"),
        "expected policy load error, got: {stderr}"
    );

    // 4. CI workflow uses --thresholds-file baselines/replay_pack_policy.json
    let ci_yml = fs::read_to_string(".github/workflows/ci.yml").expect("read ci.yml");
    assert!(ci_yml.contains("--thresholds-file baselines/replay_pack_policy.json"));

    let _ = fs::remove_dir_all(&dir);
}
