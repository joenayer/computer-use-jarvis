use computer_use_jarvis::bench_diff::{
    BenchBaselineDiff, RegressionThresholds, compare_bench_reports, ensure_distinct_export_path,
    export_baseline_diff,
};
use computer_use_jarvis::bench_live::{
    BenchReportFormat, LiveBenchReport, load_external_bench_file, run_external_bench_suite,
};
use computer_use_jarvis::bench_pack::{
    BenchPackBaselineDiff, BenchPackReport, compare_bench_pack_reports, export_pack_baseline_diff,
    run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{
    BenchLiveCliOptions, BenchPackCliOptions, CliCommand, parse_cli_args,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jarvis_p4_s26_{label}_{}_{}",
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
fn cli_parses_diff_out_and_enforces_validation() {
    let live = parse_cli_args(&s(&[
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--compare-baseline",
        "base.json",
        "--diff-out",
        "diff.json",
    ]))
    .expect("parse --bench-live --diff-out");
    match live {
        CliCommand::BenchLive(opts) => {
            assert_eq!(opts.diff_out_path.as_deref(), Some("diff.json"));
        }
        other => panic!("expected BenchLive, got {other:?}"),
    }

    let pack = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--diff-out",
        "diff.md",
    ]))
    .expect("parse --bench-pack --diff-out");
    match pack {
        CliCommand::BenchPack(opts) => {
            assert_eq!(opts.diff_out_path.as_deref(), Some("diff.md"));
        }
        other => panic!("expected BenchPack, got {other:?}"),
    }

    // --diff-out requires --compare-baseline
    let err = parse_cli_args(&s(&[
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--diff-out",
        "diff.json",
    ]))
    .expect_err("diff-out without compare-baseline must fail");
    assert!(err.0.contains("--compare-baseline"), "err={}", err.0);

    // Duplicate --diff-out
    let err = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--diff-out",
        "a.json",
        "--diff-out",
        "b.json",
    ]))
    .expect_err("duplicate --diff-out must fail");
    assert!(err.0.contains("duplicate --diff-out"), "err={}", err.0);

    // Empty / flag-like / missing value
    for bad in ["", "   ", "-x"] {
        let err = parse_cli_args(&s(&[
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--compare-baseline",
            "base.json",
            "--diff-out",
            bad,
        ]))
        .expect_err("invalid --diff-out path must fail");
        assert!(err.0.contains("invalid --diff-out path"), "err={}", err.0);
    }
    let err = parse_cli_args(&s(&[
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--compare-baseline",
        "base.json",
        "--diff-out",
    ]))
    .expect_err("missing --diff-out value must fail");
    assert!(
        err.0.contains("missing value for --diff-out"),
        "err={}",
        err.0
    );

    // Lexical collision with --out, --compare-baseline, and --thresholds-file
    let err = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--out",
        "report.json",
        "--diff-out",
        "report.json",
    ]))
    .expect_err("diff-out == out must fail");
    assert!(err.0.contains("--diff-out"), "err={}", err.0);

    let err = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--diff-out",
        "base.json",
    ]))
    .expect_err("diff-out == compare-baseline must fail");
    assert!(err.0.contains("--diff-out"), "err={}", err.0);

    let err = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--compare-baseline",
        "base.json",
        "--thresholds-file",
        "policy.json",
        "--diff-out",
        "policy.json",
    ]))
    .expect_err("diff-out == thresholds-file must fail");
    assert!(err.0.contains("--diff-out"), "err={}", err.0);

    // Legacy serde(default) backwards-compat
    let legacy_live = r#"{
        "suite_path": "suites/skybench_core.jsonl",
        "trials": 2,
        "json_output": false,
        "execution_mode": null,
        "no_l2": false,
        "no_l3": false
    }"#;
    let parsed_live: BenchLiveCliOptions =
        serde_json::from_str(legacy_live).expect("legacy BenchLiveCliOptions");
    assert_eq!(parsed_live.diff_out_path, None);

    let legacy_pack = r#"{
        "pack_dir": "suites",
        "trials": 2,
        "json_output": false,
        "execution_mode": null,
        "no_l2": false,
        "no_l3": false
    }"#;
    let parsed_pack: BenchPackCliOptions =
        serde_json::from_str(legacy_pack).expect("legacy BenchPackCliOptions");
    assert_eq!(parsed_pack.diff_out_path, None);
}

#[test]
fn export_baseline_diff_writes_json_markdown_and_blocks_traversal_and_symlink() {
    let dir = unique_temp_dir("live_diff_export");
    let tasks = load_external_bench_file(Path::new("suites/skybench_core.jsonl"))
        .expect("load skybench_core");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let report = rt.block_on(run_external_bench_suite(
        "suites/skybench_core.jsonl",
        &tasks,
        2,
    ));
    let diff = compare_bench_reports(&report, &report, &RegressionThresholds::default())
        .expect("compare reports");

    let json_path = dir.join("live_diff.json");
    export_baseline_diff(&diff, &json_path, BenchReportFormat::Json).expect("export json diff");
    let parsed: BenchBaselineDiff =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read json diff"))
            .expect("parse json diff");
    assert!(!parsed.regressed);
    assert_eq!(parsed.baseline_suite_name, diff.baseline_suite_name);
    assert_eq!(parsed.category_diffs.len(), diff.category_diffs.len());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&json_path).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "exported diff must be 0600 on unix");
    }

    let md_path = dir.join("live_diff.md");
    export_baseline_diff(&diff, &md_path, BenchReportFormat::Markdown).expect("export md diff");
    let md = fs::read_to_string(&md_path).expect("read md diff");
    assert!(
        md.starts_with("## Baseline Regression Diff"),
        "standalone markdown should start cleanly without leading newline: {md:?}"
    );

    // Path traversal blocked
    let traversal = dir.join("..").join("escape_diff.json");
    assert!(
        export_baseline_diff(&diff, &traversal, BenchReportFormat::Json).is_err(),
        "path traversal must be rejected"
    );

    #[cfg(unix)]
    {
        let real_target = dir.join("real.json");
        fs::write(&real_target, b"{}").expect("write real target");
        let link_path = dir.join("link_diff.json");
        std::os::unix::fs::symlink(&real_target, &link_path).expect("create symlink");
        assert!(
            export_baseline_diff(&diff, &link_path, BenchReportFormat::Json).is_err(),
            "symlink target must be rejected"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_pack_baseline_diff_writes_json_markdown_and_blocks_traversal() {
    let dir = unique_temp_dir("pack_diff_export");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let pack = rt
        .block_on(run_bench_pack_replay(Path::new("suites"), 2))
        .expect("run pack replay");
    let diff = compare_bench_pack_reports(&pack, &pack, &RegressionThresholds::default())
        .expect("compare pack reports");

    let json_path = dir.join("pack_diff.json");
    export_pack_baseline_diff(&diff, &json_path, BenchReportFormat::Json)
        .expect("export pack json diff");
    let parsed: BenchPackBaselineDiff =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read pack json diff"))
            .expect("parse pack json diff");
    assert!(!parsed.regressed);
    assert_eq!(parsed.suite_diffs.len(), diff.suite_diffs.len());
    assert_eq!(parsed.category_diffs.len(), diff.category_diffs.len());

    let md_path = dir.join("pack_diff.md");
    export_pack_baseline_diff(&diff, &md_path, BenchReportFormat::Markdown)
        .expect("export pack md diff");
    let md = fs::read_to_string(&md_path).expect("read pack md diff");
    assert!(
        md.starts_with("## Pack Baseline Regression Diff"),
        "standalone pack markdown should start cleanly: {md:?}"
    );

    let traversal = dir.join("..").join("escape_pack_diff.json");
    assert!(
        export_pack_baseline_diff(&diff, &traversal, BenchReportFormat::Json).is_err(),
        "path traversal must be rejected"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ensure_distinct_export_path_catches_canonical_collisions() {
    let dir = unique_temp_dir("collision_guard");
    let base = dir.join("base.json");
    fs::write(&base, b"{}").expect("write base");

    let dotted_base = dir.join(".").join("base.json");
    let err = ensure_distinct_export_path(&dotted_base, &[("--compare-baseline", base.as_path())])
        .expect_err("canonical collision with existing file must fail");
    assert!(err.contains("--compare-baseline"), "err={err}");

    let non_existent_out = dir.join("report.json");
    let dotted_out = dir.join(".").join("report.json");
    let err = ensure_distinct_export_path(&dotted_out, &[("--out", non_existent_out.as_path())])
        .expect_err("canonical collision with non-existent sibling must fail");
    assert!(err.contains("--out"), "err={err}");

    let distinct = dir.join("diff.json");
    ensure_distinct_export_path(
        &distinct,
        &[
            ("--compare-baseline", base.as_path()),
            ("--out", non_existent_out.as_path()),
        ],
    )
    .expect("distinct file in same directory must succeed");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_bench_live_exports_diff_out_even_on_regression_failure() {
    let dir = unique_temp_dir("bin_live_diff");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let base_path = dir.join("base.json");
    let base_run = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--out",
            base_path.to_str().unwrap(),
        ])
        .output()
        .expect("generate baseline");
    assert!(base_run.status.success());

    // Passing run: --out report.json + --diff-out diff.md (independent format inference)
    let report_path = dir.join("report.json");
    let diff_md_path = dir.join("diff.md");
    let pass = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().unwrap(),
            "--out",
            report_path.to_str().unwrap(),
            "--diff-out",
            diff_md_path.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run live pass with diff-out");
    assert!(
        pass.status.success(),
        "expected pass; stderr={}",
        String::from_utf8_lossy(&pass.stderr)
    );
    let _parsed_report: LiveBenchReport =
        serde_json::from_str(&fs::read_to_string(&report_path).expect("read report.json"))
            .expect("report.json must remain valid JSON");
    let md = fs::read_to_string(&diff_md_path).expect("read diff.md");
    assert!(md.starts_with("## Baseline Regression Diff"));

    // Regression failure run: synthetic 1us baseline + --max-p95-ratio 1.0 --fail-on-regression
    // Must exit non-zero AND still emit the machine-readable diff JSON artifact!
    let mut fast_base: LiveBenchReport =
        serde_json::from_str(&fs::read_to_string(&base_path).expect("read base"))
            .expect("parse base");
    fast_base.p50_latency_us = 1;
    fast_base.p95_latency_us = 1;
    let fast_base_path = dir.join("fast_base.json");
    fs::write(
        &fast_base_path,
        serde_json::to_string_pretty(&fast_base).unwrap(),
    )
    .expect("write fast base");

    let regressed_diff_path = dir.join("regressed_diff.json");
    let fail = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            fast_base_path.to_str().unwrap(),
            "--max-p95-ratio",
            "1.0",
            "--diff-out",
            regressed_diff_path.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run live regression with diff-out");
    assert!(!fail.status.success(), "expected regression exit code");
    let regressed_diff: BenchBaselineDiff = serde_json::from_str(
        &fs::read_to_string(&regressed_diff_path).expect("diff-out must be written on regression"),
    )
    .expect("parse regressed diff json");
    assert!(regressed_diff.regressed);
    assert!(!regressed_diff.regression_reasons.is_empty());

    // Canonical collision via binary must fail without clobbering baseline
    let original_bytes = fs::read(&base_path).expect("read original base");
    let dotted_base = dir.join(".").join("base.json");
    let collide = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().unwrap(),
            "--diff-out",
            dotted_base.to_str().unwrap(),
        ])
        .output()
        .expect("run colliding diff-out");
    assert!(!collide.status.success(), "colliding diff-out must fail");
    assert_eq!(
        fs::read(&base_path).expect("re-read base"),
        original_bytes,
        "baseline file must not be overwritten"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_bench_pack_exports_diff_out_json_markdown_and_on_regression() {
    let dir = unique_temp_dir("bin_pack_diff");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let pack_diff_json = dir.join("pack_diff.json");
    let pass = Command::new(bin)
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
            "--diff-out",
            pack_diff_json.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run pack pass with diff-out json");
    assert!(
        pass.status.success(),
        "expected pack pass; stderr={}",
        String::from_utf8_lossy(&pass.stderr)
    );
    let parsed: BenchPackBaselineDiff =
        serde_json::from_str(&fs::read_to_string(&pack_diff_json).expect("read pack_diff.json"))
            .expect("parse pack_diff.json");
    assert!(!parsed.regressed);
    assert!(!parsed.suite_diffs.is_empty());

    // Standalone Markdown diff export on bench-pack
    let pack_diff_md = dir.join("pack_diff.md");
    let pass_md = Command::new(bin)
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
            "--diff-out",
            pack_diff_md.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run pack pass with diff-out md");
    assert!(
        pass_md.status.success(),
        "expected pack md pass; stderr={}",
        String::from_utf8_lossy(&pass_md.stderr)
    );
    let md = fs::read_to_string(&pack_diff_md).expect("read pack_diff.md");
    assert!(md.starts_with("## Pack Baseline Regression Diff"));

    // Regression failure case on bench-pack: must exit non-zero AND write pack diff JSON
    let mut fast_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");
    fast_pack.p50_latency_us = 1;
    fast_pack.p95_latency_us = 1;
    let fast_pack_path = dir.join("fast_pack_base.json");
    fs::write(
        &fast_pack_path,
        serde_json::to_string_pretty(&fast_pack).unwrap(),
    )
    .expect("write fast pack base");

    let regressed_pack_diff = dir.join("regressed_pack_diff.json");
    let fail = Command::new(bin)
        .args([
            "--bench-pack",
            "suites",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            fast_pack_path.to_str().unwrap(),
            "--max-p95-ratio",
            "1.0",
            "--diff-out",
            regressed_pack_diff.to_str().unwrap(),
            "--fail-on-regression",
        ])
        .output()
        .expect("run pack regression with diff-out");
    assert!(!fail.status.success(), "expected pack regression exit code");
    let parsed_reg: BenchPackBaselineDiff = serde_json::from_str(
        &fs::read_to_string(&regressed_pack_diff).expect("pack diff-out must be written on fail"),
    )
    .expect("parse regressed pack diff json");
    assert!(parsed_reg.regressed);
    assert!(!parsed_reg.regression_reasons.is_empty());

    let _ = fs::remove_dir_all(&dir);
}
