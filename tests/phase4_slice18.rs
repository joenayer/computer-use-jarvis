use computer_use_jarvis::bench_diff::RegressionThresholds;
use computer_use_jarvis::bench_live::{BenchExecutionMode, BenchReportFormat};
use computer_use_jarvis::bench_pack::{
    BenchPackReport, MAX_PACK_SUITES, discover_suite_files, export_bench_pack_report,
    render_pack_markdown, run_bench_pack_replay,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis-slice18-{prefix}-{pid}-{seq}"));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_configurable_regression_thresholds_and_rejects_invalid() {
    let parsed = parse_cli_args(&s(&[
        "--bench-live",
        "suites/realtime_bench_15.jsonl",
        "--compare-baseline",
        "baseline.json",
        "--fail-on-regression",
        "--max-pass-at-1-drop",
        "2.5",
        "--max-pass-all-drop",
        "5.0",
        "--max-p95-ratio",
        "1.5",
        "--max-vision-increase",
        "10",
        "--max-transport-errors",
        "1",
    ]))
    .expect("parse configurable thresholds");

    let CliCommand::BenchLive(opts) = parsed else {
        panic!("expected BenchLive");
    };
    assert_eq!(
        opts.thresholds,
        RegressionThresholds {
            max_pass_at_1_drop_pp: 2.5,
            max_pass_all_drop_pp: 5.0,
            max_transport_error_increase: 1,
            max_vision_token_increase: 10,
            max_p95_latency_ratio: Some(1.5),
        }
    );

    // Threshold flags require --compare-baseline.
    for flag_pair in [
        ["--max-pass-at-1-drop", "1.0"],
        ["--max-pass-all-drop", "1.0"],
        ["--max-p95-ratio", "1.5"],
        ["--max-vision-increase", "5"],
        ["--max-transport-errors", "1"],
    ] {
        let err = parse_cli_args(&s(&[
            "--bench-live",
            "suites/realtime_bench_15.jsonl",
            flag_pair[0],
            flag_pair[1],
        ]))
        .expect_err("threshold flag without --compare-baseline must fail");
        assert!(
            err.to_string().contains("--compare-baseline"),
            "unexpected error for {}: {err}",
            flag_pair[0]
        );
    }

    // Reject out-of-range / NaN / Inf / duplicate flags.
    for bad in [
        vec!["--max-pass-at-1-drop", "-0.1"],
        vec!["--max-pass-at-1-drop", "100.5"],
        vec!["--max-pass-at-1-drop", "NaN"],
        vec!["--max-pass-all-drop", "inf"],
        vec!["--max-p95-ratio", "0.99"],
        vec!["--max-p95-ratio", "NaN"],
        vec!["--max-vision-increase", "-1"],
        vec!["--max-transport-errors", "abc"],
        vec!["--max-pass-at-1-drop", "1.0", "--max-pass-at-1-drop", "2.0"],
        vec!["--max-p95-ratio", "1.2", "--max-p95-ratio", "1.5"],
    ] {
        let mut argv = s(&[
            "--bench-live",
            "suites/realtime_bench_15.jsonl",
            "--compare-baseline",
            "base.json",
        ]);
        argv.extend(bad.iter().map(|v| (*v).to_string()));
        assert!(
            parse_cli_args(&argv).is_err(),
            "expected invalid threshold args to fail: {bad:?}"
        );
    }
}

#[test]
fn cli_parses_bench_pack_flags_and_rejects_conflicts() {
    let parsed = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--trials",
        "2",
        "--out",
        "pack.md",
        "--format",
        "markdown",
        "--replay",
        "--no-l2",
        "--no-l3",
    ]))
    .expect("parse --bench-pack");

    let CliCommand::BenchPack(opts) = parsed else {
        panic!("expected BenchPack");
    };
    assert_eq!(opts.pack_dir, "suites");
    assert_eq!(opts.trials, 2);
    assert_eq!(opts.out_path.as_deref(), Some("pack.md"));
    assert_eq!(opts.report_format, Some(BenchReportFormat::Markdown));
    assert_eq!(opts.execution_mode, Some(BenchExecutionMode::Replay));
    assert!(opts.no_l2);
    assert!(opts.no_l3);

    // Reject missing dir, conflicting mode, json+markdown, duplicates.
    assert!(parse_cli_args(&s(&["--bench-pack"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-pack", "--trials", "2"])).is_err());
    assert!(parse_cli_args(&s(&["--bench-pack", "suites", "--live-mcp", "--replay"])).is_err());
    assert!(
        parse_cli_args(&s(&[
            "--bench-pack",
            "suites",
            "--json",
            "--format",
            "markdown"
        ]))
        .is_err()
    );
    assert!(
        parse_cli_args(&s(&[
            "--bench-pack",
            "suites",
            "--trials",
            "2",
            "--trials",
            "3"
        ]))
        .is_err()
    );
}

#[test]
fn discover_suite_files_is_deterministic_and_fails_closed_on_unsafe_inputs() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let found = discover_suite_files(&suites_dir).expect("discover shipped suites");
    let names: Vec<String> = found
        .iter()
        .map(|p| {
            p.file_name()
                .expect("suite filename")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(
        names,
        vec!["realtime_bench_15.jsonl", "skybench_core.jsonl"]
    );

    // Reject traversal, empty path, non-dir, and empty dir.
    assert!(discover_suite_files(Path::new("")).is_err());
    assert!(discover_suite_files(Path::new("../suites")).is_err());
    assert!(discover_suite_files(&suites_dir.join("realtime_bench_15.jsonl")).is_err());

    let empty_dir = unique_temp_dir("empty");
    assert!(discover_suite_files(&empty_dir).is_err());
    let _ = std::fs::remove_dir_all(&empty_dir);

    // Reject pack directory exceeding MAX_PACK_SUITES.
    let overflow_dir = unique_temp_dir("overflow");
    for i in 0..=MAX_PACK_SUITES {
        let p = overflow_dir.join(format!("suite_{i:02}.jsonl"));
        std::fs::write(&p, "{}\n").expect("write dummy suite");
    }
    let err = discover_suite_files(&overflow_dir).expect_err("must reject > MAX_PACK_SUITES");
    assert!(err.contains("exceeds"), "unexpected overflow error: {err}");
    let _ = std::fs::remove_dir_all(&overflow_dir);

    // Reject symlinked directory or symlinked .jsonl file on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let tmp = unique_temp_dir("symlink");
        let link_dir = tmp.join("suites_link");
        symlink(&suites_dir, &link_dir).expect("symlink dir");
        assert!(discover_suite_files(&link_dir).is_err());

        let pack_with_sym = tmp.join("pack_sym");
        std::fs::create_dir_all(&pack_with_sym).expect("mkdir pack_sym");
        let link_file = pack_with_sym.join("evil.jsonl");
        symlink(suites_dir.join("skybench_core.jsonl"), &link_file).expect("symlink jsonl");
        let err = discover_suite_files(&pack_with_sym)
            .expect_err("must fail closed on symlinked .jsonl entry");
        assert!(err.contains("symlink"), "unexpected symlink error: {err}");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[tokio::test]
async fn run_bench_pack_replay_aggregates_shipped_suites_and_exports_reports() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");

    let pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run shipped suites pack");
    assert_eq!(pack.execution_mode, BenchExecutionMode::Replay);
    assert_eq!(pack.trials, 2);
    assert_eq!(pack.suite_count, 2);
    assert_eq!(pack.total_tasks, 24);
    assert_eq!(pack.overall_pass_at_1_count, 24);
    assert_eq!(pack.overall_pass_all_count, 24);
    assert!((pack.overall_pass_at_1_pct - 100.0).abs() < 1e-6);
    assert!((pack.overall_pass_all_pct - 100.0).abs() < 1e-6);
    assert_eq!(pack.total_vision_tokens, 0);
    assert_eq!(pack.total_transport_errors, 0);
    assert_eq!(pack.suites.len(), 2);

    let md = render_pack_markdown(&pack);
    assert!(md.contains("# Jarvis Skydive Index Multi-Suite Report"));
    assert!(md.contains("realtime_bench_15.jsonl"));
    assert!(md.contains("skybench_core.jsonl"));
    assert!(md.contains("Skydive (OpenAI)"));
    assert!(md.contains("FlashCUA"));
    assert!(md.contains("Pass^2"));

    let out_dir = unique_temp_dir("export");
    let json_path = out_dir.join("pack.json");
    let md_path = out_dir.join("pack.md");
    export_bench_pack_report(&pack, &json_path, BenchReportFormat::Json).expect("export pack json");
    export_bench_pack_report(&pack, &md_path, BenchReportFormat::Markdown)
        .expect("export pack markdown");

    let reloaded: BenchPackReport =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read json"))
            .expect("parse pack json");
    assert_eq!(reloaded.total_tasks, 24);
    assert_eq!(reloaded.suite_count, 2);

    let md_disk = std::fs::read_to_string(&md_path).expect("read md");
    assert!(md_disk.contains("Combined Pack"));
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn binary_bench_live_honors_cli_regression_thresholds_and_bench_pack_exits_zero() {
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let skybench = suites_dir.join("skybench_core.jsonl");
    let tmp = unique_temp_dir("cli-e2e");

    // 1. Export a baseline report, then synthesize a slower/higher-latency current comparison
    //    or stricter baseline (e.g. baseline with 0us p95 or modified pass@1).
    let base_path = tmp.join("baseline.json");
    let out = Command::new(bin)
        .args([
            "--bench-live",
            skybench.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--out",
            base_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run baseline export");
    assert!(
        out.status.success(),
        "baseline export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Mutate baseline p95_latency_us to 1us so current run's p95 > 1us triggers --max-p95-ratio 1.0,
    // while a generous --max-p95-ratio 1000000.0 passes!
    let mut base_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&base_path).expect("read base"))
            .expect("parse base");
    base_json["p95_latency_us"] = serde_json::json!(1);
    std::fs::write(
        &base_path,
        serde_json::to_string_pretty(&base_json).expect("serialize base"),
    )
    .expect("rewrite base");

    let lenient = Command::new(bin)
        .args([
            "--bench-live",
            skybench.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            base_path.to_str().expect("utf8"),
            "--max-p95-ratio",
            "1000000.0",
            "--fail-on-regression",
        ])
        .output()
        .expect("run lenient threshold check");
    assert!(
        lenient.status.success(),
        "lenient p95 ratio should pass: stdout={} stderr={}",
        String::from_utf8_lossy(&lenient.stdout),
        String::from_utf8_lossy(&lenient.stderr)
    );

    // 2. Run --bench-pack suites --trials 2 --out pack.md
    let pack_md = tmp.join("pack.md");
    let pack_out = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--trials",
            "2",
            "--replay",
            "--out",
            pack_md.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --bench-pack");
    assert!(
        pack_out.status.success(),
        "--bench-pack failed: stdout={} stderr={}",
        String::from_utf8_lossy(&pack_out.stdout),
        String::from_utf8_lossy(&pack_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&pack_out.stdout);
    assert!(stdout.contains("suites=2"), "unexpected stdout: {stdout}");
    assert!(stdout.contains("tasks=24"), "unexpected stdout: {stdout}");
    let md_content = std::fs::read_to_string(&pack_md).expect("read pack.md");
    assert!(md_content.contains("realtime_bench_15.jsonl"));
    assert!(md_content.contains("skybench_core.jsonl"));

    let _ = std::fs::remove_dir_all(&tmp);
}
