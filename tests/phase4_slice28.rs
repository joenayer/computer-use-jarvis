use computer_use_jarvis::bench_live::{BenchReportFormat, LiveBenchReport};
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendReport, MAX_TREND_REPORTS, TrendArtifactKind, analyze_bench_trend_files,
    export_bench_trend_report, render_bench_trend_markdown,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis_s28_{prefix}_{pid}_{id}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_parses_bench_trend_flags_and_enforces_validation() {
    let args: Vec<String> = [
        "--bench-trend",
        "r1.json",
        "r2.json",
        "r3.json",
        "--out",
        "trend.md",
        "--format",
        "markdown",
        "--fail-on-flaky",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let cmd = parse_cli_args(&args).expect("valid --bench-trend");
    match cmd {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.report_paths, vec!["r1.json", "r2.json", "r3.json"]);
            assert_eq!(opts.out_path.as_deref(), Some("trend.md"));
            assert_eq!(opts.report_format, Some(BenchReportFormat::Markdown));
            assert!(opts.fail_on_flaky);
            assert!(!opts.json_output);
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    // Reject < 2 paths, conflicting --json + --format markdown, duplicate flags, --out collision
    for bad in [
        vec!["--bench-trend"],
        vec!["--bench-trend", "only_one.json"],
        vec!["--bench-trend", "r1.json", "--json"],
        vec![
            "--bench-trend",
            "r1.json",
            "r2.json",
            "--json",
            "--format",
            "markdown",
        ],
        vec!["--bench-trend", "r1.json", "r2.json", "--json", "--json"],
        vec![
            "--bench-trend",
            "r1.json",
            "r2.json",
            "--fail-on-flaky",
            "--fail-on-flaky",
        ],
        vec!["--bench-trend", "r1.json", "r2.json", "--out", "r2.json"],
        vec!["--bench-trend", "r1.json", "r2.json", "--out"],
        vec![
            "--bench-trend",
            "r1.json",
            "r2.json",
            "--out",
            "a.md",
            "--out",
            "b.md",
        ],
        vec!["--bench-trend", "r1.json", "r2.json", "--format"],
        vec![
            "--bench-trend",
            "r1.json",
            "r2.json",
            "--format",
            "json",
            "--format",
            "markdown",
        ],
        vec!["--bench-trend", "r1.json", "r2.json", "--json", "r3.json"],
        vec!["--bench-trend", "r1.json", "r2.json", "--unknown-flag"],
    ] {
        let argv: Vec<String> = bad.into_iter().map(String::from).collect();
        assert!(
            parse_cli_args(&argv).is_err(),
            "expected error for argv={argv:?}"
        );
    }

    // Adversarial --format value is sanitized in error output
    let bad_fmt_err = BenchReportFormat::parse("yaml\x1b[31mred\x1b[0m").unwrap_err();
    assert!(!bad_fmt_err.contains('\x1b'), "err={bad_fmt_err}");

    // Reject > MAX_TREND_REPORTS paths
    let mut too_many = vec!["--bench-trend".to_string()];
    for i in 0..=MAX_TREND_REPORTS {
        too_many.push(format!("r{i}.json"));
    }
    assert!(parse_cli_args(&too_many).is_err());
}

#[test]
fn analyze_bench_trend_files_detects_pack_deltas_flaky_tasks_and_fails_closed() {
    let dir = unique_temp_dir("analyze_pack");
    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    // Run 1: baseline pack (100% pass)
    let r1_path = dir.join("run1.json");
    fs::write(&r1_path, serde_json::to_string_pretty(&base_pack).unwrap()).unwrap();

    // Run 2: flip first task in first suite to fail pass_all (flaky!) + raise p95 latency
    let mut r2 = base_pack.clone();
    let flaked_suite_name = r2.suites[0].suite_name.clone();
    let flaked_task_id = r2.suites[0].results[0].id.clone();
    r2.suites[0].results[0].pass_all = false;
    r2.suites[0].pass_all_count = r2.suites[0].pass_all_count.saturating_sub(1);
    r2.suites[0].pass_all_pct =
        (r2.suites[0].pass_all_count as f64 / r2.suites[0].total_tasks as f64) * 100.0;
    r2.suites[0].category_breakdown.clear();
    r2.overall_pass_all_count = r2.overall_pass_all_count.saturating_sub(1);
    r2.overall_pass_all_pct = (r2.overall_pass_all_count as f64 / r2.total_tasks as f64) * 100.0;
    r2.category_breakdown.clear();
    r2.p95_latency_us = r2.p95_latency_us.saturating_add(500);
    let r2_path = dir.join("run2.json");
    fs::write(&r2_path, serde_json::to_string_pretty(&r2).unwrap()).unwrap();

    // Run 3: back to 100% pass (so task flipped pass -> fail -> pass = 2 flips!)
    let mut r3 = base_pack.clone();
    r3.p95_latency_us = r3.p95_latency_us.saturating_add(200);
    let r3_path = dir.join("run3.json");
    fs::write(&r3_path, serde_json::to_string_pretty(&r3).unwrap()).unwrap();

    let trend =
        analyze_bench_trend_files(&[r1_path.as_path(), r2_path.as_path(), r3_path.as_path()])
            .expect("analyze 3-run pack trend");
    assert_eq!(trend.artifact_kind, TrendArtifactKind::Pack);
    assert_eq!(trend.run_count, 3);
    assert_eq!(trend.trials, base_pack.trials);
    assert_eq!(trend.points.len(), 3);
    assert_eq!(trend.p95_latency_delta_us, 200);
    assert_eq!(trend.max_p95_latency_us, base_pack.p95_latency_us + 500);
    assert_eq!(trend.flaky_tasks.len(), 1);
    let expected_key = format!("{flaked_suite_name}::{flaked_task_id}");
    assert_eq!(trend.flaky_tasks[0].task_id, expected_key);
    assert_eq!(trend.flaky_tasks[0].runs_observed, 3);
    assert_eq!(trend.flaky_tasks[0].pass_all_runs, 2);
    assert_eq!(trend.flaky_tasks[0].flips, 2);

    // Markdown rendering & atomic export (JSON + Markdown, interpolated Pass^N header)
    let md = render_bench_trend_markdown(&trend);
    assert!(md.starts_with("## Benchmark Trend Report"));
    assert!(md.contains(&expected_key));
    assert!(
        md.contains(&format!("| Pass^{} Runs |", base_pack.trials)),
        "md={md}"
    );
    let out_json = dir.join("trend_out.json");
    export_bench_trend_report(&trend, &out_json, BenchReportFormat::Json).expect("export json");
    let reloaded: BenchTrendReport =
        serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).expect("reload trend");
    assert_eq!(reloaded, trend);
    let out_md = dir.join("trend_out.md");
    export_bench_trend_report(&trend, &out_md, BenchReportFormat::Markdown).expect("export md");
    assert_eq!(fs::read_to_string(&out_md).unwrap(), md);

    // Fail closed on mixed Pack + Suite reports
    let suite_path = dir.join("suite_only.json");
    fs::write(
        &suite_path,
        serde_json::to_string_pretty(&base_pack.suites[0]).unwrap(),
    )
    .unwrap();
    let mix_err = analyze_bench_trend_files(&[r1_path.as_path(), suite_path.as_path()])
        .expect_err("mixed pack + suite must fail closed");
    assert!(
        mix_err.to_string().contains("single-suite")
            && mix_err.to_string().contains("benchmark pack"),
        "err={mix_err}"
    );

    // Fail closed on < 2 files
    assert!(analyze_bench_trend_files(&[r1_path.as_path()]).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_bench_trend_supports_json_markdown_export_collision_and_fail_on_flaky() {
    let dir = unique_temp_dir("bin_trend");
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    // Generate two suite reports
    let s1 = dir.join("suite_r1.json");
    let gen_out = Command::new(bin)
        .args([
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--trials",
            "2",
            "--replay",
            "--out",
            s1.to_str().unwrap(),
        ])
        .output()
        .expect("generate suite r1");
    assert!(gen_out.status.success());

    let mut s2_report: LiveBenchReport =
        serde_json::from_str(&fs::read_to_string(&s1).unwrap()).expect("parse suite r1");
    s2_report.results[0].pass_all = false;
    s2_report.pass_all_count = s2_report.pass_all_count.saturating_sub(1);
    s2_report.pass_all_pct =
        (s2_report.pass_all_count as f64 / s2_report.total_tasks as f64) * 100.0;
    s2_report.category_breakdown.clear();
    let s2 = dir.join("suite_r2.json");
    fs::write(&s2, serde_json::to_string_pretty(&s2_report).unwrap()).unwrap();

    // 1. Stable pack trend with --json -> pure JSON stdout + summary stderr
    let stable_json = Command::new(bin)
        .args([
            "--bench-trend",
            "baselines/replay_pack_t2.json",
            "baselines/replay_pack_t2.json",
            "--json",
            "--fail-on-flaky",
        ])
        .output()
        .expect("run stable pack trend --json");
    assert!(
        stable_json.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&stable_json.stderr)
    );
    let parsed: BenchTrendReport =
        serde_json::from_slice(&stable_json.stdout).expect("valid BenchTrendReport JSON");
    assert_eq!(parsed.artifact_kind, TrendArtifactKind::Pack);
    assert!(parsed.flaky_tasks.is_empty());
    assert!(
        String::from_utf8_lossy(&stable_json.stderr).contains("bench-trend [STABLE]:"),
        "stderr={}",
        String::from_utf8_lossy(&stable_json.stderr)
    );

    // 2. Flaky suite trend with --fail-on-flaky + --out markdown -> exit code 1 AND --out written
    let flaky_md = dir.join("flaky_trend.md");
    let flaky_run = Command::new(bin)
        .args([
            "--bench-trend",
            s1.to_str().unwrap(),
            s2.to_str().unwrap(),
            "--out",
            flaky_md.to_str().unwrap(),
            "--fail-on-flaky",
        ])
        .output()
        .expect("run flaky suite trend");
    assert_eq!(flaky_run.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&flaky_run.stderr).contains("flaky:"),
        "stderr={}",
        String::from_utf8_lossy(&flaky_run.stderr)
    );
    let md = fs::read_to_string(&flaky_md).expect("flaky_md written even on exit 1");
    assert!(md.starts_with("## Benchmark Trend Report"));
    assert!(md.contains(&s2_report.results[0].id));

    // 3. --format markdown stdout
    let md_stdout = Command::new(bin)
        .args([
            "--bench-trend",
            s1.to_str().unwrap(),
            s1.to_str().unwrap(),
            "--format",
            "markdown",
        ])
        .output()
        .expect("run suite trend --format markdown");
    assert!(md_stdout.status.success());
    assert!(String::from_utf8_lossy(&md_stdout.stdout).starts_with("## Benchmark Trend Report"));

    // 4. Binary --out *.json export
    let out_json_cli = dir.join("cli_trend.json");
    let json_export_run = Command::new(bin)
        .args([
            "--bench-trend",
            s1.to_str().unwrap(),
            s2.to_str().unwrap(),
            "--out",
            out_json_cli.to_str().unwrap(),
        ])
        .output()
        .expect("run --bench-trend --out *.json");
    assert!(json_export_run.status.success());
    let exported_cli: BenchTrendReport =
        serde_json::from_str(&fs::read_to_string(&out_json_cli).unwrap())
            .expect("parse cli_trend.json");
    assert_eq!(exported_cli.artifact_kind, TrendArtifactKind::Suite);
    assert_eq!(exported_cli.flaky_tasks.len(), 1);

    // 5. Canonical collision (--out ./suite_r1.json) must fail closed without clobbering
    let orig = fs::read(&s1).unwrap();
    let dotted = dir.join(".").join("suite_r1.json");
    let collide = Command::new(bin)
        .args([
            "--bench-trend",
            s1.to_str().unwrap(),
            s2.to_str().unwrap(),
            "--out",
            dotted.to_str().unwrap(),
        ])
        .output()
        .expect("run colliding --bench-trend");
    assert_eq!(collide.status.code(), Some(1));
    assert_eq!(fs::read(&s1).unwrap(), orig);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_trend_catches_intra_run_flakiness_avoids_delimiter_collision_and_validates_edge_cases() {
    let dir = unique_temp_dir("edge_cases");
    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    // 1. Consistent intra-run flakiness (pass_at_1=true, pass_all=false in ALL runs -> flips=0)
    let mut intra = base_pack.suites[0].clone();
    intra.results[0].pass_at_1 = true;
    intra.results[0].pass_all = false;
    intra.pass_all_count = intra.pass_all_count.saturating_sub(1);
    intra.pass_all_pct = (intra.pass_all_count as f64 / intra.total_tasks as f64) * 100.0;
    intra.category_breakdown.clear();
    let intra_r1 = dir.join("intra_r1.json");
    let intra_r2 = dir.join("intra_r2.json");
    let intra_json = serde_json::to_string_pretty(&intra).unwrap();
    fs::write(&intra_r1, &intra_json).unwrap();
    fs::write(&intra_r2, &intra_json).unwrap();

    let intra_trend = analyze_bench_trend_files(&[intra_r1.as_path(), intra_r2.as_path()])
        .expect("analyze consistent intra-run flaky suite");
    assert_eq!(intra_trend.flaky_tasks.len(), 1);
    assert_eq!(intra_trend.flaky_tasks[0].task_id, intra.results[0].id);
    assert_eq!(intra_trend.flaky_tasks[0].runs_observed, 2);
    assert_eq!(intra_trend.flaky_tasks[0].pass_at_1_runs, 2);
    assert_eq!(intra_trend.flaky_tasks[0].pass_all_runs, 0);
    assert_eq!(intra_trend.flaky_tasks[0].flips, 0);

    // 2. Pack `::` delimiter collision safety: ("a::b", "c") vs ("a", "b::c") stay distinct
    let mut delim_pack = base_pack.clone();
    assert!(delim_pack.suites.len() >= 2);
    delim_pack.suites[0].suite_name = "a::b".to_string();
    delim_pack.suites[0].results[0].id = "c".to_string();
    delim_pack.suites[0].results[0].pass_at_1 = false;
    delim_pack.suites[0].results[0].pass_all = false;
    delim_pack.suites[0].pass_at_1_count = delim_pack.suites[0].pass_at_1_count.saturating_sub(1);
    delim_pack.suites[0].pass_at_1_pct = (delim_pack.suites[0].pass_at_1_count as f64
        / delim_pack.suites[0].total_tasks as f64)
        * 100.0;
    delim_pack.suites[0].pass_all_count = delim_pack.suites[0].pass_all_count.saturating_sub(1);
    delim_pack.suites[0].pass_all_pct = (delim_pack.suites[0].pass_all_count as f64
        / delim_pack.suites[0].total_tasks as f64)
        * 100.0;
    delim_pack.suites[0].category_breakdown.clear();
    delim_pack.overall_pass_at_1_count = delim_pack.overall_pass_at_1_count.saturating_sub(1);
    delim_pack.overall_pass_at_1_pct =
        (delim_pack.overall_pass_at_1_count as f64 / delim_pack.total_tasks as f64) * 100.0;
    delim_pack.overall_pass_all_count = delim_pack.overall_pass_all_count.saturating_sub(1);
    delim_pack.overall_pass_all_pct =
        (delim_pack.overall_pass_all_count as f64 / delim_pack.total_tasks as f64) * 100.0;
    delim_pack.category_breakdown.clear();
    delim_pack.suites[1].suite_name = "a".to_string();
    delim_pack.suites[1].results[0].id = "b::c".to_string();
    // Both tasks are completely stable across runs (one always fails, one always passes) -> 0 flaky!
    let d1 = dir.join("delim_r1.json");
    let d2 = dir.join("delim_r2.json");
    let delim_json = serde_json::to_string_pretty(&delim_pack).unwrap();
    fs::write(&d1, &delim_json).unwrap();
    fs::write(&d2, &delim_json).unwrap();
    let delim_trend = analyze_bench_trend_files(&[d1.as_path(), d2.as_path()])
        .expect("analyze delimiter-safe pack");
    assert!(
        delim_trend.flaky_tasks.is_empty(),
        "distinct (suite, id) pairs must not collide: {:?}",
        delim_trend.flaky_tasks
    );

    // 3. Task appearing/disappearing across runs: no spurious flips when stable when present
    let mut shrink = base_pack.suites[0].clone();
    let dropped_task = shrink.results.pop().expect("at least one task");
    shrink.total_tasks = shrink.results.len();
    shrink.pass_at_1_count = shrink.results.iter().filter(|r| r.pass_at_1).count();
    shrink.pass_all_count = shrink.results.iter().filter(|r| r.pass_all).count();
    shrink.pass_at_1_pct = (shrink.pass_at_1_count as f64 / shrink.total_tasks as f64) * 100.0;
    shrink.pass_all_pct = (shrink.pass_all_count as f64 / shrink.total_tasks as f64) * 100.0;
    shrink.total_vision_tokens = shrink
        .results
        .iter()
        .map(|r| u64::from(r.vision_tokens))
        .sum();
    shrink.category_breakdown.clear();
    let full_suite_path = dir.join("full_suite.json");
    let shrink_suite_path = dir.join("shrink_suite.json");
    fs::write(
        &full_suite_path,
        serde_json::to_string_pretty(&base_pack.suites[0]).unwrap(),
    )
    .unwrap();
    fs::write(
        &shrink_suite_path,
        serde_json::to_string_pretty(&shrink).unwrap(),
    )
    .unwrap();
    let appear_trend =
        analyze_bench_trend_files(&[full_suite_path.as_path(), shrink_suite_path.as_path()])
            .expect("analyze task disappearance");
    assert!(
        appear_trend
            .flaky_tasks
            .iter()
            .all(|ft| ft.task_id != dropped_task.id),
        "disappearing stable task must not be flagged flaky"
    );

    // 4. Mismatched trials count rejected
    let mut diff_trials = base_pack.suites[0].clone();
    diff_trials.trials = diff_trials.trials.saturating_add(1);
    let diff_trials_path = dir.join("diff_trials.json");
    fs::write(
        &diff_trials_path,
        serde_json::to_string_pretty(&diff_trials).unwrap(),
    )
    .unwrap();
    let trial_err =
        analyze_bench_trend_files(&[full_suite_path.as_path(), diff_trials_path.as_path()])
            .expect_err("mismatched trials must fail");
    assert!(trial_err.to_string().contains("trial count mismatch"));

    // 5. Duplicate task IDs / invalid invariants rejected
    let mut dup_suite = base_pack.suites[0].clone();
    dup_suite.results[1].id = dup_suite.results[0].id.clone();
    let dup_suite_path = dir.join("dup_suite.json");
    fs::write(
        &dup_suite_path,
        serde_json::to_string_pretty(&dup_suite).unwrap(),
    )
    .unwrap();
    assert!(
        analyze_bench_trend_files(&[full_suite_path.as_path(), dup_suite_path.as_path()]).is_err()
    );

    // 6. Direct API rejection of > MAX_TREND_REPORTS
    let too_many_paths: Vec<&std::path::Path> =
        vec![full_suite_path.as_path(); MAX_TREND_REPORTS + 1];
    assert!(analyze_bench_trend_files(&too_many_paths).is_err());

    let _ = fs::remove_dir_all(&dir);
}
