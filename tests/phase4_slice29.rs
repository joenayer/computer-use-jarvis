use computer_use_jarvis::bench_diff::BenchDiffError;
use computer_use_jarvis::bench_live::BenchReportFormat;
use computer_use_jarvis::bench_pack::BenchPackReport;
use computer_use_jarvis::bench_trend::{
    BenchTrendReport, MAX_TREND_DIR_SCAN, MAX_TREND_REPORTS, TREND_FLOAT_EPS, TrendArtifactKind,
    TrendGateThresholds, analyze_bench_trend_files, discover_trend_report_files,
    evaluate_bench_trend_gates,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis_s29_{prefix}_{pid}_{id}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_parses_bench_trend_dir_last_and_drift_gates_and_enforces_validation() {
    let args: Vec<String> = [
        "--bench-trend-dir",
        "history_runs",
        "--last",
        "5",
        "--out",
        "trend.md",
        "--format",
        "markdown",
        "--fail-on-flaky",
        "--max-flaky-tasks",
        "1",
        "--max-pass-at-1-drop",
        "2.5",
        "--max-pass-all-drop",
        "5.0",
        "--max-p95-ratio",
        "1.5",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let cmd = parse_cli_args(&args).expect("valid --bench-trend-dir");
    match cmd {
        CliCommand::BenchTrendDir(opts) => {
            assert_eq!(opts.reports_dir, "history_runs");
            assert_eq!(opts.last, Some(5));
            assert_eq!(opts.out_path.as_deref(), Some("trend.md"));
            assert_eq!(opts.report_format, Some(BenchReportFormat::Markdown));
            assert!(opts.fail_on_flaky);
            assert!(!opts.json_output);
            assert_eq!(opts.gates.max_flaky_tasks, Some(1));
            assert_eq!(opts.gates.max_pass_at_1_drop_pp, Some(2.5));
            assert_eq!(opts.gates.max_pass_all_drop_pp, Some(5.0));
            assert_eq!(opts.gates.max_p95_ratio, Some(1.5));
        }
        other => panic!("expected BenchTrendDir, got {other:?}"),
    }

    // Drift gates also work on --bench-trend
    let trend_args: Vec<String> = [
        "--bench-trend",
        "r1.json",
        "r2.json",
        "--max-flaky-tasks",
        "0",
        "--max-p95-ratio",
        "1.25",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&trend_args).expect("valid --bench-trend with drift gates") {
        CliCommand::BenchTrend(opts) => {
            assert_eq!(opts.gates.max_flaky_tasks, Some(0));
            assert_eq!(opts.gates.max_p95_ratio, Some(1.25));
            assert_eq!(opts.gates.max_pass_at_1_drop_pp, None);
            assert_eq!(opts.gates.max_pass_all_drop_pp, None);
        }
        other => panic!("expected BenchTrend, got {other:?}"),
    }

    // Invalid flag combinations
    for bad in [
        vec!["--bench-trend-dir"],
        vec!["--bench-trend-dir", "--json"],
        vec!["--bench-trend-dir", "dir1", "dir2"],
        vec!["--bench-trend-dir", "dir", "--last"],
        vec!["--bench-trend-dir", "dir", "--last", "0"],
        vec!["--bench-trend-dir", "dir", "--last", "1"],
        vec!["--bench-trend-dir", "dir", "--last", "65"],
        vec!["--bench-trend-dir", "dir", "--last", "abc"],
        vec!["--bench-trend-dir", "dir", "--last", "2", "--last", "3"],
        vec!["--bench-trend", "r1.json", "r2.json", "--last", "2"],
        vec!["--bench-trend-dir", "dir", "--max-flaky-tasks"],
        vec!["--bench-trend-dir", "dir", "--max-flaky-tasks", "-1"],
        vec![
            "--bench-trend-dir",
            "dir",
            "--max-flaky-tasks",
            "0",
            "--max-flaky-tasks",
            "1",
        ],
        vec!["--bench-trend-dir", "dir", "--max-pass-at-1-drop", "-0.1"],
        vec!["--bench-trend-dir", "dir", "--max-pass-at-1-drop", "100.1"],
        vec!["--bench-trend-dir", "dir", "--max-pass-at-1-drop", "NaN"],
        vec!["--bench-trend-dir", "dir", "--max-pass-all-drop", "101"],
        vec!["--bench-trend-dir", "dir", "--max-p95-ratio", "0.99"],
        vec!["--bench-trend-dir", "dir", "--max-p95-ratio", "inf"],
        vec!["--bench-trend-dir", "dir", "--json", "--format", "markdown"],
        vec!["--bench-trend-dir", "dir", "--unknown"],
    ] {
        let argv: Vec<String> = bad.into_iter().map(String::from).collect();
        assert!(
            parse_cli_args(&argv).is_err(),
            "expected error for argv={argv:?}"
        );
    }

    // Extra positional argument reports accurate error label
    let pos_err = parse_cli_args(&[
        "--bench-trend-dir".to_string(),
        "dir1".to_string(),
        "extra_pos".to_string(),
    ])
    .expect_err("extra positional must fail");
    assert!(
        pos_err
            .to_string()
            .contains("unexpected positional argument"),
        "pos_err={pos_err}"
    );
}

#[test]
fn discover_trend_report_files_sorts_windows_and_fails_closed_on_unsafe_dir() {
    let dir = unique_temp_dir("discover");
    for name in ["run_03.json", "run_01.json", "run_04.json", "run_02.json"] {
        fs::write(dir.join(name), "{}").unwrap();
    }
    fs::write(dir.join("notes.txt"), "ignore").unwrap();
    let nested = dir.join("nested");
    fs::create_dir_all(&nested).unwrap();
    fs::write(nested.join("skip.json"), "{}").unwrap();

    // All 4 sorted deterministically
    let all = discover_trend_report_files(&dir, None).expect("discover all 4");
    let names: Vec<&str> = all
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec!["run_01.json", "run_02.json", "run_03.json", "run_04.json"]
    );

    // Sliding window --last 2
    let last2 = discover_trend_report_files(&dir, Some(2)).expect("discover last 2");
    let last2_names: Vec<&str> = last2
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(last2_names, vec!["run_03.json", "run_04.json"]);

    // Invalid last bounds
    assert!(discover_trend_report_files(&dir, Some(1)).is_err());
    assert!(discover_trend_report_files(&dir, Some(MAX_TREND_REPORTS + 1)).is_err());

    // < 2 JSON files fails closed
    let sparse = unique_temp_dir("sparse");
    fs::write(sparse.join("only_one.json"), "{}").unwrap();
    assert!(discover_trend_report_files(&sparse, None).is_err());

    // Non-existent path & regular file fail closed
    assert!(discover_trend_report_files(&dir.join("missing"), None).is_err());
    assert!(discover_trend_report_files(&dir.join("run_01.json"), None).is_err());

    // validate_dir_path parity: empty, NUL, trailing separator, parent traversal '..'
    assert!(matches!(
        discover_trend_report_files(Path::new(""), None),
        Err(BenchDiffError::InvalidPath(_))
    ));
    assert!(matches!(
        discover_trend_report_files(Path::new("bad\0dir"), None),
        Err(BenchDiffError::InvalidPath(_))
    ));
    let trailing = format!("{}/", dir.display());
    assert!(matches!(
        discover_trend_report_files(Path::new(&trailing), None),
        Err(BenchDiffError::InvalidPath(_))
    ));
    let traversal = dir.join("nested").join("..");
    assert!(matches!(
        discover_trend_report_files(&traversal, None),
        Err(BenchDiffError::InvalidPath(_))
    ));

    // Case-insensitive .JSON matching + ASCII-lowercase sort
    let case_dir = unique_temp_dir("case_sort");
    for name in ["c_run.json", "B_run.JSON", "a_run.json"] {
        fs::write(case_dir.join(name), "{}").unwrap();
    }
    let case_sorted = discover_trend_report_files(&case_dir, None).expect("case sort");
    let case_names: Vec<&str> = case_sorted
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(case_names, vec!["a_run.json", "B_run.JSON", "c_run.json"]);

    #[cfg(target_os = "linux")]
    {
        // Exact-case tie-breaker on case-sensitive filesystems
        fs::write(case_dir.join("A_run.json"), "{}").unwrap();
        let tie_sorted = discover_trend_report_files(&case_dir, None).expect("tie sort");
        let tie_names: Vec<&str> = tie_sorted
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            tie_names,
            vec!["A_run.json", "a_run.json", "B_run.JSON", "c_run.json"]
        );
    }
    let _ = fs::remove_dir_all(&case_dir);

    // Non-regular .json entry (directory named foo.json) fails closed
    let non_reg_dir = unique_temp_dir("non_reg");
    fs::write(non_reg_dir.join("r1.json"), "{}").unwrap();
    fs::write(non_reg_dir.join("r2.json"), "{}").unwrap();
    fs::create_dir_all(non_reg_dir.join("foo.json")).unwrap();
    assert!(matches!(
        discover_trend_report_files(&non_reg_dir, None),
        Err(BenchDiffError::InvalidPath(_))
    ));
    let _ = fs::remove_dir_all(&non_reg_dir);

    // > MAX_TREND_REPORTS (65 files) fails without --last, succeeds with --last 2
    let many_dir = unique_temp_dir("many65");
    for i in 0..=MAX_TREND_REPORTS {
        fs::write(many_dir.join(format!("run_{i:03}.json")), "{}").unwrap();
    }
    assert!(matches!(
        discover_trend_report_files(&many_dir, None),
        Err(BenchDiffError::IncompatibleReports(_))
    ));
    let last2_many = discover_trend_report_files(&many_dir, Some(2)).expect("65 files with last 2");
    assert_eq!(last2_many.len(), 2);
    assert_eq!(
        last2_many[1].file_name().unwrap().to_str().unwrap(),
        format!("run_{MAX_TREND_REPORTS:03}.json")
    );
    let _ = fs::remove_dir_all(&many_dir);

    // MAX_TREND_DIR_SCAN overflow (1025 entries) fails closed
    let scan_dir = unique_temp_dir("scan_cap");
    for i in 0..=MAX_TREND_DIR_SCAN {
        fs::write(scan_dir.join(format!("f_{i:04}.txt")), "").unwrap();
    }
    assert!(matches!(
        discover_trend_report_files(&scan_dir, None),
        Err(BenchDiffError::IncompatibleReports(_))
    ));
    let _ = fs::remove_dir_all(&scan_dir);

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        // Symlinked directory rejected
        let sym_dir = dir.join("sym_dir");
        symlink(&nested, &sym_dir).unwrap();
        assert!(matches!(
            discover_trend_report_files(&sym_dir, None),
            Err(BenchDiffError::InvalidPath(_))
        ));

        // Ancestor symlink rejected (sym_parent/child)
        let real_parent = unique_temp_dir("anc_real");
        let real_child = real_parent.join("child");
        fs::create_dir_all(&real_child).unwrap();
        fs::write(real_child.join("r1.json"), "{}").unwrap();
        fs::write(real_child.join("r2.json"), "{}").unwrap();
        let sym_parent = dir.join("sym_parent");
        symlink(&real_parent, &sym_parent).unwrap();
        assert!(matches!(
            discover_trend_report_files(&sym_parent.join("child"), None),
            Err(BenchDiffError::InvalidPath(_))
        ));
        let _ = fs::remove_dir_all(&real_parent);

        // Symlinked .json entry inside directory rejected
        let sym_entry_dir = unique_temp_dir("sym_entry");
        fs::write(sym_entry_dir.join("r1.json"), "{}").unwrap();
        symlink(dir.join("run_01.json"), sym_entry_dir.join("r2.json")).unwrap();
        assert!(matches!(
            discover_trend_report_files(&sym_entry_dir, None),
            Err(BenchDiffError::InvalidPath(_))
        ));
        let _ = fs::remove_dir_all(&sym_entry_dir);
    }

    let _ = fs::remove_dir_all(&sparse);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluate_bench_trend_gates_enforces_flaky_pass_drop_and_p95_ratio() {
    let dir = unique_temp_dir("gates");
    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    let mut r1 = base_pack.clone();
    r1.p95_latency_us = 100;
    let r1_path = dir.join("r1.json");
    fs::write(&r1_path, serde_json::to_string_pretty(&r1).unwrap()).unwrap();

    // Run 2: drop 1 task pass@1 & pass^2 + spike p95 to 200us (2.0x)
    let mut r2 = r1.clone();
    r2.suites[0].results[0].pass_at_1 = false;
    r2.suites[0].results[0].pass_all = false;
    r2.suites[0].pass_at_1_count = r2.suites[0].pass_at_1_count.saturating_sub(1);
    r2.suites[0].pass_at_1_pct =
        (r2.suites[0].pass_at_1_count as f64 / r2.suites[0].total_tasks as f64) * 100.0;
    r2.suites[0].pass_all_count = r2.suites[0].pass_all_count.saturating_sub(1);
    r2.suites[0].pass_all_pct =
        (r2.suites[0].pass_all_count as f64 / r2.suites[0].total_tasks as f64) * 100.0;
    r2.suites[0].category_breakdown.clear();
    r2.overall_pass_at_1_count = r2.overall_pass_at_1_count.saturating_sub(1);
    r2.overall_pass_at_1_pct = (r2.overall_pass_at_1_count as f64 / r2.total_tasks as f64) * 100.0;
    r2.overall_pass_all_count = r2.overall_pass_all_count.saturating_sub(1);
    r2.overall_pass_all_pct = (r2.overall_pass_all_count as f64 / r2.total_tasks as f64) * 100.0;
    r2.category_breakdown.clear();
    r2.p95_latency_us = 200;
    let r2_path = dir.join("r2.json");
    fs::write(&r2_path, serde_json::to_string_pretty(&r2).unwrap()).unwrap();

    let trend = analyze_bench_trend_files(&[r1_path.as_path(), r2_path.as_path()])
        .expect("analyze degraded pack trend");
    assert_eq!(trend.flaky_tasks.len(), 1);

    // Default (no gates) passes
    assert!(
        evaluate_bench_trend_gates(&trend, &TrendGateThresholds::default())
            .expect("empty gates")
            .is_empty()
    );

    // Strict gates trigger all 4 violations
    let strict = TrendGateThresholds {
        max_flaky_tasks: Some(0),
        max_pass_at_1_drop_pp: Some(1.0),
        max_pass_all_drop_pp: Some(1.0),
        max_p95_ratio: Some(1.5),
        ..Default::default()
    };
    let violations = evaluate_bench_trend_gates(&trend, &strict).expect("eval strict");
    assert_eq!(violations.len(), 4, "violations={violations:?}");

    // Relaxed gates pass
    let relaxed = TrendGateThresholds {
        max_flaky_tasks: Some(1),
        max_pass_at_1_drop_pp: Some(10.0),
        max_pass_all_drop_pp: Some(10.0),
        max_p95_ratio: Some(2.0),
        ..Default::default()
    };
    assert!(
        evaluate_bench_trend_gates(&trend, &relaxed)
            .expect("eval relaxed")
            .is_empty()
    );

    // Zero baseline p95 -> non-zero latest p95 fails closed; 0 -> 0 passes
    let mut zero_trend = trend.clone();
    zero_trend.points[0].p95_latency_us = 0;
    zero_trend.points[1].p95_latency_us = 50;
    let zero_v = evaluate_bench_trend_gates(
        &zero_trend,
        &TrendGateThresholds {
            max_p95_ratio: Some(2.0),
            ..Default::default()
        },
    )
    .expect("eval zero baseline p95");
    assert_eq!(zero_v.len(), 1);

    zero_trend.points[1].p95_latency_us = 0;
    assert!(
        evaluate_bench_trend_gates(
            &zero_trend,
            &TrendGateThresholds {
                max_p95_ratio: Some(1.0),
                ..Default::default()
            }
        )
        .expect("eval 0 -> 0 p95")
        .is_empty()
    );

    // report.points.len() < 2 fails closed
    let mut short_trend = trend.clone();
    short_trend.points.truncate(1);
    assert!(matches!(
        evaluate_bench_trend_gates(&short_trend, &TrendGateThresholds::default()),
        Err(BenchDiffError::IncompatibleReports(_))
    ));

    // TREND_FLOAT_EPS boundary & 2-decimal precision formatting
    let mut eps_trend = trend.clone();
    let eps_drop = 1.0 + TREND_FLOAT_EPS * 0.5;
    eps_trend.points[0].pass_at_1_pct = 100.0;
    eps_trend.points.last_mut().unwrap().pass_at_1_pct = 100.0 - eps_drop;
    eps_trend.pass_at_1_delta_pp = -eps_drop;
    assert!(
        evaluate_bench_trend_gates(
            &eps_trend,
            &TrendGateThresholds {
                max_pass_at_1_drop_pp: Some(1.0),
                ..Default::default()
            }
        )
        .expect("within TREND_FLOAT_EPS")
        .is_empty()
    );
    eps_trend.points[0].pass_at_1_pct = 100.0;
    eps_trend.points.last_mut().unwrap().pass_at_1_pct = 99.96;
    eps_trend.pass_at_1_delta_pp = -0.04;
    let small_drop = evaluate_bench_trend_gates(
        &eps_trend,
        &TrendGateThresholds {
            max_pass_at_1_drop_pp: Some(0.01),
            ..Default::default()
        },
    )
    .expect("small drop violation");
    assert_eq!(small_drop.len(), 1);
    assert!(
        small_drop[0].contains("-0.04pp") && small_drop[0].contains("-0.01pp"),
        "violation={}",
        small_drop[0]
    );

    // Invalid thresholds fail closed
    assert!(
        evaluate_bench_trend_gates(
            &trend,
            &TrendGateThresholds {
                max_pass_at_1_drop_pp: Some(f64::NAN),
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        evaluate_bench_trend_gates(
            &trend,
            &TrendGateThresholds {
                max_p95_ratio: Some(0.5),
                ..Default::default()
            }
        )
        .is_err()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_bench_trend_dir_supports_last_window_drift_gates_and_export_on_failure() {
    let dir = unique_temp_dir("bin_dir");
    let history = dir.join("history");
    fs::create_dir_all(&history).unwrap();
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");

    let base_pack: BenchPackReport = serde_json::from_str(
        &fs::read_to_string("baselines/replay_pack_t2.json").expect("read pack baseline"),
    )
    .expect("parse pack baseline");

    let mut run1 = base_pack.clone();
    run1.p95_latency_us = 100;
    let run2 = run1.clone();
    let mut run3 = run1.clone();
    run3.p95_latency_us = 250; // 2.5x spike vs run2
    run3.suites[0].results[0].pass_all = false;
    run3.suites[0].pass_all_count = run3.suites[0].pass_all_count.saturating_sub(1);
    run3.suites[0].pass_all_pct =
        (run3.suites[0].pass_all_count as f64 / run3.suites[0].total_tasks as f64) * 100.0;
    run3.suites[0].category_breakdown.clear();
    run3.overall_pass_all_count = run3.overall_pass_all_count.saturating_sub(1);
    run3.overall_pass_all_pct =
        (run3.overall_pass_all_count as f64 / run3.total_tasks as f64) * 100.0;
    run3.category_breakdown.clear();

    fs::write(
        history.join("2026-12-26.json"),
        serde_json::to_string_pretty(&run1).unwrap(),
    )
    .unwrap();
    fs::write(
        history.join("2026-12-27.json"),
        serde_json::to_string_pretty(&run2).unwrap(),
    )
    .unwrap();
    let run3_path = history.join("2026-12-28.json");
    fs::write(&run3_path, serde_json::to_string_pretty(&run3).unwrap()).unwrap();

    // 1. --bench-trend-dir with --last 2 + drift gates -> exits 1, logs drift:, still writes --out
    let out_md = dir.join("trend_last2.md");
    let fail_run = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--last",
            "2",
            "--max-flaky-tasks",
            "0",
            "--max-p95-ratio",
            "1.5",
            "--out",
            out_md.to_str().unwrap(),
        ])
        .output()
        .expect("run --bench-trend-dir failing drift gates");
    assert_eq!(fail_run.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&fail_run.stderr);
    assert!(stderr.contains("drift:"), "stderr={stderr}");
    let md = fs::read_to_string(&out_md).expect("out_md written even on drift gate failure");
    assert!(md.contains("2 runs"), "md={md}");
    assert!(md.contains("2026-12-27"), "md={md}");
    assert!(md.contains("2026-12-28"), "md={md}");
    assert!(!md.contains("2026-12-26"), "md={md}");

    // 2. Clean 2-run dir with --json -> pure JSON stdout + STABLE stderr + exit 0
    let clean_dir = dir.join("clean");
    fs::create_dir_all(&clean_dir).unwrap();
    fs::write(
        clean_dir.join("a.json"),
        serde_json::to_string_pretty(&run1).unwrap(),
    )
    .unwrap();
    fs::write(
        clean_dir.join("b.json"),
        serde_json::to_string_pretty(&run2).unwrap(),
    )
    .unwrap();
    let ok_json = Command::new(bin)
        .args([
            "--bench-trend-dir",
            clean_dir.to_str().unwrap(),
            "--json",
            "--max-flaky-tasks",
            "0",
            "--max-p95-ratio",
            "1.1",
        ])
        .output()
        .expect("run clean --bench-trend-dir --json");
    assert!(
        ok_json.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&ok_json.stderr)
    );
    let parsed: BenchTrendReport =
        serde_json::from_slice(&ok_json.stdout).expect("valid JSON stdout");
    assert_eq!(parsed.artifact_kind, TrendArtifactKind::Pack);
    assert_eq!(parsed.run_count, 2);
    assert!(
        String::from_utf8_lossy(&ok_json.stderr).contains("bench-trend [STABLE]:"),
        "stderr={}",
        String::from_utf8_lossy(&ok_json.stderr)
    );

    // 3. Combined --fail-on-flaky + drift gates emits both flaky: and drift: on stderr
    let combined = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--last",
            "2",
            "--fail-on-flaky",
            "--max-p95-ratio",
            "1.5",
        ])
        .output()
        .expect("run combined flaky + drift");
    assert_eq!(combined.status.code(), Some(1));
    let combined_stderr = String::from_utf8_lossy(&combined.stderr);
    assert!(
        combined_stderr.contains("flaky:") && combined_stderr.contains("drift:"),
        "combined_stderr={combined_stderr}"
    );

    // 4. --bench-trend-dir --format markdown prints Markdown to stdout;
    //    explicit --format json overrides .md extension on --out
    let md_stdout = Command::new(bin)
        .args([
            "--bench-trend-dir",
            clean_dir.to_str().unwrap(),
            "--format",
            "markdown",
        ])
        .output()
        .expect("run --bench-trend-dir --format markdown");
    assert!(md_stdout.status.success());
    let md_text = String::from_utf8_lossy(&md_stdout.stdout);
    assert!(
        md_text.contains("## Benchmark Trend Report"),
        "md={md_text}"
    );

    let forced_json_out = dir.join("forced_json.md");
    let override_run = Command::new(bin)
        .args([
            "--bench-trend-dir",
            clean_dir.to_str().unwrap(),
            "--format",
            "json",
            "--out",
            forced_json_out.to_str().unwrap(),
        ])
        .output()
        .expect("run explicit --format json --out .md");
    assert!(override_run.status.success());
    let forced_parsed: BenchTrendReport =
        serde_json::from_str(&fs::read_to_string(&forced_json_out).expect("read forced_json_out"))
            .expect("explicit --format json must override .md extension");
    assert_eq!(forced_parsed.run_count, 2);

    // 5. Collision with discovered input file (--out history/2026-12-28.json) fails closed
    let orig = fs::read(&run3_path).unwrap();
    let collide = Command::new(bin)
        .args([
            "--bench-trend-dir",
            history.to_str().unwrap(),
            "--out",
            run3_path.to_str().unwrap(),
        ])
        .output()
        .expect("run colliding --bench-trend-dir");
    assert_eq!(collide.status.code(), Some(1));
    assert_eq!(fs::read(&run3_path).unwrap(), orig);

    let _ = fs::remove_dir_all(&dir);
}
