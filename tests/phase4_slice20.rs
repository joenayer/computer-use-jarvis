use computer_use_jarvis::bench::BenchCategory;
use computer_use_jarvis::bench_live::{
    BenchBreakdownRow, BenchLivePlannerConfig, BenchReportFormat, BenchTaskFilter, LiveBenchReport,
    filter_external_bench_tasks, load_external_bench_file, parse_bench_category,
};
use computer_use_jarvis::bench_pack::{
    BenchPackReport, MAX_PACK_CATEGORY_BREAKDOWN, export_bench_pack_report,
    load_bench_pack_report_file, render_pack_markdown, run_bench_pack_live_3layer_filtered,
    run_bench_pack_replay, run_bench_pack_replay_filtered,
};
use computer_use_jarvis::runtime::{CliCommand, parse_cli_args};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("jarvis-slice20-{prefix}-{pid}-{seq}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

#[test]
fn cli_parses_category_and_task_id_filters_and_rejects_invalid_or_duplicate() {
    assert_eq!(parse_bench_category("work"), Ok(BenchCategory::Work));
    assert_eq!(parse_bench_category("SAFETY"), Ok(BenchCategory::Safety));
    assert!(parse_bench_category("unknown").is_err());

    let live = parse_cli_args(&s(&[
        "--bench-live",
        "suites/skybench_core.jsonl",
        "--category",
        "Safety",
        "--task-id",
        "sky-safety",
    ]))
    .expect("parse --bench-live with filters");
    let CliCommand::BenchLive(live_opts) = live else {
        panic!("expected BenchLive");
    };
    assert_eq!(live_opts.filter.category, Some(BenchCategory::Safety));
    assert_eq!(
        live_opts.filter.task_id_prefix.as_deref(),
        Some("sky-safety")
    );

    let pack = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--category",
        "work",
        "--task-id",
        "rt15-",
    ]))
    .expect("parse --bench-pack with filters");
    let CliCommand::BenchPack(pack_opts) = pack else {
        panic!("expected BenchPack");
    };
    assert_eq!(pack_opts.filter.category, Some(BenchCategory::Work));
    assert_eq!(pack_opts.filter.task_id_prefix.as_deref(), Some("rt15-"));

    let long_prefix = "a".repeat(129);
    for bad in [
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--category",
            "Bogus",
        ],
        vec![
            "--bench-live",
            "suites/skybench_core.jsonl",
            "--category",
            "Work",
            "--category",
            "Life",
        ],
        vec!["--bench-pack", "suites", "--task-id", "a", "--task-id", "b"],
        vec!["--bench-pack", "suites", "--task-id", ""],
        vec!["--bench-pack", "suites", "--task-id", "   "],
        vec!["--bench-pack", "suites", "--task-id", " rb15-"],
        vec!["--bench-pack", "suites", "--task-id", "rb15- "],
        vec!["--bench-pack", "suites", "--task-id", "--bad"],
        vec!["--bench-pack", "suites", "--task-id", "-\x1b[31mFAKE"],
        vec!["--bench-pack", "suites", "--task-id", "bad\x1b[31m"],
        vec!["--bench-pack", "suites", "--task-id", "bad\u{202E}id"],
        vec!["--bench-pack", "suites", "--task-id", &long_prefix],
        vec!["--bench-pack", "suites", "--category"],
        vec!["--bench-pack", "suites", "--task-id"],
    ] {
        assert!(
            parse_cli_args(&s(&bad)).is_err(),
            "invalid filter flag must fail: {bad:?}"
        );
    }
    // Control/ANSI sequence combined with leading '-' must never leak raw ESC in error message.
    let err = parse_cli_args(&s(&[
        "--bench-pack",
        "suites",
        "--task-id",
        "-\x1b[31mFAKE\u{202E}",
    ]))
    .expect_err("leading dash + ANSI must fail");
    assert!(!err.to_string().contains('\x1b'));
    assert!(!err.to_string().contains('\u{202E}'));
}

#[test]
fn filter_external_bench_tasks_filters_by_category_and_prefix_and_fails_closed_on_empty() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt15 = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let tasks = load_external_bench_file(&rt15).expect("load rt15");
    assert_eq!(tasks.len(), 15);

    let work_only = filter_external_bench_tasks(
        &tasks,
        &BenchTaskFilter {
            category: Some(BenchCategory::Work),
            task_id_prefix: None,
        },
    )
    .expect("filter Work");
    assert!(!work_only.is_empty());
    assert!(work_only.iter().all(|t| t.category == BenchCategory::Work));

    let prefix_only = filter_external_bench_tasks(
        &tasks,
        &BenchTaskFilter {
            category: None,
            task_id_prefix: Some("rb15-work-".to_string()),
        },
    )
    .expect("filter prefix");
    assert_eq!(prefix_only.len(), 6);
    assert!(prefix_only.iter().all(|t| t.id.starts_with("rb15-work-")));

    // Positive combined category + task_id_prefix match.
    let combined = filter_external_bench_tasks(
        &tasks,
        &BenchTaskFilter {
            category: Some(BenchCategory::Work),
            task_id_prefix: Some("rb15-work-scroll".to_string()),
        },
    )
    .expect("filter combined category + prefix");
    assert_eq!(combined.len(), 2);
    assert!(
        combined
            .iter()
            .all(|t| t.category == BenchCategory::Work && t.id.starts_with("rb15-work-scroll"))
    );

    // Empty match must fail closed.
    assert!(
        filter_external_bench_tasks(
            &tasks,
            &BenchTaskFilter {
                category: Some(BenchCategory::Safety),
                task_id_prefix: Some("does-not-exist".to_string()),
            },
        )
        .is_err()
    );
}

#[tokio::test]
async fn bench_pack_aggregates_layer_telemetry_category_breakdown_and_renders_markdown() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");
    let pack = run_bench_pack_replay(&suites_dir, 2)
        .await
        .expect("run pack");

    assert!(pack.layer_telemetry.l1_reflex_executed > 0);
    let cat_task_sum: usize = pack.category_breakdown.iter().map(|r| r.total_tasks).sum();
    assert_eq!(cat_task_sum, pack.total_tasks);
    assert!(pack.category_breakdown.len() >= 4);

    let md = render_pack_markdown(&pack);
    assert!(md.contains("### Category Breakdown"));
    assert!(md.contains("### 3-Layer Routing Telemetry"));

    // Legacy Slice 18/19 JSON without layer_telemetry/category_breakdown still loads cleanly.
    let tmp = unique_temp_dir("legacy-pack");
    let path = tmp.join("legacy.json");
    export_bench_pack_report(
        &pack,
        &path,
        computer_use_jarvis::bench_live::BenchReportFormat::Json,
    )
    .expect("export");
    let mut raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let obj = raw.as_object_mut().expect("object");
    obj.remove("layer_telemetry");
    obj.remove("category_breakdown");
    std::fs::write(&path, serde_json::to_string_pretty(&raw).expect("ser")).expect("rewrite");
    let loaded = load_bench_pack_report_file(&path).expect("load legacy pack json");
    assert_eq!(loaded.total_tasks, 24);
    assert!(loaded.category_breakdown.is_empty());

    // Tampered category_breakdown & layer_telemetry invariants must fail closed.
    let check_rejected = |mutated: &BenchPackReport, tag: &str| {
        let p = tmp.join(format!("bad-{tag}.json"));
        export_bench_pack_report(mutated, &p, BenchReportFormat::Json).expect("export mutated");
        assert!(
            load_bench_pack_report_file(&p).is_err(),
            "tampered pack ({tag}) must fail closed"
        );
    };

    let mut bad_sum = pack.clone();
    bad_sum.category_breakdown[0].total_tasks += 1;
    check_rejected(&bad_sum, "task-sum");

    let mut bad_pct = pack.clone();
    bad_pct.category_breakdown[0].pass_at_1_pct = 50.0;
    check_rejected(&bad_pct, "pct-mismatch");

    let mut bad_empty_label = pack.clone();
    bad_empty_label.category_breakdown[0].label = "   ".to_string();
    check_rejected(&bad_empty_label, "empty-label");

    let mut bad_bidi_label = pack.clone();
    bad_bidi_label.category_breakdown[0].label = "Work\u{202E}".to_string();
    check_rejected(&bad_bidi_label, "bidi-label");

    let mut bad_dup_cat = pack.clone();
    let dup_label = bad_dup_cat.category_breakdown[0].label.clone();
    bad_dup_cat.category_breakdown[1].label = dup_label;
    check_rejected(&bad_dup_cat, "dup-cat");

    let mut bad_zero_row = pack.clone();
    bad_zero_row.category_breakdown.push(BenchBreakdownRow {
        label: "Phantom".to_string(),
        total_tasks: 0,
        pass_at_1_count: 0,
        pass_at_1_pct: 0.0,
        pass_all_count: 0,
        pass_all_pct: 0.0,
        p50_latency_us: 0,
        p95_latency_us: 0,
        vision_tokens: 0,
    });
    check_rejected(&bad_zero_row, "zero-tasks-row");

    let mut bad_p50_gt_p95 = pack.clone();
    bad_p50_gt_p95.category_breakdown[0].p50_latency_us =
        bad_p50_gt_p95.category_breakdown[0].p95_latency_us + 10;
    check_rejected(&bad_p50_gt_p95, "p50-gt-p95");

    let mut bad_vision_sum = pack.clone();
    bad_vision_sum.category_breakdown[0].vision_tokens += 5;
    check_rejected(&bad_vision_sum, "vision-sum");

    let mut bad_layer = pack.clone();
    bad_layer.layer_telemetry.l1_reflex_executed += 1;
    check_rejected(&bad_layer, "layer-telemetry-sum");

    let mut bad_too_many_cats = pack.clone();
    for i in 0..=MAX_PACK_CATEGORY_BREAKDOWN {
        bad_too_many_cats
            .category_breakdown
            .push(BenchBreakdownRow {
                label: format!("Extra{i}"),
                total_tasks: 1,
                pass_at_1_count: 1,
                pass_at_1_pct: 100.0,
                pass_all_count: 1,
                pass_all_pct: 100.0,
                p50_latency_us: 1,
                p95_latency_us: 1,
                vision_tokens: 0,
            });
    }
    check_rejected(&bad_too_many_cats, "too-many-cats");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn run_bench_pack_replay_filtered_and_binary_cli_enforce_filters() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suites_dir = manifest_dir.join("suites");

    let safety_pack = run_bench_pack_replay_filtered(
        &suites_dir,
        2,
        &BenchTaskFilter {
            category: Some(BenchCategory::Safety),
            task_id_prefix: None,
        },
    )
    .await
    .expect("run safety-filtered pack");
    assert!(safety_pack.total_tasks > 0 && safety_pack.total_tasks < 24);
    assert_eq!(safety_pack.category_breakdown.len(), 1);
    assert_eq!(safety_pack.category_breakdown[0].label, "Safety");

    // Non-matching filter across entire pack must fail closed.
    assert!(
        run_bench_pack_replay_filtered(
            &suites_dir,
            2,
            &BenchTaskFilter {
                category: None,
                task_id_prefix: Some("no-such-prefix-xyz".to_string()),
            },
        )
        .await
        .is_err()
    );

    // run_bench_pack_live_3layer_filtered must fail closed on unmatched filter BEFORE connecting.
    let live_err = run_bench_pack_live_3layer_filtered(
        &suites_dir,
        1,
        &BenchLivePlannerConfig::default(),
        &BenchTaskFilter {
            category: None,
            task_id_prefix: Some("no-such-prefix-xyz".to_string()),
        },
    )
    .await
    .expect_err("live filtered pack must fail pre-connect on 0 matches");
    assert!(
        live_err.contains("matched 0 tasks"),
        "expected pre-connect filter error, got: {live_err}"
    );

    // Binary CLI E2E: filtered --bench-pack --json succeeds and contains only Safety tasks.
    let bin = env!("CARGO_BIN_EXE_computer-use-jarvis");
    let ok_out = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--category",
            "Safety",
            "--trials",
            "2",
            "--replay",
            "--json",
        ])
        .output()
        .expect("run filtered bench-pack");
    assert!(
        ok_out.status.success(),
        "filtered bench-pack failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let parsed: BenchPackReport =
        serde_json::from_slice(&ok_out.stdout).expect("parse filtered json");
    assert_eq!(parsed.category_breakdown.len(), 1);
    assert_eq!(parsed.category_breakdown[0].label, "Safety");

    // Binary CLI E2E: default text summary includes layer_telemetry (l1=..., l2_enabled=...).
    let text_out = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--category",
            "Safety",
            "--trials",
            "2",
            "--replay",
        ])
        .output()
        .expect("run filtered bench-pack text");
    assert!(text_out.status.success());
    let text_stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(text_stdout.contains("l1="));
    assert!(text_stdout.contains("l2_enabled="));
    assert!(text_stdout.contains("l3_escalated="));

    // Binary CLI E2E: filtered --bench-pack with --compare-baseline + --fail-on-regression passes.
    let tmp = unique_temp_dir("filtered-baseline");
    let baseline_path = tmp.join("safety_baseline.json");
    export_bench_pack_report(&parsed, &baseline_path, BenchReportFormat::Json)
        .expect("export filtered baseline");
    let diff_out = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--category",
            "Safety",
            "--trials",
            "2",
            "--replay",
            "--compare-baseline",
            baseline_path.to_str().expect("utf8"),
            "--fail-on-regression",
        ])
        .output()
        .expect("run filtered bench-pack baseline diff");
    assert!(
        diff_out.status.success(),
        "filtered bench-pack baseline diff failed: {}",
        String::from_utf8_lossy(&diff_out.stderr)
    );
    assert!(String::from_utf8_lossy(&diff_out.stdout).contains("pack-baseline-diff [PASS]"));
    let _ = std::fs::remove_dir_all(&tmp);

    // Binary CLI E2E: filtered --bench-live success path returns only matching tasks.
    let rt15 = manifest_dir.join("suites/realtime_bench_15.jsonl");
    let live_ok = Command::new(bin)
        .args([
            "--bench-live",
            rt15.to_str().expect("utf8"),
            "--category",
            "Work",
            "--task-id",
            "rb15-work-scroll",
            "--trials",
            "1",
            "--replay",
            "--json",
        ])
        .output()
        .expect("run filtered bench-live success");
    assert!(
        live_ok.status.success(),
        "filtered bench-live failed: {}",
        String::from_utf8_lossy(&live_ok.stderr)
    );
    let live_report: LiveBenchReport =
        serde_json::from_slice(&live_ok.stdout).expect("parse filtered bench-live json");
    assert_eq!(live_report.total_tasks, 2);
    assert!(
        live_report
            .results
            .iter()
            .all(|r| r.id.starts_with("rb15-work-scroll"))
    );

    // Binary CLI E2E: empty match on --bench-live fails closed.
    let skybench = manifest_dir.join("suites/skybench_core.jsonl");
    let bad_out = Command::new(bin)
        .args([
            "--bench-live",
            skybench.to_str().expect("utf8"),
            "--task-id",
            "no-match-prefix",
            "--trials",
            "1",
            "--replay",
        ])
        .output()
        .expect("run unmatched bench-live");
    assert!(
        !bad_out.status.success(),
        "unmatched filter must fail closed"
    );

    // Binary CLI E2E: ANSI sequence in invalid CLI arg is sanitized on stderr.
    let ansi_out = Command::new(bin)
        .args([
            "--bench-pack",
            suites_dir.to_str().expect("utf8"),
            "--task-id",
            "-\x1b[31mBAD",
        ])
        .output()
        .expect("run ansi bad arg");
    assert!(!ansi_out.status.success());
    let ansi_stderr = String::from_utf8_lossy(&ansi_out.stderr);
    assert!(!ansi_stderr.contains('\x1b'));
}
