use computer_use_jarvis::bench::BenchCategory;
use computer_use_jarvis::bench_live::{
    BenchTaskFilter, filter_external_bench_tasks, load_external_bench_file, parse_bench_category,
};
use computer_use_jarvis::bench_pack::{
    BenchPackReport, export_bench_pack_report, load_bench_pack_report_file, render_pack_markdown,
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
        vec!["--bench-pack", "suites", "--task-id", "--bad"],
        vec!["--bench-pack", "suites", "--task-id", "bad\x1b[31m"],
        vec!["--bench-pack", "suites", "--task-id", &long_prefix],
    ] {
        assert!(
            parse_cli_args(&s(&bad)).is_err(),
            "invalid filter flag must fail: {bad:?}"
        );
    }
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

    // Tampered category_breakdown with wrong task sum must fail closed.
    let mut bad_pack = pack.clone();
    bad_pack.category_breakdown[0].total_tasks += 1;
    let bad_path = tmp.join("bad_cat.json");
    export_bench_pack_report(
        &bad_pack,
        &bad_path,
        computer_use_jarvis::bench_live::BenchReportFormat::Json,
    )
    .expect("export bad");
    assert!(
        load_bench_pack_report_file(&bad_path).is_err(),
        "tampered category_breakdown task sum must fail closed"
    );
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
}
