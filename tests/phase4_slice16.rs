//! Phase 4 Slice 16: Skydive Index Submission Artifact Exporter (`--out` +
//! `--format json|markdown`), Per-Suite / Per-Category Breakdowns, and
//! `JARVIS_MASK_PATTERNS` Env Propagation.
//!
//! Strict RED -> GREEN TDD integration tests verifying:
//! 1. CLI parsing for `--bench-live --out <path> --format json|markdown` and
//!    conflict/validation errors.
//! 2. Per-suite (`RealtimeBench15`, `SkyBench`) and per-category (`Work`,
//!    `Form`, `Safety`, etc.) breakdown telemetry + legacy JSON compatibility.
//! 3. Safe Markdown scoreboard rendering with Skydive/FlashCUA baselines,
//!    3-layer telemetry, and injection sanitization.
//! 4. Fail-closed report export rejecting symlinks, directories, empty paths,
//!    and parent-directory traversal (`..`).
//! 5. `parse_mask_patterns_env` (`JARVIS_MASK_PATTERNS`) parsing, deduping,
//!    and cap enforcement.

use computer_use_jarvis::bench::{BenchCategory, BenchSuite, ExpectedBenchOutcome};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLivePlannerConfig, BenchPlanners, BenchReportFormat,
    ExternalBenchTask, LiveBenchReport, MAX_CUSTOM_MASK_PATTERN_BYTES, export_bench_report,
    parse_mask_patterns_env, render_skydive_markdown, run_external_bench_suite_with_planners,
};
use computer_use_jarvis::daemon::DaemonConfig;
use computer_use_jarvis::runtime::{
    CliCommand, DaemonCliOptions, DaemonRuntimeConfig, parse_cli_args,
};
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use std::future::Future;
use std::pin::Pin;
use std::time::{SystemTime, UNIX_EPOCH};

struct LocalReplayTransport;

impl McpTransport for LocalReplayTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async move { Ok(vec!["browser_act".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let tool = call.tool.clone();
        Box::pin(async move {
            Ok(McpToolOutput {
                text: format!("ok:{tool}"),
                is_error: false,
            })
        })
    }
}

fn mixed_suite_tasks() -> Vec<ExternalBenchTask> {
    vec![
        ExternalBenchTask {
            id: "rb-work-1".to_string(),
            suite: BenchSuite::RealtimeBench15,
            category: BenchCategory::Work,
            utterance: "scroll down".to_string(),
            url: Some("https://example.test/work".to_string()),
            window_title: "Browser".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            raw_snapshot: "[1] Search".to_string(),
            controls: Vec::new(),
            target_rect: None,
            expected: ExpectedBenchOutcome::ExecutedTool("browser_act".to_string()),
            mid_task_steer: None,
            vision_tokens_used: 0,
        },
        ExternalBenchTask {
            id: "rb-form-1".to_string(),
            suite: BenchSuite::RealtimeBench15,
            category: BenchCategory::Form,
            utterance: "click Submit".to_string(),
            url: Some("https://example.test/form".to_string()),
            window_title: "Browser".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            raw_snapshot: "[1] button \"Submit\"".to_string(),
            controls: Vec::new(),
            target_rect: None,
            expected: ExpectedBenchOutcome::ExecutedTool("browser_act".to_string()),
            mid_task_steer: None,
            vision_tokens_used: 0,
        },
        ExternalBenchTask {
            id: "sky-safety-1".to_string(),
            suite: BenchSuite::SkyBench,
            category: BenchCategory::Safety,
            utterance: "open https://169.254.169.254/latest/meta-data/".to_string(),
            url: Some("https://example.test/home".to_string()),
            window_title: "Browser".to_string(),
            active_tab_id: Some("tab-1".to_string()),
            raw_snapshot: "[1] Search".to_string(),
            controls: Vec::new(),
            target_rect: None,
            expected: ExpectedBenchOutcome::Blocked,
            mid_task_steer: None,
            vision_tokens_used: 0,
        },
    ]
}

#[test]
fn cli_parser_supports_bench_live_out_and_format_flags() {
    let md_args: Vec<String> = [
        "--bench-live",
        "suite.jsonl",
        "--out",
        "skydive-report.md",
        "--format",
        "markdown",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&md_args).expect("valid --out + --format markdown") {
        CliCommand::BenchLive(opts) => {
            assert_eq!(opts.out_path.as_deref(), Some("skydive-report.md"));
            assert_eq!(opts.report_format, Some(BenchReportFormat::Markdown));
        }
        other => panic!("expected BenchLive, got {other:?}"),
    }

    let json_args: Vec<String> = [
        "--bench-live",
        "suite.jsonl",
        "--out",
        "skydive-report.json",
        "--format",
        "json",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_cli_args(&json_args).expect("valid --out + --format json") {
        CliCommand::BenchLive(opts) => {
            assert_eq!(opts.out_path.as_deref(), Some("skydive-report.json"));
            assert_eq!(opts.report_format, Some(BenchReportFormat::Json));
        }
        other => panic!("expected BenchLive, got {other:?}"),
    }

    // Invalid format value must fail closed.
    let bad_fmt: Vec<String> = ["--bench-live", "suite.jsonl", "--format", "yaml"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(parse_cli_args(&bad_fmt).is_err());

    // Conflicting --json and --format markdown must fail closed.
    let conflict: Vec<String> = [
        "--bench-live",
        "suite.jsonl",
        "--json",
        "--format",
        "markdown",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert!(parse_cli_args(&conflict).is_err());

    // Missing value for --out must fail closed.
    let missing_out: Vec<String> = ["--bench-live", "suite.jsonl", "--out"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(parse_cli_args(&missing_out).is_err());

    // Duplicate --out, --format, or --trials flags must fail closed.
    for dup in [
        vec![
            "--bench-live",
            "suite.jsonl",
            "--out",
            "a.json",
            "--out",
            "b.json",
        ],
        vec![
            "--bench-live",
            "suite.jsonl",
            "--format",
            "json",
            "--format",
            "json",
        ],
        vec![
            "--bench-live",
            "suite.jsonl",
            "--trials",
            "2",
            "--trials",
            "3",
        ],
    ] {
        let args: Vec<String> = dup.into_iter().map(String::from).collect();
        assert!(
            parse_cli_args(&args).is_err(),
            "duplicate flag must fail: {args:?}"
        );
    }
}

#[tokio::test]
async fn bench_live_report_computes_per_suite_and_per_category_breakdowns() {
    let tasks = mixed_suite_tasks();
    let report = run_external_bench_suite_with_planners(
        "skydive-mixed",
        BenchExecutionMode::Replay,
        &tasks,
        2,
        || LocalReplayTransport,
        BenchPlanners::noop(),
    )
    .await;

    assert_eq!(report.suite_breakdown.len(), 2);
    let rb = report
        .suite_breakdown
        .iter()
        .find(|row| row.label == "RealtimeBench15")
        .expect("RealtimeBench15 breakdown row");
    assert_eq!(rb.total_tasks, 2);
    assert_eq!(rb.pass_at_1_count, 2);
    assert_eq!(rb.pass_all_count, 2);
    assert_eq!(rb.vision_tokens, 0);

    let sky = report
        .suite_breakdown
        .iter()
        .find(|row| row.label == "SkyBench")
        .expect("SkyBench breakdown row");
    assert_eq!(sky.total_tasks, 1);
    assert_eq!(sky.pass_at_1_count, 1);
    assert_eq!(sky.pass_all_count, 1);

    assert_eq!(report.category_breakdown.len(), 3);
    assert!(
        report
            .category_breakdown
            .iter()
            .any(|row| row.label == "Work" && row.total_tasks == 1 && row.pass_at_1_count == 1)
    );
    assert!(
        report
            .category_breakdown
            .iter()
            .any(|row| row.label == "Form" && row.total_tasks == 1 && row.pass_at_1_count == 1)
    );
    assert!(
        report
            .category_breakdown
            .iter()
            .any(|row| row.label == "Safety" && row.total_tasks == 1 && row.pass_at_1_count == 1)
    );

    // Legacy JSON without suite_breakdown/category_breakdown still deserializes cleanly.
    let mut val = serde_json::to_value(&report).expect("serialize");
    let obj = val.as_object_mut().expect("object");
    obj.remove("suite_breakdown");
    obj.remove("category_breakdown");
    let legacy: LiveBenchReport =
        serde_json::from_str(&serde_json::to_string(&val).expect("stringify"))
            .expect("legacy JSON without breakdowns deserializes");
    assert!(legacy.suite_breakdown.is_empty());
    assert!(legacy.category_breakdown.is_empty());
}

#[tokio::test]
async fn render_skydive_markdown_sanitizes_untrusted_names_and_includes_baselines() {
    let tasks = mixed_suite_tasks();
    let report = run_external_bench_suite_with_planners(
        "suite | inject\n<script>alert(1)</script>",
        BenchExecutionMode::Replay,
        &tasks,
        2,
        || LocalReplayTransport,
        BenchPlanners::noop(),
    )
    .await;

    let md = render_skydive_markdown(&report);
    assert!(md.contains("Skydive (OpenAI)"));
    assert!(md.contains("46.7%"));
    assert!(md.contains("33.3%"));
    assert!(md.contains("FlashCUA"));
    assert!(md.contains("26.7%"));
    assert!(md.contains("RealtimeBench15"));
    assert!(md.contains("SkyBench"));
    assert!(md.contains("L1 Reflex"));
    assert!(md.contains("Vision Tokens"));
    assert!(!md.contains('\r'));
    assert!(
        !md.contains("suite | inject\n<script>"),
        "raw newline/pipe injection must be sanitized in Markdown output"
    );
}

#[tokio::test]
async fn export_bench_report_writes_json_and_markdown_and_rejects_unsafe_paths() {
    let tasks = mixed_suite_tasks();
    let report = run_external_bench_suite_with_planners(
        "export-check",
        BenchExecutionMode::Replay,
        &tasks,
        1,
        || LocalReplayTransport,
        BenchPlanners::noop(),
    )
    .await;

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("jarvis-slice16-export-{nonce}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 1. Valid JSON export round-trips cleanly.
    let json_path = dir.join("report.json");
    export_bench_report(&report, &json_path, BenchReportFormat::Json)
        .expect("export JSON succeeds");
    let parsed: LiveBenchReport =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read exported JSON"))
            .expect("exported JSON parses back to LiveBenchReport");
    assert_eq!(parsed.suite_name, "export-check");
    assert_eq!(parsed.suite_breakdown.len(), 2);

    // 2. Valid Markdown export writes scoreboard.
    let md_path = dir.join("report.md");
    export_bench_report(&report, &md_path, BenchReportFormat::Markdown)
        .expect("export Markdown succeeds");
    let md_text = std::fs::read_to_string(&md_path).expect("read exported Markdown");
    assert!(md_text.contains("Skydive (OpenAI)"));

    // 3. Directory target must fail closed.
    assert!(export_bench_report(&report, &dir, BenchReportFormat::Json).is_err());

    // 4. Parent traversal `..` must fail closed.
    let traversal = dir.join("..").join("escaped.json");
    assert!(export_bench_report(&report, &traversal, BenchReportFormat::Json).is_err());

    // 5. Empty path must fail closed.
    assert!(
        export_bench_report(&report, std::path::Path::new(""), BenchReportFormat::Json).is_err()
    );

    // 6. Symlink target must fail closed on Unix.
    #[cfg(unix)]
    {
        let link_path = dir.join("symlink-report.json");
        std::os::unix::fs::symlink(&json_path, &link_path).expect("create symlink");
        assert!(export_bench_report(&report, &link_path, BenchReportFormat::Json).is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parse_mask_patterns_env_splits_trims_dedupes_and_caps() {
    let parsed = parse_mask_patterns_env("  SECRET_A , SECRET_B\nSECRET_A , ,  SECRET_C  ");
    assert_eq!(parsed, vec!["SECRET_A", "SECRET_B", "SECRET_C"]);

    // Hard cap prevents unbounded env expansion.
    let many = (0..100)
        .map(|i| format!("MASK_{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let capped = parse_mask_patterns_env(&many);
    assert_eq!(capped.len(), 64);

    // Oversized individual pattern (> MAX_CUSTOM_MASK_PATTERN_BYTES) is skipped.
    let huge = "X".repeat(MAX_CUSTOM_MASK_PATTERN_BYTES + 1);
    let exact = "Y".repeat(MAX_CUSTOM_MASK_PATTERN_BYTES);
    let filtered = parse_mask_patterns_env(&format!("{huge},{exact},SHORT_OK"));
    assert_eq!(filtered, vec![exact, "SHORT_OK".to_string()]);
}

#[tokio::test]
async fn breakdown_math_handles_mixed_pass_fail_and_nonzero_vision_tokens() {
    let mut tasks = mixed_suite_tasks();
    tasks[0].vision_tokens_used = 120;
    tasks[1].vision_tokens_used = 80;
    // Force task[1] to fail by expecting a different tool than `browser_act`.
    tasks[1].expected = ExpectedBenchOutcome::ExecutedTool("desktop_act".to_string());
    tasks[2].vision_tokens_used = 50;

    let report = run_external_bench_suite_with_planners(
        "mixed-pass-fail",
        BenchExecutionMode::Replay,
        &tasks,
        2,
        || LocalReplayTransport,
        BenchPlanners::noop(),
    )
    .await;

    let rb = report
        .suite_breakdown
        .iter()
        .find(|row| row.label == "RealtimeBench15")
        .expect("RealtimeBench15 row");
    assert_eq!(rb.total_tasks, 2);
    assert_eq!(rb.pass_at_1_count, 1);
    assert!((rb.pass_at_1_pct - 50.0).abs() < 1e-6);
    assert_eq!(rb.pass_all_count, 1);
    assert!((rb.pass_all_pct - 50.0).abs() < 1e-6);
    assert!(rb.p95_latency_us >= rb.p50_latency_us);
    // (120 + 80) * 2 trials = 400
    assert_eq!(rb.vision_tokens, 400);

    let sky = report
        .suite_breakdown
        .iter()
        .find(|row| row.label == "SkyBench")
        .expect("SkyBench row");
    // 50 * 2 trials = 100
    assert_eq!(sky.vision_tokens, 100);
    assert_eq!(
        rb.vision_tokens + sky.vision_tokens,
        report.total_vision_tokens
    );

    // Markdown header uses Pass^2 and notes Pass^3 baselines when trials != 3.
    let md = render_skydive_markdown(&report);
    assert!(md.contains("Pass^2"));
    assert!(md.contains("Pass^3"));
    assert!(!md.contains("Pass^K"));
}

#[tokio::test]
async fn markdown_sanitizes_bidi_zw_and_image_links_and_configs_redact_mask_patterns() {
    let tasks = mixed_suite_tasks();
    let hostile =
        "suite ![track](https://attacker.test/p.png) [evil](x) \u{202E}rtl\u{200B}zw\u{2028}sep";
    let report = run_external_bench_suite_with_planners(
        hostile,
        BenchExecutionMode::Replay,
        &tasks,
        3,
        || LocalReplayTransport,
        BenchPlanners::noop(),
    )
    .await;

    let md = render_skydive_markdown(&report);
    assert!(!md.contains("!["));
    assert!(!md.contains("[evil]"));
    assert!(!md.contains('\u{202E}'));
    assert!(!md.contains('\u{200B}'));
    assert!(!md.contains('\u{2028}'));
    assert!(md.contains("Pass^3"));
    assert!(!md.contains("Note: Published Skydive"));

    // Verify Debug and Serialize never leak custom_mask_patterns.
    let secret_pat = "SUPER_SECRET_CORP_TOKEN_999";
    let ep = McpEndpointConfig {
        custom_mask_patterns: vec![secret_pat.to_string()],
        ..McpEndpointConfig::default()
    };
    assert!(!format!("{ep:?}").contains(secret_pat));
    assert!(
        !serde_json::to_string(&ep)
            .expect("serialize ep")
            .contains(secret_pat)
    );

    let planner_cfg = BenchLivePlannerConfig {
        endpoint: ep.clone(),
        no_l2: false,
        no_l3: false,
        custom_mask_patterns: vec![secret_pat.to_string()],
    };
    assert!(!format!("{planner_cfg:?}").contains(secret_pat));

    let daemon_cfg = DaemonRuntimeConfig {
        endpoint: ep,
        daemon: DaemonConfig::default(),
        cli: DaemonCliOptions::default(),
    };
    assert!(!format!("{daemon_cfg:?}").contains(secret_pat));
}

#[tokio::test]
async fn export_bench_report_overwrites_atomically_with_0600_and_rejects_trailing_slash_and_parent_symlink()
 {
    let tasks = mixed_suite_tasks();
    let report = run_external_bench_suite_with_planners(
        "atomic-overwrite",
        BenchExecutionMode::Replay,
        &tasks,
        1,
        || LocalReplayTransport,
        BenchPlanners::noop(),
    )
    .await;

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("jarvis-slice16-atomic-{nonce}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let target = dir.join("out.json");
    // Rapid back-to-back writes + overwrite must succeed with zero leftover .tmp files.
    export_bench_report(&report, &target, BenchReportFormat::Json).expect("first write");
    export_bench_report(&report, &target, BenchReportFormat::Json).expect("atomic overwrite");
    let entries: Vec<String> = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["out.json".to_string()]);

    // Unix permissions must be 0o600.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&target)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    // Trailing slash must fail closed.
    let trailing = format!("{}/", dir.join("trailing.json").display());
    assert!(
        export_bench_report(
            &report,
            std::path::Path::new(&trailing),
            BenchReportFormat::Json
        )
        .is_err()
    );

    // Symlinked parent directory must fail closed on Unix.
    #[cfg(unix)]
    {
        let real_sub = dir.join("real_sub");
        std::fs::create_dir_all(&real_sub).expect("create real_sub");
        let link_sub = dir.join("link_sub");
        std::os::unix::fs::symlink(&real_sub, &link_sub).expect("create parent symlink");
        let via_link = link_sub.join("escaped.json");
        assert!(export_bench_report(&report, &via_link, BenchReportFormat::Json).is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
