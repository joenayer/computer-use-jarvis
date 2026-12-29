use computer_use_jarvis::bench::{
    builtin_realtime_bench_15, builtin_skybench, run_benchmark_suite,
};
use computer_use_jarvis::bench_diff::{
    compare_bench_reports, ensure_distinct_export_path, export_baseline_diff,
    load_bench_report_file, render_baseline_diff_markdown, resolve_effective_thresholds,
};
use computer_use_jarvis::bench_live::{
    BenchExecutionMode, BenchLivePlannerConfig, BenchReportFormat, export_bench_report_with_diff,
    filter_external_bench_tasks, load_external_bench_file, render_skydive_markdown,
    resolve_bench_execution_mode, run_external_bench_suite, run_external_bench_suite_live_3layer,
    validate_export_target,
};
use computer_use_jarvis::bench_pack::{
    OfflineBenchDiff, compare_bench_artifact_files, compare_bench_pack_reports,
    export_bench_pack_report_with_diff, export_pack_baseline_diff, load_bench_pack_report_file,
    render_pack_baseline_diff_markdown, render_pack_markdown, run_bench_pack_live_3layer_filtered,
    run_bench_pack_replay_filtered,
};
use computer_use_jarvis::bench_trend::{
    TrendGateThresholds, analyze_bench_trend_files, discover_trend_report_files,
    evaluate_bench_trend_gates, export_bench_trend_report, load_trend_gate_thresholds_file,
    render_bench_trend_markdown, resolve_effective_trend_gates,
};
use computer_use_jarvis::runtime::{
    CliCommand, DaemonRuntimeConfig, NativeHotkeyEventStream, parse_cli_args,
    run_live_daemon_with_notify, run_native_daemon_with_drivers,
};
use jarvis_audio_stt::capture::{AudioCaptureConfig, detect_default_input_backend};
use jarvis_audio_stt::native_mic::{NativeMicProcess, probe_native_mic_binary};
use jarvis_audio_stt::streaming_stt::SherpaCliSttBackend;
use jarvis_audio_stt::{ModelPaths, ModelProfile};
use jarvis_context_router_mcp::l2_live::L2ClientConfig;
use jarvis_context_router_mcp::l3_live::L3ClientConfig;
use jarvis_context_router_mcp::mcp_client::DEFAULT_CONNECT_TIMEOUT;
use jarvis_context_router_mcp::url_resolver::resolve_and_pin_endpoint_with_timeout;
use jarvis_context_router_mcp::{McpEndpointConfig, RouteDecision, route_input};
use jarvis_hotkey_abort::global_hotkey::detect_hotkey_backend;
use jarvis_hotkey_abort::native_driver::probe_native_hotkey_capabilities;
use jarvis_hud_overlay::native_hud::probe_native_hud_capabilities;
use jarvis_hud_overlay::surface::{detect_overlay_platform, sanitize_hud_text};
use jarvis_hud_overlay::{ConsoleHudSink, HudSink, HudState, LatencyTelemetry};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn infer_export_format(path: &str, explicit: Option<BenchReportFormat>) -> BenchReportFormat {
    explicit.unwrap_or_else(|| {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".md") || lower.ends_with(".markdown") {
            BenchReportFormat::Markdown
        } else {
            BenchReportFormat::Json
        }
    })
}

fn infer_diff_export_format(path: &str, explicit: Option<BenchReportFormat>) -> BenchReportFormat {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".md") || lower.ends_with(".markdown") {
        BenchReportFormat::Markdown
    } else if lower.ends_with(".json") {
        BenchReportFormat::Json
    } else {
        explicit.unwrap_or(BenchReportFormat::Json)
    }
}

fn validate_diff_out_distinct(
    diff_out: Option<&str>,
    out_path: Option<&str>,
    compare_baseline: Option<&str>,
    thresholds_file: Option<&str>,
) -> Result<(), String> {
    let Some(target) = diff_out else {
        return Ok(());
    };
    let mut others: Vec<(&str, &Path)> = Vec::with_capacity(3);
    if let Some(p) = out_path {
        others.push(("--out", Path::new(p)));
    }
    if let Some(p) = compare_baseline {
        others.push(("--compare-baseline", Path::new(p)));
    }
    if let Some(p) = thresholds_file {
        others.push(("--thresholds-file", Path::new(p)));
    }
    ensure_distinct_export_path(Path::new(target), &others)
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn validate_evdev_device_path(path: &Path) -> Result<(), String> {
    if !path.is_absolute()
        || !path.starts_with("/dev/input")
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "JARVIS_EVDEV_DEVICE '{}' must be a normalized path under /dev/input",
            path.display()
        ));
    }
    Ok(())
}

fn resolve_sherpa_cli_binary() -> Result<PathBuf, String> {
    if let Some(explicit) = std::env::var_os("JARVIS_SHERPA_BIN") {
        let candidate = PathBuf::from(explicit);
        if candidate.is_absolute() && is_executable_file(&candidate) {
            return Ok(candidate);
        }
        return Err(format!(
            "JARVIS_SHERPA_BIN '{}' is not an absolute executable file",
            candidate.display()
        ));
    }
    let program = if cfg!(windows) {
        "sherpa-onnx-cli.exe"
    } else {
        "sherpa-onnx-cli"
    };
    let Some(path_var) = std::env::var_os("PATH") else {
        return Err(format!(
            "local STT binary '{program}' not found (PATH is unset; set JARVIS_SHERPA_BIN)"
        ));
    };
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(program);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }
    Err(format!(
        "local STT binary '{program}' not found in absolute PATH directories (set JARVIS_SHERPA_BIN)"
    ))
}

fn sanitize_doctor_url(raw: &str) -> String {
    let without_query = raw.split(['?', '#']).next().unwrap_or(raw);
    if let Some((scheme, rest)) = without_query.split_once("://") {
        let authority_end = rest.find('/').unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        let path = &rest[authority_end..];
        let safe_authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
        format!("{scheme}://{safe_authority}{path}")
    } else {
        without_query.to_string()
    }
}

fn run_bench_trend_command(
    report_paths: &[PathBuf],
    json_output: bool,
    out_path: Option<&str>,
    report_format: Option<BenchReportFormat>,
    fail_on_flaky: bool,
    trend_policy_path: Option<&str>,
    gates: &TrendGateThresholds,
) -> ExitCode {
    let loaded_policy = match trend_policy_path {
        Some(path) => match load_trend_gate_thresholds_file(Path::new(path)) {
            Ok(policy) => Some(policy),
            Err(err) => {
                eprintln!(
                    "bench-trend policy failed: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let effective_gates = match resolve_effective_trend_gates(loaded_policy.as_ref(), gates) {
        Ok(g) => g,
        Err(err) => {
            eprintln!(
                "bench-trend gates failed: {}",
                sanitize_hud_text(&err.to_string())
            );
            return ExitCode::FAILURE;
        }
    };
    if let Some(out) = out_path {
        let labels: Vec<String> = (0..report_paths.len())
            .map(|idx| format!("report[{idx}]"))
            .collect();
        let mut others: Vec<(&str, &Path)> = labels
            .iter()
            .zip(report_paths.iter())
            .map(|(label, path)| (label.as_str(), path.as_path()))
            .collect();
        if let Some(tp) = trend_policy_path {
            others.push(("--trend-policy", Path::new(tp)));
        }
        if let Err(err) = ensure_distinct_export_path(Path::new(out), &others) {
            eprintln!("bench-trend export failed: {}", sanitize_hud_text(&err));
            return ExitCode::FAILURE;
        }
        if let Err(err) = validate_export_target(Path::new(out)) {
            eprintln!("bench-trend export failed: {}", sanitize_hud_text(&err));
            return ExitCode::FAILURE;
        }
    }
    let path_refs: Vec<&Path> = report_paths.iter().map(PathBuf::as_path).collect();
    let trend = match analyze_bench_trend_files(&path_refs) {
        Ok(report) => report,
        Err(err) => {
            eprintln!(
                "bench-trend failed: {}",
                sanitize_hud_text(&err.to_string())
            );
            return ExitCode::FAILURE;
        }
    };
    let drift_violations = match evaluate_bench_trend_gates(&trend, &effective_gates) {
        Ok(v) => v,
        Err(err) => {
            eprintln!(
                "bench-trend gates failed: {}",
                sanitize_hud_text(&err.to_string())
            );
            return ExitCode::FAILURE;
        }
    };
    if let Some(out) = out_path {
        let out_fmt = infer_export_format(out, report_format);
        if let Err(err) = export_bench_trend_report(&trend, Path::new(out), out_fmt) {
            eprintln!(
                "bench-trend export failed: {}",
                sanitize_hud_text(&err.to_string())
            );
            return ExitCode::FAILURE;
        }
    }
    let status = if trend.flaky_tasks.is_empty() {
        "STABLE"
    } else {
        "FLAKY"
    };
    let summary_line = format!(
        "bench-trend [{status}]: kind={} runs={} trials={} pass@1={:+.1}pp pass^{}={:+.1}pp p50={:+}us p95={:+}us vision_tokens={:+} transport_errors={:+} flaky={}",
        trend.artifact_kind.as_str(),
        trend.run_count,
        trend.trials,
        trend.pass_at_1_delta_pp,
        trend.trials,
        trend.pass_all_delta_pp,
        trend.p50_latency_delta_us,
        trend.p95_latency_delta_us,
        trend.vision_tokens_delta,
        trend.transport_errors_delta,
        trend.flaky_tasks.len(),
    );
    if json_output || report_format == Some(BenchReportFormat::Json) {
        match serde_json::to_string_pretty(&trend) {
            Ok(json) => println!("{json}"),
            Err(err) => {
                eprintln!(
                    "failed to serialize bench-trend report: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        }
        eprintln!("{summary_line}");
    } else if report_format == Some(BenchReportFormat::Markdown) {
        print!("{}", render_bench_trend_markdown(&trend));
    } else {
        println!("{summary_line}");
    }
    let mut failed = false;
    if fail_on_flaky && !trend.flaky_tasks.is_empty() {
        for ft in &trend.flaky_tasks {
            eprintln!(
                "flaky: {} (runs={}, pass@1={}, pass^{}={}, flips={})",
                sanitize_hud_text(&ft.task_id),
                ft.runs_observed,
                ft.pass_at_1_runs,
                trend.trials,
                ft.pass_all_runs,
                ft.flips
            );
        }
        failed = true;
    }
    if !drift_violations.is_empty() {
        for reason in &drift_violations {
            eprintln!("drift: {}", sanitize_hud_text(reason));
        }
        failed = true;
    }
    if failed {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = match parse_cli_args(&args) {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("invalid arguments: {}", sanitize_hud_text(&err.to_string()));
            return ExitCode::FAILURE;
        }
    };

    if matches!(command, CliCommand::Help) {
        println!("computer-use-jarvis v{}", env!("CARGO_PKG_VERSION"));
        println!("Usage: computer-use-jarvis --demo <utterance or RIL command>");
        println!(
            "       computer-use-jarvis --daemon (--stdin-voice | --native-mic) [--native-hotkey] [--native-hud] [--max-turns N] [--confirmation-ttl-ms MS] [--max-l2-actions N] [--ptt-chord CHORD] [--json-hud] [--no-l2] [--no-l3]"
        );
        println!("       computer-use-jarvis --doctor");
        println!("       computer-use-jarvis --live-check");
        println!("       computer-use-jarvis --bench");
        println!(
            "       computer-use-jarvis --bench-live <suite.jsonl> [--trials N] [--category CAT] [--task-id PREFIX] [--json] [--out PATH] [--diff-out PATH] [--format json|markdown] [--compare-baseline PATH] [--thresholds-file PATH] [--fail-on-regression] [--max-pass-at-1-drop PP] [--max-pass-all-drop PP] [--max-category-pass-at-1-drop PP] [--max-category-pass-all-drop PP] [--max-category-p95-ratio RATIO] [--max-category-vision-increase N] [--fail-on-removed-category] [--fail-on-removed-task] [--max-p95-ratio RATIO] [--max-vision-increase N] [--max-transport-errors N] [--live-mcp | --replay] [--no-l2] [--no-l3]"
        );
        println!(
            "       computer-use-jarvis --bench-pack <suites_dir> [--trials N] [--category CAT] [--task-id PREFIX] [--json] [--out PATH] [--diff-out PATH] [--format json|markdown] [--compare-baseline PATH] [--thresholds-file PATH] [--fail-on-regression] [--max-pass-at-1-drop PP] [--max-pass-all-drop PP] [--max-category-pass-at-1-drop PP] [--max-category-pass-all-drop PP] [--max-category-p95-ratio RATIO] [--max-category-vision-increase N] [--fail-on-removed-category] [--fail-on-removed-suite] [--fail-on-removed-task] [--max-p95-ratio RATIO] [--max-vision-increase N] [--max-transport-errors N] [--live-mcp | --replay] [--no-l2] [--no-l3]"
        );
        println!(
            "       computer-use-jarvis --bench-diff <baseline.json> <current.json> [--json] [--diff-out PATH] [--format json|markdown] [--thresholds-file PATH] [--fail-on-regression] [--max-pass-at-1-drop PP] [--max-pass-all-drop PP] [--max-category-pass-at-1-drop PP] [--max-category-pass-all-drop PP] [--max-category-p95-ratio RATIO] [--max-category-vision-increase N] [--fail-on-removed-category] [--fail-on-removed-suite] [--fail-on-removed-task] [--max-p95-ratio RATIO] [--max-vision-increase N] [--max-transport-errors N]"
        );
        println!(
            "       computer-use-jarvis --bench-trend <run1.json> <run2.json> [<run3.json> ...] [--json] [--out PATH] [--format json|markdown] [--fail-on-flaky] [--trend-policy PATH] [--max-flaky-tasks N] [--max-pass-at-1-drop PP] [--max-pass-all-drop PP] [--max-category-pass-at-1-drop PP] [--max-category-pass-all-drop PP] [--max-p95-ratio RATIO] [--max-vision-increase N] [--max-category-p95-ratio RATIO] [--max-category-vision-increase N] [--max-transport-errors-increase N] [--max-suite-pass-at-1-drop PP] [--max-suite-pass-all-drop PP] [--max-suite-p95-ratio RATIO] [--max-suite-vision-increase N] [--max-suite-transport-errors-increase N] [--fail-on-removed-suite] [--fail-on-removed-category] [--fail-on-removed-task] [--min-latest-pass-at-1 PCT] [--min-latest-pass-all PCT] [--max-peak-pass-at-1-drop PP] [--max-peak-pass-all-drop PP] [--max-latest-transport-errors N] [--min-category-latest-pass-at-1 PCT] [--min-category-latest-pass-all PCT] [--max-category-peak-pass-at-1-drop PP] [--max-category-peak-pass-all-drop PP] [--min-suite-latest-pass-at-1 PCT] [--min-suite-latest-pass-all PCT] [--max-suite-peak-pass-at-1-drop PP] [--max-suite-peak-pass-all-drop PP] [--max-suite-latest-transport-errors N] [--max-latest-p95-latency-us US] [--max-latest-vision-tokens N] [--max-category-latest-p95-latency-us US] [--max-category-latest-vision-tokens N] [--max-suite-latest-p95-latency-us US] [--max-suite-latest-vision-tokens N] [--max-consecutive-pass-at-1-drops N] [--max-consecutive-pass-all-drops N] [--max-latest-p50-latency-us US] [--max-consecutive-p95-latency-increases N] [--max-consecutive-vision-tokens-increases N] [--max-category-consecutive-pass-at-1-drops N] [--max-category-consecutive-pass-all-drops N] [--max-suite-consecutive-pass-at-1-drops N] [--max-suite-consecutive-pass-all-drops N] [--max-consecutive-p50-latency-increases N] [--max-consecutive-transport-errors-increases N] [--max-category-consecutive-p95-latency-increases N] [--max-category-consecutive-vision-tokens-increases N] [--max-suite-consecutive-p95-latency-increases N] [--max-suite-consecutive-vision-tokens-increases N] [--max-suite-consecutive-transport-errors-increases N]"
        );
        println!(
            "       computer-use-jarvis --bench-trend-dir <dir> [--last N] [--json] [--out PATH] [--format json|markdown] [--fail-on-flaky] [--trend-policy PATH] [--max-flaky-tasks N] [--max-pass-at-1-drop PP] [--max-pass-all-drop PP] [--max-category-pass-at-1-drop PP] [--max-category-pass-all-drop PP] [--max-p95-ratio RATIO] [--max-vision-increase N] [--max-category-p95-ratio RATIO] [--max-category-vision-increase N] [--max-transport-errors-increase N] [--max-suite-pass-at-1-drop PP] [--max-suite-pass-all-drop PP] [--max-suite-p95-ratio RATIO] [--max-suite-vision-increase N] [--max-suite-transport-errors-increase N] [--fail-on-removed-suite] [--fail-on-removed-category] [--fail-on-removed-task] [--min-latest-pass-at-1 PCT] [--min-latest-pass-all PCT] [--max-peak-pass-at-1-drop PP] [--max-peak-pass-all-drop PP] [--max-latest-transport-errors N] [--min-category-latest-pass-at-1 PCT] [--min-category-latest-pass-all PCT] [--max-category-peak-pass-at-1-drop PP] [--max-category-peak-pass-all-drop PP] [--min-suite-latest-pass-at-1 PCT] [--min-suite-latest-pass-all PCT] [--max-suite-peak-pass-at-1-drop PP] [--max-suite-peak-pass-all-drop PP] [--max-suite-latest-transport-errors N] [--max-latest-p95-latency-us US] [--max-latest-vision-tokens N] [--max-category-latest-p95-latency-us US] [--max-category-latest-vision-tokens N] [--max-suite-latest-p95-latency-us US] [--max-suite-latest-vision-tokens N] [--max-consecutive-pass-at-1-drops N] [--max-consecutive-pass-all-drops N] [--max-latest-p50-latency-us US] [--max-consecutive-p95-latency-increases N] [--max-consecutive-vision-tokens-increases N] [--max-category-consecutive-pass-at-1-drops N] [--max-category-consecutive-pass-all-drops N] [--max-suite-consecutive-pass-at-1-drops N] [--max-suite-consecutive-pass-all-drops N] [--max-consecutive-p50-latency-increases N] [--max-consecutive-transport-errors-increases N] [--max-category-consecutive-p95-latency-increases N] [--max-category-consecutive-vision-tokens-increases N] [--max-suite-consecutive-p95-latency-increases N] [--max-suite-consecutive-vision-tokens-increases N] [--max-suite-consecutive-transport-errors-increases N]"
        );
        return ExitCode::SUCCESS;
    }

    if let CliCommand::BenchLive(opts) = command {
        let effective_thresholds = match resolve_effective_thresholds(
            opts.thresholds_file.as_deref().map(Path::new),
            &opts.thresholds,
            &opts.threshold_overrides,
        ) {
            Ok(t) => t,
            Err(err) => {
                eprintln!(
                    "bench-live thresholds policy failed: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        };
        if effective_thresholds.fail_on_removed_suite {
            eprintln!(
                "bench-live thresholds policy failed: fail_on_removed_suite is only valid with --bench-pack"
            );
            return ExitCode::FAILURE;
        }
        if let Err(err) = validate_diff_out_distinct(
            opts.diff_out_path.as_deref(),
            opts.out_path.as_deref(),
            opts.compare_baseline.as_deref(),
            opts.thresholds_file.as_deref(),
        ) {
            eprintln!("bench-live diff export failed: {}", sanitize_hud_text(&err));
            return ExitCode::FAILURE;
        }
        let baseline_report = match opts.compare_baseline.as_deref() {
            Some(path) => match load_bench_report_file(Path::new(path)) {
                Ok(report) => Some(report),
                Err(err) => {
                    eprintln!(
                        "bench-live baseline failed: {}",
                        sanitize_hud_text(&err.to_string())
                    );
                    return ExitCode::FAILURE;
                }
            },
            None => None,
        };
        let loaded_tasks = match load_external_bench_file(Path::new(&opts.suite_path)) {
            Ok(tasks) => tasks,
            Err(err) => {
                eprintln!("bench-live failed: {}", sanitize_hud_text(&err.to_string()));
                return ExitCode::FAILURE;
            }
        };
        let tasks = if opts.filter.is_empty() {
            loaded_tasks
        } else {
            match filter_external_bench_tasks(&loaded_tasks, &opts.filter) {
                Ok(filtered) => filtered,
                Err(err) => {
                    eprintln!("bench-live failed: {}", sanitize_hud_text(&err));
                    return ExitCode::FAILURE;
                }
            }
        };
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("failed to initialize async runtime: {err}");
                return ExitCode::FAILURE;
            }
        };
        let env_cfg = McpEndpointConfig::from_env();
        let mode = resolve_bench_execution_mode(opts.execution_mode, env_cfg.mcp_url.as_deref());
        let report = match mode {
            BenchExecutionMode::Replay => rt.block_on(run_external_bench_suite(
                &opts.suite_path,
                &tasks,
                opts.trials,
            )),
            BenchExecutionMode::LiveMcp => {
                if env_cfg
                    .mcp_url
                    .as_deref()
                    .is_none_or(|u| u.trim().is_empty())
                {
                    eprintln!("bench-live failed: --live-mcp requires JARVIS_MCP_URL");
                    return ExitCode::FAILURE;
                }
                let custom_mask_patterns = env_cfg.custom_mask_patterns.clone();
                let planner_cfg = BenchLivePlannerConfig {
                    endpoint: env_cfg,
                    no_l2: opts.no_l2,
                    no_l3: opts.no_l3,
                    custom_mask_patterns,
                };
                match rt.block_on(run_external_bench_suite_live_3layer(
                    &opts.suite_path,
                    &tasks,
                    opts.trials,
                    &planner_cfg,
                )) {
                    Ok(report) => report,
                    Err(err) => {
                        eprintln!("bench-live failed: {}", sanitize_hud_text(&err));
                        return ExitCode::FAILURE;
                    }
                }
            }
        };
        let baseline_diff = match baseline_report.as_ref() {
            Some(baseline) => match compare_bench_reports(baseline, &report, &effective_thresholds)
            {
                Ok(diff) => Some(diff),
                Err(err) => {
                    eprintln!(
                        "bench-live baseline diff failed: {}",
                        sanitize_hud_text(&err.to_string())
                    );
                    return ExitCode::FAILURE;
                }
            },
            None => None,
        };
        if let Some(diff_out_path) = opts.diff_out_path.as_deref()
            && let Err(err) = validate_export_target(Path::new(diff_out_path))
        {
            eprintln!("bench-live diff export failed: {}", sanitize_hud_text(&err));
            return ExitCode::FAILURE;
        }
        if let Some(out_path) = opts.out_path.as_deref() {
            let export_fmt = infer_export_format(out_path, opts.report_format);
            if let Err(err) = export_bench_report_with_diff(
                &report,
                baseline_diff.as_ref(),
                Path::new(out_path),
                export_fmt,
            ) {
                eprintln!("bench-live export failed: {}", sanitize_hud_text(&err));
                return ExitCode::FAILURE;
            }
        }
        if let (Some(diff_out_path), Some(diff)) =
            (opts.diff_out_path.as_deref(), baseline_diff.as_ref())
        {
            let diff_fmt = infer_diff_export_format(diff_out_path, opts.report_format);
            if let Err(err) = export_baseline_diff(diff, Path::new(diff_out_path), diff_fmt) {
                eprintln!("bench-live diff export failed: {}", sanitize_hud_text(&err));
                return ExitCode::FAILURE;
            }
        }
        if opts.json_output
            || (opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Json))
        {
            match serde_json::to_string_pretty(&report) {
                Ok(json) => println!("{json}"),
                Err(err) => {
                    eprintln!("failed to serialize bench-live report: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else if opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Markdown)
        {
            print!("{}", render_skydive_markdown(&report));
        } else {
            println!(
                "{} [{}]: pass@1={:.1}% ({}/{}) pass^{}={:.1}% ({}/{}) p50={}us p95={}us vision_tokens={} safety_blocks={} steers={} transport_errors={} l1={} l2={} l2_enabled={} l3={} l3_enabled={} l3_escalated={}",
                sanitize_hud_text(&report.suite_name),
                report.execution_mode.as_str(),
                report.pass_at_1_pct,
                report.pass_at_1_count,
                report.total_tasks,
                report.trials,
                report.pass_all_pct,
                report.pass_all_count,
                report.total_tasks,
                report.p50_latency_us,
                report.p95_latency_us,
                report.total_vision_tokens,
                report.safety_blocks,
                report.mid_task_steers,
                report.transport_errors,
                report.layer_telemetry.l1_reflex_executed,
                report.layer_telemetry.l2_ril_executed,
                report.layer_telemetry.l2_enabled,
                report.layer_telemetry.l3_batch_executed,
                report.layer_telemetry.l3_enabled,
                report.layer_telemetry.escalated_l3_unhandled,
            );
        }
        if let Some(diff) = baseline_diff.as_ref() {
            let status = if diff.regressed { "REGRESSION" } else { "PASS" };
            let summary_line = format!(
                "baseline-diff [{status}]: pass@1={:+.1}pp pass^{}={:+.1}pp p50={:+}us p95={:+}us vision_tokens={:+} transport_errors={:+} newly_failing={} newly_passing={} added={} removed={} added_cats={} removed_cats={}",
                diff.pass_at_1_delta_pp,
                diff.current_trials,
                diff.pass_all_delta_pp,
                diff.p50_latency_delta_us,
                diff.p95_latency_delta_us,
                diff.vision_tokens_delta,
                diff.transport_errors_delta,
                diff.newly_failing_tasks.len(),
                diff.newly_passing_tasks.len(),
                diff.added_tasks.len(),
                diff.removed_tasks.len(),
                diff.added_categories.len(),
                diff.removed_categories.len(),
            );
            if opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Markdown) {
                print!("{}", render_baseline_diff_markdown(diff));
            } else if opts.json_output
                || (opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Json))
            {
                eprintln!("{summary_line}");
            } else {
                println!("{summary_line}");
            }
            if opts.fail_on_regression && diff.regressed {
                for reason in &diff.regression_reasons {
                    eprintln!("regression: {}", sanitize_hud_text(reason));
                }
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    if let CliCommand::BenchPack(opts) = command {
        let effective_thresholds = match resolve_effective_thresholds(
            opts.thresholds_file.as_deref().map(Path::new),
            &opts.thresholds,
            &opts.threshold_overrides,
        ) {
            Ok(t) => t,
            Err(err) => {
                eprintln!(
                    "bench-pack thresholds policy failed: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        };
        if let Err(err) = validate_diff_out_distinct(
            opts.diff_out_path.as_deref(),
            opts.out_path.as_deref(),
            opts.compare_baseline.as_deref(),
            opts.thresholds_file.as_deref(),
        ) {
            eprintln!("bench-pack diff export failed: {}", sanitize_hud_text(&err));
            return ExitCode::FAILURE;
        }
        let baseline_pack = match opts.compare_baseline.as_deref() {
            Some(path) => match load_bench_pack_report_file(Path::new(path)) {
                Ok(pack) => Some(pack),
                Err(err) => {
                    eprintln!(
                        "bench-pack baseline failed: {}",
                        sanitize_hud_text(&err.to_string())
                    );
                    return ExitCode::FAILURE;
                }
            },
            None => None,
        };
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("failed to initialize async runtime: {err}");
                return ExitCode::FAILURE;
            }
        };
        let env_cfg = McpEndpointConfig::from_env();
        let mode = resolve_bench_execution_mode(opts.execution_mode, env_cfg.mcp_url.as_deref());
        let pack = match mode {
            BenchExecutionMode::Replay => {
                match rt.block_on(run_bench_pack_replay_filtered(
                    Path::new(&opts.pack_dir),
                    opts.trials,
                    &opts.filter,
                )) {
                    Ok(pack) => pack,
                    Err(err) => {
                        eprintln!("bench-pack failed: {}", sanitize_hud_text(&err));
                        return ExitCode::FAILURE;
                    }
                }
            }
            BenchExecutionMode::LiveMcp => {
                if env_cfg
                    .mcp_url
                    .as_deref()
                    .is_none_or(|u| u.trim().is_empty())
                {
                    eprintln!("bench-pack failed: --live-mcp requires JARVIS_MCP_URL");
                    return ExitCode::FAILURE;
                }
                let custom_mask_patterns = env_cfg.custom_mask_patterns.clone();
                let planner_cfg = BenchLivePlannerConfig {
                    endpoint: env_cfg,
                    no_l2: opts.no_l2,
                    no_l3: opts.no_l3,
                    custom_mask_patterns,
                };
                match rt.block_on(run_bench_pack_live_3layer_filtered(
                    Path::new(&opts.pack_dir),
                    opts.trials,
                    &planner_cfg,
                    &opts.filter,
                )) {
                    Ok(pack) => pack,
                    Err(err) => {
                        eprintln!("bench-pack failed: {}", sanitize_hud_text(&err));
                        return ExitCode::FAILURE;
                    }
                }
            }
        };
        let baseline_diff = match baseline_pack.as_ref() {
            Some(baseline) => {
                match compare_bench_pack_reports(baseline, &pack, &effective_thresholds) {
                    Ok(diff) => Some(diff),
                    Err(err) => {
                        eprintln!(
                            "bench-pack baseline diff failed: {}",
                            sanitize_hud_text(&err.to_string())
                        );
                        return ExitCode::FAILURE;
                    }
                }
            }
            None => None,
        };
        if let Some(diff_out_path) = opts.diff_out_path.as_deref()
            && let Err(err) = validate_export_target(Path::new(diff_out_path))
        {
            eprintln!("bench-pack diff export failed: {}", sanitize_hud_text(&err));
            return ExitCode::FAILURE;
        }
        if let Some(out_path) = opts.out_path.as_deref() {
            let export_fmt = infer_export_format(out_path, opts.report_format);
            if let Err(err) = export_bench_pack_report_with_diff(
                &pack,
                baseline_diff.as_ref(),
                Path::new(out_path),
                export_fmt,
            ) {
                eprintln!("bench-pack export failed: {}", sanitize_hud_text(&err));
                return ExitCode::FAILURE;
            }
        }
        if let (Some(diff_out_path), Some(diff)) =
            (opts.diff_out_path.as_deref(), baseline_diff.as_ref())
        {
            let diff_fmt = infer_diff_export_format(diff_out_path, opts.report_format);
            if let Err(err) = export_pack_baseline_diff(diff, Path::new(diff_out_path), diff_fmt) {
                eprintln!("bench-pack diff export failed: {}", sanitize_hud_text(&err));
                return ExitCode::FAILURE;
            }
        }
        if opts.json_output
            || (opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Json))
        {
            match serde_json::to_string_pretty(&pack) {
                Ok(json) => println!("{json}"),
                Err(err) => {
                    eprintln!("failed to serialize bench-pack report: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else if opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Markdown)
        {
            print!("{}", render_pack_markdown(&pack));
        } else {
            println!(
                "{} [{}]: suites={} tasks={} pass@1={:.1}% ({}/{}) pass^{}={:.1}% ({}/{}) p50={}us p95={}us vision_tokens={} safety_blocks={} steers={} transport_errors={} l1={} l2={} l2_enabled={} l3={} l3_enabled={} l3_escalated={}",
                sanitize_hud_text(&pack.pack_name),
                pack.execution_mode.as_str(),
                pack.suite_count,
                pack.total_tasks,
                pack.overall_pass_at_1_pct,
                pack.overall_pass_at_1_count,
                pack.total_tasks,
                pack.trials,
                pack.overall_pass_all_pct,
                pack.overall_pass_all_count,
                pack.total_tasks,
                pack.p50_latency_us,
                pack.p95_latency_us,
                pack.total_vision_tokens,
                pack.total_safety_blocks,
                pack.total_mid_task_steers,
                pack.total_transport_errors,
                pack.layer_telemetry.l1_reflex_executed,
                pack.layer_telemetry.l2_ril_executed,
                pack.layer_telemetry.l2_enabled,
                pack.layer_telemetry.l3_batch_executed,
                pack.layer_telemetry.l3_enabled,
                pack.layer_telemetry.escalated_l3_unhandled,
            );
        }
        if let Some(diff) = baseline_diff.as_ref() {
            let status = if diff.regressed { "REGRESSION" } else { "PASS" };
            let removed_tasks = diff.total_removed_tasks();
            let summary_line = format!(
                "pack-baseline-diff [{status}]: pass@1={:+.1}pp pass^{}={:+.1}pp p50={:+}us p95={:+}us vision_tokens={:+} transport_errors={:+} suites_compared={} added_suites={} removed_suites={} added_cats={} removed_cats={} removed_tasks={}",
                diff.pass_at_1_delta_pp,
                diff.current_trials,
                diff.pass_all_delta_pp,
                diff.p50_latency_delta_us,
                diff.p95_latency_delta_us,
                diff.vision_tokens_delta,
                diff.transport_errors_delta,
                diff.suite_diffs.len(),
                diff.added_suites.len(),
                diff.removed_suites.len(),
                diff.added_categories.len(),
                diff.removed_categories.len(),
                removed_tasks,
            );
            if opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Markdown) {
                print!("{}", render_pack_baseline_diff_markdown(diff));
            } else if opts.json_output
                || (opts.out_path.is_none() && opts.report_format == Some(BenchReportFormat::Json))
            {
                eprintln!("{summary_line}");
            } else {
                println!("{summary_line}");
            }
            if opts.fail_on_regression && diff.regressed {
                for reason in &diff.regression_reasons {
                    eprintln!("regression: {}", sanitize_hud_text(reason));
                }
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    if let CliCommand::BenchDiff(opts) = command {
        let effective_thresholds = match resolve_effective_thresholds(
            opts.thresholds_file.as_deref().map(Path::new),
            &opts.thresholds,
            &opts.threshold_overrides,
        ) {
            Ok(t) => t,
            Err(err) => {
                eprintln!(
                    "bench-diff thresholds policy failed: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        };
        if let Some(diff_out) = opts.diff_out_path.as_deref() {
            let mut others: Vec<(&str, &Path)> = vec![
                ("baseline", Path::new(&opts.baseline_path)),
                ("current", Path::new(&opts.current_path)),
            ];
            if let Some(tf) = opts.thresholds_file.as_deref() {
                others.push(("--thresholds-file", Path::new(tf)));
            }
            if let Err(err) = ensure_distinct_export_path(Path::new(diff_out), &others) {
                eprintln!("bench-diff diff export failed: {}", sanitize_hud_text(&err));
                return ExitCode::FAILURE;
            }
            if let Err(err) = validate_export_target(Path::new(diff_out)) {
                eprintln!(
                    "bench-diff diff export failed: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        }
        let offline_diff = match compare_bench_artifact_files(
            Path::new(&opts.baseline_path),
            Path::new(&opts.current_path),
            &effective_thresholds,
        ) {
            Ok(diff) => diff,
            Err(err) => {
                eprintln!("bench-diff failed: {}", sanitize_hud_text(&err.to_string()));
                return ExitCode::FAILURE;
            }
        };
        if let Some(diff_out) = opts.diff_out_path.as_deref() {
            let diff_fmt = infer_diff_export_format(diff_out, opts.report_format);
            let export_res = match &offline_diff {
                OfflineBenchDiff::Suite(diff) => {
                    export_baseline_diff(diff, Path::new(diff_out), diff_fmt)
                }
                OfflineBenchDiff::Pack(diff) => {
                    export_pack_baseline_diff(diff, Path::new(diff_out), diff_fmt)
                }
            };
            if let Err(err) = export_res {
                eprintln!(
                    "bench-diff diff export failed: {}",
                    sanitize_hud_text(&err.to_string())
                );
                return ExitCode::FAILURE;
            }
        }
        match &offline_diff {
            OfflineBenchDiff::Suite(diff) => {
                let status = if diff.regressed { "REGRESSION" } else { "PASS" };
                let summary_line = format!(
                    "baseline-diff [{status}]: pass@1={:+.1}pp pass^{}={:+.1}pp p50={:+}us p95={:+}us vision_tokens={:+} transport_errors={:+} added_cats={} removed_cats={} removed_tasks={}",
                    diff.pass_at_1_delta_pp,
                    diff.current_trials,
                    diff.pass_all_delta_pp,
                    diff.p50_latency_delta_us,
                    diff.p95_latency_delta_us,
                    diff.vision_tokens_delta,
                    diff.transport_errors_delta,
                    diff.added_categories.len(),
                    diff.removed_categories.len(),
                    diff.removed_tasks.len(),
                );
                if opts.json_output || opts.report_format == Some(BenchReportFormat::Json) {
                    match serde_json::to_string_pretty(diff) {
                        Ok(json) => println!("{json}"),
                        Err(err) => {
                            eprintln!(
                                "failed to serialize bench-diff report: {}",
                                sanitize_hud_text(&err.to_string())
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                    eprintln!("{summary_line}");
                } else if opts.report_format == Some(BenchReportFormat::Markdown) {
                    print!(
                        "{}",
                        render_baseline_diff_markdown(diff).trim_start_matches('\n')
                    );
                } else {
                    println!("{summary_line}");
                }
            }
            OfflineBenchDiff::Pack(diff) => {
                let status = if diff.regressed { "REGRESSION" } else { "PASS" };
                let removed_tasks = diff.total_removed_tasks();
                let summary_line = format!(
                    "pack-baseline-diff [{status}]: pass@1={:+.1}pp pass^{}={:+.1}pp p50={:+}us p95={:+}us vision_tokens={:+} transport_errors={:+} suites_compared={} added_suites={} removed_suites={} added_cats={} removed_cats={} removed_tasks={}",
                    diff.pass_at_1_delta_pp,
                    diff.current_trials,
                    diff.pass_all_delta_pp,
                    diff.p50_latency_delta_us,
                    diff.p95_latency_delta_us,
                    diff.vision_tokens_delta,
                    diff.transport_errors_delta,
                    diff.suite_diffs.len(),
                    diff.added_suites.len(),
                    diff.removed_suites.len(),
                    diff.added_categories.len(),
                    diff.removed_categories.len(),
                    removed_tasks,
                );
                if opts.json_output || opts.report_format == Some(BenchReportFormat::Json) {
                    match serde_json::to_string_pretty(diff) {
                        Ok(json) => println!("{json}"),
                        Err(err) => {
                            eprintln!(
                                "failed to serialize bench-diff report: {}",
                                sanitize_hud_text(&err.to_string())
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                    eprintln!("{summary_line}");
                } else if opts.report_format == Some(BenchReportFormat::Markdown) {
                    print!("{}", render_pack_baseline_diff_markdown(diff));
                } else {
                    println!("{summary_line}");
                }
            }
        }
        if opts.fail_on_regression && offline_diff.is_regressed() {
            for reason in offline_diff.regression_reasons() {
                eprintln!("regression: {}", sanitize_hud_text(reason));
            }
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    if let CliCommand::BenchTrend(opts) = command {
        let report_paths: Vec<PathBuf> = opts.report_paths.iter().map(PathBuf::from).collect();
        return run_bench_trend_command(
            &report_paths,
            opts.json_output,
            opts.out_path.as_deref(),
            opts.report_format,
            opts.fail_on_flaky,
            opts.trend_policy_path.as_deref(),
            &opts.gates,
        );
    }

    if let CliCommand::BenchTrendDir(opts) = command {
        let report_paths =
            match discover_trend_report_files(Path::new(&opts.reports_dir), opts.last) {
                Ok(paths) => paths,
                Err(err) => {
                    eprintln!(
                        "bench-trend-dir failed: {}",
                        sanitize_hud_text(&err.to_string())
                    );
                    return ExitCode::FAILURE;
                }
            };
        return run_bench_trend_command(
            &report_paths,
            opts.json_output,
            opts.out_path.as_deref(),
            opts.report_format,
            opts.fail_on_flaky,
            opts.trend_policy_path.as_deref(),
            &opts.gates,
        );
    }

    if let CliCommand::Daemon(cli_opts) = command {
        let runtime_cfg = DaemonRuntimeConfig::from_env_and_cli(cli_opts);
        if let Err(err) = runtime_cfg.validate() {
            eprintln!("daemon failed: {err}");
            return ExitCode::FAILURE;
        }
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("failed to initialize async runtime: {err}");
                return ExitCode::FAILURE;
            }
        };
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_notify = Arc::new(tokio::sync::Notify::new());
        let shutdown_signal = Arc::clone(&shutdown);
        let notify_signal = Arc::clone(&shutdown_notify);
        let res = rt.block_on(async move {
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    shutdown_signal.store(true, Ordering::Release);
                    notify_signal.notify_waiters();
                }
            });
            let stdout = std::io::stdout();
            if runtime_cfg.cli.native_mic {
                let model_paths = ModelPaths::from_env(ModelProfile::MoonshineBaseEnInt8)
                    .ok_or_else(|| {
                        "JARVIS_MODELS_DIR must be set for --daemon --native-mic".to_string()
                    })?;
                if !model_paths.model_dir.is_dir() {
                    return Err(format!(
                        "local STT model directory not found: {}",
                        model_paths.model_dir.display()
                    ));
                }
                if !model_paths.vad_model.is_file() {
                    return Err(format!(
                        "local STT VAD model file not found: {}",
                        model_paths.vad_model.display()
                    ));
                }
                let sherpa_bin = resolve_sherpa_cli_binary()?;
                let stt_backend =
                    SherpaCliSttBackend::new(sherpa_bin, model_paths, Duration::from_secs(15));
                let audio_backend = detect_default_input_backend();
                let mic_proc =
                    NativeMicProcess::spawn(audio_backend, AudioCaptureConfig::default())
                        .map_err(|err| format!("failed to start native mic capture: {err}"))?;

                if runtime_cfg.cli.native_hotkey
                    && let Some(evdev_path) =
                        std::env::var_os("JARVIS_EVDEV_DEVICE").filter(|p| !p.is_empty())
                {
                    let dev_path = Path::new(&evdev_path);
                    validate_evdev_device_path(dev_path)?;
                    let dev_file = std::fs::File::open(dev_path).map_err(|err| {
                        format!(
                            "failed to open JARVIS_EVDEV_DEVICE '{}': {err}",
                            dev_path.display()
                        )
                    })?;
                    run_native_daemon_with_drivers(
                        &runtime_cfg,
                        mic_proc,
                        NativeHotkeyEventStream::EvdevBytes(BufReader::new(dev_file)),
                        stt_backend,
                        stdout,
                        shutdown,
                        shutdown_notify,
                    )
                    .await
                } else {
                    run_native_daemon_with_drivers(
                        &runtime_cfg,
                        mic_proc,
                        NativeHotkeyEventStream::LineProtocol(BufReader::new(std::io::stdin())),
                        stt_backend,
                        stdout,
                        shutdown,
                        shutdown_notify,
                    )
                    .await
                }
            } else {
                let reader = BufReader::new(std::io::stdin());
                run_live_daemon_with_notify(&runtime_cfg, reader, stdout, shutdown, shutdown_notify)
                    .await
            }
        });
        return match res {
            Ok(summary) => {
                if let Ok(json) = serde_json::to_string(&summary) {
                    eprintln!("daemon_summary={json}");
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("daemon failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if matches!(command, CliCommand::LiveCheck) {
        let cfg = McpEndpointConfig::from_env();
        let Some(mcp_url) = cfg.mcp_url.as_deref() else {
            eprintln!("live-check failed: JARVIS_MCP_URL is unset");
            return ExitCode::FAILURE;
        };
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("failed to initialize async runtime: {err}");
                return ExitCode::FAILURE;
            }
        };
        let check_res: Result<(), String> = rt.block_on(async {
            let pinned_mcp =
                resolve_and_pin_endpoint_with_timeout(mcp_url, DEFAULT_CONNECT_TIMEOUT)
                    .await
                    .map_err(|e| format!("JARVIS_MCP_URL validation failed: {e}"))?;
            println!(
                "mcp_endpoint=ok ({} -> {} pinned addr(s))",
                sanitize_doctor_url(mcp_url),
                pinned_mcp.pinned_addrs.len()
            );
            if let Some(l2_url) = cfg.l2_endpoint.as_deref() {
                if let Some(l2_key) = cfg.l2_api_key.as_deref() {
                    L2ClientConfig::new(l2_url, &cfg.l2_model)
                        .and_then(|c| c.with_api_key(l2_key))
                        .map_err(|e| format!("JARVIS_L2_API_KEY validation failed: {e}"))?;
                }
                let pinned_l2 =
                    resolve_and_pin_endpoint_with_timeout(l2_url, DEFAULT_CONNECT_TIMEOUT)
                        .await
                        .map_err(|e| format!("JARVIS_L2_ENDPOINT validation failed: {e}"))?;
                println!(
                    "l2_endpoint=ok ({} -> {} pinned addr(s), model={})",
                    sanitize_doctor_url(l2_url),
                    pinned_l2.pinned_addrs.len(),
                    cfg.l2_model
                );
            } else {
                println!("l2_endpoint=optional-unset");
            }
            if let Some(l3_url) = cfg.l3_endpoint.as_deref() {
                if let Some(l3_key) = cfg.l3_api_key.as_deref() {
                    L3ClientConfig::new(l3_url, &cfg.l3_model)
                        .and_then(|c| c.with_api_key(l3_key))
                        .map_err(|e| format!("JARVIS_L3_API_KEY validation failed: {e}"))?;
                }
                let pinned_l3 =
                    resolve_and_pin_endpoint_with_timeout(l3_url, DEFAULT_CONNECT_TIMEOUT)
                        .await
                        .map_err(|e| format!("JARVIS_L3_ENDPOINT validation failed: {e}"))?;
                println!(
                    "l3_endpoint=ok ({} -> {} pinned addr(s), model={})",
                    sanitize_doctor_url(l3_url),
                    pinned_l3.pinned_addrs.len(),
                    cfg.l3_model
                );
            } else {
                println!("l3_endpoint=optional-unset");
            }
            Ok(())
        });
        return match check_res {
            Ok(()) => {
                println!("audio_backend={}", detect_default_input_backend().as_str());
                println!("hotkey_backend={}", detect_hotkey_backend().as_str());
                println!("hud_platform={}", detect_overlay_platform().as_str());
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("live-check failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if matches!(command, CliCommand::Bench) {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("failed to initialize async runtime: {err}");
                return ExitCode::FAILURE;
            }
        };
        let (rb, sky) = rt.block_on(async {
            let rb = run_benchmark_suite(&builtin_realtime_bench_15(), 3).await;
            let sky = run_benchmark_suite(&builtin_skybench(), 3).await;
            (rb, sky)
        });
        println!(
            "Realtime-Bench 1.5: pass@1={:.1}% ({}/{}) pass^{}={:.1}% ({}/{}) median={}us vision_tokens={}",
            rb.pass_at_1_pct,
            rb.pass_at_1_count,
            rb.total_scenarios,
            rb.trials,
            rb.pass_all_pct,
            rb.pass_all_count,
            rb.total_scenarios,
            rb.median_latency_us,
            rb.total_vision_tokens
        );
        println!(
            "SkyBench:           pass@1={:.1}% ({}/{}) pass^{}={:.1}% ({}/{}) median={}us vision_tokens={}",
            sky.pass_at_1_pct,
            sky.pass_at_1_count,
            sky.total_scenarios,
            sky.trials,
            sky.pass_all_pct,
            sky.pass_all_count,
            sky.total_scenarios,
            sky.median_latency_us,
            sky.total_vision_tokens
        );
        return ExitCode::SUCCESS;
    }

    if matches!(command, CliCommand::Doctor) {
        let cfg = McpEndpointConfig::from_env();
        let models = ModelPaths::from_env(ModelProfile::MoonshineBaseEnInt8);
        println!(
            "mcp_url={}",
            cfg.mcp_url
                .as_deref()
                .map(sanitize_doctor_url)
                .as_deref()
                .unwrap_or("<unset: JARVIS_MCP_URL>")
        );
        println!(
            "mcp_auth_token={}",
            if cfg.mcp_auth_token.is_some() {
                "<set>"
            } else {
                "<unset: JARVIS_MCP_AUTH_TOKEN>"
            }
        );
        println!(
            "l2_endpoint={}",
            cfg.l2_endpoint
                .as_deref()
                .map(sanitize_doctor_url)
                .as_deref()
                .unwrap_or("<unset: JARVIS_L2_ENDPOINT>")
        );
        println!(
            "l2_api_key={}",
            if cfg.l2_api_key.is_some() {
                "<set>"
            } else {
                "<unset: JARVIS_L2_API_KEY>"
            }
        );
        println!("l2_model={}", cfg.l2_model);
        println!(
            "l2_planner={}",
            if cfg.l2_endpoint.is_some() {
                "live"
            } else {
                "disabled"
            }
        );
        println!(
            "l3_endpoint={}",
            cfg.l3_endpoint
                .as_deref()
                .map(sanitize_doctor_url)
                .as_deref()
                .unwrap_or("<unset: JARVIS_L3_ENDPOINT>")
        );
        println!(
            "l3_api_key={}",
            if cfg.l3_api_key.is_some() {
                "<set>"
            } else {
                "<unset: JARVIS_L3_API_KEY>"
            }
        );
        println!("l3_model={}", cfg.l3_model);
        println!(
            "l3_planner={}",
            if cfg.l3_endpoint.is_some() {
                "live"
            } else {
                "disabled"
            }
        );
        println!(
            "confirmation_ttl_ms={}",
            computer_use_jarvis::daemon::DEFAULT_CONFIRMATION_TTL_MS
        );
        println!(
            "max_l2_actions_per_turn={}",
            computer_use_jarvis::daemon::DEFAULT_MAX_L2_ACTIONS_PER_TURN
        );
        println!(
            "models_dir={}",
            models
                .as_ref()
                .map(|m| m.models_dir.display().to_string())
                .unwrap_or_else(|| "<unset: JARVIS_MODELS_DIR>".to_string())
        );
        let audio_backend = detect_default_input_backend();
        let mic_bin = probe_native_mic_binary(audio_backend);
        let hotkey_probe = probe_native_hotkey_capabilities();
        let hud_caps = probe_native_hud_capabilities();
        println!("audio_backend={}", audio_backend.as_str());
        println!(
            "audio_capture_binary={}",
            mic_bin
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<not found in PATH>".to_string())
        );
        println!("hotkey_backend={}", detect_hotkey_backend().as_str());
        println!(
            "hotkey_evdev_present={} hotkey_display_session={}",
            hotkey_probe.evdev_dir_present, hotkey_probe.display_session_present
        );
        println!("hud_platform={}", detect_overlay_platform().as_str());
        println!(
            "hud_display_available={} hud_click_through={} hud_auto_dodge={}",
            hud_caps.display_available,
            hud_caps.supports_click_through,
            hud_caps.supports_auto_dodge
        );
        return ExitCode::SUCCESS;
    }

    let input = match command {
        CliCommand::Demo(text) => text,
        _ => String::new(),
    };

    let start = Instant::now();
    let decision = route_input(&input, None);
    let elapsed_ms = u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX);

    let mut sink = ConsoleHudSink::default();
    let (state, telemetry) = match &decision {
        RouteDecision::L1Reflex { tool_call } => (
            HudState::Executing {
                layer: "L1".to_string(),
                summary: tool_call.tool.clone(),
            },
            LatencyTelemetry {
                l1_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
        RouteDecision::L2Ril { tool_call, .. } => (
            HudState::Executing {
                layer: "L2".to_string(),
                summary: tool_call.tool.clone(),
            },
            LatencyTelemetry {
                l2_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
        RouteDecision::L3Escalate { model, .. } => (
            HudState::Executing {
                layer: "L3".to_string(),
                summary: format!("escalate({model})"),
            },
            LatencyTelemetry {
                l3_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
        RouteDecision::Blocked { reason } => (
            HudState::Blocked {
                reason: reason.clone(),
            },
            LatencyTelemetry {
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
    };

    sink.render(&state, Some(&telemetry));
    if let Some(line) = sink.last_line {
        println!("{line}");
    }
    if let Ok(json) = serde_json::to_string_pretty(&decision) {
        println!("{json}");
    }
    ExitCode::SUCCESS
}
