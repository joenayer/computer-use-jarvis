//! Live CLI argument parsing, fail-closed runtime bootstrap, sanitized JSONL
//! HUD sink, and end-to-end `JarvisDaemon` runner wired to real `rmcp`
//! Streamable HTTP and live L2 SSE streaming.

use crate::bench_diff::{RegressionThresholds, ThresholdOverrides};
use crate::bench_live::{
    BenchExecutionMode, BenchReportFormat, BenchTaskFilter, parse_bench_category,
};
use crate::daemon::{
    DEFAULT_CONFIRMATION_TTL_MS, DEFAULT_MAX_L2_ACTIONS_PER_TURN, DaemonConfig, DaemonMetrics,
    DaemonTurnOutcome, JarvisDaemon, L2RilPlanner, L3BatchPlanner, LiveL2RilPlanner,
    LiveL3BatchPlanner, McpContextProvider, NoopL2RilPlanner, NoopL3BatchPlanner, PlannedL2Step,
};
use crate::live_session::{LiveSessionConfig, LiveVoicePipeline};
use crate::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use jarvis_audio_stt::capture::{
    AudioCaptureConfig, AudioCaptureError, PcmFrame, ScriptedMicSource,
};
use jarvis_audio_stt::native_mic::{NativeMicProcess, Pcm16StreamCapture};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient};
use jarvis_context_router_mcp::mcp_client::{
    McpError, McpToolOutput, McpTransport, RmcpConnectOptions, RmcpStreamableClient,
};
use jarvis_context_router_mcp::url_resolver::validate_mcp_endpoint_url;
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::native_driver::{
    LINUX_INPUT_EVENT_SIZE_64, LinuxEvdevKeyDecoder, MAX_KEY_EVENT_LINE_BYTES,
    decode_linux_input_event_64, parse_key_event_token_line,
};
use jarvis_hotkey_abort::{AbortSignal, SharedAbortLatch};
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::native_hud::{HudOutputMode, NativeHudDriver};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay, sanitize_hud_text};
use jarvis_hud_overlay::{HudSink, HudState, LatencyTelemetry};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::io::{BufRead, Read, Write};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Hard cap (bytes) on a single line read from `--stdin-voice`.
pub const MAX_STDIN_LINE_BYTES: usize = 4096;

/// Error returned when parsing CLI arguments fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError(pub String);

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CliError {}

/// CLI options for `--daemon`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonCliOptions {
    pub max_turns: Option<usize>,
    pub confirmation_ttl_ms: u64,
    pub max_l2_actions_per_turn: usize,
    pub ptt_chord: String,
    pub no_l2: bool,
    pub no_l3: bool,
    pub json_hud: bool,
    pub stdin_voice: bool,
    pub native_mic: bool,
    pub native_hotkey: bool,
    pub native_hud: bool,
}

impl Default for DaemonCliOptions {
    fn default() -> Self {
        Self {
            max_turns: None,
            confirmation_ttl_ms: DEFAULT_CONFIRMATION_TTL_MS,
            max_l2_actions_per_turn: DEFAULT_MAX_L2_ACTIONS_PER_TURN,
            ptt_chord: "Alt+Space".to_string(),
            no_l2: false,
            no_l3: false,
            json_hud: false,
            stdin_voice: false,
            native_mic: false,
            native_hotkey: false,
            native_hud: false,
        }
    }
}

/// CLI options for `--bench-live <suite.jsonl>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchLiveCliOptions {
    pub suite_path: String,
    pub trials: u8,
    pub json_output: bool,
    pub execution_mode: Option<BenchExecutionMode>,
    pub no_l2: bool,
    pub no_l3: bool,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub diff_out_path: Option<String>,
    #[serde(default)]
    pub report_format: Option<BenchReportFormat>,
    #[serde(default)]
    pub compare_baseline: Option<String>,
    #[serde(default)]
    pub thresholds_file: Option<String>,
    #[serde(default)]
    pub fail_on_regression: bool,
    #[serde(default)]
    pub thresholds: RegressionThresholds,
    #[serde(default)]
    pub threshold_overrides: ThresholdOverrides,
    #[serde(default)]
    pub filter: BenchTaskFilter,
}

/// CLI options for `--bench-pack <suites_dir>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchPackCliOptions {
    pub pack_dir: String,
    pub trials: u8,
    pub json_output: bool,
    pub execution_mode: Option<BenchExecutionMode>,
    pub no_l2: bool,
    pub no_l3: bool,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub diff_out_path: Option<String>,
    #[serde(default)]
    pub report_format: Option<BenchReportFormat>,
    #[serde(default)]
    pub compare_baseline: Option<String>,
    #[serde(default)]
    pub thresholds_file: Option<String>,
    #[serde(default)]
    pub fail_on_regression: bool,
    #[serde(default)]
    pub thresholds: RegressionThresholds,
    #[serde(default)]
    pub threshold_overrides: ThresholdOverrides,
    #[serde(default)]
    pub filter: BenchTaskFilter,
}

/// CLI options for `--bench-diff <baseline.json> <current.json>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchDiffCliOptions {
    pub baseline_path: String,
    pub current_path: String,
    #[serde(default)]
    pub json_output: bool,
    #[serde(default)]
    pub diff_out_path: Option<String>,
    #[serde(default)]
    pub report_format: Option<BenchReportFormat>,
    #[serde(default)]
    pub thresholds_file: Option<String>,
    #[serde(default)]
    pub fail_on_regression: bool,
    #[serde(default)]
    pub thresholds: RegressionThresholds,
    #[serde(default)]
    pub threshold_overrides: ThresholdOverrides,
}

/// CLI options for `--bench-trend <r1.json> <r2.json> [<r3.json> ...]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchTrendCliOptions {
    pub report_paths: Vec<String>,
    #[serde(default)]
    pub json_output: bool,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub report_format: Option<BenchReportFormat>,
    #[serde(default)]
    pub fail_on_flaky: bool,
    #[serde(default)]
    pub trend_policy_path: Option<String>,
    #[serde(default)]
    pub gates: crate::bench_trend::TrendGateThresholds,
}

/// CLI options for directory-backed `--bench-trend-dir <dir>` multi-run analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchTrendDirCliOptions {
    pub reports_dir: String,
    #[serde(default)]
    pub last: Option<usize>,
    #[serde(default)]
    pub json_output: bool,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub report_format: Option<BenchReportFormat>,
    #[serde(default)]
    pub fail_on_flaky: bool,
    #[serde(default)]
    pub trend_policy_path: Option<String>,
    #[serde(default)]
    pub gates: crate::bench_trend::TrendGateThresholds,
}

/// Top-level CLI command parsed from process arguments.
#[derive(Debug, Clone, PartialEq)]
pub enum CliCommand {
    Help,
    Doctor,
    LiveCheck,
    Bench,
    BenchLive(BenchLiveCliOptions),
    BenchPack(BenchPackCliOptions),
    BenchDiff(BenchDiffCliOptions),
    BenchTrend(BenchTrendCliOptions),
    BenchTrendDir(BenchTrendDirCliOptions),
    Demo(String),
    Daemon(DaemonCliOptions),
}

/// Parse CLI arguments (excluding argv[0]) into a typed [`CliCommand`].
pub fn parse_cli_args(args: &[String]) -> Result<CliCommand, CliError> {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        return Ok(CliCommand::Help);
    }
    match args[0].as_str() {
        "--doctor" => Ok(CliCommand::Doctor),
        "--live-check" => Ok(CliCommand::LiveCheck),
        "--bench" => Ok(CliCommand::Bench),
        "--bench-live" => parse_bench_live_flags(&args[1..]).map(CliCommand::BenchLive),
        "--bench-pack" => parse_bench_pack_flags(&args[1..]).map(CliCommand::BenchPack),
        "--bench-diff" => parse_bench_diff_flags(&args[1..]).map(CliCommand::BenchDiff),
        "--bench-trend" => parse_bench_trend_flags(&args[1..]).map(CliCommand::BenchTrend),
        "--bench-trend-dir" => {
            parse_bench_trend_dir_flags(&args[1..]).map(CliCommand::BenchTrendDir)
        }
        "--demo" => Ok(CliCommand::Demo(args[1..].join(" "))),
        "--daemon" => parse_daemon_flags(&args[1..]).map(CliCommand::Daemon),
        _ => Ok(CliCommand::Demo(args.join(" "))),
    }
}

struct BenchCommonCliOptions {
    trials: u8,
    json_output: bool,
    execution_mode: Option<BenchExecutionMode>,
    no_l2: bool,
    no_l3: bool,
    out_path: Option<String>,
    diff_out_path: Option<String>,
    report_format: Option<BenchReportFormat>,
    compare_baseline: Option<String>,
    thresholds_file: Option<String>,
    fail_on_regression: bool,
    thresholds: RegressionThresholds,
    threshold_overrides: ThresholdOverrides,
    filter: BenchTaskFilter,
}

fn parse_bench_common_flags(
    args: &[String],
    cmd_name: &str,
) -> Result<BenchCommonCliOptions, CliError> {
    let mut opts = BenchCommonCliOptions {
        trials: 3,
        json_output: false,
        execution_mode: None,
        no_l2: false,
        no_l3: false,
        out_path: None,
        diff_out_path: None,
        report_format: None,
        compare_baseline: None,
        thresholds_file: None,
        fail_on_regression: false,
        thresholds: RegressionThresholds::default(),
        threshold_overrides: ThresholdOverrides::default(),
        filter: BenchTaskFilter::default(),
    };
    let mut idx = 0usize;
    let mut trials_set = false;
    while idx < args.len() {
        match args[idx].as_str() {
            "--trials" => {
                if trials_set {
                    return Err(CliError("duplicate --trials flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--trials")?;
                let parsed: u8 = raw
                    .parse()
                    .map_err(|_| CliError(format!("invalid --trials value: {raw}")))?;
                if parsed == 0 || parsed > crate::bench_live::MAX_BENCH_TRIALS {
                    return Err(CliError(format!(
                        "--trials must be in 1..={}",
                        crate::bench_live::MAX_BENCH_TRIALS
                    )));
                }
                opts.trials = parsed;
                trials_set = true;
            }
            "--json" => {
                if opts.json_output {
                    return Err(CliError("duplicate --json flag".to_string()));
                }
                opts.json_output = true;
            }
            "--out" => {
                if opts.out_path.is_some() {
                    return Err(CliError("duplicate --out flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--out")?;
                if raw.trim().is_empty() || raw.starts_with('-') {
                    return Err(CliError(format!(
                        "invalid --out path: {}",
                        sanitize_hud_text(raw)
                    )));
                }
                opts.out_path = Some(raw.to_string());
            }
            "--diff-out" => {
                if opts.diff_out_path.is_some() {
                    return Err(CliError("duplicate --diff-out flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--diff-out")?;
                if raw.trim().is_empty() || raw.starts_with('-') {
                    return Err(CliError(format!(
                        "invalid --diff-out path: {}",
                        sanitize_hud_text(raw)
                    )));
                }
                opts.diff_out_path = Some(raw.to_string());
            }
            "--format" => {
                if opts.report_format.is_some() {
                    return Err(CliError("duplicate --format flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--format")?;
                let fmt = BenchReportFormat::parse(raw).map_err(CliError)?;
                opts.report_format = Some(fmt);
            }
            "--live-mcp" => {
                if opts.execution_mode == Some(BenchExecutionMode::Replay) {
                    return Err(CliError(
                        "cannot combine --live-mcp and --replay".to_string(),
                    ));
                }
                if opts.execution_mode == Some(BenchExecutionMode::LiveMcp) {
                    return Err(CliError("duplicate --live-mcp flag".to_string()));
                }
                opts.execution_mode = Some(BenchExecutionMode::LiveMcp);
            }
            "--replay" => {
                if opts.execution_mode == Some(BenchExecutionMode::LiveMcp) {
                    return Err(CliError(
                        "cannot combine --live-mcp and --replay".to_string(),
                    ));
                }
                if opts.execution_mode == Some(BenchExecutionMode::Replay) {
                    return Err(CliError("duplicate --replay flag".to_string()));
                }
                opts.execution_mode = Some(BenchExecutionMode::Replay);
            }
            "--no-l2" => {
                if opts.no_l2 {
                    return Err(CliError("duplicate --no-l2 flag".to_string()));
                }
                opts.no_l2 = true;
            }
            "--no-l3" => {
                if opts.no_l3 {
                    return Err(CliError("duplicate --no-l3 flag".to_string()));
                }
                opts.no_l3 = true;
            }
            "--compare-baseline" => {
                if opts.compare_baseline.is_some() {
                    return Err(CliError("duplicate --compare-baseline flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--compare-baseline")?;
                if raw.trim().is_empty() || raw.starts_with('-') {
                    return Err(CliError(format!(
                        "invalid --compare-baseline path: {}",
                        sanitize_hud_text(raw)
                    )));
                }
                opts.compare_baseline = Some(raw.to_string());
            }
            "--thresholds-file" => {
                if opts.thresholds_file.is_some() {
                    return Err(CliError("duplicate --thresholds-file flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--thresholds-file")?;
                if raw.trim().is_empty() || raw.starts_with('-') {
                    return Err(CliError(format!(
                        "invalid --thresholds-file path: {}",
                        sanitize_hud_text(raw)
                    )));
                }
                opts.thresholds_file = Some(raw.to_string());
            }
            "--fail-on-regression" => {
                if opts.fail_on_regression {
                    return Err(CliError("duplicate --fail-on-regression flag".to_string()));
                }
                opts.fail_on_regression = true;
            }
            "--category" => {
                if opts.filter.category.is_some() {
                    return Err(CliError("duplicate --category flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--category")?;
                let category = parse_bench_category(raw).map_err(CliError)?;
                opts.filter.category = Some(category);
            }
            "--task-id" => {
                if opts.filter.task_id_prefix.is_some() {
                    return Err(CliError("duplicate --task-id flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--task-id")?;
                opts.filter.task_id_prefix = Some(raw.to_string());
                opts.filter.validate().map_err(CliError)?;
            }
            unknown => {
                if !try_parse_threshold_flag(
                    args,
                    &mut idx,
                    cmd_name == "--bench-pack",
                    &mut opts.thresholds,
                    &mut opts.threshold_overrides,
                )? {
                    return Err(CliError(format!(
                        "unknown {cmd_name} flag: {}",
                        sanitize_hud_text(unknown)
                    )));
                }
            }
        }
        idx = idx.saturating_add(1);
    }
    if opts.json_output && opts.report_format == Some(BenchReportFormat::Markdown) {
        return Err(CliError(
            "cannot combine --json and --format markdown".to_string(),
        ));
    }
    let any_threshold_set = opts.thresholds_file.is_some() || !opts.threshold_overrides.is_empty();
    if (opts.fail_on_regression || any_threshold_set) && opts.compare_baseline.is_none() {
        return Err(CliError(
            "regression threshold flags and --fail-on-regression require --compare-baseline <path.json>"
                .to_string(),
        ));
    }
    if opts.diff_out_path.is_some() && opts.compare_baseline.is_none() {
        return Err(CliError(
            "--diff-out requires --compare-baseline <path.json>".to_string(),
        ));
    }
    if let Some(diff_out) = opts.diff_out_path.as_deref() {
        let diff_path = std::path::Path::new(diff_out);
        for (flag, other) in [
            ("--out", opts.out_path.as_deref()),
            ("--compare-baseline", opts.compare_baseline.as_deref()),
            ("--thresholds-file", opts.thresholds_file.as_deref()),
        ] {
            if let Some(other_path) = other
                && diff_path == std::path::Path::new(other_path)
            {
                return Err(CliError(format!(
                    "--diff-out cannot use the same path as {flag}"
                )));
            }
        }
    }
    opts.thresholds
        .validate()
        .map_err(|err| CliError(err.to_string()))?;
    opts.filter.validate().map_err(CliError)?;
    Ok(opts)
}

fn parse_bench_live_flags(args: &[String]) -> Result<BenchLiveCliOptions, CliError> {
    let Some(first) = args.first() else {
        return Err(CliError(
            "missing JSONL suite path after --bench-live".to_string(),
        ));
    };
    if first.starts_with('-') || first.trim().is_empty() {
        return Err(CliError(
            "expected JSONL suite file path after --bench-live".to_string(),
        ));
    }
    let common = parse_bench_common_flags(&args[1..], "--bench-live")?;
    Ok(BenchLiveCliOptions {
        suite_path: first.clone(),
        trials: common.trials,
        json_output: common.json_output,
        execution_mode: common.execution_mode,
        no_l2: common.no_l2,
        no_l3: common.no_l3,
        out_path: common.out_path,
        diff_out_path: common.diff_out_path,
        report_format: common.report_format,
        compare_baseline: common.compare_baseline,
        thresholds_file: common.thresholds_file,
        fail_on_regression: common.fail_on_regression,
        thresholds: common.thresholds,
        threshold_overrides: common.threshold_overrides,
        filter: common.filter,
    })
}

fn parse_bench_pack_flags(args: &[String]) -> Result<BenchPackCliOptions, CliError> {
    let Some(first) = args.first() else {
        return Err(CliError(
            "missing suite directory path after --bench-pack".to_string(),
        ));
    };
    if first.starts_with('-') || first.trim().is_empty() {
        return Err(CliError(
            "expected suite directory path after --bench-pack".to_string(),
        ));
    }
    let common = parse_bench_common_flags(&args[1..], "--bench-pack")?;
    Ok(BenchPackCliOptions {
        pack_dir: first.clone(),
        trials: common.trials,
        json_output: common.json_output,
        execution_mode: common.execution_mode,
        no_l2: common.no_l2,
        no_l3: common.no_l3,
        out_path: common.out_path,
        diff_out_path: common.diff_out_path,
        report_format: common.report_format,
        compare_baseline: common.compare_baseline,
        thresholds_file: common.thresholds_file,
        fail_on_regression: common.fail_on_regression,
        thresholds: common.thresholds,
        threshold_overrides: common.threshold_overrides,
        filter: common.filter,
    })
}

fn try_parse_threshold_flag(
    args: &[String],
    idx: &mut usize,
    allow_removed_suite: bool,
    thresholds: &mut RegressionThresholds,
    overrides: &mut ThresholdOverrides,
) -> Result<bool, CliError> {
    match args[*idx].as_str() {
        "--max-pass-at-1-drop" => {
            if overrides.max_pass_at_1_drop_pp.is_some() {
                return Err(CliError("duplicate --max-pass-at-1-drop flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-pass-at-1-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-pass-at-1-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(
                    "--max-pass-at-1-drop must be finite in 0.0..=100.0".to_string(),
                ));
            }
            thresholds.max_pass_at_1_drop_pp = val;
            overrides.max_pass_at_1_drop_pp = Some(val);
            Ok(true)
        }
        "--max-pass-all-drop" => {
            if overrides.max_pass_all_drop_pp.is_some() {
                return Err(CliError("duplicate --max-pass-all-drop flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-pass-all-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-pass-all-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(
                    "--max-pass-all-drop must be finite in 0.0..=100.0".to_string(),
                ));
            }
            thresholds.max_pass_all_drop_pp = val;
            overrides.max_pass_all_drop_pp = Some(val);
            Ok(true)
        }
        "--max-category-pass-at-1-drop" => {
            if overrides.max_category_pass_at_1_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-category-pass-at-1-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-pass-at-1-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-pass-at-1-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(
                    "--max-category-pass-at-1-drop must be finite in 0.0..=100.0".to_string(),
                ));
            }
            thresholds.max_category_pass_at_1_drop_pp = Some(val);
            overrides.max_category_pass_at_1_drop_pp = Some(val);
            Ok(true)
        }
        "--max-category-pass-all-drop" => {
            if overrides.max_category_pass_all_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-category-pass-all-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-pass-all-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-pass-all-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(
                    "--max-category-pass-all-drop must be finite in 0.0..=100.0".to_string(),
                ));
            }
            thresholds.max_category_pass_all_drop_pp = Some(val);
            overrides.max_category_pass_all_drop_pp = Some(val);
            Ok(true)
        }
        "--max-category-p95-ratio" => {
            if overrides.max_category_p95_latency_ratio.is_some() {
                return Err(CliError(
                    "duplicate --max-category-p95-ratio flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-p95-ratio")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-p95-ratio value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || val < 1.0 {
                return Err(CliError(
                    "--max-category-p95-ratio must be finite and >= 1.0".to_string(),
                ));
            }
            thresholds.max_category_p95_latency_ratio = Some(val);
            overrides.max_category_p95_latency_ratio = Some(val);
            Ok(true)
        }
        "--max-category-vision-increase" => {
            if overrides.max_category_vision_token_increase.is_some() {
                return Err(CliError(
                    "duplicate --max-category-vision-increase flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-vision-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-vision-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            thresholds.max_category_vision_token_increase = Some(val);
            overrides.max_category_vision_token_increase = Some(val);
            Ok(true)
        }
        "--fail-on-removed-category" => {
            if overrides.fail_on_removed_category.is_some() {
                return Err(CliError(
                    "duplicate --fail-on-removed-category flag".to_string(),
                ));
            }
            thresholds.fail_on_removed_category = true;
            overrides.fail_on_removed_category = Some(true);
            Ok(true)
        }
        "--fail-on-removed-suite" => {
            if !allow_removed_suite {
                return Err(CliError(
                    "--fail-on-removed-suite is only valid with --bench-pack".to_string(),
                ));
            }
            if overrides.fail_on_removed_suite.is_some() {
                return Err(CliError(
                    "duplicate --fail-on-removed-suite flag".to_string(),
                ));
            }
            thresholds.fail_on_removed_suite = true;
            overrides.fail_on_removed_suite = Some(true);
            Ok(true)
        }
        "--fail-on-removed-task" => {
            if overrides.fail_on_removed_task.is_some() {
                return Err(CliError(
                    "duplicate --fail-on-removed-task flag".to_string(),
                ));
            }
            thresholds.fail_on_removed_task = true;
            overrides.fail_on_removed_task = Some(true);
            Ok(true)
        }
        "--max-p95-ratio" => {
            if overrides.max_p95_latency_ratio.is_some() {
                return Err(CliError("duplicate --max-p95-ratio flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-p95-ratio")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-p95-ratio value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || val < 1.0 {
                return Err(CliError(
                    "--max-p95-ratio must be finite and >= 1.0".to_string(),
                ));
            }
            thresholds.max_p95_latency_ratio = Some(val);
            overrides.max_p95_latency_ratio = Some(val);
            Ok(true)
        }
        "--max-vision-increase" => {
            if overrides.max_vision_token_increase.is_some() {
                return Err(CliError("duplicate --max-vision-increase flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-vision-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-vision-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            thresholds.max_vision_token_increase = val;
            overrides.max_vision_token_increase = Some(val);
            Ok(true)
        }
        "--max-transport-errors" => {
            if overrides.max_transport_error_increase.is_some() {
                return Err(CliError(
                    "duplicate --max-transport-errors flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-transport-errors")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-transport-errors value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            thresholds.max_transport_error_increase = val;
            overrides.max_transport_error_increase = Some(val);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_bench_diff_flags(args: &[String]) -> Result<BenchDiffCliOptions, CliError> {
    let Some(baseline) = args.first() else {
        return Err(CliError(
            "missing baseline and current report paths after --bench-diff".to_string(),
        ));
    };
    if baseline.starts_with('-') || baseline.trim().is_empty() {
        return Err(CliError(
            "expected baseline report JSON path after --bench-diff".to_string(),
        ));
    }
    let Some(current) = args.get(1) else {
        return Err(CliError(
            "missing current report JSON path after --bench-diff <baseline.json>".to_string(),
        ));
    };
    if current.starts_with('-') || current.trim().is_empty() {
        return Err(CliError(
            "expected current report JSON path after --bench-diff <baseline.json>".to_string(),
        ));
    }

    let mut opts = BenchDiffCliOptions {
        baseline_path: baseline.clone(),
        current_path: current.clone(),
        json_output: false,
        diff_out_path: None,
        report_format: None,
        thresholds_file: None,
        fail_on_regression: false,
        thresholds: RegressionThresholds::default(),
        threshold_overrides: ThresholdOverrides::default(),
    };
    let mut idx = 2usize;

    while idx < args.len() {
        match args[idx].as_str() {
            "--json" => {
                if opts.json_output {
                    return Err(CliError("duplicate --json flag".to_string()));
                }
                opts.json_output = true;
            }
            "--diff-out" => {
                if opts.diff_out_path.is_some() {
                    return Err(CliError("duplicate --diff-out flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--diff-out")?;
                if raw.trim().is_empty() || raw.starts_with('-') {
                    return Err(CliError(format!(
                        "invalid --diff-out path: {}",
                        sanitize_hud_text(raw)
                    )));
                }
                opts.diff_out_path = Some(raw.to_string());
            }
            "--format" => {
                if opts.report_format.is_some() {
                    return Err(CliError("duplicate --format flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--format")?;
                let fmt = BenchReportFormat::parse(raw).map_err(CliError)?;
                opts.report_format = Some(fmt);
            }
            "--thresholds-file" => {
                if opts.thresholds_file.is_some() {
                    return Err(CliError("duplicate --thresholds-file flag".to_string()));
                }
                let raw = next_flag_value(args, &mut idx, "--thresholds-file")?;
                if raw.trim().is_empty() || raw.starts_with('-') {
                    return Err(CliError(format!(
                        "invalid --thresholds-file path: {}",
                        sanitize_hud_text(raw)
                    )));
                }
                opts.thresholds_file = Some(raw.to_string());
            }
            "--fail-on-regression" => {
                if opts.fail_on_regression {
                    return Err(CliError("duplicate --fail-on-regression flag".to_string()));
                }
                opts.fail_on_regression = true;
            }
            unknown => {
                if !try_parse_threshold_flag(
                    args,
                    &mut idx,
                    true,
                    &mut opts.thresholds,
                    &mut opts.threshold_overrides,
                )? {
                    if !unknown.starts_with('-') {
                        return Err(CliError(format!(
                            "unexpected positional argument after --bench-diff <baseline> <current>: {}",
                            sanitize_hud_text(unknown)
                        )));
                    }
                    return Err(CliError(format!(
                        "unknown --bench-diff flag: {}",
                        sanitize_hud_text(unknown)
                    )));
                }
            }
        }
        idx = idx.saturating_add(1);
    }

    if opts.json_output && opts.report_format == Some(BenchReportFormat::Markdown) {
        return Err(CliError(
            "cannot combine --json and --format markdown".to_string(),
        ));
    }
    if let Some(diff_out) = opts.diff_out_path.as_deref() {
        let diff_path = std::path::Path::new(diff_out);
        for (label, other) in [
            ("baseline", Some(opts.baseline_path.as_str())),
            ("current", Some(opts.current_path.as_str())),
            ("--thresholds-file", opts.thresholds_file.as_deref()),
        ] {
            if let Some(other_path) = other
                && diff_path == std::path::Path::new(other_path)
            {
                return Err(CliError(format!(
                    "--diff-out cannot use the same path as {label}"
                )));
            }
        }
    }
    opts.thresholds
        .validate()
        .map_err(|err| CliError(err.to_string()))?;
    Ok(opts)
}

#[derive(Default)]
struct TrendCommonFlags {
    json_output: bool,
    out_path: Option<String>,
    report_format: Option<BenchReportFormat>,
    fail_on_flaky: bool,
    trend_policy_path: Option<String>,
    gates: crate::bench_trend::TrendGateThresholds,
}

fn try_parse_trend_common_flag(
    arg: &str,
    args: &[String],
    idx: &mut usize,
    common: &mut TrendCommonFlags,
) -> Result<bool, CliError> {
    match arg {
        "--json" => {
            if common.json_output {
                return Err(CliError("duplicate --json flag".to_string()));
            }
            common.json_output = true;
            Ok(true)
        }
        "--out" => {
            if common.out_path.is_some() {
                return Err(CliError("duplicate --out flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--out")?;
            if raw.trim().is_empty() || raw.starts_with('-') {
                return Err(CliError(format!(
                    "invalid --out path: {}",
                    sanitize_hud_text(raw)
                )));
            }
            common.out_path = Some(raw.to_string());
            Ok(true)
        }
        "--format" => {
            if common.report_format.is_some() {
                return Err(CliError("duplicate --format flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--format")?;
            let fmt =
                BenchReportFormat::parse(raw).map_err(|err| CliError(sanitize_hud_text(&err)))?;
            common.report_format = Some(fmt);
            Ok(true)
        }
        "--fail-on-flaky" => {
            if common.fail_on_flaky {
                return Err(CliError("duplicate --fail-on-flaky flag".to_string()));
            }
            common.fail_on_flaky = true;
            Ok(true)
        }
        "--max-flaky-tasks" => {
            if common.gates.max_flaky_tasks.is_some() {
                return Err(CliError("duplicate --max-flaky-tasks flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-flaky-tasks")?;
            let val: usize = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-flaky-tasks value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_flaky_tasks = Some(val);
            Ok(true)
        }
        "--max-pass-at-1-drop" => {
            if common.gates.max_pass_at_1_drop_pp.is_some() {
                return Err(CliError("duplicate --max-pass-at-1-drop flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-pass-at-1-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-pass-at-1-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_pass_at_1_drop_pp = Some(val);
            Ok(true)
        }
        "--max-pass-all-drop" => {
            if common.gates.max_pass_all_drop_pp.is_some() {
                return Err(CliError("duplicate --max-pass-all-drop flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-pass-all-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-pass-all-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_pass_all_drop_pp = Some(val);
            Ok(true)
        }
        "--max-p95-ratio" => {
            if common.gates.max_p95_ratio.is_some() {
                return Err(CliError("duplicate --max-p95-ratio flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-p95-ratio")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-p95-ratio value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_p95_ratio = Some(val);
            Ok(true)
        }
        "--trend-policy" => {
            if common.trend_policy_path.is_some() {
                return Err(CliError("duplicate --trend-policy flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--trend-policy")?;
            if raw.trim().is_empty() || raw.starts_with('-') {
                return Err(CliError(format!(
                    "invalid --trend-policy path: {}",
                    sanitize_hud_text(raw)
                )));
            }
            common.trend_policy_path = Some(raw.to_string());
            Ok(true)
        }
        "--max-category-pass-at-1-drop" => {
            if common.gates.max_category_pass_at_1_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-category-pass-at-1-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-pass-at-1-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-pass-at-1-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_category_pass_at_1_drop_pp = Some(val);
            Ok(true)
        }
        "--max-category-pass-all-drop" => {
            if common.gates.max_category_pass_all_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-category-pass-all-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-pass-all-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-pass-all-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_category_pass_all_drop_pp = Some(val);
            Ok(true)
        }
        "--max-vision-increase" => {
            if common.gates.max_vision_tokens_increase.is_some() {
                return Err(CliError("duplicate --max-vision-increase flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-vision-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-vision-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_vision_tokens_increase = Some(val);
            Ok(true)
        }
        "--max-category-p95-ratio" => {
            if common.gates.max_category_p95_ratio.is_some() {
                return Err(CliError(
                    "duplicate --max-category-p95-ratio flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-p95-ratio")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-p95-ratio value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || val < 1.0 {
                return Err(CliError(
                    "--max-category-p95-ratio must be finite and >= 1.0".to_string(),
                ));
            }
            common.gates.max_category_p95_ratio = Some(val);
            Ok(true)
        }
        "--max-category-vision-increase" => {
            if common.gates.max_category_vision_tokens_increase.is_some() {
                return Err(CliError(
                    "duplicate --max-category-vision-increase flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-category-vision-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-category-vision-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_category_vision_tokens_increase = Some(val);
            Ok(true)
        }
        "--max-transport-errors-increase" => {
            if common.gates.max_transport_errors_increase.is_some() {
                return Err(CliError(
                    "duplicate --max-transport-errors-increase flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-transport-errors-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-transport-errors-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_transport_errors_increase = Some(val);
            Ok(true)
        }
        "--max-suite-pass-at-1-drop" => {
            if common.gates.max_suite_pass_at_1_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-suite-pass-at-1-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-suite-pass-at-1-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-suite-pass-at-1-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(
                    "--max-suite-pass-at-1-drop must be finite within 0.0..=100.0".to_string(),
                ));
            }
            common.gates.max_suite_pass_at_1_drop_pp = Some(val);
            Ok(true)
        }
        "--max-suite-pass-all-drop" => {
            if common.gates.max_suite_pass_all_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-suite-pass-all-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-suite-pass-all-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-suite-pass-all-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(
                    "--max-suite-pass-all-drop must be finite within 0.0..=100.0".to_string(),
                ));
            }
            common.gates.max_suite_pass_all_drop_pp = Some(val);
            Ok(true)
        }
        "--max-suite-p95-ratio" => {
            if common.gates.max_suite_p95_ratio.is_some() {
                return Err(CliError("duplicate --max-suite-p95-ratio flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--max-suite-p95-ratio")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-suite-p95-ratio value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || val < 1.0 {
                return Err(CliError(
                    "--max-suite-p95-ratio must be finite and >= 1.0".to_string(),
                ));
            }
            common.gates.max_suite_p95_ratio = Some(val);
            Ok(true)
        }
        "--max-suite-vision-increase" => {
            if common.gates.max_suite_vision_tokens_increase.is_some() {
                return Err(CliError(
                    "duplicate --max-suite-vision-increase flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-suite-vision-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-suite-vision-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_suite_vision_tokens_increase = Some(val);
            Ok(true)
        }
        "--max-suite-transport-errors-increase" => {
            if common.gates.max_suite_transport_errors_increase.is_some() {
                return Err(CliError(
                    "duplicate --max-suite-transport-errors-increase flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-suite-transport-errors-increase")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-suite-transport-errors-increase value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_suite_transport_errors_increase = Some(val);
            Ok(true)
        }
        "--fail-on-removed-suite" => {
            if common.gates.fail_on_removed_suite.is_some() {
                return Err(CliError(
                    "duplicate --fail-on-removed-suite flag".to_string(),
                ));
            }
            common.gates.fail_on_removed_suite = Some(true);
            Ok(true)
        }
        "--fail-on-removed-category" => {
            if common.gates.fail_on_removed_category.is_some() {
                return Err(CliError(
                    "duplicate --fail-on-removed-category flag".to_string(),
                ));
            }
            common.gates.fail_on_removed_category = Some(true);
            Ok(true)
        }
        "--fail-on-removed-task" => {
            if common.gates.fail_on_removed_task.is_some() {
                return Err(CliError(
                    "duplicate --fail-on-removed-task flag".to_string(),
                ));
            }
            common.gates.fail_on_removed_task = Some(true);
            Ok(true)
        }
        "--min-latest-pass-at-1" => {
            if common.gates.min_latest_pass_at_1_pct.is_some() {
                return Err(CliError(
                    "duplicate --min-latest-pass-at-1 flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--min-latest-pass-at-1")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --min-latest-pass-at-1 value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(format!(
                    "--min-latest-pass-at-1 must be finite within 0..=100 (got {val})"
                )));
            }
            common.gates.min_latest_pass_at_1_pct = Some(val);
            Ok(true)
        }
        "--min-latest-pass-all" => {
            if common.gates.min_latest_pass_all_pct.is_some() {
                return Err(CliError("duplicate --min-latest-pass-all flag".to_string()));
            }
            let raw = next_flag_value(args, idx, "--min-latest-pass-all")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --min-latest-pass-all value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(format!(
                    "--min-latest-pass-all must be finite within 0..=100 (got {val})"
                )));
            }
            common.gates.min_latest_pass_all_pct = Some(val);
            Ok(true)
        }
        "--max-peak-pass-at-1-drop" => {
            if common.gates.max_peak_pass_at_1_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-peak-pass-at-1-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-peak-pass-at-1-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-peak-pass-at-1-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(format!(
                    "--max-peak-pass-at-1-drop must be finite within 0..=100 (got {val})"
                )));
            }
            common.gates.max_peak_pass_at_1_drop_pp = Some(val);
            Ok(true)
        }
        "--max-peak-pass-all-drop" => {
            if common.gates.max_peak_pass_all_drop_pp.is_some() {
                return Err(CliError(
                    "duplicate --max-peak-pass-all-drop flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-peak-pass-all-drop")?;
            let val: f64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-peak-pass-all-drop value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(CliError(format!(
                    "--max-peak-pass-all-drop must be finite within 0..=100 (got {val})"
                )));
            }
            common.gates.max_peak_pass_all_drop_pp = Some(val);
            Ok(true)
        }
        "--max-latest-transport-errors" => {
            if common.gates.max_latest_transport_errors.is_some() {
                return Err(CliError(
                    "duplicate --max-latest-transport-errors flag".to_string(),
                ));
            }
            let raw = next_flag_value(args, idx, "--max-latest-transport-errors")?;
            let val: u64 = raw.parse().map_err(|_| {
                CliError(format!(
                    "invalid --max-latest-transport-errors value: {}",
                    sanitize_hud_text(raw)
                ))
            })?;
            common.gates.max_latest_transport_errors = Some(val);
            Ok(true)
        }
        "--min-category-latest-pass-at-1" => parse_pct_trend_flag(
            args,
            idx,
            "--min-category-latest-pass-at-1",
            &mut common.gates.min_category_latest_pass_at_1_pct,
        ),
        "--min-category-latest-pass-all" => parse_pct_trend_flag(
            args,
            idx,
            "--min-category-latest-pass-all",
            &mut common.gates.min_category_latest_pass_all_pct,
        ),
        "--max-category-peak-pass-at-1-drop" => parse_pct_trend_flag(
            args,
            idx,
            "--max-category-peak-pass-at-1-drop",
            &mut common.gates.max_category_peak_pass_at_1_drop_pp,
        ),
        "--max-category-peak-pass-all-drop" => parse_pct_trend_flag(
            args,
            idx,
            "--max-category-peak-pass-all-drop",
            &mut common.gates.max_category_peak_pass_all_drop_pp,
        ),
        "--min-suite-latest-pass-at-1" => parse_pct_trend_flag(
            args,
            idx,
            "--min-suite-latest-pass-at-1",
            &mut common.gates.min_suite_latest_pass_at_1_pct,
        ),
        "--min-suite-latest-pass-all" => parse_pct_trend_flag(
            args,
            idx,
            "--min-suite-latest-pass-all",
            &mut common.gates.min_suite_latest_pass_all_pct,
        ),
        "--max-suite-peak-pass-at-1-drop" => parse_pct_trend_flag(
            args,
            idx,
            "--max-suite-peak-pass-at-1-drop",
            &mut common.gates.max_suite_peak_pass_at_1_drop_pp,
        ),
        "--max-suite-peak-pass-all-drop" => parse_pct_trend_flag(
            args,
            idx,
            "--max-suite-peak-pass-all-drop",
            &mut common.gates.max_suite_peak_pass_all_drop_pp,
        ),
        "--max-suite-latest-transport-errors" => parse_u64_trend_flag(
            args,
            idx,
            "--max-suite-latest-transport-errors",
            &mut common.gates.max_suite_latest_transport_errors,
        ),
        "--max-latest-p95-latency-us" => parse_u64_trend_flag(
            args,
            idx,
            "--max-latest-p95-latency-us",
            &mut common.gates.max_latest_p95_latency_us,
        ),
        "--max-latest-vision-tokens" => parse_u64_trend_flag(
            args,
            idx,
            "--max-latest-vision-tokens",
            &mut common.gates.max_latest_vision_tokens,
        ),
        "--max-category-latest-p95-latency-us" => parse_u64_trend_flag(
            args,
            idx,
            "--max-category-latest-p95-latency-us",
            &mut common.gates.max_category_latest_p95_latency_us,
        ),
        "--max-category-latest-vision-tokens" => parse_u64_trend_flag(
            args,
            idx,
            "--max-category-latest-vision-tokens",
            &mut common.gates.max_category_latest_vision_tokens,
        ),
        "--max-suite-latest-p95-latency-us" => parse_u64_trend_flag(
            args,
            idx,
            "--max-suite-latest-p95-latency-us",
            &mut common.gates.max_suite_latest_p95_latency_us,
        ),
        "--max-suite-latest-vision-tokens" => parse_u64_trend_flag(
            args,
            idx,
            "--max-suite-latest-vision-tokens",
            &mut common.gates.max_suite_latest_vision_tokens,
        ),
        "--max-consecutive-pass-at-1-drops" => parse_usize_trend_flag(
            args,
            idx,
            "--max-consecutive-pass-at-1-drops",
            &mut common.gates.max_consecutive_pass_at_1_drops,
        ),
        "--max-consecutive-pass-all-drops" => parse_usize_trend_flag(
            args,
            idx,
            "--max-consecutive-pass-all-drops",
            &mut common.gates.max_consecutive_pass_all_drops,
        ),
        "--max-latest-p50-latency-us" => parse_u64_trend_flag(
            args,
            idx,
            "--max-latest-p50-latency-us",
            &mut common.gates.max_latest_p50_latency_us,
        ),
        "--max-consecutive-p95-latency-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-consecutive-p95-latency-increases",
            &mut common.gates.max_consecutive_p95_latency_increases,
        ),
        "--max-consecutive-vision-tokens-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-consecutive-vision-tokens-increases",
            &mut common.gates.max_consecutive_vision_tokens_increases,
        ),
        "--max-category-consecutive-pass-at-1-drops" => parse_usize_trend_flag(
            args,
            idx,
            "--max-category-consecutive-pass-at-1-drops",
            &mut common.gates.max_category_consecutive_pass_at_1_drops,
        ),
        "--max-category-consecutive-pass-all-drops" => parse_usize_trend_flag(
            args,
            idx,
            "--max-category-consecutive-pass-all-drops",
            &mut common.gates.max_category_consecutive_pass_all_drops,
        ),
        "--max-suite-consecutive-pass-at-1-drops" => parse_usize_trend_flag(
            args,
            idx,
            "--max-suite-consecutive-pass-at-1-drops",
            &mut common.gates.max_suite_consecutive_pass_at_1_drops,
        ),
        "--max-suite-consecutive-pass-all-drops" => parse_usize_trend_flag(
            args,
            idx,
            "--max-suite-consecutive-pass-all-drops",
            &mut common.gates.max_suite_consecutive_pass_all_drops,
        ),
        "--max-consecutive-p50-latency-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-consecutive-p50-latency-increases",
            &mut common.gates.max_consecutive_p50_latency_increases,
        ),
        "--max-consecutive-transport-errors-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-consecutive-transport-errors-increases",
            &mut common.gates.max_consecutive_transport_errors_increases,
        ),
        "--max-category-consecutive-p95-latency-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-category-consecutive-p95-latency-increases",
            &mut common.gates.max_category_consecutive_p95_latency_increases,
        ),
        "--max-category-consecutive-vision-tokens-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-category-consecutive-vision-tokens-increases",
            &mut common
                .gates
                .max_category_consecutive_vision_tokens_increases,
        ),
        "--max-suite-consecutive-p95-latency-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-suite-consecutive-p95-latency-increases",
            &mut common.gates.max_suite_consecutive_p95_latency_increases,
        ),
        "--max-suite-consecutive-vision-tokens-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-suite-consecutive-vision-tokens-increases",
            &mut common.gates.max_suite_consecutive_vision_tokens_increases,
        ),
        "--max-suite-consecutive-transport-errors-increases" => parse_usize_trend_flag(
            args,
            idx,
            "--max-suite-consecutive-transport-errors-increases",
            &mut common
                .gates
                .max_suite_consecutive_transport_errors_increases,
        ),
        _ => Ok(false),
    }
}

fn parse_u64_trend_flag(
    args: &[String],
    idx: &mut usize,
    flag: &str,
    slot: &mut Option<u64>,
) -> Result<bool, CliError> {
    if slot.is_some() {
        return Err(CliError(format!("duplicate {flag} flag")));
    }
    let raw = next_flag_value(args, idx, flag)?;
    let val: u64 = raw
        .parse()
        .map_err(|_| CliError(format!("invalid {flag} value: {}", sanitize_hud_text(raw))))?;
    *slot = Some(val);
    Ok(true)
}

fn parse_usize_trend_flag(
    args: &[String],
    idx: &mut usize,
    flag: &str,
    slot: &mut Option<usize>,
) -> Result<bool, CliError> {
    if slot.is_some() {
        return Err(CliError(format!("duplicate {flag} flag")));
    }
    let raw = next_flag_value(args, idx, flag)?;
    let val: usize = raw
        .parse()
        .map_err(|_| CliError(format!("invalid {flag} value: {}", sanitize_hud_text(raw))))?;
    *slot = Some(val);
    Ok(true)
}

fn parse_pct_trend_flag(
    args: &[String],
    idx: &mut usize,
    flag: &str,
    slot: &mut Option<f64>,
) -> Result<bool, CliError> {
    if slot.is_some() {
        return Err(CliError(format!("duplicate {flag} flag")));
    }
    let raw = next_flag_value(args, idx, flag)?;
    let val: f64 = raw
        .parse()
        .map_err(|_| CliError(format!("invalid {flag} value: {}", sanitize_hud_text(raw))))?;
    if !val.is_finite() || !(0.0..=100.0).contains(&val) {
        return Err(CliError(format!(
            "{flag} must be finite within 0..=100 (got {val})"
        )));
    }
    *slot = Some(val);
    Ok(true)
}

fn parse_bench_trend_flags(args: &[String]) -> Result<BenchTrendCliOptions, CliError> {
    let mut report_paths = Vec::new();
    let mut common = TrendCommonFlags::default();
    let mut idx = 0usize;
    let mut seen_flag = false;

    while idx < args.len() {
        let arg = args[idx].as_str();
        if !arg.starts_with('-') {
            if seen_flag {
                return Err(CliError(format!(
                    "report paths must precede flags in --bench-trend: {}",
                    sanitize_hud_text(arg)
                )));
            }
            if arg.trim().is_empty() {
                return Err(CliError("empty report path in --bench-trend".to_string()));
            }
            report_paths.push(arg.to_string());
            idx = idx.saturating_add(1);
            continue;
        }
        seen_flag = true;
        if !try_parse_trend_common_flag(arg, args, &mut idx, &mut common)? {
            return Err(CliError(format!(
                "unknown --bench-trend flag: {}",
                sanitize_hud_text(arg)
            )));
        }
        idx = idx.saturating_add(1);
    }

    if report_paths.len() < 2 {
        return Err(CliError(
            "--bench-trend requires at least 2 report JSON paths".to_string(),
        ));
    }
    if report_paths.len() > crate::bench_trend::MAX_TREND_REPORTS {
        return Err(CliError(format!(
            "--bench-trend accepts at most {} report paths (got {})",
            crate::bench_trend::MAX_TREND_REPORTS,
            report_paths.len()
        )));
    }
    if common.json_output && common.report_format == Some(BenchReportFormat::Markdown) {
        return Err(CliError(
            "cannot combine --json and --format markdown".to_string(),
        ));
    }
    common
        .gates
        .validate()
        .map_err(|err| CliError(err.to_string()))?;
    if let Some(out_path) = common.out_path.as_deref() {
        let out_p = std::path::Path::new(out_path);
        for (i, rp) in report_paths.iter().enumerate() {
            if out_p == std::path::Path::new(rp) {
                return Err(CliError(format!(
                    "--out cannot use the same path as input report[{i}]"
                )));
            }
        }
        if let Some(tp) = common.trend_policy_path.as_deref()
            && out_p == std::path::Path::new(tp)
        {
            return Err(CliError(
                "--out cannot use the same path as --trend-policy".to_string(),
            ));
        }
    }
    Ok(BenchTrendCliOptions {
        report_paths,
        json_output: common.json_output,
        out_path: common.out_path,
        report_format: common.report_format,
        fail_on_flaky: common.fail_on_flaky,
        trend_policy_path: common.trend_policy_path,
        gates: common.gates,
    })
}

fn parse_bench_trend_dir_flags(args: &[String]) -> Result<BenchTrendDirCliOptions, CliError> {
    let Some(dir_arg) = args.first() else {
        return Err(CliError(
            "--bench-trend-dir requires a directory path".to_string(),
        ));
    };
    if dir_arg.trim().is_empty() || dir_arg.starts_with('-') {
        return Err(CliError(format!(
            "invalid --bench-trend-dir path: {}",
            sanitize_hud_text(dir_arg)
        )));
    }
    let mut last: Option<usize> = None;
    let mut common = TrendCommonFlags::default();
    let mut idx = 1usize;

    while idx < args.len() {
        let arg = args[idx].as_str();
        if !arg.starts_with('-') {
            return Err(CliError(format!(
                "unexpected positional argument in --bench-trend-dir: {}",
                sanitize_hud_text(arg)
            )));
        }
        if arg == "--last" {
            if last.is_some() {
                return Err(CliError("duplicate --last flag".to_string()));
            }
            let raw = next_flag_value(args, &mut idx, "--last")?;
            let val: usize = raw.parse().map_err(|_| {
                CliError(format!("invalid --last value: {}", sanitize_hud_text(raw)))
            })?;
            if !(2..=crate::bench_trend::MAX_TREND_REPORTS).contains(&val) {
                return Err(CliError(format!(
                    "--last must be between 2 and {} (got {val})",
                    crate::bench_trend::MAX_TREND_REPORTS
                )));
            }
            last = Some(val);
        } else if !try_parse_trend_common_flag(arg, args, &mut idx, &mut common)? {
            return Err(CliError(format!(
                "unknown --bench-trend-dir flag: {}",
                sanitize_hud_text(arg)
            )));
        }
        idx = idx.saturating_add(1);
    }

    if common.json_output && common.report_format == Some(BenchReportFormat::Markdown) {
        return Err(CliError(
            "cannot combine --json and --format markdown".to_string(),
        ));
    }
    common
        .gates
        .validate()
        .map_err(|err| CliError(err.to_string()))?;
    if let (Some(out_path), Some(tp)) = (
        common.out_path.as_deref(),
        common.trend_policy_path.as_deref(),
    ) && std::path::Path::new(out_path) == std::path::Path::new(tp)
    {
        return Err(CliError(
            "--out cannot use the same path as --trend-policy".to_string(),
        ));
    }

    Ok(BenchTrendDirCliOptions {
        reports_dir: dir_arg.clone(),
        last,
        json_output: common.json_output,
        out_path: common.out_path,
        report_format: common.report_format,
        fail_on_flaky: common.fail_on_flaky,
        trend_policy_path: common.trend_policy_path,
        gates: common.gates,
    })
}

fn next_flag_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
) -> Result<&'a str, CliError> {
    let next = idx.saturating_add(1);
    let Some(val) = args.get(next) else {
        return Err(CliError(format!("missing value for {flag}")));
    };
    *idx = next;
    Ok(val.as_str())
}

fn parse_daemon_flags(args: &[String]) -> Result<DaemonCliOptions, CliError> {
    let mut opts = DaemonCliOptions::default();
    let mut idx = 0usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        match flag {
            "--max-turns" => {
                let raw = next_flag_value(args, &mut idx, flag)?;
                let n: usize = raw
                    .parse()
                    .map_err(|_| CliError(format!("invalid --max-turns value: {raw}")))?;
                if n == 0 {
                    return Err(CliError("--max-turns must be >= 1".to_string()));
                }
                opts.max_turns = Some(n);
            }
            "--confirmation-ttl-ms" => {
                let raw = next_flag_value(args, &mut idx, flag)?;
                let ttl: u64 = raw
                    .parse()
                    .map_err(|_| CliError(format!("invalid --confirmation-ttl-ms value: {raw}")))?;
                opts.confirmation_ttl_ms = ttl;
            }
            "--max-l2-actions" => {
                let raw = next_flag_value(args, &mut idx, flag)?;
                let cap: usize = raw
                    .parse()
                    .map_err(|_| CliError(format!("invalid --max-l2-actions value: {raw}")))?;
                opts.max_l2_actions_per_turn = cap;
            }
            "--ptt-chord" => {
                let raw = next_flag_value(args, &mut idx, flag)?;
                HotkeyBinding::parse(raw)
                    .map_err(|err| CliError(format!("invalid --ptt-chord '{raw}': {err}")))?;
                opts.ptt_chord = raw.to_string();
            }
            "--no-l2" => opts.no_l2 = true,
            "--no-l3" => opts.no_l3 = true,
            "--json-hud" => opts.json_hud = true,
            "--stdin-voice" => opts.stdin_voice = true,
            "--native-mic" => opts.native_mic = true,
            "--native-hotkey" => opts.native_hotkey = true,
            "--native-hud" => opts.native_hud = true,
            other => return Err(CliError(format!("unknown --daemon flag: {other}"))),
        }
        idx = idx.saturating_add(1);
    }

    if opts.stdin_voice && opts.native_mic {
        return Err(CliError(
            "cannot combine --stdin-voice and --native-mic".to_string(),
        ));
    }

    // Validate daemon bounds up front.
    DaemonConfig::new(opts.confirmation_ttl_ms, opts.max_l2_actions_per_turn).map_err(CliError)?;
    HotkeyBinding::parse(&opts.ptt_chord)
        .map_err(|err| CliError(format!("invalid --ptt-chord '{}': {err}", opts.ptt_chord)))?;
    Ok(opts)
}

/// Validated runtime configuration for [`run_live_daemon_with_reader`].
///
/// Implements a custom [`fmt::Debug`] that NEVER exposes `mcp_auth_token` or
/// `l2_api_key`.
#[derive(Clone)]
pub struct DaemonRuntimeConfig {
    pub endpoint: McpEndpointConfig,
    pub daemon: DaemonConfig,
    pub cli: DaemonCliOptions,
}

impl fmt::Debug for DaemonRuntimeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaemonRuntimeConfig")
            .field("mcp_url", &self.endpoint.mcp_url)
            .field(
                "mcp_auth_token",
                &self.endpoint.mcp_auth_token.as_ref().map(|_| "<redacted>"),
            )
            .field("l2_endpoint", &self.endpoint.l2_endpoint)
            .field(
                "l2_api_key",
                &self.endpoint.l2_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("l2_model", &self.endpoint.l2_model)
            .field("l3_endpoint", &self.endpoint.l3_endpoint)
            .field(
                "l3_api_key",
                &self.endpoint.l3_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("l3_model", &self.endpoint.l3_model)
            .field(
                "custom_mask_patterns",
                &format!(
                    "<redacted: {} pattern(s)>",
                    self.endpoint.custom_mask_patterns.len()
                ),
            )
            .field("daemon", &self.daemon)
            .field("cli", &self.cli)
            .finish()
    }
}

impl DaemonRuntimeConfig {
    /// Construct from environment variables + parsed CLI options.
    #[must_use]
    pub fn from_env_and_cli(cli: DaemonCliOptions) -> Self {
        let endpoint = McpEndpointConfig::from_env();
        let daemon = DaemonConfig {
            confirmation_ttl_ms: cli.confirmation_ttl_ms,
            max_l2_actions_per_turn: cli.max_l2_actions_per_turn,
        };
        Self {
            endpoint,
            daemon,
            cli,
        }
    }

    /// Fail-closed validation of endpoints, daemon limits, and hotkey binding.
    pub fn validate(&self) -> Result<(), String> {
        let mcp_url = self
            .endpoint
            .mcp_url
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "JARVIS_MCP_URL must be set to run --daemon".to_string())?;
        validate_mcp_endpoint_url(mcp_url)
            .map_err(|err| format!("invalid JARVIS_MCP_URL: {err}"))?;

        if !self.cli.no_l2
            && let Some(l2_url) = self
                .endpoint
                .l2_endpoint
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        {
            validate_mcp_endpoint_url(l2_url)
                .map_err(|err| format!("invalid JARVIS_L2_ENDPOINT: {err}"))?;
        }

        if !self.cli.no_l3
            && let Some(l3_url) = self
                .endpoint
                .l3_endpoint
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        {
            validate_mcp_endpoint_url(l3_url)
                .map_err(|err| format!("invalid JARVIS_L3_ENDPOINT: {err}"))?;
        }

        DaemonConfig::new(
            self.daemon.confirmation_ttl_ms,
            self.daemon.max_l2_actions_per_turn,
        )?;
        if self.cli.confirmation_ttl_ms != self.daemon.confirmation_ttl_ms {
            return Err(format!(
                "cli.confirmation_ttl_ms ({}) does not match daemon.confirmation_ttl_ms ({})",
                self.cli.confirmation_ttl_ms, self.daemon.confirmation_ttl_ms
            ));
        }
        if self.cli.max_l2_actions_per_turn != self.daemon.max_l2_actions_per_turn {
            return Err(format!(
                "cli.max_l2_actions_per_turn ({}) does not match daemon.max_l2_actions_per_turn ({})",
                self.cli.max_l2_actions_per_turn, self.daemon.max_l2_actions_per_turn
            ));
        }
        if self.cli.max_turns == Some(0) {
            return Err("max_turns must be >= 1".to_string());
        }
        if self.cli.stdin_voice && self.cli.native_mic {
            return Err("cannot combine --stdin-voice and --native-mic".to_string());
        }
        HotkeyBinding::parse(&self.cli.ptt_chord)
            .map_err(|err| format!("invalid ptt_chord '{}': {err}", self.cli.ptt_chord))?;
        Ok(())
    }
}

/// Sanitized single-line JSONL HUD sink for structured daemon observability.
pub struct JsonlHudSink<W: Write + Send> {
    writer: W,
}

impl<W: Write + Send> JsonlHudSink<W> {
    #[must_use]
    pub const fn new(writer: W) -> Self {
        Self { writer }
    }

    #[must_use]
    pub fn into_inner(self) -> W {
        self.writer
    }
}

fn hud_state_to_json(state: &HudState, telemetry: Option<&LatencyTelemetry>) -> serde_json::Value {
    let mut obj = match state {
        HudState::Idle => json!({ "kind": "idle" }),
        HudState::Listening => json!({ "kind": "listening" }),
        HudState::Routing { transcript } => json!({
            "kind": "routing",
            "transcript": sanitize_hud_text(transcript),
        }),
        HudState::Executing { layer, summary } => json!({
            "kind": "executing",
            "layer": sanitize_hud_text(layer),
            "summary": sanitize_hud_text(summary),
        }),
        HudState::Aborted => json!({ "kind": "aborted" }),
        HudState::Stopped { receipt } => json!({
            "kind": "stopped",
            "reason": sanitize_hud_text(&receipt.reason),
            "done": receipt.done.iter().map(|s| sanitize_hud_text(s)).collect::<Vec<_>>(),
            "queued": receipt.queued.iter().map(|s| sanitize_hud_text(s)).collect::<Vec<_>>(),
            "uncertain": receipt.uncertain.iter().map(|s| sanitize_hud_text(s)).collect::<Vec<_>>(),
        }),
        HudState::CaptchaHandoff { challenge } => json!({
            "kind": "captcha_handoff",
            "challenge": sanitize_hud_text(challenge),
        }),
        HudState::FirstFramePreview {
            target_window,
            masked_regions,
        } => json!({
            "kind": "first_frame_preview",
            "target_window": sanitize_hud_text(target_window),
            "masked_regions": masked_regions,
        }),
        HudState::Dodged { anchor } => json!({
            "kind": "dodged",
            "anchor": format!("{anchor:?}"),
        }),
        HudState::TemporarilyHidden => json!({ "kind": "temporarily_hidden" }),
        HudState::Blocked { reason } => json!({
            "kind": "blocked",
            "reason": sanitize_hud_text(reason),
        }),
    };
    if let (Some(t), Some(map)) = (telemetry, obj.as_object_mut()) {
        map.insert(
            "telemetry".to_string(),
            json!({
                "stt_ms": t.stt_ms,
                "l1_ms": t.l1_ms,
                "l2_ms": t.l2_ms,
                "l3_ms": t.l3_ms,
                "total_ms": t.total_ms,
            }),
        );
    }
    obj
}

impl<W: Write + Send> HudSink for JsonlHudSink<W> {
    fn render(&mut self, state: &HudState, telemetry: Option<&LatencyTelemetry>) {
        let payload = hud_state_to_json(state, telemetry);
        let _ = writeln!(self.writer, "{payload}");
        let _ = self.writer.flush();
    }
}

/// Reason the live daemon loop terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShutdownReason {
    InputEof,
    MaxTurnsReached,
    SignalRequested,
    Aborted,
}

/// Summary returned after [`run_live_daemon_with_reader`] exits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonRunSummary {
    pub turns_executed: usize,
    pub metrics: DaemonMetrics,
    pub shutdown_reason: ShutdownReason,
}

struct SharedRmcpTransport(Arc<RmcpStreamableClient>);

impl McpTransport for SharedRmcpTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        self.0.list_tools()
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        self.0.call_tool_raw(call)
    }
}

enum RuntimeL2Planner {
    Live(LiveL2RilPlanner),
    Noop(NoopL2RilPlanner),
}

impl L2RilPlanner for RuntimeL2Planner {
    fn plan_ril<'a>(
        &'a self,
        utterance: &'a str,
        redacted_snapshot: &'a str,
        abort: &'a AbortSignal,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PlannedL2Step>, String>> + Send + 'a>> {
        match self {
            Self::Live(p) => p.plan_ril(utterance, redacted_snapshot, abort),
            Self::Noop(p) => p.plan_ril(utterance, redacted_snapshot, abort),
        }
    }
}

#[derive(Clone, Default)]
struct QueuedSttBackend {
    queue: Arc<Mutex<VecDeque<String>>>,
}

impl QueuedSttBackend {
    fn push(&self, text: String) {
        self.queue.lock().expect("stt queue").push_back(text);
    }
}

impl SttBackend for QueuedSttBackend {
    fn profile(&self) -> ModelProfile {
        ModelProfile::MoonshineBaseEnInt8
    }

    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String> {
        if pcm_i16.is_empty() {
            return Ok(TranscriptEvent::Cancelled);
        }
        let next = self
            .queue
            .lock()
            .expect("stt queue")
            .pop_front()
            .unwrap_or_default();
        if next.is_empty() {
            Ok(TranscriptEvent::Cancelled)
        } else {
            Ok(TranscriptEvent::Final(next))
        }
    }
}

fn read_bounded_line<R: BufRead>(reader: &mut R) -> Result<Option<String>, String> {
    let mut raw = Vec::new();
    let mut limited = reader
        .by_ref()
        .take((MAX_STDIN_LINE_BYTES as u64).saturating_add(1));
    let n = limited
        .read_until(b'\n', &mut raw)
        .map_err(|err| format!("failed reading voice input: {err}"))?;
    if n == 0 {
        return Ok(None);
    }
    if raw.len() > MAX_STDIN_LINE_BYTES {
        return Err(format!(
            "stdin voice line exceeded {MAX_STDIN_LINE_BYTES} byte limit"
        ));
    }
    let line = String::from_utf8(raw)
        .map_err(|err| format!("stdin voice line is not valid UTF-8: {err}"))?;
    Ok(Some(line))
}

fn current_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

async fn connect_runtime_l3_planner(
    cfg: &DaemonRuntimeConfig,
) -> Result<Arc<dyn L3BatchPlanner>, String> {
    if !cfg.cli.no_l3
        && let Some(l3_url) = cfg
            .endpoint
            .l3_endpoint
            .as_deref()
            .filter(|s| !s.trim().is_empty())
    {
        let mut l3_cfg = L3ClientConfig::new(l3_url, &cfg.endpoint.l3_model)
            .map_err(|err| format!("failed to configure L3 client: {err}"))?;
        if let Some(key) = cfg.endpoint.l3_api_key.as_deref() {
            l3_cfg = l3_cfg
                .with_api_key(key)
                .map_err(|err| format!("invalid JARVIS_L3_API_KEY: {err}"))?;
        }
        let l3_client = L3LiveClient::connect(l3_cfg)
            .await
            .map_err(|err| format!("failed to initialize L3 client: {err}"))?;
        Ok(Arc::new(LiveL3BatchPlanner::with_mask_patterns(
            l3_client,
            cfg.endpoint.custom_mask_patterns.clone(),
        )))
    } else {
        Ok(Arc::new(NoopL3BatchPlanner))
    }
}

/// Connect to the configured MCP server (and optional L2 SSE planner) and run
/// the live [`JarvisDaemon`] loop over a line-delimited voice input stream
/// (`--stdin-voice`).
pub async fn run_live_daemon_with_reader<R, W>(
    cfg: &DaemonRuntimeConfig,
    reader: R,
    hud_writer: W,
    shutdown: Arc<AtomicBool>,
) -> Result<DaemonRunSummary, String>
where
    R: BufRead + Send + 'static,
    W: Write + Send,
{
    let notify = Arc::new(tokio::sync::Notify::new());
    run_live_daemon_with_notify(cfg, reader, hud_writer, shutdown, notify).await
}

/// Connect to the configured MCP server (and optional L2 SSE planner) and run
/// the live [`JarvisDaemon`] loop with non-blocking stdin reading on a dedicated
/// OS thread and instant `tokio::select!` shutdown via `shutdown_notify`.
pub async fn run_live_daemon_with_notify<R, W>(
    cfg: &DaemonRuntimeConfig,
    mut reader: R,
    hud_writer: W,
    shutdown: Arc<AtomicBool>,
    shutdown_notify: Arc<tokio::sync::Notify>,
) -> Result<DaemonRunSummary, String>
where
    R: BufRead + Send + 'static,
    W: Write + Send,
{
    cfg.validate()?;
    if !cfg.cli.stdin_voice {
        return Err(
            "live microphone daemon loop requires --stdin-voice until native OS audio capture backend is enabled"
                .to_string(),
        );
    }

    let mcp_url = cfg
        .endpoint
        .mcp_url
        .as_deref()
        .ok_or_else(|| "JARVIS_MCP_URL is unset".to_string())?;
    let connect_opts = RmcpConnectOptions {
        auth_token: cfg.endpoint.mcp_auth_token.clone(),
        ..RmcpConnectOptions::default()
    };

    let client = Arc::new(
        RmcpStreamableClient::connect_with_options(mcp_url, connect_opts)
            .await
            .map_err(|err| format!("failed to connect MCP server: {err}"))?,
    );

    let planner = if !cfg.cli.no_l2
        && let Some(l2_url) = cfg
            .endpoint
            .l2_endpoint
            .as_deref()
            .filter(|s| !s.trim().is_empty())
    {
        let mut l2_cfg = L2ClientConfig::new(l2_url, &cfg.endpoint.l2_model)
            .map_err(|err| format!("failed to configure L2 client: {err}"))?;
        if let Some(key) = cfg.endpoint.l2_api_key.as_deref() {
            l2_cfg = l2_cfg
                .with_api_key(key)
                .map_err(|err| format!("invalid JARVIS_L2_API_KEY: {err}"))?;
        }
        let l2_client = L2LiveClient::connect(l2_cfg)
            .await
            .map_err(|err| format!("failed to initialize L2 client: {err}"))?;
        RuntimeL2Planner::Live(LiveL2RilPlanner::with_mask_patterns(
            l2_client,
            cfg.endpoint.custom_mask_patterns.clone(),
        ))
    } else {
        RuntimeL2Planner::Noop(NoopL2RilPlanner)
    };

    let binding = HotkeyBinding::parse(&cfg.cli.ptt_chord)
        .map_err(|err| format!("invalid ptt_chord: {err}"))?;
    let latch = SharedAbortLatch::new(Duration::from_millis(400));
    let stt_backend = QueuedSttBackend::default();

    let hud_overlay = ManagedHudOverlay::new(
        HudLayout::new(
            ScreenRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
            320,
            44,
            16,
            HudAnchor::BottomRight,
        ),
        DpiScale::default(),
    );

    let orchestrator = JarvisOrchestrator::with_shared_abort_latch(
        SharedRmcpTransport(Arc::clone(&client)),
        hud_overlay,
        OrchestratorConfig {
            custom_mask_patterns: cfg.endpoint.custom_mask_patterns.clone(),
            ..OrchestratorConfig::default()
        },
        latch.clone(),
    );
    let hotkey_router = GlobalHotkeyRouter::with_shared_latch(binding.clone(), latch);
    let stt_session = StreamingSttSession::new(
        stt_backend.clone(),
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )?;
    let mic = ScriptedMicSource::new("stdin-voice", AudioCaptureConfig::default(), Vec::new());
    let driver = VirtualHotkeyDriver::default();
    let pipeline = LiveVoicePipeline::new(
        driver,
        hotkey_router,
        mic,
        stt_session,
        orchestrator,
        LiveSessionConfig::default(),
    );

    let l3_planner = connect_runtime_l3_planner(cfg).await?;
    let mut daemon = JarvisDaemon::new(pipeline, planner, cfg.daemon).with_l3_planner(l3_planner);
    let mut ctx_provider = McpContextProvider::new(SharedRmcpTransport(Arc::clone(&client)));
    let mut hud_output =
        RuntimeHudOutput::from_cli(cfg.cli.native_hud, cfg.cli.json_hud, hud_writer);

    // Move blocking `BufRead::read_until` off Tokio worker threads onto a
    // dedicated OS reader thread so `Ctrl+C` / `shutdown_notify` wakes
    // immediately via `tokio::select!`.
    let (line_tx, mut line_rx) = tokio::sync::mpsc::channel::<Result<Option<String>, String>>(4);
    let reader_shutdown = Arc::clone(&shutdown);
    std::thread::spawn(move || {
        while !reader_shutdown.load(Ordering::Acquire) {
            let res = read_bounded_line(&mut reader);
            let is_done = matches!(res, Ok(None) | Err(_));
            if line_tx.blocking_send(res).is_err() || is_done {
                break;
            }
        }
    });

    let mut last_hud_total: u64 = 0;
    let mut turns_executed = 0usize;
    let start_instant = Instant::now();

    let shutdown_reason = loop {
        if shutdown.load(Ordering::Acquire) {
            break ShutdownReason::SignalRequested;
        }
        if let Some(limit) = cfg.cli.max_turns
            && turns_executed >= limit
        {
            break ShutdownReason::MaxTurnsReached;
        }

        let line = tokio::select! {
            biased;
            () = shutdown_notify.notified() => {
                break ShutdownReason::SignalRequested;
            }
            maybe_res = line_rx.recv() => {
                match maybe_res {
                    Some(Ok(Some(line))) => line,
                    Some(Ok(None)) | None => break ShutdownReason::InputEof,
                    Some(Err(err)) => return Err(err),
                }
            }
            () = tokio::time::sleep(Duration::from_millis(25)) => {
                if shutdown.load(Ordering::Acquire) {
                    break ShutdownReason::SignalRequested;
                }
                continue;
            }
        };

        let utterance = line.trim();
        if utterance.is_empty() {
            continue;
        }
        if shutdown.load(Ordering::Acquire) {
            break ShutdownReason::SignalRequested;
        }

        // Enqueue a synthetic PTT + speech + silence + release cycle for this line.
        let now_instant = start_instant + Duration::from_millis((turns_executed as u64 + 1) * 500);
        daemon
            .pipeline_mut()
            .hotkey_driver_mut()
            .push_raw(RawKeyEvent {
                key: binding.key,
                modifiers: binding.modifiers.clone(),
                pressed: true,
                is_repeat: false,
                at: now_instant,
            });
        daemon
            .pipeline_mut()
            .hotkey_driver_mut()
            .push_raw(RawKeyEvent {
                key: binding.key,
                modifiers: binding.modifiers.clone(),
                pressed: false,
                is_repeat: false,
                at: now_instant + Duration::from_millis(80),
            });
        daemon
            .pipeline_mut()
            .mic_mut()
            .push_frame(PcmFrame::from_mono_i16(vec![4_000_i16; 320], 16_000));
        daemon
            .pipeline_mut()
            .mic_mut()
            .push_frame(PcmFrame::from_mono_i16(vec![0_i16; 320], 16_000));
        stt_backend.push(utterance.to_string());

        let now_ms = current_epoch_ms();
        let outcome = daemon.step_tick_live(&mut ctx_provider, now_ms).await?;
        turns_executed = turns_executed.saturating_add(1);

        let hud = daemon.pipeline().hud();
        for frame in hud.frames_since(last_hud_total) {
            hud_output.render(&frame.state, frame.telemetry.as_ref());
        }
        last_hud_total = hud.total_recorded();

        if matches!(outcome, DaemonTurnOutcome::Aborted { .. }) {
            break ShutdownReason::Aborted;
        }
    };

    Ok(DaemonRunSummary {
        turns_executed,
        metrics: daemon.metrics().clone(),
        shutdown_reason,
    })
}

enum RuntimeHudOutput<W: Write + Send> {
    None,
    Jsonl(JsonlHudSink<W>),
    Native(Box<NativeHudDriver<W>>),
}

impl<W: Write + Send> RuntimeHudOutput<W> {
    fn from_cli(native_hud: bool, json_hud: bool, writer: W) -> Self {
        if native_hud {
            let layout = default_daemon_hud_layout();
            let mode = if json_hud {
                HudOutputMode::JsonlIpc
            } else {
                HudOutputMode::TerminalStatusBar
            };
            Self::Native(Box::new(NativeHudDriver::new(
                layout,
                DpiScale::default(),
                writer,
                mode,
            )))
        } else if json_hud {
            Self::Jsonl(JsonlHudSink::new(writer))
        } else {
            Self::None
        }
    }

    fn render(&mut self, state: &HudState, telemetry: Option<&LatencyTelemetry>) {
        match self {
            Self::None => {}
            Self::Jsonl(sink) => sink.render(state, telemetry),
            Self::Native(driver) => driver.render(state, telemetry),
        }
    }
}

fn default_daemon_hud_layout() -> HudLayout {
    HudLayout::new(
        ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        320,
        44,
        16,
        HudAnchor::BottomRight,
    )
}

/// Source of native OS hotkey events fed into [`run_native_daemon_with_drivers`].
pub enum NativeHotkeyEventStream<H> {
    /// Raw 24-byte 64-bit Linux `evdev` `struct input_event` byte stream.
    EvdevBytes(H),
    /// Cross-platform line-delimited key-event protocol (`DOWN Alt+Space`, `UP Escape`).
    LineProtocol(H),
}

/// Bounded channel capacity between the OS hotkey reader thread and the async
/// daemon loop.
const HOTKEY_CHANNEL_CAPACITY: usize = 32;

/// Abort latch window shared between [`SharedAbortLatch`] and native daemon
/// double-Esc batch detection.
const DAEMON_ABORT_LATCH_WINDOW: Duration = Duration::from_millis(400);

/// Abstraction over a native PCM16 audio capture source (`Pcm16StreamCapture`
/// in tests or `NativeMicProcess` in live `--daemon --native-mic` mode).
pub trait NativePcmFrameSource: Send + 'static {
    fn read_frames_until_aborted(
        &mut self,
        target_frames: usize,
        is_aborted: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<PcmFrame>, AudioCaptureError>;
}

impl<R: Read + Send + 'static> NativePcmFrameSource for Pcm16StreamCapture<R> {
    fn read_frames_until_aborted(
        &mut self,
        target_frames: usize,
        is_aborted: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<PcmFrame>, AudioCaptureError> {
        self.read_frames_until(target_frames, is_aborted)
    }
}

impl NativePcmFrameSource for NativeMicProcess {
    fn read_frames_until_aborted(
        &mut self,
        target_frames: usize,
        is_aborted: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<PcmFrame>, AudioCaptureError> {
        self.read_frames_until(target_frames, is_aborted)
    }
}

fn spawn_native_hotkey_reader<H: BufRead + Send + 'static>(
    stream: NativeHotkeyEventStream<H>,
    start_instant: Instant,
    shutdown: Arc<AtomicBool>,
) -> tokio::sync::mpsc::Receiver<Result<RawKeyEvent, String>> {
    let (tx, rx) =
        tokio::sync::mpsc::channel::<Result<RawKeyEvent, String>>(HOTKEY_CHANNEL_CAPACITY);
    std::thread::spawn(move || match stream {
        NativeHotkeyEventStream::EvdevBytes(mut reader) => {
            let mut decoder = LinuxEvdevKeyDecoder::new();
            let mut base_us: Option<i128> = None;
            let mut buf = [0u8; LINUX_INPUT_EVENT_SIZE_64];
            while !shutdown.load(Ordering::Acquire) {
                match reader.read_exact(&mut buf) {
                    Ok(()) => {
                        let ev = decode_linux_input_event_64(&buf);
                        if !(0..1_000_000).contains(&ev.tv_usec) {
                            let _ = tx.blocking_send(Err(format!(
                                "evdev event has out-of-range tv_usec: {}",
                                ev.tv_usec
                            )));
                            break;
                        }
                        let ts_us = i128::from(ev.tv_sec)
                            .saturating_mul(1_000_000)
                            .saturating_add(i128::from(ev.tv_usec));
                        let origin = *base_us.get_or_insert(ts_us);
                        let delta_us = ts_us.saturating_sub(origin).max(0);
                        let Ok(delta_u64) = u64::try_from(delta_us) else {
                            let _ = tx.blocking_send(Err(
                                "evdev event timestamp delta overflowed u64".to_string(),
                            ));
                            break;
                        };
                        let Some(at) = start_instant.checked_add(Duration::from_micros(delta_u64))
                        else {
                            let _ = tx.blocking_send(Err(
                                "evdev event timestamp overflowed Instant".to_string(),
                            ));
                            break;
                        };
                        if let Some(raw) = decoder.decode_raw_event(&ev, at)
                            && tx.blocking_send(Ok(raw)).is_err()
                        {
                            break;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
                    Err(err) => {
                        let _ = tx.blocking_send(Err(format!(
                            "failed reading evdev hotkey stream: {err}"
                        )));
                        break;
                    }
                }
            }
        }
        NativeHotkeyEventStream::LineProtocol(mut reader) => {
            let mut consecutive_blanks: usize = 0;
            while !shutdown.load(Ordering::Acquire) {
                let mut raw = Vec::new();
                let mut limited = reader
                    .by_ref()
                    .take((MAX_KEY_EVENT_LINE_BYTES as u64).saturating_add(1));
                let n = match limited.read_until(b'\n', &mut raw) {
                    Ok(n) => n,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        let _ = tx.blocking_send(Err(format!(
                            "failed reading hotkey line stream: {err}"
                        )));
                        break;
                    }
                };
                if n == 0 {
                    break;
                }
                if raw.len() > MAX_KEY_EVENT_LINE_BYTES {
                    let _ = tx.blocking_send(Err(format!(
                        "hotkey line exceeded {MAX_KEY_EVENT_LINE_BYTES} byte limit"
                    )));
                    break;
                }
                let line = match String::from_utf8(raw) {
                    Ok(s) => s,
                    Err(err) => {
                        let _ =
                            tx.blocking_send(Err(format!("hotkey line is not valid UTF-8: {err}")));
                        break;
                    }
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    consecutive_blanks = consecutive_blanks.saturating_add(1);
                    if consecutive_blanks >= 16 {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    continue;
                }
                consecutive_blanks = 0;
                match parse_key_event_token_line(trimmed) {
                    Ok(Some(mut parsed)) => {
                        parsed.at = Instant::now();
                        if tx.blocking_send(Ok(parsed)).is_err() {
                            break;
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let _ = tx.blocking_send(Err(format!(
                            "invalid hotkey event line '{}': {err}",
                            sanitize_hud_text(trimmed)
                        )));
                        break;
                    }
                }
            }
        }
    });
    rx
}

/// Connect to the configured MCP server (and optional L2 SSE planner) and run
/// [`JarvisDaemon`] directly wired to native PCM16 audio capture
/// ([`NativePcmFrameSource`]), streaming native OS hotkey decoding
/// ([`NativeHotkeyEventStream`]), a real [`SttBackend`], and [`NativeHudDriver`].
pub async fn run_native_daemon_with_drivers<C, H, S, W>(
    cfg: &DaemonRuntimeConfig,
    pcm_capture: C,
    hotkey_stream: NativeHotkeyEventStream<H>,
    stt_backend: S,
    hud_writer: W,
    shutdown: Arc<AtomicBool>,
    shutdown_notify: Arc<tokio::sync::Notify>,
) -> Result<DaemonRunSummary, String>
where
    C: NativePcmFrameSource,
    H: BufRead + Send + 'static,
    S: SttBackend + Send,
    W: Write + Send,
{
    cfg.validate()?;
    if !cfg.cli.native_mic {
        return Err("run_native_daemon_with_drivers requires --native-mic".to_string());
    }

    let mcp_url = cfg
        .endpoint
        .mcp_url
        .as_deref()
        .ok_or_else(|| "JARVIS_MCP_URL is unset".to_string())?;
    let connect_opts = RmcpConnectOptions {
        auth_token: cfg.endpoint.mcp_auth_token.clone(),
        ..RmcpConnectOptions::default()
    };

    let client = Arc::new(
        RmcpStreamableClient::connect_with_options(mcp_url, connect_opts)
            .await
            .map_err(|err| format!("failed to connect MCP server: {err}"))?,
    );

    let planner = if !cfg.cli.no_l2
        && let Some(l2_url) = cfg
            .endpoint
            .l2_endpoint
            .as_deref()
            .filter(|s| !s.trim().is_empty())
    {
        let mut l2_cfg = L2ClientConfig::new(l2_url, &cfg.endpoint.l2_model)
            .map_err(|err| format!("failed to configure L2 client: {err}"))?;
        if let Some(key) = cfg.endpoint.l2_api_key.as_deref() {
            l2_cfg = l2_cfg
                .with_api_key(key)
                .map_err(|err| format!("invalid JARVIS_L2_API_KEY: {err}"))?;
        }
        let l2_client = L2LiveClient::connect(l2_cfg)
            .await
            .map_err(|err| format!("failed to initialize L2 client: {err}"))?;
        RuntimeL2Planner::Live(LiveL2RilPlanner::with_mask_patterns(
            l2_client,
            cfg.endpoint.custom_mask_patterns.clone(),
        ))
    } else {
        RuntimeL2Planner::Noop(NoopL2RilPlanner)
    };

    let binding = HotkeyBinding::parse(&cfg.cli.ptt_chord)
        .map_err(|err| format!("invalid ptt_chord: {err}"))?;
    let latch = SharedAbortLatch::new(DAEMON_ABORT_LATCH_WINDOW);

    let hud_overlay = ManagedHudOverlay::new(default_daemon_hud_layout(), DpiScale::default());
    let orchestrator = JarvisOrchestrator::with_shared_abort_latch(
        SharedRmcpTransport(Arc::clone(&client)),
        hud_overlay,
        OrchestratorConfig {
            custom_mask_patterns: cfg.endpoint.custom_mask_patterns.clone(),
            ..OrchestratorConfig::default()
        },
        latch.clone(),
    );
    let hotkey_router = GlobalHotkeyRouter::with_shared_latch(binding.clone(), latch);
    let stt_session = StreamingSttSession::new(
        stt_backend,
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )?;
    let mic = ScriptedMicSource::new("native-mic", AudioCaptureConfig::default(), Vec::new());
    let driver = VirtualHotkeyDriver::default();
    let pipeline = LiveVoicePipeline::new(
        driver,
        hotkey_router,
        mic,
        stt_session,
        orchestrator,
        LiveSessionConfig::default(),
    );

    let l3_planner = connect_runtime_l3_planner(cfg).await?;
    let mut daemon = JarvisDaemon::new(pipeline, planner, cfg.daemon).with_l3_planner(l3_planner);
    let mut ctx_provider = McpContextProvider::new(SharedRmcpTransport(Arc::clone(&client)));
    let mut hud_output =
        RuntimeHudOutput::from_cli(cfg.cli.native_hud, cfg.cli.json_hud, hud_writer);

    let start_instant = Instant::now();
    let mut hotkey_rx =
        spawn_native_hotkey_reader(hotkey_stream, start_instant, Arc::clone(&shutdown));

    let mut pcm_slot: Option<C> = Some(pcm_capture);
    let mut last_hud_total: u64 = 0;
    let mut turns_executed = 0usize;
    let mut pending_events = 0usize;
    let mut ptt_active = false;
    let mut escape_presses_in_batch = 0usize;
    let mut last_esc_press_at: Option<Instant> = None;

    let mut shutdown_reason = loop {
        if shutdown.load(Ordering::Acquire) {
            break ShutdownReason::SignalRequested;
        }
        if let Some(limit) = cfg.cli.max_turns
            && turns_executed >= limit
        {
            break ShutdownReason::MaxTurnsReached;
        }

        let raw = tokio::select! {
            biased;
            () = shutdown_notify.notified() => {
                break ShutdownReason::SignalRequested;
            }
            maybe_ev = hotkey_rx.recv() => {
                match maybe_ev {
                    Some(Ok(ev)) => ev,
                    Some(Err(err)) => return Err(err),
                    None => break ShutdownReason::InputEof,
                }
            }
            () = tokio::time::sleep(Duration::from_millis(25)) => {
                if shutdown.load(Ordering::Acquire) {
                    break ShutdownReason::SignalRequested;
                }
                continue;
            }
        };

        let binding_modifiers_held = binding.modifiers.iter().all(|m| raw.modifiers.contains(m));
        if raw.pressed && raw.key == binding.key && binding_modifiers_held && !raw.is_repeat {
            ptt_active = true;
        }
        let is_ptt_release = ptt_active && !raw.pressed && raw.key == binding.key;
        if is_ptt_release {
            ptt_active = false;
        }

        if raw.pressed && raw.key == KeyCode::Escape && !raw.is_repeat {
            if last_esc_press_at.is_some_and(|prev| {
                raw.at.saturating_duration_since(prev) <= DAEMON_ABORT_LATCH_WINDOW
            }) {
                escape_presses_in_batch = escape_presses_in_batch.saturating_add(1);
            } else {
                escape_presses_in_batch = 1;
            }
            last_esc_press_at = Some(raw.at);
        }

        daemon.pipeline_mut().hotkey_driver_mut().push_raw(raw);
        pending_events = pending_events.saturating_add(1);

        let should_flush_turn = is_ptt_release || escape_presses_in_batch >= 2;
        if !should_flush_turn {
            continue;
        }

        if is_ptt_release {
            let Some(mut cap) = pcm_slot.take() else {
                break ShutdownReason::SignalRequested;
            };
            let cap_shutdown = Arc::clone(&shutdown);
            let mut read_handle = tokio::task::spawn_blocking(move || {
                let mut is_aborted = || cap_shutdown.load(Ordering::Acquire);
                let res = cap.read_frames_until_aborted(2, &mut is_aborted);
                (cap, res)
            });
            let frames = tokio::select! {
                biased;
                () = shutdown_notify.notified() => {
                    shutdown.store(true, Ordering::Release);
                    break ShutdownReason::SignalRequested;
                }
                joined = &mut read_handle => {
                    let (cap, res) = joined
                        .map_err(|err| format!("native mic capture task failed: {err}"))?;
                    pcm_slot = Some(cap);
                    match res {
                        Ok(frames) => frames,
                        Err(AudioCaptureError::Aborted) => {
                            break ShutdownReason::SignalRequested;
                        }
                        Err(err) => return Err(format!("native mic capture failed: {err}")),
                    }
                }
            };
            for frame in frames {
                daemon.pipeline_mut().mic_mut().push_frame(frame);
            }
        }

        let outcome = tokio::select! {
            biased;
            () = shutdown_notify.notified() => {
                break ShutdownReason::SignalRequested;
            }
            res = daemon.step_tick_live(&mut ctx_provider, current_epoch_ms()) => res?,
        };
        pending_events = 0;
        escape_presses_in_batch = 0;
        last_esc_press_at = None;
        turns_executed = turns_executed.saturating_add(1);

        let hud = daemon.pipeline().hud();
        for frame in hud.frames_since(last_hud_total) {
            hud_output.render(&frame.state, frame.telemetry.as_ref());
        }
        last_hud_total = hud.total_recorded();

        if matches!(outcome, DaemonTurnOutcome::Aborted { .. }) {
            break ShutdownReason::Aborted;
        }
    };

    // Flush any trailing unsubmitted hotkey batch before exiting cleanly,
    // raced against `shutdown_notify`.
    if pending_events > 0
        && shutdown_reason == ShutdownReason::InputEof
        && !shutdown.load(Ordering::Acquire)
        && cfg.cli.max_turns.is_none_or(|limit| turns_executed < limit)
    {
        let maybe_outcome = tokio::select! {
            biased;
            () = shutdown_notify.notified() => {
                shutdown_reason = ShutdownReason::SignalRequested;
                None
            }
            res = daemon.step_tick_live(&mut ctx_provider, current_epoch_ms()) => Some(res?),
        };
        if let Some(outcome) = maybe_outcome {
            turns_executed = turns_executed.saturating_add(1);
            let hud = daemon.pipeline().hud();
            for frame in hud.frames_since(last_hud_total) {
                hud_output.render(&frame.state, frame.telemetry.as_ref());
            }
            if matches!(outcome, DaemonTurnOutcome::Aborted { .. }) {
                shutdown_reason = ShutdownReason::Aborted;
            }
        }
    }

    Ok(DaemonRunSummary {
        turns_executed,
        metrics: daemon.metrics().clone(),
        shutdown_reason,
    })
}
