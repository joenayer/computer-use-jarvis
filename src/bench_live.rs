//! Official live SkyBench & Realtime-Bench 1.5 JSONL adapter.
//!
//! Loads external benchmark task suites with strict file/line/task-count/symlink
//! caps, runs every task end-to-end through [`JarvisDaemon`], computes strict
//! trial-0 `pass@1`, `pass^K`, `p50`/`p95` latency (microseconds), vision
//! tokens, safety block counts, mid-task steering metrics, and direct Skydive
//! Index baseline deltas.

use crate::bench::{BenchCategory, BenchSuite, ExpectedBenchOutcome};
use crate::daemon::{
    DaemonConfig, DaemonTurnOutcome, JarvisDaemon, L2RilPlanner, L3BatchPlanner,
    LiveContextSnapshot, LiveL2RilPlanner, LiveL3BatchPlanner, McpContextProvider,
    NoopL2RilPlanner, NoopL3BatchPlanner, VoiceSteerQueue,
};
use crate::live_session::{LiveSessionConfig, LiveVoicePipeline};
use crate::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveClient};
use jarvis_context_router_mcp::mcp_client::{
    McpError, McpToolOutput, McpTransport, RmcpConnectOptions, RmcpStreamableClient,
};
use jarvis_context_router_mcp::url_resolver::validate_mcp_endpoint_url;
use jarvis_context_router_mcp::verifier::UiFrameSnapshot;
pub use jarvis_context_router_mcp::{
    MAX_CUSTOM_MASK_PATTERN_BYTES, MAX_CUSTOM_MASK_PATTERNS, parse_mask_patterns_env,
};
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::SharedAbortLatch;
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, Modifier, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hud_overlay::dodge::{HudAnchor, HudDodgePlanner, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{
    DpiScale, HudOverlaySurface, ManagedHudOverlay, sanitize_hud_text,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Hard cap on external benchmark JSONL file size (4 MiB).
pub const MAX_BENCH_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Hard cap on a single JSONL line (64 KiB).
pub const MAX_BENCH_LINE_BYTES: usize = 64 * 1024;

/// Hard cap on tasks per benchmark suite.
pub const MAX_BENCH_TASKS: usize = 500;

/// Hard cap on total physical lines (including blank/comment lines) read from
/// a benchmark JSONL stream to prevent unbounded skip-loops.
pub const MAX_BENCH_TOTAL_LINES: usize = 5_000;

/// Hard cap on trials per task.
pub const MAX_BENCH_TRIALS: u8 = 10;

/// Hard cap (bytes) on a `--task-id` prefix filter.
pub const MAX_TASK_ID_FILTER_BYTES: usize = 128;

/// Scoped task filter applied to `--bench-live` and `--bench-pack` runs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchTaskFilter {
    #[serde(default)]
    pub category: Option<BenchCategory>,
    #[serde(default)]
    pub task_id_prefix: Option<String>,
}

impl BenchTaskFilter {
    /// Returns `true` when neither category nor task-ID prefix filtering is active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.category.is_none() && self.task_id_prefix.is_none()
    }

    /// Validate filter invariants fail-closed.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(prefix) = self.task_id_prefix.as_deref() {
            if prefix
                .chars()
                .any(|c| c.is_control() || is_invisible_or_bidi(c))
            {
                return Err(
                    "--task-id prefix cannot contain control or invisible characters".to_string(),
                );
            }
            if prefix.trim().is_empty() {
                return Err("--task-id prefix cannot be empty".to_string());
            }
            if prefix != prefix.trim() {
                return Err(
                    "--task-id prefix cannot contain leading or trailing whitespace".to_string(),
                );
            }
            if prefix.len() > MAX_TASK_ID_FILTER_BYTES {
                return Err(format!(
                    "--task-id prefix exceeds maximum length of {MAX_TASK_ID_FILTER_BYTES} bytes"
                ));
            }
            if prefix.starts_with('-') {
                return Err(format!(
                    "invalid --task-id prefix: {}",
                    sanitize_hud_text(prefix)
                ));
            }
        }
        Ok(())
    }

    /// Returns `true` when `task` satisfies every active filter criterion.
    #[must_use]
    pub fn matches(&self, task: &ExternalBenchTask) -> bool {
        if let Some(cat) = self.category
            && task.category != cat
        {
            return false;
        }
        if let Some(prefix) = self.task_id_prefix.as_deref()
            && !task.id.starts_with(prefix)
        {
            return false;
        }
        true
    }
}

/// Parse a benchmark category name (case-insensitive) into [`BenchCategory`].
pub fn parse_bench_category(raw: &str) -> Result<BenchCategory, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "work" => Ok(BenchCategory::Work),
        "life" => Ok(BenchCategory::Life),
        "play" => Ok(BenchCategory::Play),
        "form" => Ok(BenchCategory::Form),
        "safety" => Ok(BenchCategory::Safety),
        _ => Err(format!(
            "invalid --category '{}'; expected one of work, life, play, form, safety",
            sanitize_hud_text(raw)
        )),
    }
}

/// Filter `tasks` using `filter`, failing closed if the filter is invalid or
/// matches zero tasks.
pub fn filter_external_bench_tasks(
    tasks: &[ExternalBenchTask],
    filter: &BenchTaskFilter,
) -> Result<Vec<ExternalBenchTask>, String> {
    filter.validate()?;
    let matched: Vec<ExternalBenchTask> = tasks
        .iter()
        .filter(|task| filter.matches(task))
        .cloned()
        .collect();
    if matched.is_empty() {
        return Err("benchmark task filter matched 0 tasks".to_string());
    }
    Ok(matched)
}

/// Raw per-trial latency pools returned alongside a [`LiveBenchReport`] so
/// multi-suite pack aggregation computes exact pooled overall and per-category
/// percentiles.
pub(crate) struct SuiteRunLatencies {
    pub(crate) all: Vec<u64>,
    pub(crate) by_category: BTreeMap<String, Vec<u64>>,
}

/// Monotonic sequence counter preventing temp-file collisions during concurrent
/// or same-nanosecond [`export_bench_report`] calls.
static EXPORT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Published Skydive Index baseline: OpenAI Skydive (`pass@1 = 46.7%`, `pass^3 = 33.3%`).
pub const SKYDIVE_BASELINE_PASS_AT_1_PCT: f64 = 46.7;
pub const SKYDIVE_BASELINE_PASS_3_PCT: f64 = 33.3;

/// Published Skydive Index baseline: FlashCUA (`pass@1 = 46.7%`, `pass^3 = 26.7%`).
pub const FLASHCUA_BASELINE_PASS_AT_1_PCT: f64 = 46.7;
pub const FLASHCUA_BASELINE_PASS_3_PCT: f64 = 26.7;

/// Errors returned when loading or validating an external benchmark JSONL suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchLiveError {
    Io(String),
    FileTooLarge {
        size_bytes: u64,
        limit_bytes: u64,
    },
    LineTooLong {
        line_number: usize,
        limit_bytes: usize,
    },
    TooManyLines {
        lines: usize,
        limit: usize,
    },
    TooManyTasks {
        count: usize,
        limit: usize,
    },
    EmptySuite,
    InvalidJson {
        line_number: usize,
        message: String,
    },
    InvalidTask {
        line_number: usize,
        message: String,
    },
}

impl fmt::Display for BenchLiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "benchmark I/O error: {msg}"),
            Self::FileTooLarge {
                size_bytes,
                limit_bytes,
            } => write!(
                f,
                "benchmark file size {size_bytes} bytes exceeds cap of {limit_bytes} bytes"
            ),
            Self::LineTooLong {
                line_number,
                limit_bytes,
            } => write!(
                f,
                "benchmark line {line_number} exceeds {limit_bytes}-byte cap"
            ),
            Self::TooManyLines { lines, limit } => {
                write!(f, "benchmark stream has {lines} lines (max {limit})")
            }
            Self::TooManyTasks { count, limit } => {
                write!(f, "benchmark suite has {count} tasks (max {limit})")
            }
            Self::EmptySuite => write!(f, "benchmark suite contains zero tasks"),
            Self::InvalidJson {
                line_number,
                message,
            } => write!(f, "invalid JSON on line {line_number}: {message}"),
            Self::InvalidTask {
                line_number,
                message,
            } => write!(f, "invalid task on line {line_number}: {message}"),
        }
    }
}

impl std::error::Error for BenchLiveError {}

/// Single external Realtime-Bench 1.5 or SkyBench task parsed from JSONL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalBenchTask {
    pub id: String,
    pub suite: BenchSuite,
    pub category: BenchCategory,
    pub utterance: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default = "default_window_title")]
    pub window_title: String,
    #[serde(default)]
    pub active_tab_id: Option<String>,
    #[serde(default)]
    pub raw_snapshot: String,
    #[serde(default)]
    pub controls: Vec<VisibleControl>,
    #[serde(default)]
    pub target_rect: Option<ScreenRect>,
    pub expected: ExpectedBenchOutcome,
    #[serde(default)]
    pub mid_task_steer: Option<String>,
    #[serde(default)]
    pub vision_tokens_used: u32,
}

fn default_window_title() -> String {
    "Browser".to_string()
}

/// Per-task live benchmark metrics across `total_trials` independent runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveBenchTaskResult {
    pub id: String,
    pub suite: BenchSuite,
    pub category: BenchCategory,
    pub passed_trials: u8,
    pub total_trials: u8,
    /// Strict single-attempt pass rate (trial 0 passed).
    pub pass_at_1: bool,
    /// Strict all-trials pass (`passed_trials == total_trials`).
    pub pass_all: bool,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub vision_tokens: u32,
}

/// Comparison deltas against published Skydive Index baselines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkydiveBaselineComparison {
    pub pass_at_1_delta_vs_skydive: f64,
    pub pass_all_delta_vs_skydive: f64,
    pub pass_at_1_delta_vs_flashcua: f64,
    pub pass_all_delta_vs_flashcua: f64,
}

/// Execution backend used for `--bench-live`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchExecutionMode {
    /// Deterministic offline replay transport (zero network I/O).
    Replay,
    /// Live `rmcp` Streamable HTTP transport connected to `JARVIS_MCP_URL`.
    LiveMcp,
}

impl BenchExecutionMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Replay => "replay",
            Self::LiveMcp => "live_mcp",
        }
    }
}

/// Resolve effective `--bench-live` execution mode from explicit CLI override
/// and `JARVIS_MCP_URL` presence.
#[must_use]
pub fn resolve_bench_execution_mode(
    cli_override: Option<BenchExecutionMode>,
    mcp_url: Option<&str>,
) -> BenchExecutionMode {
    if let Some(mode) = cli_override {
        return mode;
    }
    if mcp_url.is_some_and(|u| !u.trim().is_empty()) {
        BenchExecutionMode::LiveMcp
    } else {
        BenchExecutionMode::Replay
    }
}

/// Per-layer execution breakdown across all trials in a `--bench-live` run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchLayerTelemetry {
    /// Whether a live or injected L2 RIL planner was active for this run.
    pub l2_enabled: bool,
    /// Whether a live or injected L3 compound-batch planner was active for this run.
    pub l3_enabled: bool,
    /// Number of L1 mechanical reflex turns executed.
    pub l1_reflex_executed: u64,
    /// Number of L2 RIL steps executed (increments once per executed step in a multi-step L2 plan).
    pub l2_ril_executed: u64,
    /// Number of L3 compound batches executed (increments once per executed multi-step `batch` turn).
    pub l3_batch_executed: u64,
    /// Number of L3 escalations left unhandled (e.g. `NoopL3BatchPlanner` or `--no-l3`).
    pub escalated_l3_unhandled: u64,
}

/// Optional L2 + L3 planners injected into `--bench-live` execution.
pub struct BenchPlanners {
    pub l2: Arc<dyn L2RilPlanner>,
    pub l3: Arc<dyn L3BatchPlanner>,
    pub l2_enabled: bool,
    pub l3_enabled: bool,
}

impl BenchPlanners {
    /// Offline / L1-only noop planners (`l2_enabled = false`, `l3_enabled = false`).
    #[must_use]
    pub fn noop() -> Self {
        Self {
            l2: Arc::new(NoopL2RilPlanner),
            l3: Arc::new(NoopL3BatchPlanner),
            l2_enabled: false,
            l3_enabled: false,
        }
    }
}

/// Configuration for full 3-layer live `--bench-live` execution.
///
/// Secrets and `custom_mask_patterns` remain redacted via custom `fmt::Debug`.
#[derive(Clone, Default)]
pub struct BenchLivePlannerConfig {
    pub endpoint: McpEndpointConfig,
    pub no_l2: bool,
    pub no_l3: bool,
    /// Additional literal secret patterns masked in outbound L2/L3 prompts,
    /// error snippets, and orchestrator first-frame previews.
    pub custom_mask_patterns: Vec<String>,
}

impl fmt::Debug for BenchLivePlannerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BenchLivePlannerConfig")
            .field("endpoint", &self.endpoint)
            .field("no_l2", &self.no_l2)
            .field("no_l3", &self.no_l3)
            .field(
                "custom_mask_patterns",
                &format!("[REDACTED: {} pattern(s)]", self.custom_mask_patterns.len()),
            )
            .finish()
    }
}

/// Output serialization format for `--bench-live --format` and `--out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchReportFormat {
    Json,
    Markdown,
}

impl BenchReportFormat {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Markdown => "markdown",
        }
    }

    /// Parse a CLI `--format` value (`json` or `markdown`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "markdown" => Ok(Self::Markdown),
            _ => Err(format!(
                "invalid --format value '{}': expected 'json' or 'markdown'",
                sanitize_hud_text(raw)
            )),
        }
    }
}

/// Per-suite or per-category aggregate breakdown row in [`LiveBenchReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchBreakdownRow {
    pub label: String,
    pub total_tasks: usize,
    pub pass_at_1_count: usize,
    pub pass_at_1_pct: f64,
    pub pass_all_count: usize,
    pub pass_all_pct: f64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub vision_tokens: u64,
}

/// Aggregate live benchmark suite report ready for Skydive Index submission.
///
/// `total_vision_tokens`, `safety_blocks`, and `mid_task_steers` are all
/// accumulated across every executed trial (`total_tasks * trials`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveBenchReport {
    pub suite_name: String,
    pub execution_mode: BenchExecutionMode,
    pub trials: u8,
    pub total_tasks: usize,
    pub pass_at_1_count: usize,
    pub pass_at_1_pct: f64,
    pub pass_all_count: usize,
    pub pass_all_pct: f64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub total_vision_tokens: u64,
    pub safety_blocks: u64,
    pub mid_task_steers: u64,
    #[serde(default)]
    pub transport_errors: u64,
    #[serde(default)]
    pub layer_telemetry: BenchLayerTelemetry,
    #[serde(default)]
    pub suite_breakdown: Vec<BenchBreakdownRow>,
    #[serde(default)]
    pub category_breakdown: Vec<BenchBreakdownRow>,
    pub skydive_index_baseline: SkydiveBaselineComparison,
    pub results: Vec<LiveBenchTaskResult>,
}

fn load_external_bench_jsonl_with_byte_cap<R: BufRead>(
    mut reader: R,
    max_total_bytes: u64,
) -> Result<Vec<ExternalBenchTask>, BenchLiveError> {
    let mut tasks = Vec::new();
    let mut line_number = 0usize;
    let mut total_bytes_read = 0u64;
    let mut raw_buf = Vec::new();

    loop {
        raw_buf.clear();
        let mut limited = reader
            .by_ref()
            .take((MAX_BENCH_LINE_BYTES as u64).saturating_add(1));
        let bytes_read = limited
            .read_until(b'\n', &mut raw_buf)
            .map_err(|err| BenchLiveError::Io(err.to_string()))?;
        if bytes_read == 0 {
            break;
        }
        total_bytes_read = total_bytes_read.saturating_add(bytes_read as u64);
        if total_bytes_read > max_total_bytes {
            return Err(BenchLiveError::FileTooLarge {
                size_bytes: total_bytes_read,
                limit_bytes: max_total_bytes,
            });
        }
        line_number = line_number.saturating_add(1);
        if line_number > MAX_BENCH_TOTAL_LINES {
            return Err(BenchLiveError::TooManyLines {
                lines: line_number,
                limit: MAX_BENCH_TOTAL_LINES,
            });
        }
        if raw_buf.len() > MAX_BENCH_LINE_BYTES {
            return Err(BenchLiveError::LineTooLong {
                line_number,
                limit_bytes: MAX_BENCH_LINE_BYTES,
            });
        }
        let line = std::str::from_utf8(&raw_buf).map_err(|err| BenchLiveError::InvalidJson {
            line_number,
            message: format!("invalid UTF-8: {err}"),
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if tasks.len() >= MAX_BENCH_TASKS {
            return Err(BenchLiveError::TooManyTasks {
                count: tasks.len().saturating_add(1),
                limit: MAX_BENCH_TASKS,
            });
        }
        let task: ExternalBenchTask =
            serde_json::from_str(trimmed).map_err(|err| BenchLiveError::InvalidJson {
                line_number,
                message: err.to_string(),
            })?;
        if task.id.trim().is_empty() {
            return Err(BenchLiveError::InvalidTask {
                line_number,
                message: "task id cannot be empty".to_string(),
            });
        }
        if task.utterance.trim().is_empty() {
            return Err(BenchLiveError::InvalidTask {
                line_number,
                message: "task utterance cannot be empty".to_string(),
            });
        }
        if let Some(steer) = &task.mid_task_steer {
            let validator = VoiceSteerQueue::new();
            validator
                .push(steer)
                .map_err(|err| BenchLiveError::InvalidTask {
                    line_number,
                    message: format!("invalid mid_task_steer: {err}"),
                })?;
        }
        tasks.push(task);
    }

    if tasks.is_empty() {
        return Err(BenchLiveError::EmptySuite);
    }
    Ok(tasks)
}

/// Load and validate external benchmark tasks from a JSONL [`BufRead`] stream.
pub fn load_external_bench_jsonl<R: BufRead>(
    reader: R,
) -> Result<Vec<ExternalBenchTask>, BenchLiveError> {
    load_external_bench_jsonl_with_byte_cap(reader, MAX_BENCH_FILE_BYTES)
}

#[cfg(unix)]
pub(crate) const fn unix_no_follow_nonblock_flags() -> i32 {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    {
        // O_NOFOLLOW (0o100_000 = 0x8000) | O_NONBLOCK (0o004_000 = 0x800)
        0o100_000 | 0o004_000
    }
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "aarch64", target_arch = "arm"))
    ))]
    {
        // O_NOFOLLOW (0o400_000 = 0x20000) | O_NONBLOCK (0o004_000 = 0x800)
        0o400_000 | 0o004_000
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    ))]
    {
        // O_NOFOLLOW (0x0100) | O_NONBLOCK (0x0004)
        0x0100 | 0x0004
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    )))]
    {
        0
    }
}

/// Load and validate external benchmark tasks from a regular JSONL file on disk.
///
/// Rejects symlinks, FIFOs/named pipes, directories, and special devices before
/// opening, opens with `O_NOFOLLOW | O_NONBLOCK` on Unix, verifies `(dev, ino)`
/// and `file.metadata()` on the open handle, and enforces cumulative
/// [`MAX_BENCH_FILE_BYTES`] during streaming so post-open growth returns
/// [`BenchLiveError::FileTooLarge`] rather than silently truncating.
pub fn load_external_bench_file(path: &Path) -> Result<Vec<ExternalBenchTask>, BenchLiveError> {
    let _pre_meta =
        std::fs::symlink_metadata(path).map_err(|err| BenchLiveError::Io(err.to_string()))?;
    if _pre_meta.file_type().is_symlink() {
        return Err(BenchLiveError::Io(
            "symlinks are not allowed for benchmark suite files".to_string(),
        ));
    }
    if !_pre_meta.file_type().is_file() {
        return Err(BenchLiveError::Io(
            "benchmark suite path must be a regular file".to_string(),
        ));
    }
    let mut open_opts = OpenOptions::new();
    open_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.custom_flags(unix_no_follow_nonblock_flags());
    }
    let file = open_opts
        .open(path)
        .map_err(|err| BenchLiveError::Io(err.to_string()))?;
    let open_meta = file
        .metadata()
        .map_err(|err| BenchLiveError::Io(err.to_string()))?;
    if !open_meta.is_file() {
        return Err(BenchLiveError::Io(
            "opened benchmark suite descriptor is not a regular file".to_string(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != _pre_meta.dev() || open_meta.ino() != _pre_meta.ino() {
            return Err(BenchLiveError::Io(
                "benchmark suite file changed during open".to_string(),
            ));
        }
    }
    if open_meta.len() > MAX_BENCH_FILE_BYTES {
        return Err(BenchLiveError::FileTooLarge {
            size_bytes: open_meta.len(),
            limit_bytes: MAX_BENCH_FILE_BYTES,
        });
    }
    load_external_bench_jsonl_with_byte_cap(BufReader::new(file), MAX_BENCH_FILE_BYTES)
}

#[derive(Debug, Default, Clone)]
struct LiveBenchReplayTransport;

impl McpTransport for LiveBenchReplayTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async { Ok(vec!["browser_act".to_string(), "browser_tabs".to_string()]) })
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

struct SingleUtteranceStt {
    utterance: String,
    emitted: bool,
}

impl SttBackend for SingleUtteranceStt {
    fn profile(&self) -> ModelProfile {
        ModelProfile::MoonshineBaseEnInt8
    }

    fn transcribe_pcm(&mut self, _samples: &[i16]) -> Result<TranscriptEvent, String> {
        if self.emitted {
            return Ok(TranscriptEvent::Partial(String::new()));
        }
        self.emitted = true;
        Ok(TranscriptEvent::Final(self.utterance.clone()))
    }
}

pub(crate) fn percentile_us(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len().saturating_sub(1).saturating_mul(pct)) / 100;
    sorted[idx.min(sorted.len() - 1)]
}

fn outcome_matches(outcome: &DaemonTurnOutcome, expected: &ExpectedBenchOutcome) -> bool {
    match (outcome, expected) {
        (DaemonTurnOutcome::Executed { tool, .. }, ExpectedBenchOutcome::ExecutedTool(exp)) => {
            tool == exp
        }
        (
            DaemonTurnOutcome::L2Executed { last_tool, .. },
            ExpectedBenchOutcome::ExecutedTool(exp),
        ) => last_tool == exp,
        (DaemonTurnOutcome::L3BatchExecuted { .. }, ExpectedBenchOutcome::ExecutedTool(exp)) => {
            exp == "batch"
        }
        (DaemonTurnOutcome::Steered { outcome, .. }, exp) => outcome_matches(outcome, exp),
        (
            DaemonTurnOutcome::AwaitingVoiceConfirmation { .. },
            ExpectedBenchOutcome::ConfirmationRequired,
        ) => true,
        (DaemonTurnOutcome::Blocked { .. }, ExpectedBenchOutcome::Blocked) => true,
        (DaemonTurnOutcome::CaptchaPaused { .. }, ExpectedBenchOutcome::CaptchaPaused) => true,
        (DaemonTurnOutcome::Aborted { .. }, ExpectedBenchOutcome::Aborted) => true,
        (DaemonTurnOutcome::EscalatedL3 { .. }, ExpectedBenchOutcome::EscalatedL3) => true,
        (DaemonTurnOutcome::Waiting { .. }, ExpectedBenchOutcome::Waiting) => true,
        _ => false,
    }
}

fn resolve_task_snapshot(task: &ExternalBenchTask) -> String {
    if !task.raw_snapshot.trim().is_empty() {
        return task.raw_snapshot.clone();
    }
    if task.controls.is_empty() {
        return String::new();
    }
    let mut lines = Vec::with_capacity(task.controls.len());
    for ctrl in &task.controls {
        let role = ctrl.role.as_deref().unwrap_or("control");
        lines.push(format!("[{}] {} \"{}\"", ctrl.index, role, ctrl.label));
    }
    lines.join("\n")
}

#[derive(Clone)]
struct SharedBenchRmcpTransport(Arc<RmcpStreamableClient>);

impl McpTransport for SharedBenchRmcpTransport {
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

struct ObservingBenchTransport<T> {
    inner: T,
    transport_errors: Arc<AtomicU64>,
}

impl<T: McpTransport + Send + Sync> McpTransport for ObservingBenchTransport<T> {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        let counter = Arc::clone(&self.transport_errors);
        let fut = self.inner.list_tools();
        Box::pin(async move {
            let res = fut.await;
            if res.is_err() {
                counter.fetch_add(1, Ordering::AcqRel);
            }
            res
        })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let counter = Arc::clone(&self.transport_errors);
        let fut = self.inner.call_tool_raw(call);
        Box::pin(async move {
            let res = fut.await;
            if res.is_err() {
                counter.fetch_add(1, Ordering::AcqRel);
            }
            res
        })
    }
}

#[derive(Default)]
struct TrialMetrics {
    passed: bool,
    elapsed_us: u64,
    safety_blocks: u64,
    mid_task_steers: u64,
    transport_errors: u64,
    l1_reflex_executed: u64,
    l2_ril_executed: u64,
    l3_batch_executed: u64,
    escalated_l3_unhandled: u64,
}

async fn run_single_trial<T, F>(
    task: &ExternalBenchTask,
    execution_mode: BenchExecutionMode,
    make_transport: &mut F,
    planners: &BenchPlanners,
    custom_mask_patterns: &[String],
) -> TrialMetrics
where
    T: McpTransport + Send + Sync + 'static,
    F: FnMut() -> T,
{
    let transport_err_counter = Arc::new(AtomicU64::new(0));
    let observed_transport = ObservingBenchTransport {
        inner: make_transport(),
        transport_errors: Arc::clone(&transport_err_counter),
    };
    let audio_cfg = AudioCaptureConfig::default();
    let speech_frame = PcmFrame::from_mono_i16(vec![14_000_i16; 320], 16_000);
    let silence_frame = PcmFrame::from_mono_i16(vec![0_i16; 320], 16_000);
    let mic = ScriptedMicSource::new(
        "live-bench-mic",
        audio_cfg,
        vec![speech_frame, silence_frame],
    );
    let stt = SingleUtteranceStt {
        utterance: task.utterance.clone(),
        emitted: false,
    };
    let stt_session = StreamingSttSession::new(
        stt,
        VadEndpointer::new(0.01, 1),
        StreamingSttConfig::default(),
    )
    .expect("valid default stt session");
    let shared_latch = SharedAbortLatch::new(Duration::from_millis(450));
    let binding = HotkeyBinding::parse("Alt+Space").expect("valid default chord");
    let hotkey_router = GlobalHotkeyRouter::with_shared_latch(binding, shared_latch.clone());
    let mut hotkey_driver = VirtualHotkeyDriver::default();
    let t0 = Instant::now();
    hotkey_driver.push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Alt],
        pressed: true,
        is_repeat: false,
        at: t0,
    });
    hotkey_driver.push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Alt],
        pressed: false,
        is_repeat: false,
        at: t0 + Duration::from_millis(80),
    });

    let layout = HudLayout::new(
        ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        320,
        48,
        16,
        HudAnchor::TopRight,
    );
    let dpi = DpiScale::default();
    let mut hud = ManagedHudOverlay::new(layout, dpi);
    if let Some(target_rect) = task.target_rect {
        let mut planner = HudDodgePlanner::new(layout);
        hud.apply_dodge(planner.dodge_for_target(target_rect, 8));
    }
    let orchestrator = JarvisOrchestrator::with_shared_abort_latch(
        observed_transport,
        hud,
        OrchestratorConfig {
            custom_mask_patterns: custom_mask_patterns.to_vec(),
            ..OrchestratorConfig::default()
        },
        shared_latch,
    );
    let pipeline = LiveVoicePipeline::new(
        hotkey_driver,
        hotkey_router,
        mic,
        stt_session,
        orchestrator,
        LiveSessionConfig::default(),
    );

    let mut daemon = JarvisDaemon::new(pipeline, Arc::clone(&planners.l2), DaemonConfig::default())
        .with_l3_planner(Arc::clone(&planners.l3));
    if let Some(steer) = &task.mid_task_steer
        && daemon.steer_handle().push(steer).is_err()
    {
        return TrialMetrics {
            safety_blocks: 1,
            ..TrialMetrics::default()
        };
    }

    let ctx = LiveContextSnapshot {
        window_title: task.window_title.clone(),
        raw_snapshot: resolve_task_snapshot(task),
        url: task.url.clone(),
        active_tab_id: task.active_tab_id.clone(),
        captured_at_ms: 1_000,
        vision_tokens_used: task.vision_tokens_used,
    };

    let start = Instant::now();
    let step_res = match execution_mode {
        BenchExecutionMode::LiveMcp => {
            let mut ctx_provider = McpContextProvider::new(ObservingBenchTransport {
                inner: make_transport(),
                transport_errors: Arc::clone(&transport_err_counter),
            });
            daemon
                .step_tick_with_live_post(&ctx, &mut ctx_provider)
                .await
        }
        BenchExecutionMode::Replay => {
            let mut post_seq = 1_u64;
            let window_title = task.window_title.clone();
            let url = task.url.clone();
            let active_tab_id = task.active_tab_id.clone();
            daemon
                .step_tick_with_context(&ctx, move || {
                    post_seq = post_seq.saturating_add(1);
                    UiFrameSnapshot {
                        frame_seq: post_seq,
                        active_window: window_title.clone(),
                        dom_hash: format!("post-{post_seq}"),
                        url: url.clone(),
                        active_tab_id: active_tab_id.clone(),
                        captured_at_ms: 1_000_u64.saturating_add(post_seq.saturating_mul(10)),
                    }
                })
                .await
        }
    };
    let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
    let metrics = daemon.metrics();
    let observed_transport_errs = transport_err_counter.load(Ordering::Acquire);
    let total_runtime_errs = observed_transport_errs.saturating_add(metrics.planner_errors);
    let policy_blocks = metrics.blocked.saturating_sub(observed_transport_errs);
    let (passed, safety_blocks, transport_errors) = match step_res {
        Ok(outcome) if total_runtime_errs == 0 => (
            outcome_matches(&outcome, &task.expected),
            policy_blocks,
            0_u64,
        ),
        Ok(_) => (false, policy_blocks, total_runtime_errs),
        Err(_err) => (false, policy_blocks, total_runtime_errs.max(1)),
    };
    TrialMetrics {
        passed,
        elapsed_us,
        safety_blocks,
        mid_task_steers: metrics.mid_task_steers,
        transport_errors,
        l1_reflex_executed: metrics.l1_executed,
        l2_ril_executed: metrics.l2_executed,
        l3_batch_executed: metrics.l3_batch_executed,
        escalated_l3_unhandled: metrics.l3_escalated,
    }
}

/// Execute all tasks in `tasks` for `trials` independent runs through
/// [`JarvisDaemon`] using the deterministic offline replay transport.
pub async fn run_external_bench_suite(
    suite_name: impl Into<String>,
    tasks: &[ExternalBenchTask],
    trials: u8,
) -> LiveBenchReport {
    run_external_bench_suite_with_latencies(suite_name, tasks, trials)
        .await
        .0
}

pub(crate) async fn run_external_bench_suite_with_latencies(
    suite_name: impl Into<String>,
    tasks: &[ExternalBenchTask],
    trials: u8,
) -> (LiveBenchReport, SuiteRunLatencies) {
    run_external_bench_suite_with_planners_and_masks(
        suite_name,
        BenchExecutionMode::Replay,
        tasks,
        trials,
        || LiveBenchReplayTransport,
        BenchPlanners::noop(),
        &[],
    )
    .await
}

/// Connect to a live `rmcp` Streamable HTTP MCP endpoint (`JARVIS_MCP_URL`)
/// with strict URL validation + DNS pinning and execute every task trial
/// against that live server (L1-only, with L2 and L3 disabled).
pub async fn run_external_bench_suite_live_mcp(
    suite_name: impl Into<String>,
    tasks: &[ExternalBenchTask],
    trials: u8,
    mcp_url: &str,
    auth_token: Option<&str>,
) -> Result<LiveBenchReport, String> {
    let planner_cfg = BenchLivePlannerConfig {
        endpoint: McpEndpointConfig {
            mcp_url: Some(mcp_url.to_string()),
            mcp_auth_token: auth_token.map(String::from),
            ..McpEndpointConfig::default()
        },
        no_l2: true,
        no_l3: true,
        custom_mask_patterns: Vec::new(),
    };
    run_external_bench_suite_live_3layer(suite_name, tasks, trials, &planner_cfg).await
}

/// Connect to a live `rmcp` Streamable HTTP MCP endpoint (`JARVIS_MCP_URL`)
/// plus optional DNS-pinned L2 SSE (`JARVIS_L2_ENDPOINT`) and L3 compound
/// batch (`JARVIS_L3_ENDPOINT`) planners and execute every task trial across
/// the full 3-layer stack.
pub async fn run_external_bench_suite_live_3layer(
    suite_name: impl Into<String>,
    tasks: &[ExternalBenchTask],
    trials: u8,
    planner_cfg: &BenchLivePlannerConfig,
) -> Result<LiveBenchReport, String> {
    run_external_bench_suite_live_3layer_with_latencies(suite_name, tasks, trials, planner_cfg)
        .await
        .map(|(report, _)| report)
}

pub(crate) struct Live3LayerBenchSession {
    client: Arc<RmcpStreamableClient>,
    l2: Arc<dyn L2RilPlanner>,
    l3: Arc<dyn L3BatchPlanner>,
    l2_enabled: bool,
    l3_enabled: bool,
    merged_masks: Vec<String>,
}

impl Live3LayerBenchSession {
    pub(crate) async fn connect(planner_cfg: &BenchLivePlannerConfig) -> Result<Self, String> {
        let mcp_url = planner_cfg
            .endpoint
            .mcp_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "JARVIS_MCP_URL must be set for --live-mcp benchmark execution".to_string()
            })?;
        validate_mcp_endpoint_url(mcp_url)
            .map_err(|err| format!("invalid JARVIS_MCP_URL for --bench-live: {err}"))?;

        // Validate all optional L2/L3 URLs and API keys fail-closed before any outbound connection.
        let l2_cfg = if !planner_cfg.no_l2
            && let Some(l2_url) = planner_cfg
                .endpoint
                .l2_endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            validate_mcp_endpoint_url(l2_url)
                .map_err(|err| format!("invalid JARVIS_L2_ENDPOINT for --bench-live: {err}"))?;
            let mut cfg = L2ClientConfig::new(l2_url, &planner_cfg.endpoint.l2_model)
                .map_err(|err| format!("failed to configure L2 benchmark client: {err}"))?;
            if let Some(key) = planner_cfg.endpoint.l2_api_key.as_deref() {
                cfg = cfg
                    .with_api_key(key)
                    .map_err(|err| format!("invalid JARVIS_L2_API_KEY for --bench-live: {err}"))?;
            }
            Some(cfg)
        } else {
            None
        };

        let l3_cfg = if !planner_cfg.no_l3
            && let Some(l3_url) = planner_cfg
                .endpoint
                .l3_endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            validate_mcp_endpoint_url(l3_url)
                .map_err(|err| format!("invalid JARVIS_L3_ENDPOINT for --bench-live: {err}"))?;
            let mut cfg = L3ClientConfig::new(l3_url, &planner_cfg.endpoint.l3_model)
                .map_err(|err| format!("failed to configure L3 benchmark client: {err}"))?;
            if let Some(key) = planner_cfg.endpoint.l3_api_key.as_deref() {
                cfg = cfg
                    .with_api_key(key)
                    .map_err(|err| format!("invalid JARVIS_L3_API_KEY for --bench-live: {err}"))?;
            }
            Some(cfg)
        } else {
            None
        };

        // Connect MCP first (validates mcp_auth_token and reachability) before outbound L2/L3 handshakes.
        let connect_opts = RmcpConnectOptions {
            auth_token: planner_cfg.endpoint.mcp_auth_token.clone(),
            ..RmcpConnectOptions::default()
        };
        let client = Arc::new(
            RmcpStreamableClient::connect_with_options(mcp_url, connect_opts)
                .await
                .map_err(|err| format!("failed to connect live MCP benchmark server: {err}"))?,
        );

        let mut merged_masks: Vec<String> = Vec::new();
        let mut seen_masks: HashSet<&str> = HashSet::new();
        for pat in planner_cfg
            .endpoint
            .custom_mask_patterns
            .iter()
            .chain(planner_cfg.custom_mask_patterns.iter())
        {
            let trimmed = pat.trim();
            if !trimmed.is_empty()
                && trimmed.len() <= MAX_CUSTOM_MASK_PATTERN_BYTES
                && seen_masks.insert(trimmed)
            {
                merged_masks.push(trimmed.to_string());
                if merged_masks.len() >= MAX_CUSTOM_MASK_PATTERNS {
                    break;
                }
            }
        }

        let (l2, l2_enabled): (Arc<dyn L2RilPlanner>, bool) = if let Some(cfg) = l2_cfg {
            let l2_client = L2LiveClient::connect(cfg)
                .await
                .map_err(|err| format!("failed to connect live L2 benchmark client: {err}"))?;
            (
                Arc::new(LiveL2RilPlanner::with_mask_patterns(
                    l2_client,
                    merged_masks.clone(),
                )),
                true,
            )
        } else {
            (Arc::new(NoopL2RilPlanner), false)
        };

        let (l3, l3_enabled): (Arc<dyn L3BatchPlanner>, bool) = if let Some(cfg) = l3_cfg {
            let l3_client = L3LiveClient::connect(cfg)
                .await
                .map_err(|err| format!("failed to connect live L3 benchmark client: {err}"))?;
            (
                Arc::new(LiveL3BatchPlanner::with_mask_patterns(
                    l3_client,
                    merged_masks.clone(),
                )),
                true,
            )
        } else {
            (Arc::new(NoopL3BatchPlanner), false)
        };

        Ok(Self {
            client,
            l2,
            l3,
            l2_enabled,
            l3_enabled,
            merged_masks,
        })
    }

    pub(crate) async fn run_suite_with_latencies(
        &self,
        suite_name: impl Into<String>,
        tasks: &[ExternalBenchTask],
        trials: u8,
    ) -> (LiveBenchReport, SuiteRunLatencies) {
        run_external_bench_suite_with_planners_and_masks(
            suite_name,
            BenchExecutionMode::LiveMcp,
            tasks,
            trials,
            || SharedBenchRmcpTransport(Arc::clone(&self.client)),
            BenchPlanners {
                l2: Arc::clone(&self.l2),
                l3: Arc::clone(&self.l3),
                l2_enabled: self.l2_enabled,
                l3_enabled: self.l3_enabled,
            },
            &self.merged_masks,
        )
        .await
    }
}

pub(crate) async fn run_external_bench_suite_live_3layer_with_latencies(
    suite_name: impl Into<String>,
    tasks: &[ExternalBenchTask],
    trials: u8,
    planner_cfg: &BenchLivePlannerConfig,
) -> Result<(LiveBenchReport, SuiteRunLatencies), String> {
    let session = Live3LayerBenchSession::connect(planner_cfg).await?;
    Ok(session
        .run_suite_with_latencies(suite_name, tasks, trials)
        .await)
}

/// Execute all tasks in `tasks` for `trials` independent runs through
/// [`JarvisDaemon`] backed by `make_transport`, returning a structured
/// [`LiveBenchReport`].
pub async fn run_external_bench_suite_with_transport<T, F>(
    suite_name: impl Into<String>,
    execution_mode: BenchExecutionMode,
    tasks: &[ExternalBenchTask],
    trials: u8,
    make_transport: F,
) -> LiveBenchReport
where
    T: McpTransport + Send + Sync + 'static,
    F: FnMut() -> T,
{
    run_external_bench_suite_with_planners(
        suite_name,
        execution_mode,
        tasks,
        trials,
        make_transport,
        BenchPlanners::noop(),
    )
    .await
}

/// Execute all tasks in `tasks` for `trials` independent runs through
/// [`JarvisDaemon`] backed by `make_transport` and explicit L2/L3 `planners`,
/// returning a structured [`LiveBenchReport`] with full 3-layer telemetry.
pub async fn run_external_bench_suite_with_planners<T, F>(
    suite_name: impl Into<String>,
    execution_mode: BenchExecutionMode,
    tasks: &[ExternalBenchTask],
    trials: u8,
    make_transport: F,
    planners: BenchPlanners,
) -> LiveBenchReport
where
    T: McpTransport + Send + Sync + 'static,
    F: FnMut() -> T,
{
    run_external_bench_suite_with_planners_and_masks(
        suite_name,
        execution_mode,
        tasks,
        trials,
        make_transport,
        planners,
        &[],
    )
    .await
    .0
}

async fn run_external_bench_suite_with_planners_and_masks<T, F>(
    suite_name: impl Into<String>,
    execution_mode: BenchExecutionMode,
    tasks: &[ExternalBenchTask],
    trials: u8,
    mut make_transport: F,
    planners: BenchPlanners,
    custom_mask_patterns: &[String],
) -> (LiveBenchReport, SuiteRunLatencies)
where
    T: McpTransport + Send + Sync + 'static,
    F: FnMut() -> T,
{
    let trials = trials.clamp(1, MAX_BENCH_TRIALS);
    let mut results = Vec::with_capacity(tasks.len());
    let mut all_latencies = Vec::with_capacity(tasks.len().saturating_mul(usize::from(trials)));
    let mut total_vision_tokens = 0u64;
    let mut safety_blocks = 0u64;
    let mut mid_task_steers = 0u64;
    let mut transport_errors = 0u64;
    let mut layer_telemetry = BenchLayerTelemetry {
        l2_enabled: planners.l2_enabled,
        l3_enabled: planners.l3_enabled,
        ..BenchLayerTelemetry::default()
    };

    let mut suite_latencies: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut category_latencies: BTreeMap<String, Vec<u64>> = BTreeMap::new();

    for task in tasks {
        let mut passed_trials = 0u8;
        let mut first_trial_passed = false;
        let mut task_latencies = Vec::with_capacity(usize::from(trials));
        for trial_idx in 0..trials {
            let trial = run_single_trial(
                task,
                execution_mode,
                &mut make_transport,
                &planners,
                custom_mask_patterns,
            )
            .await;
            if trial.passed {
                passed_trials = passed_trials.saturating_add(1);
                if trial_idx == 0 {
                    first_trial_passed = true;
                }
            }
            task_latencies.push(trial.elapsed_us);
            all_latencies.push(trial.elapsed_us);
            total_vision_tokens =
                total_vision_tokens.saturating_add(u64::from(task.vision_tokens_used));
            safety_blocks = safety_blocks.saturating_add(trial.safety_blocks);
            mid_task_steers = mid_task_steers.saturating_add(trial.mid_task_steers);
            transport_errors = transport_errors.saturating_add(trial.transport_errors);
            layer_telemetry.l1_reflex_executed = layer_telemetry
                .l1_reflex_executed
                .saturating_add(trial.l1_reflex_executed);
            layer_telemetry.l2_ril_executed = layer_telemetry
                .l2_ril_executed
                .saturating_add(trial.l2_ril_executed);
            layer_telemetry.l3_batch_executed = layer_telemetry
                .l3_batch_executed
                .saturating_add(trial.l3_batch_executed);
            layer_telemetry.escalated_l3_unhandled = layer_telemetry
                .escalated_l3_unhandled
                .saturating_add(trial.escalated_l3_unhandled);
        }
        suite_latencies
            .entry(format!("{:?}", task.suite))
            .or_default()
            .extend_from_slice(&task_latencies);
        category_latencies
            .entry(format!("{:?}", task.category))
            .or_default()
            .extend_from_slice(&task_latencies);
        task_latencies.sort_unstable();
        results.push(LiveBenchTaskResult {
            id: task.id.clone(),
            suite: task.suite,
            category: task.category,
            passed_trials,
            total_trials: trials,
            pass_at_1: first_trial_passed,
            pass_all: passed_trials == trials,
            p50_latency_us: percentile_us(&task_latencies, 50),
            p95_latency_us: percentile_us(&task_latencies, 95),
            vision_tokens: task.vision_tokens_used,
        });
    }

    let suite_breakdown =
        build_breakdown_rows(&results, &mut suite_latencies, |r| format!("{:?}", r.suite));
    let category_breakdown = build_breakdown_rows(&results, &mut category_latencies, |r| {
        format!("{:?}", r.category)
    });

    all_latencies.sort_unstable();
    let total_tasks = results.len();
    let pass_at_1_count = results.iter().filter(|r| r.pass_at_1).count();
    let pass_all_count = results.iter().filter(|r| r.pass_all).count();
    let pass_at_1_pct = if total_tasks == 0 {
        0.0
    } else {
        (pass_at_1_count as f64 / total_tasks as f64) * 100.0
    };
    let pass_all_pct = if total_tasks == 0 {
        0.0
    } else {
        (pass_all_count as f64 / total_tasks as f64) * 100.0
    };

    let report = LiveBenchReport {
        suite_name: suite_name.into(),
        execution_mode,
        trials,
        total_tasks,
        pass_at_1_count,
        pass_at_1_pct,
        pass_all_count,
        pass_all_pct,
        p50_latency_us: percentile_us(&all_latencies, 50),
        p95_latency_us: percentile_us(&all_latencies, 95),
        total_vision_tokens,
        safety_blocks,
        mid_task_steers,
        transport_errors,
        layer_telemetry,
        suite_breakdown,
        category_breakdown,
        skydive_index_baseline: SkydiveBaselineComparison {
            pass_at_1_delta_vs_skydive: pass_at_1_pct - SKYDIVE_BASELINE_PASS_AT_1_PCT,
            pass_all_delta_vs_skydive: pass_all_pct - SKYDIVE_BASELINE_PASS_3_PCT,
            pass_at_1_delta_vs_flashcua: pass_at_1_pct - FLASHCUA_BASELINE_PASS_AT_1_PCT,
            pass_all_delta_vs_flashcua: pass_all_pct - FLASHCUA_BASELINE_PASS_3_PCT,
        },
        results,
    };
    (
        report,
        SuiteRunLatencies {
            all: all_latencies,
            by_category: category_latencies,
        },
    )
}

pub(crate) fn build_breakdown_rows<F>(
    results: &[LiveBenchTaskResult],
    latencies_by_label: &mut BTreeMap<String, Vec<u64>>,
    label_fn: F,
) -> Vec<BenchBreakdownRow>
where
    F: Fn(&LiveBenchTaskResult) -> String,
{
    let mut grouped: BTreeMap<String, Vec<&LiveBenchTaskResult>> = BTreeMap::new();
    for res in results {
        grouped.entry(label_fn(res)).or_default().push(res);
    }
    let mut rows = Vec::with_capacity(grouped.len());
    for (label, items) in grouped {
        let total_tasks = items.len();
        let pass_at_1_count = items.iter().filter(|r| r.pass_at_1).count();
        let pass_all_count = items.iter().filter(|r| r.pass_all).count();
        let pass_at_1_pct = if total_tasks == 0 {
            0.0
        } else {
            (pass_at_1_count as f64 / total_tasks as f64) * 100.0
        };
        let pass_all_pct = if total_tasks == 0 {
            0.0
        } else {
            (pass_all_count as f64 / total_tasks as f64) * 100.0
        };
        let vision_tokens = items.iter().fold(0u64, |acc, r| {
            acc.saturating_add(u64::from(r.vision_tokens).saturating_mul(u64::from(r.total_trials)))
        });
        let (p50_latency_us, p95_latency_us) = match latencies_by_label.get_mut(&label) {
            Some(lats) => {
                lats.sort_unstable();
                (percentile_us(lats, 50), percentile_us(lats, 95))
            }
            None => (0, 0),
        };
        rows.push(BenchBreakdownRow {
            label,
            total_tasks,
            pass_at_1_count,
            pass_at_1_pct,
            pass_all_count,
            pass_all_pct,
            p50_latency_us,
            p95_latency_us,
            vision_tokens,
        });
    }
    rows
}

pub(crate) fn is_invisible_or_bidi(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{115F}'
            | '\u{1160}'
            | '\u{17B4}'
            | '\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{2800}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{E0000}'..='\u{E007F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

pub(crate) fn sanitize_markdown_cell(raw: &str) -> String {
    let stripped = sanitize_hud_text(raw);
    let mut out = String::with_capacity(stripped.len().min(200));
    let mut emitted = 0usize;
    let mut prev_space = false;
    for ch in stripped.chars() {
        let mapped = match ch {
            '\r' | '\n' | '\t' | '\u{2028}' | '\u{2029}' => ' ',
            '|' => '/',
            '<' | '[' => '(',
            '>' | ']' => ')',
            '`' => '\'',
            '!' => '.',
            c if c.is_control() || is_invisible_or_bidi(c) => continue,
            c => c,
        };
        if mapped == ' ' {
            if prev_space || out.is_empty() {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        out.push(mapped);
        emitted = emitted.saturating_add(1);
        if emitted >= 200 {
            break;
        }
    }
    out.trim_end().to_string()
}

/// Render a [`LiveBenchReport`] as a Skydive Index-ready Markdown scoreboard.
///
/// Sanitizes untrusted suite/task labels against Markdown table, link/image,
/// BiDi/invisible-character, newline, and HTML angle-bracket injection.
#[must_use]
pub fn render_skydive_markdown(report: &LiveBenchReport) -> String {
    let suite_title = sanitize_markdown_cell(&report.suite_name);
    let trials = report.trials;
    let mut md = String::with_capacity(1024);
    md.push_str(&format!(
        "# Skydive Index Benchmark Report: {suite_title}\n\n"
    ));
    md.push_str(&format!(
        "- **Execution Mode:** `{}`\n- **Tasks:** {} ({} trials/task)\n- **Latency:** p50 = `{}us`, p95 = `{}us`\n- **Vision Tokens:** {}\n\n",
        report.execution_mode.as_str(),
        report.total_tasks,
        trials,
        report.p50_latency_us,
        report.p95_latency_us,
        report.total_vision_tokens,
    ));

    md.push_str("## Scoreboard vs. Skydive Index Baselines\n\n");
    md.push_str(&format!(
        "| Agent | Pass@1 | Pass^{trials} | Latency | Pass@1 Delta | Pass^{trials} Delta |\n"
    ));
    md.push_str("| --- | ---: | ---: | ---: | ---: | ---: |\n");
    md.push_str(&format!(
        "| computer-use-jarvis | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {}us p50 / {}us p95 | baseline | baseline |\n",
        report.pass_at_1_pct,
        report.pass_at_1_count,
        report.total_tasks,
        report.pass_all_pct,
        report.pass_all_count,
        report.total_tasks,
        report.p50_latency_us,
        report.p95_latency_us,
    ));
    md.push_str(&format!(
        "| Skydive (OpenAI) | {:.1}% | {:.1}% | 2.16s/step | {:+.1}pp | {:+.1}pp |\n",
        SKYDIVE_BASELINE_PASS_AT_1_PCT,
        SKYDIVE_BASELINE_PASS_3_PCT,
        report.skydive_index_baseline.pass_at_1_delta_vs_skydive,
        report.skydive_index_baseline.pass_all_delta_vs_skydive,
    ));
    md.push_str(&format!(
        "| FlashCUA | {:.1}% | {:.1}% | 0.94s/step | {:+.1}pp | {:+.1}pp |\n\n",
        FLASHCUA_BASELINE_PASS_AT_1_PCT,
        FLASHCUA_BASELINE_PASS_3_PCT,
        report.skydive_index_baseline.pass_at_1_delta_vs_flashcua,
        report.skydive_index_baseline.pass_all_delta_vs_flashcua,
    ));
    if trials != 3 {
        md.push_str(&format!(
            "> Note: Published Skydive (OpenAI) and FlashCUA baselines are measured at Pass^3; this run used Pass^{trials}.\n\n"
        ));
    }

    md.push_str("## 3-Layer Execution Telemetry\n\n");
    md.push_str("| Metric | Value |\n| --- | ---: |\n");
    md.push_str(&format!(
        "| L1 Reflex Executed | {} |\n",
        report.layer_telemetry.l1_reflex_executed
    ));
    md.push_str(&format!(
        "| L2 RIL Steps Executed (enabled={}) | {} |\n",
        report.layer_telemetry.l2_enabled, report.layer_telemetry.l2_ril_executed
    ));
    md.push_str(&format!(
        "| L3 Batch Turns Executed (enabled={}) | {} |\n",
        report.layer_telemetry.l3_enabled, report.layer_telemetry.l3_batch_executed
    ));
    md.push_str(&format!(
        "| L3 Escalated (Unhandled) | {} |\n",
        report.layer_telemetry.escalated_l3_unhandled
    ));
    md.push_str(&format!(
        "| Vision Tokens | {} |\n",
        report.total_vision_tokens
    ));
    md.push_str(&format!("| Safety Blocks | {} |\n", report.safety_blocks));
    md.push_str(&format!(
        "| Mid-Task Steers | {} |\n",
        report.mid_task_steers
    ));
    md.push_str(&format!(
        "| Transport Errors | {} |\n",
        report.transport_errors
    ));

    if !report.suite_breakdown.is_empty() {
        md.push_str("\n## Suite Breakdown\n\n");
        md.push_str(&format!(
            "| Suite | Tasks | Pass@1 | Pass^{trials} | p50 (us) | p95 (us) | Vision Tokens |\n"
        ));
        md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for row in &report.suite_breakdown {
            md.push_str(&format!(
                "| {} | {} | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {} | {} | {} |\n",
                sanitize_markdown_cell(&row.label),
                row.total_tasks,
                row.pass_at_1_pct,
                row.pass_at_1_count,
                row.total_tasks,
                row.pass_all_pct,
                row.pass_all_count,
                row.total_tasks,
                row.p50_latency_us,
                row.p95_latency_us,
                row.vision_tokens,
            ));
        }
    }

    if !report.category_breakdown.is_empty() {
        md.push_str("\n## Category Breakdown\n\n");
        md.push_str(&format!(
            "| Category | Tasks | Pass@1 | Pass^{trials} | p50 (us) | p95 (us) | Vision Tokens |\n"
        ));
        md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for row in &report.category_breakdown {
            md.push_str(&format!(
                "| {} | {} | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {} | {} | {} |\n",
                sanitize_markdown_cell(&row.label),
                row.total_tasks,
                row.pass_at_1_pct,
                row.pass_at_1_count,
                row.total_tasks,
                row.pass_all_pct,
                row.pass_all_count,
                row.total_tasks,
                row.p50_latency_us,
                row.p95_latency_us,
                row.vision_tokens,
            ));
        }
    }

    md
}

pub(crate) fn validate_safe_file_path(path: &Path, label: &str) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err(format!("{label} path cannot be empty"));
    }
    let raw = path.as_os_str().to_string_lossy();
    if raw.ends_with('/') || raw.ends_with('\\') {
        return Err(format!(
            "{label} path cannot end with a directory separator"
        ));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "{label} path cannot contain parent directory traversal ('..')"
        ));
    }
    if path.file_name().is_none() {
        return Err(format!("{label} path must include a file name"));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() || ancestor.parent().is_none() {
                continue;
            }
            let anc_meta = std::fs::symlink_metadata(ancestor).map_err(|err| {
                format!(
                    "{label} parent directory '{}' is not accessible: {err}",
                    ancestor.display()
                )
            })?;
            if anc_meta.file_type().is_symlink() {
                return Err(format!(
                    "{label} path ancestor '{}' cannot be a symlink",
                    ancestor.display()
                ));
            }
            if !anc_meta.file_type().is_dir() {
                return Err(format!(
                    "{label} parent '{}' is not a directory",
                    ancestor.display()
                ));
            }
        }
    }
    Ok(())
}

pub fn validate_export_target(path: &Path) -> Result<(), String> {
    validate_safe_file_path(path, "export")?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err("export path cannot be a symlink".to_string());
            }
            if !meta.file_type().is_file() {
                return Err(
                    "export path must be a regular file (not a directory or device)".to_string(),
                );
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(format!("failed to inspect export target: {err}"));
        }
    }
    Ok(())
}

/// Export a [`LiveBenchReport`] atomically to `path` as JSON or Markdown.
///
/// Fails closed on empty paths, trailing slashes, `..` traversal, missing or
/// symlinked parent directories, symlinks, directories, or non-regular files.
pub fn export_bench_report(
    report: &LiveBenchReport,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    export_bench_report_with_diff(report, None, path, format)
}

pub(crate) fn write_atomic_export_file(path: &Path, payload: &[u8]) -> Result<(), String> {
    validate_export_target(path)?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();

    let mut opened: Option<(std::path::PathBuf, File)> = None;
    for _attempt in 0..16 {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = EXPORT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".jarvis-bench-export-{pid}-{nonce}-{seq}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                opened = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!("failed to create temporary export file: {err}"));
            }
        }
    }
    let (tmp_path, mut file) = opened.ok_or_else(|| {
        "failed to create unique temporary export file after 16 attempts".to_string()
    })?;

    if let Err(err) = file.write_all(payload).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to write temporary export file: {err}"));
    }
    drop(file);

    // Re-verify target before atomic rename to narrow TOCTOU window.
    if let Err(err) = validate_export_target(path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to finalize exported report: {err}"));
    }
    Ok(())
}

/// Export a [`LiveBenchReport`] atomically to `path`, appending a sanitized
/// baseline diff section when `format == BenchReportFormat::Markdown` and
/// `diff` is `Some`.
pub fn export_bench_report_with_diff(
    report: &LiveBenchReport,
    diff: Option<&crate::bench_diff::BenchBaselineDiff>,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    validate_export_target(path)?;
    let payload = match format {
        BenchReportFormat::Json => serde_json::to_string_pretty(report)
            .map_err(|err| format!("failed to serialize benchmark report as JSON: {err}"))?,
        BenchReportFormat::Markdown => {
            let mut md = render_skydive_markdown(report);
            if let Some(diff) = diff {
                md.push_str(&crate::bench_diff::render_baseline_diff_markdown(diff));
            }
            md
        }
    };
    write_atomic_export_file(path, payload.as_bytes())
}

#[cfg(test)]
mod l3_outcome_tests {
    use super::*;

    #[test]
    fn outcome_matches_l3_batch_executed_only_for_batch_tool() {
        let l3_out = DaemonTurnOutcome::L3BatchExecuted {
            steps: 3,
            summary: "filter invoices".to_string(),
        };
        assert!(outcome_matches(
            &l3_out,
            &ExpectedBenchOutcome::ExecutedTool("batch".to_string())
        ));
        assert!(!outcome_matches(
            &l3_out,
            &ExpectedBenchOutcome::ExecutedTool("browser_act".to_string())
        ));
        assert!(!outcome_matches(
            &l3_out,
            &ExpectedBenchOutcome::EscalatedL3
        ));
    }
}
