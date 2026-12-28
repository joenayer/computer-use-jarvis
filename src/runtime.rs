//! Live CLI argument parsing, fail-closed runtime bootstrap, sanitized JSONL
//! HUD sink, and end-to-end `JarvisDaemon` runner wired to real `rmcp`
//! Streamable HTTP and live L2 SSE streaming.

use crate::daemon::{
    DEFAULT_CONFIRMATION_TTL_MS, DEFAULT_MAX_L2_ACTIONS_PER_TURN, DaemonConfig, DaemonMetrics,
    DaemonTurnOutcome, JarvisDaemon, L2RilPlanner, LiveL2RilPlanner, McpContextProvider,
    NoopL2RilPlanner, PlannedL2Step,
};
use crate::live_session::{LiveSessionConfig, LiveVoicePipeline};
use crate::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use jarvis_audio_stt::capture::{AudioCaptureConfig, PcmFrame, ScriptedMicSource};
use jarvis_audio_stt::streaming_stt::{StreamingSttConfig, StreamingSttSession};
use jarvis_audio_stt::{ModelProfile, SttBackend, TranscriptEvent, VadEndpointer};
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient};
use jarvis_context_router_mcp::mcp_client::{
    McpError, McpToolOutput, McpTransport, RmcpConnectOptions, RmcpStreamableClient,
};
use jarvis_context_router_mcp::url_resolver::validate_mcp_endpoint_url;
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::{AbortSignal, SharedAbortLatch};
use jarvis_hud_overlay::dodge::{HudAnchor, HudLayout, ScreenRect};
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
    pub json_hud: bool,
    pub stdin_voice: bool,
}

impl Default for DaemonCliOptions {
    fn default() -> Self {
        Self {
            max_turns: None,
            confirmation_ttl_ms: DEFAULT_CONFIRMATION_TTL_MS,
            max_l2_actions_per_turn: DEFAULT_MAX_L2_ACTIONS_PER_TURN,
            ptt_chord: "Alt+Space".to_string(),
            no_l2: false,
            json_hud: false,
            stdin_voice: false,
        }
    }
}

/// CLI options for `--bench-live <suite.jsonl>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchLiveCliOptions {
    pub suite_path: String,
    pub trials: u8,
    pub json_output: bool,
}

/// Top-level CLI command parsed from process arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    Help,
    Doctor,
    LiveCheck,
    Bench,
    BenchLive(BenchLiveCliOptions),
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
        "--demo" => Ok(CliCommand::Demo(args[1..].join(" "))),
        "--daemon" => parse_daemon_flags(&args[1..]).map(CliCommand::Daemon),
        _ => Ok(CliCommand::Demo(args.join(" "))),
    }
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
    let mut opts = BenchLiveCliOptions {
        suite_path: first.clone(),
        trials: 3,
        json_output: false,
    };
    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--trials" => {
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
            }
            "--json" => {
                opts.json_output = true;
            }
            unknown => {
                return Err(CliError(format!("unknown --bench-live flag: {unknown}")));
            }
        }
        idx = idx.saturating_add(1);
    }
    Ok(opts)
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
            "--json-hud" => opts.json_hud = true,
            "--stdin-voice" => opts.stdin_voice = true,
            other => return Err(CliError(format!("unknown --daemon flag: {other}"))),
        }
        idx = idx.saturating_add(1);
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
        RuntimeL2Planner::Live(LiveL2RilPlanner::new(l2_client))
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
        OrchestratorConfig::default(),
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

    let mut daemon = JarvisDaemon::new(pipeline, planner, cfg.daemon);
    let mut ctx_provider = McpContextProvider::new(SharedRmcpTransport(Arc::clone(&client)));
    let mut jsonl_sink = if cfg.cli.json_hud {
        Some(JsonlHudSink::new(hud_writer))
    } else {
        None
    };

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

        if let Some(sink) = jsonl_sink.as_mut() {
            let hud = daemon.pipeline().hud();
            for frame in hud.frames_since(last_hud_total) {
                sink.render(&frame.state, frame.telemetry.as_ref());
            }
            last_hud_total = hud.total_recorded();
        }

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
