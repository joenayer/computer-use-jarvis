//! Multi-suite Skydive Index benchmark pack runner (`--bench-pack <dir>`).
//!
//! Deterministically discovers `.jsonl` benchmark suites inside a directory
//! (failing closed on path traversal, trailing separators, symlinks,
//! non-regular entries, empty packs, or oversized directories), preloads and
//! validates every suite before execution, executes via replay or live 3-layer
//! MCP, pools raw trial latencies for accurate Skydive Index percentiles, and
//! exports sanitized JSON or Markdown leaderboard reports atomically.

use crate::bench_diff::{
    BenchBaselineDiff, BenchDiffError, CategoryBaselineDiff, MAX_CATEGORY_BREAKDOWN_ROWS,
    RegressionThresholds, append_category_diffs_markdown, compare_bench_reports,
    compute_category_diffs, derive_category_rows_from_report, evaluate_category_regressions,
    read_bounded_baseline_bytes, read_bounded_report_bytes, validate_category_breakdown_rows,
    validate_report_invariants,
};
use crate::bench_live::{
    BenchBreakdownRow, BenchExecutionMode, BenchLayerTelemetry, BenchLivePlannerConfig,
    BenchReportFormat, BenchTaskFilter, ExternalBenchTask, Live3LayerBenchSession, LiveBenchReport,
    LiveBenchTaskResult, MAX_BENCH_TRIALS, build_breakdown_rows, load_external_bench_file,
    percentile_us, run_external_bench_suite_with_latencies, sanitize_markdown_cell,
    write_atomic_export_file,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

/// Hard cap on `.jsonl` suite files discovered inside a single pack directory.
pub const MAX_PACK_SUITES: usize = 32;

/// Hard cap on total directory entries scanned inside a pack directory.
pub const MAX_PACK_DIR_ENTRIES: usize = 1_024;

/// Hard cap on category breakdown rows accepted in a [`BenchPackReport`].
pub const MAX_PACK_CATEGORY_BREAKDOWN: usize = MAX_CATEGORY_BREAKDOWN_ROWS;

/// Floating-point comparison tolerance preventing IEEE-754 boundary false positives.
const FLOAT_EPS: f64 = 1e-9;

/// Combined multi-suite Skydive Index report returned by `--bench-pack`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchPackReport {
    pub pack_name: String,
    pub execution_mode: BenchExecutionMode,
    pub trials: u8,
    pub suite_count: usize,
    pub total_tasks: usize,
    pub overall_pass_at_1_count: usize,
    pub overall_pass_at_1_pct: f64,
    pub overall_pass_all_count: usize,
    pub overall_pass_all_pct: f64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub total_vision_tokens: u64,
    pub total_safety_blocks: u64,
    pub total_mid_task_steers: u64,
    pub total_transport_errors: u64,
    #[serde(default)]
    pub layer_telemetry: BenchLayerTelemetry,
    #[serde(default)]
    pub category_breakdown: Vec<BenchBreakdownRow>,
    pub suites: Vec<LiveBenchReport>,
}

pub(crate) fn validate_dir_path(dir: &Path, label: &str) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err(format!("{label} directory path cannot be empty"));
    }
    let raw = dir.as_os_str().to_string_lossy();
    if raw.contains('\0') {
        return Err(format!("{label} directory path cannot contain NUL bytes"));
    }
    if raw.ends_with('/') || raw.ends_with('\\') {
        return Err(format!(
            "{label} directory path cannot end with a directory separator"
        ));
    }
    if dir.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "{label} directory path cannot contain parent directory traversal ('..')"
        ));
    }

    let mut prefix = PathBuf::new();
    for comp in dir.components() {
        match comp {
            Component::Prefix(p) => {
                prefix.push(p.as_os_str());
            }
            Component::RootDir => {
                prefix.push(comp.as_os_str());
            }
            Component::CurDir => {
                if prefix.as_os_str().is_empty() {
                    prefix.push(".");
                }
            }
            Component::Normal(seg) => {
                prefix.push(seg);
                let meta = std::fs::symlink_metadata(&prefix).map_err(|err| {
                    format!(
                        "{label} directory '{}' is not accessible: {err}",
                        prefix.display()
                    )
                })?;
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "{label} directory or ancestor '{}' cannot be a symlink",
                        prefix.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!(
                        "{label} directory path '{}' is not a directory",
                        prefix.display()
                    ));
                }
            }
            Component::ParentDir => {
                return Err(format!(
                    "{label} directory path cannot contain parent directory traversal ('..')"
                ));
            }
        }
    }

    let meta = std::fs::symlink_metadata(dir).map_err(|err| {
        format!(
            "failed to inspect {label} directory '{}': {err}",
            dir.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "{label} directory '{}' cannot be a symlink",
            dir.display()
        ));
    }
    if !meta.file_type().is_dir() {
        return Err(format!(
            "{label} path '{}' must be a directory",
            dir.display()
        ));
    }
    Ok(())
}

fn validate_pack_dir(dir: &Path) -> Result<(), String> {
    validate_dir_path(dir, "pack")
}

/// Deterministically discover `.jsonl` benchmark suites inside `dir`.
///
/// Fails closed on empty paths, trailing separators, `..` traversal, symlinked
/// directories or ancestors, symlinked/non-regular `.jsonl` entries, empty
/// directories, directories with more than [`MAX_PACK_DIR_ENTRIES`] total
/// entries, or more than [`MAX_PACK_SUITES`] `.jsonl` files.
pub fn discover_suite_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    validate_pack_dir(dir)?;
    let entries = std::fs::read_dir(dir)
        .map_err(|err| format!("failed to read pack directory '{}': {err}", dir.display()))?;

    let mut scanned = 0usize;
    let mut suites: Vec<(String, PathBuf)> = Vec::new();
    for entry_res in entries {
        scanned = scanned.saturating_add(1);
        if scanned > MAX_PACK_DIR_ENTRIES {
            return Err(format!(
                "pack directory '{}' exceeds maximum entry scan limit of {MAX_PACK_DIR_ENTRIES}",
                dir.display()
            ));
        }
        let entry = entry_res
            .map_err(|err| format!("failed to read pack entry in '{}': {err}", dir.display()))?;
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if !file_name.to_ascii_lowercase().ends_with(".jsonl") {
            continue;
        }
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|err| format!("failed to inspect suite entry '{}': {err}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "suite entry '{}' cannot be a symlink",
                path.display()
            ));
        }
        if !meta.file_type().is_file() {
            return Err(format!(
                "suite entry '{}' must be a regular file",
                path.display()
            ));
        }
        if suites.len() >= MAX_PACK_SUITES {
            return Err(format!(
                "pack directory '{}' exceeds maximum limit of {MAX_PACK_SUITES} .jsonl suites",
                dir.display()
            ));
        }
        suites.push((file_name, path));
    }

    if suites.is_empty() {
        return Err(format!(
            "no .jsonl benchmark suites found in '{}'",
            dir.display()
        ));
    }
    suites.sort_by(|a, b| {
        a.0.to_ascii_lowercase()
            .cmp(&b.0.to_ascii_lowercase())
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(suites.into_iter().map(|(_, p)| p).collect())
}

fn validate_trials(trials: u8) -> Result<(), String> {
    if trials == 0 || trials > MAX_BENCH_TRIALS {
        return Err(format!("trials must be in 1..={MAX_BENCH_TRIALS}"));
    }
    Ok(())
}

fn pack_display_name(dir: &Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| dir.display().to_string())
}

fn suite_display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| path.display().to_string())
}

fn preload_pack_suites(dir: &Path) -> Result<Vec<(String, Vec<ExternalBenchTask>)>, String> {
    let paths = discover_suite_files(dir)?;
    let mut loaded = Vec::with_capacity(paths.len());
    for path in &paths {
        let tasks = load_external_bench_file(path)
            .map_err(|err| format!("failed to load '{}': {err}", path.display()))?;
        loaded.push((suite_display_name(path), tasks));
    }
    Ok(loaded)
}

fn preload_pack_suites_filtered(
    dir: &Path,
    filter: &BenchTaskFilter,
) -> Result<Vec<(String, Vec<ExternalBenchTask>)>, String> {
    filter.validate()?;
    let loaded = preload_pack_suites(dir)?;
    if filter.is_empty() {
        return Ok(loaded);
    }
    let mut filtered = Vec::new();
    for (name, tasks) in loaded {
        let matched: Vec<ExternalBenchTask> =
            tasks.into_iter().filter(|t| filter.matches(t)).collect();
        if !matched.is_empty() {
            filtered.push((name, matched));
        }
    }
    if filtered.is_empty() {
        return Err(format!(
            "benchmark task filter matched 0 tasks across pack '{}'",
            dir.display()
        ));
    }
    Ok(filtered)
}

fn build_pack_report(
    pack_name: String,
    execution_mode: BenchExecutionMode,
    trials: u8,
    suites: Vec<LiveBenchReport>,
    mut pooled_trial_latencies: Vec<u64>,
    mut pooled_category_latencies: BTreeMap<String, Vec<u64>>,
) -> BenchPackReport {
    let suite_count = suites.len();
    let mut total_tasks = 0usize;
    let mut overall_pass_at_1_count = 0usize;
    let mut overall_pass_all_count = 0usize;
    let mut total_vision_tokens = 0u64;
    let mut total_safety_blocks = 0u64;
    let mut total_mid_task_steers = 0u64;
    let mut total_transport_errors = 0u64;
    let mut layer_telemetry = BenchLayerTelemetry::default();
    let mut all_results: Vec<LiveBenchTaskResult> = Vec::new();

    for suite in &suites {
        total_tasks = total_tasks.saturating_add(suite.total_tasks);
        overall_pass_at_1_count = overall_pass_at_1_count.saturating_add(suite.pass_at_1_count);
        overall_pass_all_count = overall_pass_all_count.saturating_add(suite.pass_all_count);
        total_vision_tokens = total_vision_tokens.saturating_add(suite.total_vision_tokens);
        total_safety_blocks = total_safety_blocks.saturating_add(suite.safety_blocks);
        total_mid_task_steers = total_mid_task_steers.saturating_add(suite.mid_task_steers);
        total_transport_errors = total_transport_errors.saturating_add(suite.transport_errors);
        layer_telemetry.l2_enabled |= suite.layer_telemetry.l2_enabled;
        layer_telemetry.l3_enabled |= suite.layer_telemetry.l3_enabled;
        layer_telemetry.l1_reflex_executed = layer_telemetry
            .l1_reflex_executed
            .saturating_add(suite.layer_telemetry.l1_reflex_executed);
        layer_telemetry.l2_ril_executed = layer_telemetry
            .l2_ril_executed
            .saturating_add(suite.layer_telemetry.l2_ril_executed);
        layer_telemetry.l3_batch_executed = layer_telemetry
            .l3_batch_executed
            .saturating_add(suite.layer_telemetry.l3_batch_executed);
        layer_telemetry.escalated_l3_unhandled = layer_telemetry
            .escalated_l3_unhandled
            .saturating_add(suite.layer_telemetry.escalated_l3_unhandled);
        all_results.extend(suite.results.iter().cloned());
    }

    let category_breakdown =
        build_breakdown_rows(&all_results, &mut pooled_category_latencies, |r| {
            format!("{:?}", r.category)
        });

    pooled_trial_latencies.sort_unstable();

    let (overall_pass_at_1_pct, overall_pass_all_pct) = if total_tasks == 0 {
        (0.0, 0.0)
    } else {
        (
            (overall_pass_at_1_count as f64 / total_tasks as f64) * 100.0,
            (overall_pass_all_count as f64 / total_tasks as f64) * 100.0,
        )
    };

    BenchPackReport {
        pack_name,
        execution_mode,
        trials,
        suite_count,
        total_tasks,
        overall_pass_at_1_count,
        overall_pass_at_1_pct,
        overall_pass_all_count,
        overall_pass_all_pct,
        p50_latency_us: percentile_us(&pooled_trial_latencies, 50),
        p95_latency_us: percentile_us(&pooled_trial_latencies, 95),
        total_vision_tokens,
        total_safety_blocks,
        total_mid_task_steers,
        total_transport_errors,
        layer_telemetry,
        category_breakdown,
        suites,
    }
}

/// Run all `.jsonl` suites in `dir` using deterministic in-process replay.
pub async fn run_bench_pack_replay(dir: &Path, trials: u8) -> Result<BenchPackReport, String> {
    run_bench_pack_replay_filtered(dir, trials, &BenchTaskFilter::default()).await
}

/// Run `.jsonl` suites in `dir` matching `filter` using deterministic in-process replay.
pub async fn run_bench_pack_replay_filtered(
    dir: &Path,
    trials: u8,
    filter: &BenchTaskFilter,
) -> Result<BenchPackReport, String> {
    validate_trials(trials)?;
    let loaded = preload_pack_suites_filtered(dir, filter)?;
    let mut reports = Vec::with_capacity(loaded.len());
    let mut pooled_latencies = Vec::new();
    let mut pooled_category_latencies: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (name, tasks) in &loaded {
        let (report, latencies) =
            run_external_bench_suite_with_latencies(name, tasks, trials).await;
        pooled_latencies.extend(latencies.all);
        for (cat, lats) in latencies.by_category {
            pooled_category_latencies
                .entry(cat)
                .or_default()
                .extend(lats);
        }
        reports.push(report);
    }
    Ok(build_pack_report(
        pack_display_name(dir),
        BenchExecutionMode::Replay,
        trials,
        reports,
        pooled_latencies,
        pooled_category_latencies,
    ))
}

/// Run all `.jsonl` suites in `dir` against a live 3-layer MCP/L2/L3 stack,
/// pooling a single connected MCP + L2/L3 session across every suite in the pack.
pub async fn run_bench_pack_live_3layer(
    dir: &Path,
    trials: u8,
    config: &BenchLivePlannerConfig,
) -> Result<BenchPackReport, String> {
    run_bench_pack_live_3layer_filtered(dir, trials, config, &BenchTaskFilter::default()).await
}

/// Run `.jsonl` suites in `dir` matching `filter` against a live 3-layer
/// MCP/L2/L3 stack, pooling a single connected MCP + L2/L3 session across every
/// matched suite in the pack.
pub async fn run_bench_pack_live_3layer_filtered(
    dir: &Path,
    trials: u8,
    config: &BenchLivePlannerConfig,
    filter: &BenchTaskFilter,
) -> Result<BenchPackReport, String> {
    validate_trials(trials)?;
    let loaded = preload_pack_suites_filtered(dir, filter)?;
    let session = Live3LayerBenchSession::connect(config).await?;
    let mut reports = Vec::with_capacity(loaded.len());
    let mut pooled_latencies = Vec::new();
    let mut pooled_category_latencies: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (name, tasks) in &loaded {
        let (report, latencies) = session.run_suite_with_latencies(name, tasks, trials).await;
        pooled_latencies.extend(latencies.all);
        for (cat, lats) in latencies.by_category {
            pooled_category_latencies
                .entry(cat)
                .or_default()
                .extend(lats);
        }
        reports.push(report);
    }
    Ok(build_pack_report(
        pack_display_name(dir),
        BenchExecutionMode::LiveMcp,
        trials,
        reports,
        pooled_latencies,
        pooled_category_latencies,
    ))
}

/// Structured baseline diff for a multi-suite [`BenchPackReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchPackBaselineDiff {
    pub baseline_pack_name: String,
    pub current_pack_name: String,
    pub baseline_trials: u8,
    pub current_trials: u8,
    pub pass_at_1_delta_pp: f64,
    pub pass_all_delta_pp: f64,
    pub p50_latency_delta_us: i128,
    pub p95_latency_delta_us: i128,
    pub vision_tokens_delta: i128,
    pub safety_blocks_delta: i128,
    pub transport_errors_delta: i128,
    #[serde(default)]
    pub category_diffs: Vec<CategoryBaselineDiff>,
    #[serde(default)]
    pub added_categories: Vec<String>,
    #[serde(default)]
    pub removed_categories: Vec<String>,
    pub suite_diffs: Vec<BenchBaselineDiff>,
    pub added_suites: Vec<String>,
    pub removed_suites: Vec<String>,
    /// Total tasks belonging to suites in `removed_suites` (0 when no suites were removed).
    #[serde(default)]
    pub removed_suite_task_count: usize,
    pub regressed: bool,
    pub regression_reasons: Vec<String>,
}

impl BenchPackBaselineDiff {
    /// Total removed tasks across both overlapping suites and wholly removed suites.
    #[must_use]
    pub fn total_removed_tasks(&self) -> usize {
        self.suite_diffs
            .iter()
            .map(|s| s.removed_tasks.len())
            .fold(self.removed_suite_task_count, usize::saturating_add)
    }
}

pub(crate) fn validate_pack_invariants(
    pack: &BenchPackReport,
    label: &str,
) -> Result<(), BenchDiffError> {
    if pack.pack_name.trim().is_empty() {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report has empty pack_name"
        )));
    }
    if pack.trials == 0 || pack.trials > MAX_BENCH_TRIALS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report trials {} must be in 1..={MAX_BENCH_TRIALS}",
            pack.trials
        )));
    }
    if pack.suite_count != pack.suites.len() {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report suite_count ({}) does not match suites.len() ({})",
            pack.suite_count,
            pack.suites.len()
        )));
    }
    if pack.suites.is_empty() {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report has no suites"
        )));
    }
    if pack.suites.len() > MAX_PACK_SUITES {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report exceeds maximum limit of {MAX_PACK_SUITES} suites"
        )));
    }
    if !pack.overall_pass_at_1_pct.is_finite()
        || !(0.0..=100.0).contains(&pack.overall_pass_at_1_pct)
    {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_at_1_pct must be finite in 0.0..=100.0"
        )));
    }
    if !pack.overall_pass_all_pct.is_finite() || !(0.0..=100.0).contains(&pack.overall_pass_all_pct)
    {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_all_pct must be finite in 0.0..=100.0"
        )));
    }
    if pack.overall_pass_at_1_count > pack.total_tasks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_at_1_count ({}) exceeds total_tasks ({})",
            pack.overall_pass_at_1_count, pack.total_tasks
        )));
    }
    if pack.overall_pass_all_count > pack.total_tasks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_all_count ({}) exceeds total_tasks ({})",
            pack.overall_pass_all_count, pack.total_tasks
        )));
    }
    if pack.overall_pass_all_count > pack.overall_pass_at_1_count {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_all_count ({}) exceeds overall_pass_at_1_count ({})",
            pack.overall_pass_all_count, pack.overall_pass_at_1_count
        )));
    }
    if pack.p50_latency_us > pack.p95_latency_us {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report p50_latency_us ({}) exceeds p95_latency_us ({})",
            pack.p50_latency_us, pack.p95_latency_us
        )));
    }

    let mut seen_suites = HashSet::with_capacity(pack.suites.len());
    let mut sum_tasks = 0usize;
    let mut sum_pass_at_1 = 0usize;
    let mut sum_pass_all = 0usize;
    let mut sum_vision = 0u64;
    let mut sum_safety = 0u64;
    let mut sum_steers = 0u64;
    let mut sum_transport = 0u64;
    let mut expected_layer = BenchLayerTelemetry::default();
    for suite in &pack.suites {
        validate_report_invariants(suite, label)?;
        if suite.trials != pack.trials {
            return Err(BenchDiffError::InvalidReport(format!(
                "{label} pack suite '{}' trials ({}) does not match pack trials ({})",
                sanitize_markdown_cell(&suite.suite_name),
                suite.trials,
                pack.trials
            )));
        }
        if !seen_suites.insert(suite.suite_name.as_str()) {
            return Err(BenchDiffError::InvalidReport(format!(
                "{label} pack report contains duplicate suite_name '{}'",
                sanitize_markdown_cell(&suite.suite_name)
            )));
        }
        sum_tasks = sum_tasks.saturating_add(suite.total_tasks);
        sum_pass_at_1 = sum_pass_at_1.saturating_add(suite.pass_at_1_count);
        sum_pass_all = sum_pass_all.saturating_add(suite.pass_all_count);
        sum_vision = sum_vision
            .checked_add(suite.total_vision_tokens)
            .ok_or_else(|| {
                BenchDiffError::InvalidReport(format!(
                    "{label} pack report suite vision_tokens sum overflowed u64"
                ))
            })?;
        sum_safety = sum_safety.saturating_add(suite.safety_blocks);
        sum_steers = sum_steers.saturating_add(suite.mid_task_steers);
        sum_transport = sum_transport.saturating_add(suite.transport_errors);
        expected_layer.l2_enabled |= suite.layer_telemetry.l2_enabled;
        expected_layer.l3_enabled |= suite.layer_telemetry.l3_enabled;
        expected_layer.l1_reflex_executed = expected_layer
            .l1_reflex_executed
            .saturating_add(suite.layer_telemetry.l1_reflex_executed);
        expected_layer.l2_ril_executed = expected_layer
            .l2_ril_executed
            .saturating_add(suite.layer_telemetry.l2_ril_executed);
        expected_layer.l3_batch_executed = expected_layer
            .l3_batch_executed
            .saturating_add(suite.layer_telemetry.l3_batch_executed);
        expected_layer.escalated_l3_unhandled = expected_layer
            .escalated_l3_unhandled
            .saturating_add(suite.layer_telemetry.escalated_l3_unhandled);
    }
    if sum_tasks != pack.total_tasks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report total_tasks ({}) does not match sum of suite tasks ({sum_tasks})",
            pack.total_tasks
        )));
    }
    if sum_pass_at_1 != pack.overall_pass_at_1_count {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_at_1_count ({}) does not match sum of suite pass_at_1_count ({sum_pass_at_1})",
            pack.overall_pass_at_1_count
        )));
    }
    if sum_pass_all != pack.overall_pass_all_count {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_all_count ({}) does not match sum of suite pass_all_count ({sum_pass_all})",
            pack.overall_pass_all_count
        )));
    }
    if sum_vision != pack.total_vision_tokens {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report total_vision_tokens ({}) does not match sum of suite vision tokens ({sum_vision})",
            pack.total_vision_tokens
        )));
    }
    if sum_safety != pack.total_safety_blocks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report total_safety_blocks ({}) does not match sum of suite safety blocks ({sum_safety})",
            pack.total_safety_blocks
        )));
    }
    if sum_steers != pack.total_mid_task_steers {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report total_mid_task_steers ({}) does not match sum of suite mid_task_steers ({sum_steers})",
            pack.total_mid_task_steers
        )));
    }
    if sum_transport != pack.total_transport_errors {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report total_transport_errors ({}) does not match sum of suite transport errors ({sum_transport})",
            pack.total_transport_errors
        )));
    }
    let (expected_p1_pct, expected_pall_pct) = if pack.total_tasks == 0 {
        (0.0, 0.0)
    } else {
        (
            (pack.overall_pass_at_1_count as f64 / pack.total_tasks as f64) * 100.0,
            (pack.overall_pass_all_count as f64 / pack.total_tasks as f64) * 100.0,
        )
    };
    if (pack.overall_pass_at_1_pct - expected_p1_pct).abs() > FLOAT_EPS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_at_1_pct ({}) does not match count/total ({expected_p1_pct})",
            pack.overall_pass_at_1_pct
        )));
    }
    if (pack.overall_pass_all_pct - expected_pall_pct).abs() > FLOAT_EPS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report overall_pass_all_pct ({}) does not match count/total ({expected_pall_pct})",
            pack.overall_pass_all_pct
        )));
    }
    if pack.layer_telemetry != BenchLayerTelemetry::default()
        && pack.layer_telemetry != expected_layer
    {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} pack report layer_telemetry does not match sum of suite layer_telemetry"
        )));
    }
    if !pack.category_breakdown.is_empty() {
        let expected_cat_rows = derive_pack_category_rows_from_suites(&pack.suites);
        validate_category_breakdown_rows(
            &pack.category_breakdown,
            &expected_cat_rows,
            pack.total_tasks,
            pack.overall_pass_at_1_count,
            pack.overall_pass_all_count,
            pack.total_vision_tokens,
            &format!("{label} pack"),
        )?;
    }
    Ok(())
}

/// Load and validate a previously exported [`BenchPackReport`] JSON baseline.
pub fn load_bench_pack_report_file(path: &Path) -> Result<BenchPackReport, BenchDiffError> {
    let bytes = read_bounded_baseline_bytes(path)?;
    let pack: BenchPackReport = serde_json::from_slice(&bytes)
        .map_err(|err| BenchDiffError::InvalidJson(err.to_string()))?;
    validate_pack_invariants(&pack, "baseline")?;
    Ok(pack)
}

#[derive(Default)]
struct PackCatAcc {
    total: usize,
    pass_at_1: usize,
    pass_all: usize,
    vision: u64,
    p50s: Vec<u64>,
    p95s: Vec<u64>,
}

fn derive_pack_category_rows_from_suites(suites: &[LiveBenchReport]) -> Vec<BenchBreakdownRow> {
    let mut grouped: BTreeMap<String, PackCatAcc> = BTreeMap::new();
    for suite in suites {
        for row in derive_category_rows_from_report(suite) {
            let entry = grouped.entry(row.label).or_default();
            entry.total = entry.total.saturating_add(row.total_tasks);
            entry.pass_at_1 = entry.pass_at_1.saturating_add(row.pass_at_1_count);
            entry.pass_all = entry.pass_all.saturating_add(row.pass_all_count);
            entry.vision = entry.vision.saturating_add(row.vision_tokens);
        }
        for res in &suite.results {
            let entry = grouped.entry(format!("{:?}", res.category)).or_default();
            entry.p50s.push(res.p50_latency_us);
            entry.p95s.push(res.p95_latency_us);
        }
    }
    grouped
        .into_iter()
        .map(|(label, mut acc)| {
            acc.p50s.sort_unstable();
            acc.p95s.sort_unstable();
            BenchBreakdownRow {
                label,
                total_tasks: acc.total,
                pass_at_1_count: acc.pass_at_1,
                pass_at_1_pct: if acc.total == 0 {
                    0.0
                } else {
                    (acc.pass_at_1 as f64 / acc.total as f64) * 100.0
                },
                pass_all_count: acc.pass_all,
                pass_all_pct: if acc.total == 0 {
                    0.0
                } else {
                    (acc.pass_all as f64 / acc.total as f64) * 100.0
                },
                p50_latency_us: crate::bench_live::percentile_us(&acc.p50s, 50),
                p95_latency_us: crate::bench_live::percentile_us(&acc.p95s, 95),
                vision_tokens: acc.vision,
            }
        })
        .collect()
}

fn pack_has_shared_categories(
    baseline_suites: &[LiveBenchReport],
    current_suites: &[LiveBenchReport],
) -> bool {
    for suites in [baseline_suites, current_suites] {
        let mut seen = HashSet::new();
        for suite in suites {
            for row in derive_category_rows_from_report(suite) {
                if !seen.insert(row.label) {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn derive_pack_category_rows(pack: &BenchPackReport) -> Vec<BenchBreakdownRow> {
    if !pack.category_breakdown.is_empty() {
        return pack.category_breakdown.clone();
    }
    derive_pack_category_rows_from_suites(&pack.suites)
}

/// Compare a fresh [`BenchPackReport`] against a baseline pack report using
/// fail-closed [`RegressionThresholds`].
pub fn compare_bench_pack_reports(
    baseline: &BenchPackReport,
    current: &BenchPackReport,
    thresholds: &RegressionThresholds,
) -> Result<BenchPackBaselineDiff, BenchDiffError> {
    thresholds.validate()?;
    validate_pack_invariants(baseline, "baseline")?;
    validate_pack_invariants(current, "current")?;

    if baseline.trials != current.trials {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "baseline pack trials ({}) != current pack trials ({})",
            baseline.trials, current.trials
        )));
    }

    let base_map: BTreeMap<&str, &LiveBenchReport> = baseline
        .suites
        .iter()
        .map(|s| (s.suite_name.as_str(), s))
        .collect();
    let curr_map: BTreeMap<&str, &LiveBenchReport> = current
        .suites
        .iter()
        .map(|s| (s.suite_name.as_str(), s))
        .collect();

    let mut added_suites = Vec::new();
    let mut removed_suites = Vec::new();
    let mut suite_diffs = Vec::new();

    for name in curr_map.keys() {
        if !base_map.contains_key(name) {
            added_suites.push((*name).to_string());
        }
    }
    let has_shared_categories = pack_has_shared_categories(&baseline.suites, &current.suites);
    let suite_thresholds = RegressionThresholds {
        fail_on_removed_category: false,
        fail_on_removed_suite: false,
        max_category_pass_at_1_drop_pp: if has_shared_categories {
            thresholds.max_category_pass_at_1_drop_pp
        } else {
            None
        },
        max_category_pass_all_drop_pp: if has_shared_categories {
            thresholds.max_category_pass_all_drop_pp
        } else {
            None
        },
        max_category_p95_latency_ratio: if has_shared_categories {
            thresholds.max_category_p95_latency_ratio
        } else {
            None
        },
        max_category_vision_token_increase: if has_shared_categories {
            thresholds.max_category_vision_token_increase
        } else {
            None
        },
        ..thresholds.clone()
    };
    for (name, base_suite) in &base_map {
        if let Some(curr_suite) = curr_map.get(name) {
            suite_diffs.push(compare_bench_reports(
                base_suite,
                curr_suite,
                &suite_thresholds,
            )?);
        } else {
            removed_suites.push((*name).to_string());
        }
    }
    if suite_diffs.is_empty() {
        return Err(BenchDiffError::IncompatibleReports(
            "no overlapping suites between baseline and current pack".to_string(),
        ));
    }

    let pass_at_1_delta_pp = current.overall_pass_at_1_pct - baseline.overall_pass_at_1_pct;
    let pass_all_delta_pp = current.overall_pass_all_pct - baseline.overall_pass_all_pct;
    let p50_latency_delta_us =
        i128::from(current.p50_latency_us) - i128::from(baseline.p50_latency_us);
    let p95_latency_delta_us =
        i128::from(current.p95_latency_us) - i128::from(baseline.p95_latency_us);
    let vision_tokens_delta =
        i128::from(current.total_vision_tokens) - i128::from(baseline.total_vision_tokens);
    let safety_blocks_delta =
        i128::from(current.total_safety_blocks) - i128::from(baseline.total_safety_blocks);
    let transport_errors_delta =
        i128::from(current.total_transport_errors) - i128::from(baseline.total_transport_errors);

    let mut regression_reasons = Vec::new();
    if -pass_at_1_delta_pp > thresholds.max_pass_at_1_drop_pp + FLOAT_EPS {
        regression_reasons.push(format!(
            "pack pass@1 dropped by {:.2}pp (allowed <= {:.2}pp)",
            -pass_at_1_delta_pp, thresholds.max_pass_at_1_drop_pp
        ));
    }
    if -pass_all_delta_pp > thresholds.max_pass_all_drop_pp + FLOAT_EPS {
        regression_reasons.push(format!(
            "pack pass^{} dropped by {:.2}pp (allowed <= {:.2}pp)",
            current.trials, -pass_all_delta_pp, thresholds.max_pass_all_drop_pp
        ));
    }
    if transport_errors_delta > i128::from(thresholds.max_transport_error_increase) {
        regression_reasons.push(format!(
            "pack transport_errors increased by +{transport_errors_delta} (allowed <= +{})",
            thresholds.max_transport_error_increase
        ));
    }
    if vision_tokens_delta > i128::from(thresholds.max_vision_token_increase) {
        regression_reasons.push(format!(
            "pack vision_tokens increased by +{vision_tokens_delta} (allowed <= +{})",
            thresholds.max_vision_token_increase
        ));
    }
    if let Some(max_ratio) = thresholds.max_p95_latency_ratio {
        if baseline.p95_latency_us == 0 && current.p95_latency_us > 0 {
            regression_reasons.push(format!(
                "pack p95 latency regressed from 0us to {}us (max ratio {:.2}x)",
                current.p95_latency_us, max_ratio
            ));
        } else if baseline.p95_latency_us > 0 {
            let ratio = current.p95_latency_us as f64 / baseline.p95_latency_us as f64;
            if ratio > max_ratio + FLOAT_EPS {
                regression_reasons.push(format!(
                    "pack p95 latency ratio {:.2}x ({}us vs {}us) exceeds {:.2}x",
                    ratio, current.p95_latency_us, baseline.p95_latency_us, max_ratio
                ));
            }
        }
    }
    let base_cat_rows = derive_pack_category_rows(baseline);
    let curr_cat_rows = derive_pack_category_rows(current);
    let (category_diffs, added_categories, removed_categories) =
        compute_category_diffs(&base_cat_rows, &curr_cat_rows);
    evaluate_category_regressions(
        &category_diffs,
        &removed_categories,
        thresholds,
        current.trials,
        "pack ",
        &mut regression_reasons,
    );
    if thresholds.fail_on_removed_suite {
        for suite in &removed_suites {
            regression_reasons.push(format!(
                "pack suite {} was removed from benchmark pack",
                sanitize_markdown_cell(suite)
            ));
        }
    }
    let mut removed_suite_task_count = 0usize;
    for suite_name in &removed_suites {
        if let Some(base_suite) = base_map.get(suite_name.as_str()) {
            removed_suite_task_count =
                removed_suite_task_count.saturating_add(base_suite.results.len());
            if thresholds.fail_on_removed_task {
                let mut task_ids: Vec<&str> =
                    base_suite.results.iter().map(|r| r.id.as_str()).collect();
                task_ids.sort_unstable();
                for task_id in task_ids {
                    regression_reasons.push(format!(
                        "suite {}: task {} was removed from benchmark suite",
                        sanitize_markdown_cell(suite_name),
                        sanitize_markdown_cell(task_id)
                    ));
                }
            }
        }
    }

    for sdiff in &suite_diffs {
        if sdiff.regressed {
            for reason in &sdiff.regression_reasons {
                regression_reasons.push(format!(
                    "suite {}: {reason}",
                    sanitize_markdown_cell(&sdiff.current_suite_name)
                ));
            }
        }
    }

    let regressed = !regression_reasons.is_empty();
    Ok(BenchPackBaselineDiff {
        baseline_pack_name: baseline.pack_name.clone(),
        current_pack_name: current.pack_name.clone(),
        baseline_trials: baseline.trials,
        current_trials: current.trials,
        pass_at_1_delta_pp,
        pass_all_delta_pp,
        p50_latency_delta_us,
        p95_latency_delta_us,
        vision_tokens_delta,
        safety_blocks_delta,
        transport_errors_delta,
        category_diffs,
        added_categories,
        removed_categories,
        suite_diffs,
        added_suites,
        removed_suites,
        removed_suite_task_count,
        regressed,
        regression_reasons,
    })
}

/// Render a sanitized Markdown summary section for a [`BenchPackBaselineDiff`].
pub fn render_pack_baseline_diff_markdown(diff: &BenchPackBaselineDiff) -> String {
    let mut out = String::new();
    let status = if diff.regressed { "REGRESSION" } else { "PASS" };
    let _ = writeln!(out, "## Pack Baseline Regression Diff\n");
    let _ = writeln!(out, "- **Status:** `{status}`");
    let _ = writeln!(
        out,
        "- **Baseline -> Current:** `{}` -> `{}`",
        sanitize_markdown_cell(&diff.baseline_pack_name),
        sanitize_markdown_cell(&diff.current_pack_name)
    );
    let _ = writeln!(out, "- **Trials:** {}\n", diff.current_trials);
    let _ = writeln!(out, "| Metric | Delta |");
    let _ = writeln!(out, "| --- | ---: |");
    let _ = writeln!(out, "| Pass@1 | {:+.2}pp |", diff.pass_at_1_delta_pp);
    let _ = writeln!(
        out,
        "| Pass^{} | {:+.2}pp |",
        diff.current_trials, diff.pass_all_delta_pp
    );
    let _ = writeln!(out, "| p50 Latency | {:+}us |", diff.p50_latency_delta_us);
    let _ = writeln!(out, "| p95 Latency | {:+}us |", diff.p95_latency_delta_us);
    let _ = writeln!(out, "| Vision Tokens | {:+} |", diff.vision_tokens_delta);
    let _ = writeln!(out, "| Safety Blocks | {:+} |", diff.safety_blocks_delta);
    let _ = writeln!(
        out,
        "| Transport Errors | {:+} |",
        diff.transport_errors_delta
    );

    append_category_diffs_markdown(
        &mut out,
        diff.current_trials,
        &diff.category_diffs,
        &diff.added_categories,
        &diff.removed_categories,
    );

    if !diff.suite_diffs.is_empty() {
        let _ = writeln!(out, "\n### Per-Suite Deltas\n");
        let _ = writeln!(
            out,
            "| Suite | Pass@1 Delta | Pass^{} Delta | p95 Delta | Status |",
            diff.current_trials
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | --- |");
        for sdiff in &diff.suite_diffs {
            let s_status = if sdiff.regressed {
                "REGRESSION"
            } else {
                "PASS"
            };
            let _ = writeln!(
                out,
                "| {} | {:+.2}pp | {:+.2}pp | {:+}us | {s_status} |",
                sanitize_markdown_cell(&sdiff.current_suite_name),
                sdiff.pass_at_1_delta_pp,
                sdiff.pass_all_delta_pp,
                sdiff.p95_latency_delta_us,
            );
        }
    }

    if !diff.added_suites.is_empty() {
        let _ = writeln!(out, "\n### Added Suites\n");
        for name in &diff.added_suites {
            let _ = writeln!(out, "- `{}`", sanitize_markdown_cell(name));
        }
    }
    if !diff.removed_suites.is_empty() {
        let _ = writeln!(out, "\n### Removed Suites\n");
        for name in &diff.removed_suites {
            let _ = writeln!(out, "- `{}`", sanitize_markdown_cell(name));
        }
    }
    if !diff.regression_reasons.is_empty() {
        let _ = writeln!(out, "\n### Regression Reasons\n");
        for reason in &diff.regression_reasons {
            let _ = writeln!(out, "- {}", sanitize_markdown_cell(reason));
        }
    }
    out
}

/// Render a sanitized multi-suite Skydive Index leaderboard Markdown report.
pub fn render_pack_markdown(pack: &BenchPackReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Jarvis Skydive Index Multi-Suite Report\n");
    let _ = writeln!(
        out,
        "- **Pack:** `{}`",
        sanitize_markdown_cell(&pack.pack_name)
    );
    let _ = writeln!(
        out,
        "- **Execution Mode:** `{}`",
        pack.execution_mode.as_str()
    );
    let _ = writeln!(out, "- **Trials:** {}", pack.trials);
    let _ = writeln!(
        out,
        "- **Suites / Tasks:** {} suites ({} tasks total)\n",
        pack.suite_count, pack.total_tasks
    );

    let _ = writeln!(
        out,
        "| Suite / Agent | Tasks | Pass@1 | Pass^{} | p50 | p95 | Vision Tokens | Steers | Transport Errors |",
        pack.trials
    );
    let _ = writeln!(
        out,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );

    for suite in &pack.suites {
        let _ = writeln!(
            out,
            "| {} | {} | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {}us | {}us | {} | {} | {} |",
            sanitize_markdown_cell(&suite.suite_name),
            suite.total_tasks,
            suite.pass_at_1_pct,
            suite.pass_at_1_count,
            suite.total_tasks,
            suite.pass_all_pct,
            suite.pass_all_count,
            suite.total_tasks,
            suite.p50_latency_us,
            suite.p95_latency_us,
            suite.total_vision_tokens,
            suite.mid_task_steers,
            suite.transport_errors,
        );
    }

    let _ = writeln!(
        out,
        "| **Combined Pack** | **{}** | **{:.1}% ({}/{})** | **{:.1}% ({}/{})** | **{}us** | **{}us** | **{}** | **{}** | **{}** |",
        pack.total_tasks,
        pack.overall_pass_at_1_pct,
        pack.overall_pass_at_1_count,
        pack.total_tasks,
        pack.overall_pass_all_pct,
        pack.overall_pass_all_count,
        pack.total_tasks,
        pack.p50_latency_us,
        pack.p95_latency_us,
        pack.total_vision_tokens,
        pack.total_mid_task_steers,
        pack.total_transport_errors,
    );
    let _ = writeln!(
        out,
        "| Skydive (OpenAI) *(ref)* | 15 | 46.7% | 33.3% (Pass^3) | 2.16s/step | - | High (screenshots) | - | - |"
    );
    let _ = writeln!(
        out,
        "| FlashCUA *(ref)* | 15 | 46.7% | 26.7% (Pass^3) | 0.94s/step | - | High (screenshots) | - | - |"
    );

    let _ = writeln!(out, "\n### 3-Layer Routing Telemetry\n");
    let _ = writeln!(out, "| Metric | Value |");
    let _ = writeln!(out, "| --- | ---: |");
    let _ = writeln!(
        out,
        "| L1 Reflex Executed | {} |",
        pack.layer_telemetry.l1_reflex_executed
    );
    let _ = writeln!(
        out,
        "| L2 RIL Steps Executed (enabled={}) | {} |",
        pack.layer_telemetry.l2_enabled, pack.layer_telemetry.l2_ril_executed
    );
    let _ = writeln!(
        out,
        "| L3 Batch Turns Executed (enabled={}) | {} |",
        pack.layer_telemetry.l3_enabled, pack.layer_telemetry.l3_batch_executed
    );
    let _ = writeln!(
        out,
        "| L3 Escalated (Unhandled) | {} |",
        pack.layer_telemetry.escalated_l3_unhandled
    );
    let _ = writeln!(out, "| Vision Tokens | {} |", pack.total_vision_tokens);
    let _ = writeln!(out, "| Safety Blocks | {} |", pack.total_safety_blocks);
    let _ = writeln!(out, "| Mid-Task Steers | {} |", pack.total_mid_task_steers);
    let _ = writeln!(
        out,
        "| Transport Errors | {} |",
        pack.total_transport_errors
    );

    if !pack.category_breakdown.is_empty() {
        let _ = writeln!(out, "\n### Category Breakdown\n");
        let _ = writeln!(
            out,
            "| Category | Tasks | Pass@1 | Pass^{} | p50 (us) | p95 (us) | Vision Tokens |",
            pack.trials
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
        for row in &pack.category_breakdown {
            let _ = writeln!(
                out,
                "| {} | {} | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {} | {} | {} |",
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
            );
        }
    }
    out
}

/// Export a [`BenchPackReport`] atomically as JSON or Markdown.
pub fn export_bench_pack_report(
    pack: &BenchPackReport,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    export_bench_pack_report_with_diff(pack, None, path, format)
}

/// Export a [`BenchPackReport`] (optionally appending a Markdown baseline diff
/// section) atomically as JSON or Markdown.
pub fn export_bench_pack_report_with_diff(
    pack: &BenchPackReport,
    diff: Option<&BenchPackBaselineDiff>,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    let payload = match format {
        BenchReportFormat::Json => serde_json::to_string_pretty(pack)
            .map_err(|err| format!("failed to serialize benchmark pack report as JSON: {err}"))?,
        BenchReportFormat::Markdown => {
            let mut md = render_pack_markdown(pack);
            if let Some(diff) = diff {
                md.push('\n');
                md.push_str(&render_pack_baseline_diff_markdown(diff));
            }
            md
        }
    };
    write_atomic_export_file(path, payload.as_bytes())
}

/// Export a standalone [`BenchPackBaselineDiff`] atomically as JSON or Markdown.
pub fn export_pack_baseline_diff(
    diff: &BenchPackBaselineDiff,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    let payload = match format {
        BenchReportFormat::Json => serde_json::to_string_pretty(diff)
            .map_err(|err| format!("failed to serialize pack baseline diff as JSON: {err}"))?,
        BenchReportFormat::Markdown => render_pack_baseline_diff_markdown(diff),
    };
    write_atomic_export_file(path, payload.as_bytes())
}

/// Result of an offline comparison between two exported benchmark artifacts
/// (either two single-suite [`LiveBenchReport`] files or two [`BenchPackReport`]
/// files).
///
/// Note: Serializing `OfflineBenchDiff` directly emits an `artifact_kind` tag,
/// whereas the CLI `--bench-diff --json` / `--diff-out` surface serializes the
/// inner [`BenchBaselineDiff`] or [`BenchPackBaselineDiff`] directly so output
/// stays 1:1 schema-compatible with `--bench-live`/`--bench-pack --diff-out`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "artifact_kind", rename_all = "snake_case")]
pub enum OfflineBenchDiff {
    Suite(Box<BenchBaselineDiff>),
    Pack(Box<BenchPackBaselineDiff>),
}

impl OfflineBenchDiff {
    /// Whether the compared run regressed under the active thresholds.
    #[must_use]
    pub fn is_regressed(&self) -> bool {
        match self {
            Self::Suite(d) => d.regressed,
            Self::Pack(d) => d.regressed,
        }
    }

    /// Human-readable regression failure reasons (empty when passing).
    #[must_use]
    pub fn regression_reasons(&self) -> &[String] {
        match self {
            Self::Suite(d) => &d.regression_reasons,
            Self::Pack(d) => &d.regression_reasons,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BenchArtifactKind {
    Suite,
    Pack,
}

impl BenchArtifactKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Suite => "single-suite",
            Self::Pack => "benchmark pack",
        }
    }
}

pub(crate) fn parse_and_classify_bench_artifact(
    bytes: &[u8],
    label: &str,
) -> Result<(BenchArtifactKind, serde_json::Value), BenchDiffError> {
    let val: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|err| BenchDiffError::InvalidJson(format!("{label} report JSON: {err}")))?;
    let Some(obj) = val.as_object() else {
        return Err(BenchDiffError::InvalidJson(format!(
            "{label} benchmark report artifact must be a JSON object"
        )));
    };
    let is_pack = obj.contains_key("pack_name") && obj.contains_key("suites");
    let is_suite = obj.contains_key("suite_name") && obj.contains_key("results");
    match (is_suite, is_pack) {
        (true, false) => Ok((BenchArtifactKind::Suite, val)),
        (false, true) => Ok((BenchArtifactKind::Pack, val)),
        (true, true) => Err(BenchDiffError::InvalidJson(format!(
            "ambiguous {label} benchmark report artifact (contains both single-suite and pack fields)"
        ))),
        (false, false) => Err(BenchDiffError::InvalidJson(format!(
            "unrecognized {label} benchmark report artifact (expected LiveBenchReport or BenchPackReport)"
        ))),
    }
}

/// Compare two previously exported benchmark JSON artifacts (`baseline_path` vs
/// `current_path`) offline, auto-detecting whether the pair consists of two
/// [`LiveBenchReport`] files or two [`BenchPackReport`] files.
///
/// Reads each file once via hardened bounded I/O (`O_NOFOLLOW | O_NONBLOCK`,
/// TOCTOU `fstat` verification on Unix, and [`crate::bench_diff::MAX_BASELINE_REPORT_BYTES`]
/// size cap), parses each JSON payload once, and fails closed on mismatched
/// artifact kinds, invalid thresholds, or violated report invariants.
pub fn compare_bench_artifact_files(
    baseline_path: &Path,
    current_path: &Path,
    thresholds: &RegressionThresholds,
) -> Result<OfflineBenchDiff, BenchDiffError> {
    thresholds.validate()?;
    let base_bytes = read_bounded_report_bytes(baseline_path, "baseline")?;
    let curr_bytes = read_bounded_report_bytes(current_path, "current")?;

    let (base_kind, base_val) = parse_and_classify_bench_artifact(&base_bytes, "baseline")?;
    let (curr_kind, curr_val) = parse_and_classify_bench_artifact(&curr_bytes, "current")?;
    if base_kind != curr_kind {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "cannot compare baseline ({}) report against current ({}) report",
            base_kind.as_str(),
            curr_kind.as_str()
        )));
    }

    match base_kind {
        BenchArtifactKind::Suite => {
            if thresholds.fail_on_removed_suite {
                return Err(BenchDiffError::InvalidThreshold(
                    "fail_on_removed_suite is only valid for benchmark pack reports".to_string(),
                ));
            }
            let base: LiveBenchReport = serde_json::from_value(base_val)
                .map_err(|err| BenchDiffError::InvalidJson(format!("baseline report: {err}")))?;
            let curr: LiveBenchReport = serde_json::from_value(curr_val)
                .map_err(|err| BenchDiffError::InvalidJson(format!("current report: {err}")))?;
            let diff = compare_bench_reports(&base, &curr, thresholds)?;
            Ok(OfflineBenchDiff::Suite(Box::new(diff)))
        }
        BenchArtifactKind::Pack => {
            let base: BenchPackReport = serde_json::from_value(base_val)
                .map_err(|err| BenchDiffError::InvalidJson(format!("baseline report: {err}")))?;
            let curr: BenchPackReport = serde_json::from_value(curr_val)
                .map_err(|err| BenchDiffError::InvalidJson(format!("current report: {err}")))?;
            let diff = compare_bench_pack_reports(&base, &curr, thresholds)?;
            Ok(OfflineBenchDiff::Pack(Box::new(diff)))
        }
    }
}
