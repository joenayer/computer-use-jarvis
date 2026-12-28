//! Multi-suite Skydive Index benchmark pack runner (`--bench-pack <dir>`).
//!
//! Deterministically discovers `.jsonl` benchmark suites inside a directory
//! (failing closed on path traversal, trailing separators, symlinks,
//! non-regular entries, empty packs, or oversized directories), preloads and
//! validates every suite before execution, executes via replay or live 3-layer
//! MCP, pools raw trial latencies for accurate Skydive Index percentiles, and
//! exports sanitized JSON or Markdown leaderboard reports atomically.

use crate::bench_live::{
    BenchExecutionMode, BenchLivePlannerConfig, BenchReportFormat, ExternalBenchTask,
    LiveBenchReport, MAX_BENCH_TRIALS, load_external_bench_file, percentile_us,
    run_external_bench_suite_live_3layer_with_latencies, run_external_bench_suite_with_latencies,
    sanitize_markdown_cell, write_atomic_export_file,
};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

/// Hard cap on `.jsonl` suite files discovered inside a single pack directory.
pub const MAX_PACK_SUITES: usize = 32;

/// Hard cap on total directory entries scanned inside a pack directory.
pub const MAX_PACK_DIR_ENTRIES: usize = 1_024;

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
    pub suites: Vec<LiveBenchReport>,
}

fn validate_pack_dir(dir: &Path) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err("pack directory path cannot be empty".to_string());
    }
    let raw = dir.as_os_str().to_string_lossy();
    if raw.contains('\0') {
        return Err("pack directory path cannot contain NUL bytes".to_string());
    }
    if raw.ends_with('/') || raw.ends_with('\\') {
        return Err("pack directory path cannot end with a directory separator".to_string());
    }
    if dir.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(
            "pack directory path cannot contain parent directory traversal ('..')".to_string(),
        );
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
                        "pack directory '{}' is not accessible: {err}",
                        prefix.display()
                    )
                })?;
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "pack directory or ancestor '{}' cannot be a symlink",
                        prefix.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!(
                        "pack directory path '{}' is not a directory",
                        prefix.display()
                    ));
                }
            }
            Component::ParentDir => {
                return Err(
                    "pack directory path cannot contain parent directory traversal ('..')"
                        .to_string(),
                );
            }
        }
    }

    let meta = std::fs::symlink_metadata(dir).map_err(|err| {
        format!(
            "failed to inspect pack directory '{}': {err}",
            dir.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "pack directory '{}' cannot be a symlink",
            dir.display()
        ));
    }
    if !meta.file_type().is_dir() {
        return Err(format!("pack path '{}' must be a directory", dir.display()));
    }
    Ok(())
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

fn build_pack_report(
    pack_name: String,
    execution_mode: BenchExecutionMode,
    trials: u8,
    suites: Vec<LiveBenchReport>,
    mut pooled_trial_latencies: Vec<u64>,
) -> BenchPackReport {
    let suite_count = suites.len();
    let mut total_tasks = 0usize;
    let mut overall_pass_at_1_count = 0usize;
    let mut overall_pass_all_count = 0usize;
    let mut total_vision_tokens = 0u64;
    let mut total_safety_blocks = 0u64;
    let mut total_mid_task_steers = 0u64;
    let mut total_transport_errors = 0u64;

    for suite in &suites {
        total_tasks = total_tasks.saturating_add(suite.total_tasks);
        overall_pass_at_1_count = overall_pass_at_1_count.saturating_add(suite.pass_at_1_count);
        overall_pass_all_count = overall_pass_all_count.saturating_add(suite.pass_all_count);
        total_vision_tokens = total_vision_tokens.saturating_add(suite.total_vision_tokens);
        total_safety_blocks = total_safety_blocks.saturating_add(suite.safety_blocks);
        total_mid_task_steers = total_mid_task_steers.saturating_add(suite.mid_task_steers);
        total_transport_errors = total_transport_errors.saturating_add(suite.transport_errors);
    }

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
        suites,
    }
}

/// Run all `.jsonl` suites in `dir` using deterministic in-process replay.
pub async fn run_bench_pack_replay(dir: &Path, trials: u8) -> Result<BenchPackReport, String> {
    validate_trials(trials)?;
    let loaded = preload_pack_suites(dir)?;
    let mut reports = Vec::with_capacity(loaded.len());
    let mut pooled_latencies = Vec::new();
    for (name, tasks) in &loaded {
        let (report, latencies) =
            run_external_bench_suite_with_latencies(name, tasks, trials).await;
        pooled_latencies.extend(latencies);
        reports.push(report);
    }
    Ok(build_pack_report(
        pack_display_name(dir),
        BenchExecutionMode::Replay,
        trials,
        reports,
        pooled_latencies,
    ))
}

/// Run all `.jsonl` suites in `dir` against a live 3-layer MCP/L2/L3 stack.
pub async fn run_bench_pack_live_3layer(
    dir: &Path,
    trials: u8,
    config: &BenchLivePlannerConfig,
) -> Result<BenchPackReport, String> {
    validate_trials(trials)?;
    let loaded = preload_pack_suites(dir)?;
    let mut reports = Vec::with_capacity(loaded.len());
    let mut pooled_latencies = Vec::new();
    for (name, tasks) in &loaded {
        let (report, latencies) =
            run_external_bench_suite_live_3layer_with_latencies(name, tasks, trials, config)
                .await?;
        pooled_latencies.extend(latencies);
        reports.push(report);
    }
    Ok(build_pack_report(
        pack_display_name(dir),
        BenchExecutionMode::LiveMcp,
        trials,
        reports,
        pooled_latencies,
    ))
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
    out
}

/// Export a [`BenchPackReport`] atomically as JSON or Markdown.
pub fn export_bench_pack_report(
    pack: &BenchPackReport,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    let payload = match format {
        BenchReportFormat::Json => serde_json::to_string_pretty(pack)
            .map_err(|err| format!("failed to serialize benchmark pack report as JSON: {err}"))?,
        BenchReportFormat::Markdown => render_pack_markdown(pack),
    };
    write_atomic_export_file(path, payload.as_bytes())
}
