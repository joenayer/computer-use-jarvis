//! Multi-run benchmark trend and flake analyzer (`--bench-trend`).
//!
//! Reads a time-ordered series of 2..=[`MAX_TREND_REPORTS`] previously exported
//! benchmark JSON artifacts (either all [`LiveBenchReport`] or all
//! [`BenchPackReport`]) via hardened single-open bounded I/O, validates report
//! invariants and trial consistency, tracks headline metric progression
//! (first -> latest delta + min/max bounds), detects per-task flakiness (pass^k
//! flips across runs), and renders sanitized JSON or Markdown reports.

use crate::bench_diff::{BenchDiffError, read_bounded_report_bytes, validate_report_invariants};
use crate::bench_live::{
    BenchLiveError, BenchReportFormat, LiveBenchReport, sanitize_markdown_cell,
    write_atomic_export_file,
};
use crate::bench_pack::{
    BenchArtifactKind, BenchPackReport, parse_and_classify_bench_artifact, validate_pack_invariants,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Maximum number of benchmark report artifacts accepted in a single trend run.
pub const MAX_TREND_REPORTS: usize = 64;

/// Maximum number of unique tasks tracked across all reports in a trend analysis.
pub const MAX_TREND_UNIQUE_TASKS: usize = 10_000;

/// Maximum number of directory entries scanned when discovering trend reports.
pub const MAX_TREND_DIR_SCAN: usize = 1_024;

/// Floating-point tolerance for trend drift threshold comparisons.
pub const TREND_FLOAT_EPS: f64 = 1e-6;

/// Optional trend-level drift and flake quality gates evaluated over a [`BenchTrendReport`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrendGateThresholds {
    #[serde(default)]
    pub max_flaky_tasks: Option<usize>,
    #[serde(default)]
    pub max_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_p95_ratio: Option<f64>,
}

impl TrendGateThresholds {
    /// Validate that all configured trend gate thresholds are finite and within valid bounds.
    pub fn validate(&self) -> Result<(), BenchDiffError> {
        if let Some(pp) = self.max_pass_at_1_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_pass_at_1_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        if let Some(pp) = self.max_pass_all_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_pass_all_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        if let Some(ratio) = self.max_p95_ratio
            && (!ratio.is_finite() || ratio < 1.0)
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_p95_ratio must be finite and >= 1.0 (got {ratio})"
            )));
        }
        Ok(())
    }
}

/// Discover `.json` benchmark report files inside `dir` in deterministic ascending
/// filename order, optionally keeping only the trailing `last` (`2..=MAX_TREND_REPORTS`)
/// entries. Fails closed on symlinks, non-directories, scan-cap overflow, or `< 2` / `> 64`
/// selected files.
pub fn discover_trend_report_files(
    dir: &Path,
    last: Option<usize>,
) -> Result<Vec<PathBuf>, BenchDiffError> {
    if let Some(n) = last
        && !(2..=MAX_TREND_REPORTS).contains(&n)
    {
        return Err(BenchDiffError::InvalidThreshold(format!(
            "--last must be between 2 and {MAX_TREND_REPORTS} (got {n})"
        )));
    }
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|err| BenchDiffError::Io(format!("cannot stat trend dir: {err}")))?;
    if meta.file_type().is_symlink() {
        return Err(BenchDiffError::Io(
            "trend report directory must not be a symlink".to_string(),
        ));
    }
    if !meta.is_dir() {
        return Err(BenchDiffError::Io(
            "trend report path must be a directory".to_string(),
        ));
    }

    let entries = std::fs::read_dir(dir)
        .map_err(|err| BenchDiffError::Io(format!("cannot read trend dir: {err}")))?;
    let mut json_files: Vec<(std::ffi::OsString, PathBuf)> = Vec::new();
    let mut scanned = 0usize;
    for entry_res in entries {
        scanned = scanned.saturating_add(1);
        if scanned > MAX_TREND_DIR_SCAN {
            return Err(BenchDiffError::IncompatibleReports(format!(
                "trend directory exceeds maximum entry scan cap ({MAX_TREND_DIR_SCAN})"
            )));
        }
        let entry = entry_res
            .map_err(|err| BenchDiffError::Io(format!("cannot read trend dir entry: {err}")))?;
        let path = entry.path();
        let file_name = entry.file_name();
        let is_json = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
        if !is_json {
            continue;
        }
        let entry_meta = std::fs::symlink_metadata(&path)
            .map_err(|err| BenchDiffError::Io(format!("cannot stat trend file: {err}")))?;
        if entry_meta.file_type().is_symlink() {
            return Err(BenchDiffError::Io(
                "trend report directory contains a symlinked .json file".to_string(),
            ));
        }
        if !entry_meta.is_file() {
            continue;
        }
        json_files.push((file_name, path));
    }

    json_files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut paths: Vec<PathBuf> = json_files.into_iter().map(|(_, p)| p).collect();
    if let Some(n) = last
        && paths.len() > n
    {
        paths = paths.split_off(paths.len() - n);
    }
    if paths.len() < 2 {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "trend directory requires at least 2 .json report files (found {})",
            paths.len()
        )));
    }
    if paths.len() > MAX_TREND_REPORTS {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "trend directory has {} .json files, exceeding max {MAX_TREND_REPORTS} (use --last N)",
            paths.len()
        )));
    }
    Ok(paths)
}

/// Evaluate configured [`TrendGateThresholds`] against a [`BenchTrendReport`],
/// returning a list of violation descriptions (empty when all gates pass).
pub fn evaluate_bench_trend_gates(
    report: &BenchTrendReport,
    gates: &TrendGateThresholds,
) -> Result<Vec<String>, BenchDiffError> {
    gates.validate()?;
    if report.points.len() < 2 {
        return Err(BenchDiffError::IncompatibleReports(
            "trend report must contain at least 2 points".to_string(),
        ));
    }
    let mut violations = Vec::new();
    if let Some(limit) = gates.max_flaky_tasks
        && report.flaky_tasks.len() > limit
    {
        violations.push(format!(
            "flaky task count {} exceeds max_flaky_tasks ({limit})",
            report.flaky_tasks.len()
        ));
    }
    if let Some(limit) = gates.max_pass_at_1_drop_pp
        && report.pass_at_1_delta_pp < -(limit + TREND_FLOAT_EPS)
    {
        violations.push(format!(
            "Pass@1 dropped {:+.1}pp across {} runs (max allowed drop -{limit:.1}pp)",
            report.pass_at_1_delta_pp, report.run_count
        ));
    }
    if let Some(limit) = gates.max_pass_all_drop_pp
        && report.pass_all_delta_pp < -(limit + TREND_FLOAT_EPS)
    {
        violations.push(format!(
            "Pass^{} dropped {:+.1}pp across {} runs (max allowed drop -{limit:.1}pp)",
            report.trials, report.pass_all_delta_pp, report.run_count
        ));
    }
    if let Some(limit) = gates.max_p95_ratio {
        let first_p95 = report.points[0].p95_latency_us;
        let last_p95 = report.points[report.points.len() - 1].p95_latency_us;
        if first_p95 == 0 {
            if last_p95 > 0 {
                violations.push(format!(
                    "p95 latency rose from 0us to {last_p95}us (exceeds max_p95_ratio {limit:.2}x)"
                ));
            }
        } else {
            let ratio = last_p95 as f64 / first_p95 as f64;
            if ratio > limit + TREND_FLOAT_EPS {
                violations.push(format!(
                    "p95 latency ratio {ratio:.2}x ({first_p95}us -> {last_p95}us) exceeds max_p95_ratio ({limit:.2}x)"
                ));
            }
        }
    }
    Ok(violations)
}

/// Homogeneous artifact kind of a benchmark trend series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrendArtifactKind {
    Suite,
    Pack,
}

impl TrendArtifactKind {
    /// Human-readable label for summaries and Markdown headers.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Suite => "single-suite",
            Self::Pack => "benchmark pack",
        }
    }
}

/// Single time-ordered run point in a [`BenchTrendReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchTrendPoint {
    pub index: usize,
    pub label: String,
    pub total_tasks: usize,
    pub pass_at_1_pct: f64,
    pub pass_all_pct: f64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub total_vision_tokens: u64,
    pub total_transport_errors: u64,
}

/// Per-task flakiness summary across a multi-run trend series.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlakyTaskSummary {
    pub task_id: String,
    pub runs_observed: usize,
    pub pass_at_1_runs: usize,
    pub pass_all_runs: usize,
    pub flips: usize,
}

/// Aggregated multi-run benchmark trend and flakiness report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchTrendReport {
    pub artifact_kind: TrendArtifactKind,
    pub run_count: usize,
    pub trials: u8,
    pub points: Vec<BenchTrendPoint>,
    pub pass_at_1_delta_pp: f64,
    pub pass_all_delta_pp: f64,
    pub p50_latency_delta_us: i64,
    pub p95_latency_delta_us: i64,
    pub vision_tokens_delta: i64,
    pub transport_errors_delta: i64,
    pub min_pass_at_1_pct: f64,
    pub max_pass_at_1_pct: f64,
    pub min_p95_latency_us: u64,
    pub max_p95_latency_us: u64,
    pub flaky_tasks: Vec<FlakyTaskSummary>,
}

struct TaskFlakeAcc {
    runs_observed: usize,
    pass_at_1_runs: usize,
    pass_all_runs: usize,
    flips: usize,
    last_pass_all: Option<bool>,
}

impl TaskFlakeAcc {
    fn record(&mut self, pass_at_1: bool, pass_all: bool) {
        self.runs_observed = self.runs_observed.saturating_add(1);
        if pass_at_1 {
            self.pass_at_1_runs = self.pass_at_1_runs.saturating_add(1);
        }
        if pass_all {
            self.pass_all_runs = self.pass_all_runs.saturating_add(1);
        }
        if let Some(prev) = self.last_pass_all
            && prev != pass_all
        {
            self.flips = self.flips.saturating_add(1);
        }
        self.last_pass_all = Some(pass_all);
    }
}

fn saturating_u64_delta(current: u64, baseline: u64) -> i64 {
    if current >= baseline {
        i64::try_from(current - baseline).unwrap_or(i64::MAX)
    } else {
        let diff = baseline - current;
        i64::try_from(diff).map_or(i64::MIN, |d| -d)
    }
}

fn display_label_for_path(path: &Path, idx: usize) -> String {
    path.file_stem()
        .or_else(|| path.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("run_{idx}"))
}

/// Analyze a time-ordered series of 2..=[`MAX_TREND_REPORTS`] exported benchmark
/// JSON artifacts (`LiveBenchReport` or `BenchPackReport`), computing headline
/// metric progression and per-task flakiness across runs.
pub fn analyze_bench_trend_files(paths: &[&Path]) -> Result<BenchTrendReport, BenchDiffError> {
    if paths.len() < 2 {
        return Err(BenchDiffError::IncompatibleReports(
            "benchmark trend requires at least 2 report artifacts".to_string(),
        ));
    }
    if paths.len() > MAX_TREND_REPORTS {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "benchmark trend supports at most {MAX_TREND_REPORTS} report artifacts (got {})",
            paths.len()
        )));
    }

    let mut expected_kind: Option<BenchArtifactKind> = None;
    let mut expected_trials: Option<u8> = None;
    let mut points = Vec::with_capacity(paths.len());
    let mut task_history: BTreeMap<(Option<String>, String), TaskFlakeAcc> = BTreeMap::new();

    for (idx, path) in paths.iter().enumerate() {
        let label = format!("trend[{idx}]");
        let bytes = read_bounded_report_bytes(path, &label)?;
        let (kind, val) = parse_and_classify_bench_artifact(&bytes, &label)?;

        match expected_kind {
            None => expected_kind = Some(kind),
            Some(first_kind) if first_kind != kind => {
                return Err(BenchDiffError::IncompatibleReports(format!(
                    "cannot mix {} report (trend[0]) with {} report ({label})",
                    first_kind.as_str(),
                    kind.as_str()
                )));
            }
            Some(_) => {}
        }

        let point_label = display_label_for_path(path, idx);
        match kind {
            BenchArtifactKind::Suite => {
                let report: LiveBenchReport = serde_json::from_value(val).map_err(|err| {
                    BenchDiffError::InvalidJson(format!("{label} suite report: {err}"))
                })?;
                validate_report_invariants(&report, &label)?;
                match expected_trials {
                    None => expected_trials = Some(report.trials),
                    Some(t) if t != report.trials => {
                        return Err(BenchDiffError::IncompatibleReports(format!(
                            "trial count mismatch in {label}: expected {t}, got {}",
                            report.trials
                        )));
                    }
                    Some(_) => {}
                }
                for r in &report.results {
                    let key = (None, r.id.clone());
                    if !task_history.contains_key(&key)
                        && task_history.len() >= MAX_TREND_UNIQUE_TASKS
                    {
                        return Err(BenchDiffError::IncompatibleReports(format!(
                            "benchmark trend exceeds maximum unique task cap ({MAX_TREND_UNIQUE_TASKS})"
                        )));
                    }
                    task_history
                        .entry(key)
                        .or_insert(TaskFlakeAcc {
                            runs_observed: 0,
                            pass_at_1_runs: 0,
                            pass_all_runs: 0,
                            flips: 0,
                            last_pass_all: None,
                        })
                        .record(r.pass_at_1, r.pass_all);
                }
                points.push(BenchTrendPoint {
                    index: idx,
                    label: point_label,
                    total_tasks: report.total_tasks,
                    pass_at_1_pct: report.pass_at_1_pct,
                    pass_all_pct: report.pass_all_pct,
                    p50_latency_us: report.p50_latency_us,
                    p95_latency_us: report.p95_latency_us,
                    total_vision_tokens: report.total_vision_tokens,
                    total_transport_errors: report.transport_errors,
                });
            }
            BenchArtifactKind::Pack => {
                let pack: BenchPackReport = serde_json::from_value(val).map_err(|err| {
                    BenchDiffError::InvalidJson(format!("{label} pack report: {err}"))
                })?;
                validate_pack_invariants(&pack, &label)?;
                match expected_trials {
                    None => expected_trials = Some(pack.trials),
                    Some(t) if t != pack.trials => {
                        return Err(BenchDiffError::IncompatibleReports(format!(
                            "trial count mismatch in {label}: expected {t}, got {}",
                            pack.trials
                        )));
                    }
                    Some(_) => {}
                }
                for suite in &pack.suites {
                    for r in &suite.results {
                        let key = (Some(suite.suite_name.clone()), r.id.clone());
                        if !task_history.contains_key(&key)
                            && task_history.len() >= MAX_TREND_UNIQUE_TASKS
                        {
                            return Err(BenchDiffError::IncompatibleReports(format!(
                                "benchmark trend exceeds maximum unique task cap ({MAX_TREND_UNIQUE_TASKS})"
                            )));
                        }
                        task_history
                            .entry(key)
                            .or_insert(TaskFlakeAcc {
                                runs_observed: 0,
                                pass_at_1_runs: 0,
                                pass_all_runs: 0,
                                flips: 0,
                                last_pass_all: None,
                            })
                            .record(r.pass_at_1, r.pass_all);
                    }
                }
                points.push(BenchTrendPoint {
                    index: idx,
                    label: point_label,
                    total_tasks: pack.total_tasks,
                    pass_at_1_pct: pack.overall_pass_at_1_pct,
                    pass_all_pct: pack.overall_pass_all_pct,
                    p50_latency_us: pack.p50_latency_us,
                    p95_latency_us: pack.p95_latency_us,
                    total_vision_tokens: pack.total_vision_tokens,
                    total_transport_errors: pack.total_transport_errors,
                });
            }
        }
    }

    let first = &points[0];
    let last = &points[points.len() - 1];
    let mut min_pass_at_1_pct = first.pass_at_1_pct;
    let mut max_pass_at_1_pct = first.pass_at_1_pct;
    let mut min_p95_latency_us = first.p95_latency_us;
    let mut max_p95_latency_us = first.p95_latency_us;
    for p in &points[1..] {
        if p.pass_at_1_pct < min_pass_at_1_pct {
            min_pass_at_1_pct = p.pass_at_1_pct;
        }
        if p.pass_at_1_pct > max_pass_at_1_pct {
            max_pass_at_1_pct = p.pass_at_1_pct;
        }
        if p.p95_latency_us < min_p95_latency_us {
            min_p95_latency_us = p.p95_latency_us;
        }
        if p.p95_latency_us > max_p95_latency_us {
            max_p95_latency_us = p.p95_latency_us;
        }
    }

    let mut flaky_tasks: Vec<FlakyTaskSummary> = task_history
        .into_iter()
        .filter(|(_, acc)| acc.flips > 0 || acc.pass_at_1_runs > acc.pass_all_runs)
        .map(|((suite_name, id), acc)| {
            let task_id = match suite_name {
                Some(suite) => format!("{suite}::{id}"),
                None => id,
            };
            FlakyTaskSummary {
                task_id,
                runs_observed: acc.runs_observed,
                pass_at_1_runs: acc.pass_at_1_runs,
                pass_all_runs: acc.pass_all_runs,
                flips: acc.flips,
            }
        })
        .collect();
    flaky_tasks.sort_by(|a, b| {
        b.flips
            .cmp(&a.flips)
            .then_with(|| a.task_id.cmp(&b.task_id))
    });

    let pass_at_1_delta_pp = last.pass_at_1_pct - first.pass_at_1_pct;
    let pass_all_delta_pp = last.pass_all_pct - first.pass_all_pct;
    let p50_latency_delta_us = saturating_u64_delta(last.p50_latency_us, first.p50_latency_us);
    let p95_latency_delta_us = saturating_u64_delta(last.p95_latency_us, first.p95_latency_us);
    let vision_tokens_delta =
        saturating_u64_delta(last.total_vision_tokens, first.total_vision_tokens);
    let transport_errors_delta =
        saturating_u64_delta(last.total_transport_errors, first.total_transport_errors);

    let artifact_kind = match expected_kind.unwrap_or(BenchArtifactKind::Suite) {
        BenchArtifactKind::Suite => TrendArtifactKind::Suite,
        BenchArtifactKind::Pack => TrendArtifactKind::Pack,
    };

    Ok(BenchTrendReport {
        artifact_kind,
        run_count: points.len(),
        trials: expected_trials.unwrap_or(1),
        points,
        pass_at_1_delta_pp,
        pass_all_delta_pp,
        p50_latency_delta_us,
        p95_latency_delta_us,
        vision_tokens_delta,
        transport_errors_delta,
        min_pass_at_1_pct,
        max_pass_at_1_pct,
        min_p95_latency_us,
        max_p95_latency_us,
        flaky_tasks,
    })
}

/// Render a [`BenchTrendReport`] as a sanitized Markdown report.
#[must_use]
pub fn render_bench_trend_markdown(report: &BenchTrendReport) -> String {
    let mut md = String::new();
    let status = if report.flaky_tasks.is_empty() {
        "STABLE"
    } else {
        "FLAKY"
    };
    let _ = writeln!(
        md,
        "## Benchmark Trend Report ({}, {} runs, {} trials) — {status}",
        report.artifact_kind.as_str(),
        report.run_count,
        report.trials
    );
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "| # | Run | Tasks | Pass@1 | Pass^{} | p50 (us) | p95 (us) | Vision Tokens | Transport Errors |",
        report.trials
    );
    let _ = writeln!(md, "|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    for p in &report.points {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.1}% | {:.1}% | {} | {} | {} | {} |",
            p.index,
            sanitize_markdown_cell(&p.label),
            p.total_tasks,
            p.pass_at_1_pct,
            p.pass_all_pct,
            p.p50_latency_us,
            p.p95_latency_us,
            p.total_vision_tokens,
            p.total_transport_errors
        );
    }
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "- **First → Latest Delta:** Pass@1 `{:+.1}pp`, Pass^{} `{:+.1}pp`, p50 `{:+}us`, p95 `{:+}us`, Vision Tokens `{:+}`, Transport Errors `{:+}`",
        report.pass_at_1_delta_pp,
        report.trials,
        report.pass_all_delta_pp,
        report.p50_latency_delta_us,
        report.p95_latency_delta_us,
        report.vision_tokens_delta,
        report.transport_errors_delta
    );
    let _ = writeln!(
        md,
        "- **Range:** Pass@1 `{:.1}%..={:.1}%`, p95 `{}us..={}us`",
        report.min_pass_at_1_pct,
        report.max_pass_at_1_pct,
        report.min_p95_latency_us,
        report.max_p95_latency_us
    );
    if !report.flaky_tasks.is_empty() {
        let _ = writeln!(md);
        let _ = writeln!(md, "### Flaky Tasks ({})", report.flaky_tasks.len());
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "| Task | Runs | Pass@1 Runs | Pass^{} Runs | Flips |",
            report.trials
        );
        let _ = writeln!(md, "|---|---:|---:|---:|---:|");
        for ft in &report.flaky_tasks {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} |",
                sanitize_markdown_cell(&ft.task_id),
                ft.runs_observed,
                ft.pass_at_1_runs,
                ft.pass_all_runs,
                ft.flips
            );
        }
    }
    md
}

/// Export a [`BenchTrendReport`] atomically (`0600` on Unix) as JSON or Markdown.
pub fn export_bench_trend_report(
    report: &BenchTrendReport,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), BenchLiveError> {
    let payload = match format {
        BenchReportFormat::Json => serde_json::to_string_pretty(report)
            .map_err(|err| BenchLiveError::Io(format!("failed to serialize trend JSON: {err}")))?,
        BenchReportFormat::Markdown => render_bench_trend_markdown(report),
    };
    write_atomic_export_file(path, payload.as_bytes()).map_err(BenchLiveError::Io)
}
