//! Multi-run benchmark trend and flake analyzer (`--bench-trend`).
//!
//! Reads a time-ordered series of 2..=[`MAX_TREND_REPORTS`] previously exported
//! benchmark JSON artifacts (either all [`LiveBenchReport`] or all
//! [`BenchPackReport`]) via hardened single-open bounded I/O, validates report
//! invariants and trial consistency, tracks headline metric progression
//! (first -> latest delta + min/max bounds), detects per-task flakiness (pass^k
//! flips across runs), and renders sanitized JSON or Markdown reports.

use crate::bench_diff::{
    BenchDiffError, derive_category_rows_from_report, read_bounded_report_bytes,
    read_bounded_thresholds_bytes, validate_report_invariants,
};
use crate::bench_live::{
    BenchBreakdownRow, BenchLiveError, BenchReportFormat, LiveBenchReport, sanitize_markdown_cell,
    write_atomic_export_file,
};
use crate::bench_pack::{
    BenchArtifactKind, BenchPackReport, derive_pack_category_rows,
    parse_and_classify_bench_artifact, validate_dir_path, validate_pack_invariants,
};
use jarvis_hud_overlay::surface::sanitize_hud_text;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Maximum number of benchmark report artifacts accepted in a single trend run.
pub const MAX_TREND_REPORTS: usize = 64;

/// Maximum number of unique tasks tracked across all reports in a trend analysis.
pub const MAX_TREND_UNIQUE_TASKS: usize = 10_000;

/// Maximum number of unique categories tracked across all reports in a trend analysis.
pub const MAX_TREND_CATEGORIES: usize = 1_024;

/// Maximum number of unique suites tracked across all pack reports in a trend analysis.
pub const MAX_TREND_SUITES: usize = 256;

/// Maximum number of directory entries scanned when discovering trend reports.
pub const MAX_TREND_DIR_SCAN: usize = 1_024;

/// Floating-point tolerance for trend drift threshold comparisons.
pub const TREND_FLOAT_EPS: f64 = 1e-6;

/// Optional trend-level drift and flake quality gates evaluated over a [`BenchTrendReport`].
///
/// Scoped gate semantics:
/// - Historical delta/ratio gates (`max_{category,suite}_pass_*_drop_pp`, `max_{category,suite}_p95_ratio`,
///   `max_{category,suite}_vision_tokens_increase`, `max_suite_transport_errors_increase`) evaluate all
///   categories/suites with `runs_observed >= 2`.
/// - Latest-snapshot and scoped-streak gates (`min_{category,suite}_latest_*`, `max_{category,suite}_peak_*`,
///   `max_suite_latest_transport_errors`, `max_{category,suite}_latest_{p95_latency_us,vision_tokens}`,
///   `max_{category,suite}_consecutive_pass_{at_1,all}_drops`,
///   `max_category_consecutive_{p95_latency,vision_tokens}_increases`,
///   `max_suite_consecutive_{p95_latency,vision_tokens,transport_errors}_increases`) evaluate only entries
///   present in the latest run (`present_in_latest && !removed`).
/// - Scoped consecutive-drop streaks measure consecutive drops (`curr + TREND_FLOAT_EPS < prev`) and scoped
///   consecutive-increase streaks measure consecutive strict increases (`curr > prev`) across observed runs
///   with `total_tasks > 0`; a gap where a category/suite is absent or empty does not reset either streak.
/// - Upfront validation rejects inconsistent `present_in_latest`/`runs_observed`/`removed_*` combinations
///   and impossible streaks (`streak >= runs_observed`); full cross-point integrity of intermediate-only
///   entries and per-category/per-suite streaks requires re-analyzing raw artifacts via
///   [`analyze_bench_trend_files`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrendGateThresholds {
    #[serde(default)]
    pub max_flaky_tasks: Option<usize>,
    #[serde(default)]
    pub max_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_p95_ratio: Option<f64>,
    #[serde(default)]
    pub max_vision_tokens_increase: Option<u64>,
    #[serde(default)]
    pub max_category_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_category_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_category_p95_ratio: Option<f64>,
    #[serde(default)]
    pub max_category_vision_tokens_increase: Option<u64>,
    #[serde(default)]
    pub max_transport_errors_increase: Option<u64>,
    #[serde(default)]
    pub max_suite_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_suite_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_suite_p95_ratio: Option<f64>,
    #[serde(default)]
    pub max_suite_vision_tokens_increase: Option<u64>,
    #[serde(default)]
    pub max_suite_transport_errors_increase: Option<u64>,
    #[serde(default)]
    pub fail_on_removed_suite: Option<bool>,
    #[serde(default)]
    pub fail_on_removed_category: Option<bool>,
    #[serde(default)]
    pub fail_on_removed_task: Option<bool>,
    #[serde(default)]
    pub min_latest_pass_at_1_pct: Option<f64>,
    #[serde(default)]
    pub min_latest_pass_all_pct: Option<f64>,
    #[serde(default)]
    pub max_peak_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_peak_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_latest_transport_errors: Option<u64>,
    #[serde(default)]
    pub min_category_latest_pass_at_1_pct: Option<f64>,
    #[serde(default)]
    pub min_category_latest_pass_all_pct: Option<f64>,
    #[serde(default)]
    pub max_category_peak_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_category_peak_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub min_suite_latest_pass_at_1_pct: Option<f64>,
    #[serde(default)]
    pub min_suite_latest_pass_all_pct: Option<f64>,
    #[serde(default)]
    pub max_suite_peak_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_suite_peak_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_suite_latest_transport_errors: Option<u64>,
    #[serde(default)]
    pub max_latest_p95_latency_us: Option<u64>,
    #[serde(default)]
    pub max_latest_vision_tokens: Option<u64>,
    #[serde(default)]
    pub max_category_latest_p95_latency_us: Option<u64>,
    #[serde(default)]
    pub max_category_latest_vision_tokens: Option<u64>,
    #[serde(default)]
    pub max_suite_latest_p95_latency_us: Option<u64>,
    #[serde(default)]
    pub max_suite_latest_vision_tokens: Option<u64>,
    #[serde(default)]
    pub max_consecutive_pass_at_1_drops: Option<usize>,
    #[serde(default)]
    pub max_consecutive_pass_all_drops: Option<usize>,
    #[serde(default)]
    pub max_latest_p50_latency_us: Option<u64>,
    #[serde(default)]
    pub max_consecutive_p95_latency_increases: Option<usize>,
    #[serde(default)]
    pub max_consecutive_vision_tokens_increases: Option<usize>,
    #[serde(default)]
    pub max_category_consecutive_pass_at_1_drops: Option<usize>,
    #[serde(default)]
    pub max_category_consecutive_pass_all_drops: Option<usize>,
    #[serde(default)]
    pub max_suite_consecutive_pass_at_1_drops: Option<usize>,
    #[serde(default)]
    pub max_suite_consecutive_pass_all_drops: Option<usize>,
    /// Maximum allowed trailing consecutive increases in top-level `p50_latency_us` (recomputed from `report.points`).
    #[serde(default)]
    pub max_consecutive_p50_latency_increases: Option<usize>,
    /// Maximum allowed trailing consecutive increases in top-level `total_transport_errors` (recomputed from `report.points`).
    #[serde(default)]
    pub max_consecutive_transport_errors_increases: Option<usize>,
    /// Maximum allowed trailing consecutive `p95_latency_us` increases per category (evaluated on categories present in the latest run; computed across observed runs with `total_tasks > 0`, skipping gaps).
    #[serde(default)]
    pub max_category_consecutive_p95_latency_increases: Option<usize>,
    /// Maximum allowed trailing consecutive `vision_tokens` increases per category (evaluated on categories present in the latest run; computed across observed runs with `total_tasks > 0`, skipping gaps).
    #[serde(default)]
    pub max_category_consecutive_vision_tokens_increases: Option<usize>,
    /// Maximum allowed trailing consecutive `p95_latency_us` increases per suite (evaluated on suites present in the latest run; computed across observed runs with `total_tasks > 0`, skipping gaps).
    #[serde(default)]
    pub max_suite_consecutive_p95_latency_increases: Option<usize>,
    /// Maximum allowed trailing consecutive `total_vision_tokens` increases per suite (evaluated on suites present in the latest run; computed across observed runs with `total_tasks > 0`, skipping gaps).
    #[serde(default)]
    pub max_suite_consecutive_vision_tokens_increases: Option<usize>,
    /// Maximum allowed trailing consecutive `transport_errors` increases per suite (evaluated on suites present in the latest run; computed across observed runs with `total_tasks > 0`, skipping gaps).
    #[serde(default)]
    pub max_suite_consecutive_transport_errors_increases: Option<usize>,
}

fn validate_pct_range(name: &str, value: Option<f64>) -> Result<(), BenchDiffError> {
    if let Some(v) = value
        && (!v.is_finite() || !(0.0..=100.0).contains(&v))
    {
        return Err(BenchDiffError::InvalidThreshold(format!(
            "{name} must be finite within 0.0..=100.0 (got {v})"
        )));
    }
    Ok(())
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
        if let Some(pp) = self.max_category_pass_at_1_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_category_pass_at_1_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        if let Some(pp) = self.max_category_pass_all_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_category_pass_all_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        if let Some(ratio) = self.max_category_p95_ratio
            && (!ratio.is_finite() || ratio < 1.0)
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_category_p95_ratio must be finite and >= 1.0 (got {ratio})"
            )));
        }
        if let Some(pp) = self.max_suite_pass_at_1_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_suite_pass_at_1_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        if let Some(pp) = self.max_suite_pass_all_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_suite_pass_all_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        if let Some(ratio) = self.max_suite_p95_ratio
            && (!ratio.is_finite() || ratio < 1.0)
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_suite_p95_ratio must be finite and >= 1.0 (got {ratio})"
            )));
        }
        if let Some(pct) = self.min_latest_pass_at_1_pct
            && (!pct.is_finite() || !(0.0..=100.0).contains(&pct))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "min_latest_pass_at_1_pct must be finite within 0.0..=100.0 (got {pct})"
            )));
        }
        if let Some(pct) = self.min_latest_pass_all_pct
            && (!pct.is_finite() || !(0.0..=100.0).contains(&pct))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "min_latest_pass_all_pct must be finite within 0.0..=100.0 (got {pct})"
            )));
        }
        if let Some(pp) = self.max_peak_pass_at_1_drop_pp
            && (!pp.is_finite() || !(0.0..=100.0).contains(&pp))
        {
            return Err(BenchDiffError::InvalidThreshold(format!(
                "max_peak_pass_at_1_drop_pp must be finite within 0.0..=100.0 (got {pp})"
            )));
        }
        validate_pct_range("max_peak_pass_all_drop_pp", self.max_peak_pass_all_drop_pp)?;
        validate_pct_range(
            "min_category_latest_pass_at_1_pct",
            self.min_category_latest_pass_at_1_pct,
        )?;
        validate_pct_range(
            "min_category_latest_pass_all_pct",
            self.min_category_latest_pass_all_pct,
        )?;
        validate_pct_range(
            "max_category_peak_pass_at_1_drop_pp",
            self.max_category_peak_pass_at_1_drop_pp,
        )?;
        validate_pct_range(
            "max_category_peak_pass_all_drop_pp",
            self.max_category_peak_pass_all_drop_pp,
        )?;
        validate_pct_range(
            "min_suite_latest_pass_at_1_pct",
            self.min_suite_latest_pass_at_1_pct,
        )?;
        validate_pct_range(
            "min_suite_latest_pass_all_pct",
            self.min_suite_latest_pass_all_pct,
        )?;
        validate_pct_range(
            "max_suite_peak_pass_at_1_drop_pp",
            self.max_suite_peak_pass_at_1_drop_pp,
        )?;
        validate_pct_range(
            "max_suite_peak_pass_all_drop_pp",
            self.max_suite_peak_pass_all_drop_pp,
        )?;
        Ok(())
    }
}

/// Load a [`TrendGateThresholds`] policy JSON file using bounded single-open I/O.
///
/// Rejects unknown JSON fields (`#[serde(deny_unknown_fields)]`), symlinks,
/// traversal paths, oversized files, and out-of-range threshold values.
pub fn load_trend_gate_thresholds_file(path: &Path) -> Result<TrendGateThresholds, BenchDiffError> {
    let bytes = read_bounded_thresholds_bytes(path, "trend policy")?;
    let gates: TrendGateThresholds = serde_json::from_slice(&bytes)
        .map_err(|err| BenchDiffError::InvalidJson(format!("trend policy JSON: {err}")))?;
    gates.validate()?;
    Ok(gates)
}

/// Layer explicit CLI [`TrendGateThresholds`] overrides over an optional policy file.
///
/// Any `Some(...)` field in `cli_overrides` takes precedence over `policy`.
pub fn resolve_effective_trend_gates(
    policy: Option<&TrendGateThresholds>,
    cli_overrides: &TrendGateThresholds,
) -> Result<TrendGateThresholds, BenchDiffError> {
    let base = policy.cloned().unwrap_or_default();
    let effective = TrendGateThresholds {
        max_flaky_tasks: cli_overrides.max_flaky_tasks.or(base.max_flaky_tasks),
        max_pass_at_1_drop_pp: cli_overrides
            .max_pass_at_1_drop_pp
            .or(base.max_pass_at_1_drop_pp),
        max_pass_all_drop_pp: cli_overrides
            .max_pass_all_drop_pp
            .or(base.max_pass_all_drop_pp),
        max_p95_ratio: cli_overrides.max_p95_ratio.or(base.max_p95_ratio),
        max_vision_tokens_increase: cli_overrides
            .max_vision_tokens_increase
            .or(base.max_vision_tokens_increase),
        max_category_pass_at_1_drop_pp: cli_overrides
            .max_category_pass_at_1_drop_pp
            .or(base.max_category_pass_at_1_drop_pp),
        max_category_pass_all_drop_pp: cli_overrides
            .max_category_pass_all_drop_pp
            .or(base.max_category_pass_all_drop_pp),
        max_category_p95_ratio: cli_overrides
            .max_category_p95_ratio
            .or(base.max_category_p95_ratio),
        max_category_vision_tokens_increase: cli_overrides
            .max_category_vision_tokens_increase
            .or(base.max_category_vision_tokens_increase),
        max_transport_errors_increase: cli_overrides
            .max_transport_errors_increase
            .or(base.max_transport_errors_increase),
        max_suite_pass_at_1_drop_pp: cli_overrides
            .max_suite_pass_at_1_drop_pp
            .or(base.max_suite_pass_at_1_drop_pp),
        max_suite_pass_all_drop_pp: cli_overrides
            .max_suite_pass_all_drop_pp
            .or(base.max_suite_pass_all_drop_pp),
        max_suite_p95_ratio: cli_overrides
            .max_suite_p95_ratio
            .or(base.max_suite_p95_ratio),
        max_suite_vision_tokens_increase: cli_overrides
            .max_suite_vision_tokens_increase
            .or(base.max_suite_vision_tokens_increase),
        max_suite_transport_errors_increase: cli_overrides
            .max_suite_transport_errors_increase
            .or(base.max_suite_transport_errors_increase),
        fail_on_removed_suite: cli_overrides
            .fail_on_removed_suite
            .or(base.fail_on_removed_suite),
        fail_on_removed_category: cli_overrides
            .fail_on_removed_category
            .or(base.fail_on_removed_category),
        fail_on_removed_task: cli_overrides
            .fail_on_removed_task
            .or(base.fail_on_removed_task),
        min_latest_pass_at_1_pct: cli_overrides
            .min_latest_pass_at_1_pct
            .or(base.min_latest_pass_at_1_pct),
        min_latest_pass_all_pct: cli_overrides
            .min_latest_pass_all_pct
            .or(base.min_latest_pass_all_pct),
        max_peak_pass_at_1_drop_pp: cli_overrides
            .max_peak_pass_at_1_drop_pp
            .or(base.max_peak_pass_at_1_drop_pp),
        max_peak_pass_all_drop_pp: cli_overrides
            .max_peak_pass_all_drop_pp
            .or(base.max_peak_pass_all_drop_pp),
        max_latest_transport_errors: cli_overrides
            .max_latest_transport_errors
            .or(base.max_latest_transport_errors),
        min_category_latest_pass_at_1_pct: cli_overrides
            .min_category_latest_pass_at_1_pct
            .or(base.min_category_latest_pass_at_1_pct),
        min_category_latest_pass_all_pct: cli_overrides
            .min_category_latest_pass_all_pct
            .or(base.min_category_latest_pass_all_pct),
        max_category_peak_pass_at_1_drop_pp: cli_overrides
            .max_category_peak_pass_at_1_drop_pp
            .or(base.max_category_peak_pass_at_1_drop_pp),
        max_category_peak_pass_all_drop_pp: cli_overrides
            .max_category_peak_pass_all_drop_pp
            .or(base.max_category_peak_pass_all_drop_pp),
        min_suite_latest_pass_at_1_pct: cli_overrides
            .min_suite_latest_pass_at_1_pct
            .or(base.min_suite_latest_pass_at_1_pct),
        min_suite_latest_pass_all_pct: cli_overrides
            .min_suite_latest_pass_all_pct
            .or(base.min_suite_latest_pass_all_pct),
        max_suite_peak_pass_at_1_drop_pp: cli_overrides
            .max_suite_peak_pass_at_1_drop_pp
            .or(base.max_suite_peak_pass_at_1_drop_pp),
        max_suite_peak_pass_all_drop_pp: cli_overrides
            .max_suite_peak_pass_all_drop_pp
            .or(base.max_suite_peak_pass_all_drop_pp),
        max_suite_latest_transport_errors: cli_overrides
            .max_suite_latest_transport_errors
            .or(base.max_suite_latest_transport_errors),
        max_latest_p95_latency_us: cli_overrides
            .max_latest_p95_latency_us
            .or(base.max_latest_p95_latency_us),
        max_latest_vision_tokens: cli_overrides
            .max_latest_vision_tokens
            .or(base.max_latest_vision_tokens),
        max_category_latest_p95_latency_us: cli_overrides
            .max_category_latest_p95_latency_us
            .or(base.max_category_latest_p95_latency_us),
        max_category_latest_vision_tokens: cli_overrides
            .max_category_latest_vision_tokens
            .or(base.max_category_latest_vision_tokens),
        max_suite_latest_p95_latency_us: cli_overrides
            .max_suite_latest_p95_latency_us
            .or(base.max_suite_latest_p95_latency_us),
        max_suite_latest_vision_tokens: cli_overrides
            .max_suite_latest_vision_tokens
            .or(base.max_suite_latest_vision_tokens),
        max_consecutive_pass_at_1_drops: cli_overrides
            .max_consecutive_pass_at_1_drops
            .or(base.max_consecutive_pass_at_1_drops),
        max_consecutive_pass_all_drops: cli_overrides
            .max_consecutive_pass_all_drops
            .or(base.max_consecutive_pass_all_drops),
        max_latest_p50_latency_us: cli_overrides
            .max_latest_p50_latency_us
            .or(base.max_latest_p50_latency_us),
        max_consecutive_p95_latency_increases: cli_overrides
            .max_consecutive_p95_latency_increases
            .or(base.max_consecutive_p95_latency_increases),
        max_consecutive_vision_tokens_increases: cli_overrides
            .max_consecutive_vision_tokens_increases
            .or(base.max_consecutive_vision_tokens_increases),
        max_category_consecutive_pass_at_1_drops: cli_overrides
            .max_category_consecutive_pass_at_1_drops
            .or(base.max_category_consecutive_pass_at_1_drops),
        max_category_consecutive_pass_all_drops: cli_overrides
            .max_category_consecutive_pass_all_drops
            .or(base.max_category_consecutive_pass_all_drops),
        max_suite_consecutive_pass_at_1_drops: cli_overrides
            .max_suite_consecutive_pass_at_1_drops
            .or(base.max_suite_consecutive_pass_at_1_drops),
        max_suite_consecutive_pass_all_drops: cli_overrides
            .max_suite_consecutive_pass_all_drops
            .or(base.max_suite_consecutive_pass_all_drops),
        max_consecutive_p50_latency_increases: cli_overrides
            .max_consecutive_p50_latency_increases
            .or(base.max_consecutive_p50_latency_increases),
        max_consecutive_transport_errors_increases: cli_overrides
            .max_consecutive_transport_errors_increases
            .or(base.max_consecutive_transport_errors_increases),
        max_category_consecutive_p95_latency_increases: cli_overrides
            .max_category_consecutive_p95_latency_increases
            .or(base.max_category_consecutive_p95_latency_increases),
        max_category_consecutive_vision_tokens_increases: cli_overrides
            .max_category_consecutive_vision_tokens_increases
            .or(base.max_category_consecutive_vision_tokens_increases),
        max_suite_consecutive_p95_latency_increases: cli_overrides
            .max_suite_consecutive_p95_latency_increases
            .or(base.max_suite_consecutive_p95_latency_increases),
        max_suite_consecutive_vision_tokens_increases: cli_overrides
            .max_suite_consecutive_vision_tokens_increases
            .or(base.max_suite_consecutive_vision_tokens_increases),
        max_suite_consecutive_transport_errors_increases: cli_overrides
            .max_suite_consecutive_transport_errors_increases
            .or(base.max_suite_consecutive_transport_errors_increases),
    };
    effective.validate()?;
    Ok(effective)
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
    validate_dir_path(dir, "trend").map_err(BenchDiffError::InvalidPath)?;

    let entries = std::fs::read_dir(dir)
        .map_err(|err| BenchDiffError::Io(format!("cannot read trend dir: {err}")))?;
    let mut json_files: Vec<(String, PathBuf)> = Vec::new();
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
        let file_name = entry.file_name().to_string_lossy().into_owned();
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
            return Err(BenchDiffError::InvalidPath(
                "trend report directory contains a symlinked .json file".to_string(),
            ));
        }
        if !entry_meta.is_file() {
            return Err(BenchDiffError::InvalidPath(format!(
                "trend report entry '{}' is not a regular file",
                sanitize_hud_text(&file_name)
            )));
        }
        json_files.push((file_name, path));
    }

    json_files.sort_by(|a, b| {
        a.0.to_ascii_lowercase()
            .cmp(&b.0.to_ascii_lowercase())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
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
    if report.run_count != report.points.len() {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "trend report run_count ({}) does not match points.len() ({})",
            report.run_count,
            report.points.len()
        )));
    }
    let is_valid_pct = |v: f64| v.is_finite() && (0.0..=100.0).contains(&v);
    let is_valid_delta_pp = |v: f64| v.is_finite() && (-100.0..=100.0).contains(&v);
    if !is_valid_delta_pp(report.pass_at_1_delta_pp) || !is_valid_delta_pp(report.pass_all_delta_pp)
    {
        return Err(BenchDiffError::IncompatibleReports(
            "trend report contains non-finite or out-of-range top-level pass delta".to_string(),
        ));
    }
    for (idx, p) in report.points.iter().enumerate() {
        if !is_valid_pct(p.pass_at_1_pct) || !is_valid_pct(p.pass_all_pct) {
            return Err(BenchDiffError::IncompatibleReports(format!(
                "trend report point[{idx}] contains non-finite or out-of-range pass percentage"
            )));
        }
    }
    let removed_categories_set: BTreeSet<&str> = report
        .removed_categories
        .iter()
        .map(String::as_str)
        .collect();
    let removed_suites_set: BTreeSet<&str> =
        report.removed_suites.iter().map(String::as_str).collect();
    for (idx, ct) in report.category_trends.iter().enumerate() {
        if ct.runs_observed == 0
            || ct.runs_observed > report.points.len()
            || (ct.runs_observed >= report.points.len() && !ct.present_in_latest)
            || (removed_categories_set.contains(ct.category.as_str()) && ct.present_in_latest)
            || ct.consecutive_pass_at_1_drops >= ct.runs_observed
            || ct.consecutive_pass_all_drops >= ct.runs_observed
            || ct.consecutive_p95_latency_increases >= ct.runs_observed
            || ct.consecutive_vision_tokens_increases >= ct.runs_observed
        {
            return Err(BenchDiffError::IncompatibleReports(format!(
                "trend report category_trends[{idx}] ('{}') has inconsistent runs_observed/present_in_latest/removed/streak state",
                sanitize_hud_text(&ct.category)
            )));
        }
        if !is_valid_pct(ct.first_pass_at_1_pct)
            || !is_valid_pct(ct.latest_pass_at_1_pct)
            || !is_valid_pct(ct.first_pass_all_pct)
            || !is_valid_pct(ct.latest_pass_all_pct)
            || !is_valid_pct(ct.min_pass_at_1_pct)
            || !is_valid_pct(ct.max_pass_at_1_pct)
            || !is_valid_delta_pp(ct.pass_at_1_delta_pp)
            || !is_valid_delta_pp(ct.pass_all_delta_pp)
            || !is_valid_pct(ct.peak_pass_at_1_drop_pp)
            || !is_valid_pct(ct.peak_pass_all_drop_pp)
        {
            return Err(BenchDiffError::IncompatibleReports(format!(
                "trend report category_trends[{idx}] ('{}') contains non-finite or out-of-range pass metric",
                sanitize_hud_text(&ct.category)
            )));
        }
    }
    for (idx, st) in report.suite_trends.iter().enumerate() {
        if st.runs_observed == 0
            || st.runs_observed > report.points.len()
            || (st.runs_observed >= report.points.len() && !st.present_in_latest)
            || (removed_suites_set.contains(st.suite_name.as_str()) && st.present_in_latest)
            || st.consecutive_pass_at_1_drops >= st.runs_observed
            || st.consecutive_pass_all_drops >= st.runs_observed
            || st.consecutive_p95_latency_increases >= st.runs_observed
            || st.consecutive_vision_tokens_increases >= st.runs_observed
            || st.consecutive_transport_errors_increases >= st.runs_observed
        {
            return Err(BenchDiffError::IncompatibleReports(format!(
                "trend report suite_trends[{idx}] ('{}') has inconsistent runs_observed/present_in_latest/removed/streak state",
                sanitize_hud_text(&st.suite_name)
            )));
        }
        if !is_valid_pct(st.first_pass_at_1_pct)
            || !is_valid_pct(st.latest_pass_at_1_pct)
            || !is_valid_pct(st.first_pass_all_pct)
            || !is_valid_pct(st.latest_pass_all_pct)
            || !is_valid_pct(st.min_pass_at_1_pct)
            || !is_valid_pct(st.max_pass_at_1_pct)
            || !is_valid_delta_pp(st.pass_at_1_delta_pp)
            || !is_valid_delta_pp(st.pass_all_delta_pp)
            || !is_valid_pct(st.peak_pass_at_1_drop_pp)
            || !is_valid_pct(st.peak_pass_all_drop_pp)
        {
            return Err(BenchDiffError::IncompatibleReports(format!(
                "trend report suite_trends[{idx}] ('{}') contains non-finite or out-of-range pass metric",
                sanitize_hud_text(&st.suite_name)
            )));
        }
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
    let first_point = &report.points[0];
    let last_point = &report.points[report.points.len() - 1];
    let effective_pass_at_1_delta_pp = last_point.pass_at_1_pct - first_point.pass_at_1_pct;
    let effective_pass_all_delta_pp = last_point.pass_all_pct - first_point.pass_all_pct;
    if let Some(limit) = gates.max_pass_at_1_drop_pp
        && effective_pass_at_1_delta_pp < -(limit + TREND_FLOAT_EPS)
    {
        violations.push(format!(
            "Pass@1 dropped {:+.2}pp across {} runs (max allowed drop -{limit:.2}pp)",
            effective_pass_at_1_delta_pp, report.run_count
        ));
    }
    if let Some(limit) = gates.max_pass_all_drop_pp
        && effective_pass_all_delta_pp < -(limit + TREND_FLOAT_EPS)
    {
        violations.push(format!(
            "Pass^{} dropped {:+.2}pp across {} runs (max allowed drop -{limit:.2}pp)",
            report.trials, effective_pass_all_delta_pp, report.run_count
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
    if let Some(limit) = gates.max_vision_tokens_increase {
        let vision_increase = match (report.points.first(), report.points.last()) {
            (Some(first), Some(last)) => last
                .total_vision_tokens
                .saturating_sub(first.total_vision_tokens),
            _ => report.vision_tokens_delta.max(0) as u64,
        };
        if vision_increase > limit {
            violations.push(format!(
                "vision tokens increased by +{vision_increase} across {} runs (max allowed +{limit})",
                report.run_count
            ));
        }
    }
    if let Some(limit) = gates.max_category_pass_at_1_drop_pp {
        for ct in &report.category_trends {
            if ct.runs_observed >= 2 && ct.pass_at_1_delta_pp < -(limit + TREND_FLOAT_EPS) {
                violations.push(format!(
                    "category '{}' Pass@1 dropped {:+.2}pp across {} runs (max allowed drop -{limit:.2}pp)",
                    sanitize_hud_text(&ct.category),
                    ct.pass_at_1_delta_pp,
                    ct.runs_observed
                ));
            }
        }
    }
    if let Some(limit) = gates.max_category_pass_all_drop_pp {
        for ct in &report.category_trends {
            if ct.runs_observed >= 2 && ct.pass_all_delta_pp < -(limit + TREND_FLOAT_EPS) {
                violations.push(format!(
                    "category '{}' Pass^{} dropped {:+.2}pp across {} runs (max allowed drop -{limit:.2}pp)",
                    sanitize_hud_text(&ct.category),
                    report.trials,
                    ct.pass_all_delta_pp,
                    ct.runs_observed
                ));
            }
        }
    }
    if let Some(limit) = gates.max_category_p95_ratio {
        for ct in &report.category_trends {
            if ct.runs_observed < 2 {
                continue;
            }
            if ct.first_p95_latency_us == 0 {
                if ct.latest_p95_latency_us > 0 {
                    violations.push(format!(
                        "category '{}' p95 latency rose from 0us to {}us across {} runs (exceeds max_category_p95_ratio {limit:.2}x)",
                        sanitize_hud_text(&ct.category),
                        ct.latest_p95_latency_us,
                        ct.runs_observed
                    ));
                }
            } else {
                let ratio = ct.latest_p95_latency_us as f64 / ct.first_p95_latency_us as f64;
                if ratio > limit + TREND_FLOAT_EPS {
                    violations.push(format!(
                        "category '{}' p95 latency ratio {ratio:.2}x ({}us -> {}us) across {} runs exceeds max_category_p95_ratio ({limit:.2}x)",
                        sanitize_hud_text(&ct.category),
                        ct.first_p95_latency_us,
                        ct.latest_p95_latency_us,
                        ct.runs_observed
                    ));
                }
            }
        }
    }
    if let Some(limit) = gates.max_category_vision_tokens_increase {
        for ct in &report.category_trends {
            let cat_increase = ct
                .latest_vision_tokens
                .saturating_sub(ct.first_vision_tokens);
            if ct.runs_observed >= 2 && cat_increase > limit {
                violations.push(format!(
                    "category '{}' vision tokens increased by +{cat_increase} across {} runs (max allowed +{limit})",
                    sanitize_hud_text(&ct.category),
                    ct.runs_observed
                ));
            }
        }
    }
    if let Some(limit) = gates.max_transport_errors_increase {
        let transport_increase = match (report.points.first(), report.points.last()) {
            (Some(first), Some(last)) => last
                .total_transport_errors
                .saturating_sub(first.total_transport_errors),
            _ => report.transport_errors_delta.max(0) as u64,
        };
        if transport_increase > limit {
            violations.push(format!(
                "transport errors increased by +{transport_increase} across {} runs (max allowed +{limit})",
                report.run_count
            ));
        }
    }
    if let Some(limit) = gates.max_suite_pass_at_1_drop_pp {
        for st in &report.suite_trends {
            if st.runs_observed >= 2 && st.pass_at_1_delta_pp < -(limit + TREND_FLOAT_EPS) {
                violations.push(format!(
                    "suite '{}' Pass@1 dropped {:+.2}pp across {} runs (max allowed drop -{limit:.2}pp)",
                    sanitize_hud_text(&st.suite_name),
                    st.pass_at_1_delta_pp,
                    st.runs_observed
                ));
            }
        }
    }
    if let Some(limit) = gates.max_suite_pass_all_drop_pp {
        for st in &report.suite_trends {
            if st.runs_observed >= 2 && st.pass_all_delta_pp < -(limit + TREND_FLOAT_EPS) {
                violations.push(format!(
                    "suite '{}' Pass^{} dropped {:+.2}pp across {} runs (max allowed drop -{limit:.2}pp)",
                    sanitize_hud_text(&st.suite_name),
                    report.trials,
                    st.pass_all_delta_pp,
                    st.runs_observed
                ));
            }
        }
    }
    if let Some(limit) = gates.max_suite_p95_ratio {
        for st in &report.suite_trends {
            if st.runs_observed < 2 {
                continue;
            }
            if st.first_p95_latency_us == 0 {
                if st.latest_p95_latency_us > 0 {
                    violations.push(format!(
                        "suite '{}' p95 latency rose from 0us to {}us across {} runs (exceeds max_suite_p95_ratio {limit:.2}x)",
                        sanitize_hud_text(&st.suite_name),
                        st.latest_p95_latency_us,
                        st.runs_observed
                    ));
                }
            } else {
                let ratio = st.latest_p95_latency_us as f64 / st.first_p95_latency_us as f64;
                if ratio > limit + TREND_FLOAT_EPS {
                    violations.push(format!(
                        "suite '{}' p95 latency ratio {ratio:.2}x ({}us -> {}us) across {} runs exceeds max_suite_p95_ratio ({limit:.2}x)",
                        sanitize_hud_text(&st.suite_name),
                        st.first_p95_latency_us,
                        st.latest_p95_latency_us,
                        st.runs_observed
                    ));
                }
            }
        }
    }
    if let Some(limit) = gates.max_suite_vision_tokens_increase {
        for st in &report.suite_trends {
            let suite_increase = st
                .latest_vision_tokens
                .saturating_sub(st.first_vision_tokens);
            if st.runs_observed >= 2 && suite_increase > limit {
                violations.push(format!(
                    "suite '{}' vision tokens increased by +{suite_increase} across {} runs (max allowed +{limit})",
                    sanitize_hud_text(&st.suite_name),
                    st.runs_observed
                ));
            }
        }
    }
    if let Some(limit) = gates.max_suite_transport_errors_increase {
        for st in &report.suite_trends {
            let suite_increase = st
                .latest_transport_errors
                .saturating_sub(st.first_transport_errors);
            if st.runs_observed >= 2 && suite_increase > limit {
                violations.push(format!(
                    "suite '{}' transport errors increased by +{suite_increase} across {} runs (max allowed +{limit})",
                    sanitize_hud_text(&st.suite_name),
                    st.runs_observed
                ));
            }
        }
    }
    if gates.fail_on_removed_suite == Some(true) && !report.removed_suites.is_empty() {
        let preview = format_sanitized_preview(&report.removed_suites, 5);
        violations.push(format!(
            "removed suites between first and latest run ({}): {preview}",
            report.removed_suites.len()
        ));
    }
    if gates.fail_on_removed_category == Some(true) && !report.removed_categories.is_empty() {
        let preview = format_sanitized_preview(&report.removed_categories, 5);
        violations.push(format!(
            "removed categories between first and latest run ({}): {preview}",
            report.removed_categories.len()
        ));
    }
    if gates.fail_on_removed_task == Some(true) && !report.removed_tasks.is_empty() {
        let preview = format_sanitized_preview(&report.removed_tasks, 5);
        violations.push(format!(
            "removed tasks between first and latest run ({}): {preview}",
            report.removed_tasks.len()
        ));
    }
    let last = &report.points[report.points.len() - 1];
    if let Some(min_p1) = gates.min_latest_pass_at_1_pct
        && last.pass_at_1_pct + TREND_FLOAT_EPS < min_p1
    {
        violations.push(format!(
            "latest Pass@1 {:.1}% fell below minimum floor {:.1}%",
            last.pass_at_1_pct, min_p1
        ));
    }
    if let Some(min_all) = gates.min_latest_pass_all_pct
        && last.pass_all_pct + TREND_FLOAT_EPS < min_all
    {
        violations.push(format!(
            "latest Pass^{} {:.1}% fell below minimum floor {:.1}%",
            report.trials, last.pass_all_pct, min_all
        ));
    }
    if let Some(max_err) = gates.max_latest_transport_errors
        && last.total_transport_errors > max_err
    {
        violations.push(format!(
            "latest transport errors {} exceeded max {}",
            last.total_transport_errors, max_err
        ));
    }
    if let Some(max_peak_p1) = gates.max_peak_pass_at_1_drop_pp {
        let peak_drop = peak_drawdown_for(&report.points, |p| p.pass_at_1_pct);
        if peak_drop > max_peak_p1 + TREND_FLOAT_EPS {
            violations.push(format!(
                "peak Pass@1 drawdown {:.1}pp exceeded max {:.1}pp",
                peak_drop, max_peak_p1
            ));
        }
    }
    if let Some(max_peak_all) = gates.max_peak_pass_all_drop_pp {
        let peak_drop = peak_drawdown_for(&report.points, |p| p.pass_all_pct);
        if peak_drop > max_peak_all + TREND_FLOAT_EPS {
            violations.push(format!(
                "peak Pass^{} drawdown {:.1}pp exceeded max {:.1}pp",
                report.trials, peak_drop, max_peak_all
            ));
        }
    }
    if let Some(min_cat_p1) = gates.min_category_latest_pass_at_1_pct {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.latest_pass_at_1_pct + TREND_FLOAT_EPS < min_cat_p1
            {
                violations.push(format!(
                    "category '{}' latest Pass@1 {:.2}% fell below minimum floor {:.2}%",
                    sanitize_hud_text(&ct.category),
                    ct.latest_pass_at_1_pct,
                    min_cat_p1
                ));
            }
        }
    }
    if let Some(min_cat_all) = gates.min_category_latest_pass_all_pct {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.latest_pass_all_pct + TREND_FLOAT_EPS < min_cat_all
            {
                violations.push(format!(
                    "category '{}' latest Pass^{} {:.2}% fell below minimum floor {:.2}%",
                    sanitize_hud_text(&ct.category),
                    report.trials,
                    ct.latest_pass_all_pct,
                    min_cat_all
                ));
            }
        }
    }
    if let Some(max_cat_peak_p1) = gates.max_category_peak_pass_at_1_drop_pp {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.runs_observed >= 2
                && ct.peak_pass_at_1_drop_pp > max_cat_peak_p1 + TREND_FLOAT_EPS
            {
                violations.push(format!(
                    "category '{}' peak Pass@1 drawdown {:.2}pp across {} runs exceeded max {:.2}pp",
                    sanitize_hud_text(&ct.category),
                    ct.peak_pass_at_1_drop_pp,
                    ct.runs_observed,
                    max_cat_peak_p1
                ));
            }
        }
    }
    if let Some(max_cat_peak_all) = gates.max_category_peak_pass_all_drop_pp {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.runs_observed >= 2
                && ct.peak_pass_all_drop_pp > max_cat_peak_all + TREND_FLOAT_EPS
            {
                violations.push(format!(
                    "category '{}' peak Pass^{} drawdown {:.2}pp across {} runs exceeded max {:.2}pp",
                    sanitize_hud_text(&ct.category),
                    report.trials,
                    ct.peak_pass_all_drop_pp,
                    ct.runs_observed,
                    max_cat_peak_all
                ));
            }
        }
    }
    if let Some(min_suite_p1) = gates.min_suite_latest_pass_at_1_pct {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.latest_pass_at_1_pct + TREND_FLOAT_EPS < min_suite_p1
            {
                violations.push(format!(
                    "suite '{}' latest Pass@1 {:.2}% fell below minimum floor {:.2}%",
                    sanitize_hud_text(&st.suite_name),
                    st.latest_pass_at_1_pct,
                    min_suite_p1
                ));
            }
        }
    }
    if let Some(min_suite_all) = gates.min_suite_latest_pass_all_pct {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.latest_pass_all_pct + TREND_FLOAT_EPS < min_suite_all
            {
                violations.push(format!(
                    "suite '{}' latest Pass^{} {:.2}% fell below minimum floor {:.2}%",
                    sanitize_hud_text(&st.suite_name),
                    report.trials,
                    st.latest_pass_all_pct,
                    min_suite_all
                ));
            }
        }
    }
    if let Some(max_suite_peak_p1) = gates.max_suite_peak_pass_at_1_drop_pp {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.runs_observed >= 2
                && st.peak_pass_at_1_drop_pp > max_suite_peak_p1 + TREND_FLOAT_EPS
            {
                violations.push(format!(
                    "suite '{}' peak Pass@1 drawdown {:.2}pp across {} runs exceeded max {:.2}pp",
                    sanitize_hud_text(&st.suite_name),
                    st.peak_pass_at_1_drop_pp,
                    st.runs_observed,
                    max_suite_peak_p1
                ));
            }
        }
    }
    if let Some(max_suite_peak_all) = gates.max_suite_peak_pass_all_drop_pp {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.runs_observed >= 2
                && st.peak_pass_all_drop_pp > max_suite_peak_all + TREND_FLOAT_EPS
            {
                violations.push(format!(
                    "suite '{}' peak Pass^{} drawdown {:.2}pp across {} runs exceeded max {:.2}pp",
                    sanitize_hud_text(&st.suite_name),
                    report.trials,
                    st.peak_pass_all_drop_pp,
                    st.runs_observed,
                    max_suite_peak_all
                ));
            }
        }
    }
    if let Some(max_suite_err) = gates.max_suite_latest_transport_errors {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.latest_transport_errors > max_suite_err
            {
                violations.push(format!(
                    "suite '{}' latest transport errors {} exceeded max {}",
                    sanitize_hud_text(&st.suite_name),
                    st.latest_transport_errors,
                    max_suite_err
                ));
            }
        }
    }
    if let Some(max_p95) = gates.max_latest_p95_latency_us
        && last.p95_latency_us > max_p95
    {
        violations.push(format!(
            "latest p95 latency {}us exceeded max_latest_p95_latency_us ({max_p95}us)",
            last.p95_latency_us
        ));
    }
    if let Some(max_vis) = gates.max_latest_vision_tokens
        && last.total_vision_tokens > max_vis
    {
        violations.push(format!(
            "latest vision tokens {} exceeded max_latest_vision_tokens ({max_vis})",
            last.total_vision_tokens
        ));
    }
    if let Some(max_cat_p95) = gates.max_category_latest_p95_latency_us {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.latest_p95_latency_us > max_cat_p95
            {
                violations.push(format!(
                    "category '{}' latest p95 latency {}us exceeded max_category_latest_p95_latency_us ({max_cat_p95}us)",
                    sanitize_hud_text(&ct.category),
                    ct.latest_p95_latency_us
                ));
            }
        }
    }
    if let Some(max_cat_vis) = gates.max_category_latest_vision_tokens {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.latest_vision_tokens > max_cat_vis
            {
                violations.push(format!(
                    "category '{}' latest vision tokens {} exceeded max_category_latest_vision_tokens ({max_cat_vis})",
                    sanitize_hud_text(&ct.category),
                    ct.latest_vision_tokens
                ));
            }
        }
    }
    if let Some(max_suite_p95) = gates.max_suite_latest_p95_latency_us {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.latest_p95_latency_us > max_suite_p95
            {
                violations.push(format!(
                    "suite '{}' latest p95 latency {}us exceeded max_suite_latest_p95_latency_us ({max_suite_p95}us)",
                    sanitize_hud_text(&st.suite_name),
                    st.latest_p95_latency_us
                ));
            }
        }
    }
    if let Some(max_suite_vis) = gates.max_suite_latest_vision_tokens {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.latest_vision_tokens > max_suite_vis
            {
                violations.push(format!(
                    "suite '{}' latest vision tokens {} exceeded max_suite_latest_vision_tokens ({max_suite_vis})",
                    sanitize_hud_text(&st.suite_name),
                    st.latest_vision_tokens
                ));
            }
        }
    }
    if let Some(max_p1_streak) = gates.max_consecutive_pass_at_1_drops {
        let streak = trailing_drop_streak_for(&report.points, |p| p.pass_at_1_pct);
        if streak > max_p1_streak {
            violations.push(format!(
                "trailing consecutive Pass@1 drop streak {streak} exceeded max_consecutive_pass_at_1_drops ({max_p1_streak})"
            ));
        }
    }
    if let Some(max_all_streak) = gates.max_consecutive_pass_all_drops {
        let streak = trailing_drop_streak_for(&report.points, |p| p.pass_all_pct);
        if streak > max_all_streak {
            violations.push(format!(
                "trailing consecutive Pass^{} drop streak {streak} exceeded max_consecutive_pass_all_drops ({max_all_streak})",
                report.trials
            ));
        }
    }
    if let Some(max_p50) = gates.max_latest_p50_latency_us {
        let latest_p50 = last_point.p50_latency_us;
        if latest_p50 > max_p50 {
            violations.push(format!(
                "latest p50 latency {latest_p50}us exceeded max_latest_p50_latency_us ({max_p50}us)"
            ));
        }
    }
    if let Some(max_p95_inc) = gates.max_consecutive_p95_latency_increases {
        let streak = trailing_u64_increase_streak_for(&report.points, |p| p.p95_latency_us);
        if streak > max_p95_inc {
            violations.push(format!(
                "trailing consecutive p95 latency increase streak {streak} exceeded max_consecutive_p95_latency_increases ({max_p95_inc})"
            ));
        }
    }
    if let Some(max_vis_inc) = gates.max_consecutive_vision_tokens_increases {
        let streak = trailing_u64_increase_streak_for(&report.points, |p| p.total_vision_tokens);
        if streak > max_vis_inc {
            violations.push(format!(
                "trailing consecutive vision tokens increase streak {streak} exceeded max_consecutive_vision_tokens_increases ({max_vis_inc})"
            ));
        }
    }
    if let Some(max_cat_p1_streak) = gates.max_category_consecutive_pass_at_1_drops {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.consecutive_pass_at_1_drops > max_cat_p1_streak
            {
                violations.push(format!(
                    "category '{}' trailing consecutive Pass@1 drop streak {} exceeded max_category_consecutive_pass_at_1_drops ({max_cat_p1_streak})",
                    sanitize_hud_text(&ct.category),
                    ct.consecutive_pass_at_1_drops
                ));
            }
        }
    }
    if let Some(max_cat_all_streak) = gates.max_category_consecutive_pass_all_drops {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.consecutive_pass_all_drops > max_cat_all_streak
            {
                violations.push(format!(
                    "category '{}' trailing consecutive Pass^{} drop streak {} exceeded max_category_consecutive_pass_all_drops ({max_cat_all_streak})",
                    sanitize_hud_text(&ct.category),
                    report.trials,
                    ct.consecutive_pass_all_drops
                ));
            }
        }
    }
    if let Some(max_suite_p1_streak) = gates.max_suite_consecutive_pass_at_1_drops {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.consecutive_pass_at_1_drops > max_suite_p1_streak
            {
                violations.push(format!(
                    "suite '{}' trailing consecutive Pass@1 drop streak {} exceeded max_suite_consecutive_pass_at_1_drops ({max_suite_p1_streak})",
                    sanitize_hud_text(&st.suite_name),
                    st.consecutive_pass_at_1_drops
                ));
            }
        }
    }
    if let Some(max_suite_all_streak) = gates.max_suite_consecutive_pass_all_drops {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.consecutive_pass_all_drops > max_suite_all_streak
            {
                violations.push(format!(
                    "suite '{}' trailing consecutive Pass^{} drop streak {} exceeded max_suite_consecutive_pass_all_drops ({max_suite_all_streak})",
                    sanitize_hud_text(&st.suite_name),
                    report.trials,
                    st.consecutive_pass_all_drops
                ));
            }
        }
    }
    if let Some(max_p50_inc) = gates.max_consecutive_p50_latency_increases {
        let streak = trailing_u64_increase_streak_for(&report.points, |p| p.p50_latency_us);
        if streak > max_p50_inc {
            violations.push(format!(
                "trailing consecutive p50 latency increase streak {streak} exceeded max_consecutive_p50_latency_increases ({max_p50_inc})"
            ));
        }
    }
    if let Some(max_err_inc) = gates.max_consecutive_transport_errors_increases {
        let streak = trailing_u64_increase_streak_for(&report.points, |p| p.total_transport_errors);
        if streak > max_err_inc {
            violations.push(format!(
                "trailing consecutive transport errors increase streak {streak} exceeded max_consecutive_transport_errors_increases ({max_err_inc})"
            ));
        }
    }
    if let Some(max_cat_p95_inc) = gates.max_category_consecutive_p95_latency_increases {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.consecutive_p95_latency_increases > max_cat_p95_inc
            {
                violations.push(format!(
                    "category '{}' trailing consecutive p95 latency increase streak {} exceeded max_category_consecutive_p95_latency_increases ({max_cat_p95_inc})",
                    sanitize_hud_text(&ct.category),
                    ct.consecutive_p95_latency_increases
                ));
            }
        }
    }
    if let Some(max_cat_vis_inc) = gates.max_category_consecutive_vision_tokens_increases {
        for ct in &report.category_trends {
            if ct.present_in_latest
                && !removed_categories_set.contains(ct.category.as_str())
                && ct.consecutive_vision_tokens_increases > max_cat_vis_inc
            {
                violations.push(format!(
                    "category '{}' trailing consecutive vision tokens increase streak {} exceeded max_category_consecutive_vision_tokens_increases ({max_cat_vis_inc})",
                    sanitize_hud_text(&ct.category),
                    ct.consecutive_vision_tokens_increases
                ));
            }
        }
    }
    if let Some(max_suite_p95_inc) = gates.max_suite_consecutive_p95_latency_increases {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.consecutive_p95_latency_increases > max_suite_p95_inc
            {
                violations.push(format!(
                    "suite '{}' trailing consecutive p95 latency increase streak {} exceeded max_suite_consecutive_p95_latency_increases ({max_suite_p95_inc})",
                    sanitize_hud_text(&st.suite_name),
                    st.consecutive_p95_latency_increases
                ));
            }
        }
    }
    if let Some(max_suite_vis_inc) = gates.max_suite_consecutive_vision_tokens_increases {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.consecutive_vision_tokens_increases > max_suite_vis_inc
            {
                violations.push(format!(
                    "suite '{}' trailing consecutive vision tokens increase streak {} exceeded max_suite_consecutive_vision_tokens_increases ({max_suite_vis_inc})",
                    sanitize_hud_text(&st.suite_name),
                    st.consecutive_vision_tokens_increases
                ));
            }
        }
    }
    if let Some(max_suite_err_inc) = gates.max_suite_consecutive_transport_errors_increases {
        for st in &report.suite_trends {
            if st.present_in_latest
                && !removed_suites_set.contains(st.suite_name.as_str())
                && st.consecutive_transport_errors_increases > max_suite_err_inc
            {
                violations.push(format!(
                    "suite '{}' trailing consecutive transport errors increase streak {} exceeded max_suite_consecutive_transport_errors_increases ({max_suite_err_inc})",
                    sanitize_hud_text(&st.suite_name),
                    st.consecutive_transport_errors_increases
                ));
            }
        }
    }
    Ok(violations)
}

fn trailing_u64_increase_streak_for(
    points: &[BenchTrendPoint],
    metric: impl Fn(&BenchTrendPoint) -> u64,
) -> usize {
    let mut streak = 0usize;
    for pair in points.windows(2).rev() {
        if metric(&pair[1]) > metric(&pair[0]) {
            streak += 1;
        } else {
            break;
        }
    }
    streak
}

fn peak_drawdown_for(points: &[BenchTrendPoint], metric: impl Fn(&BenchTrendPoint) -> f64) -> f64 {
    let Some(last) = points.last() else {
        return 0.0;
    };
    let latest = metric(last);
    let peak = points.iter().map(&metric).fold(latest, f64::max);
    (peak - latest).max(0.0)
}

fn trailing_drop_streak_for(
    points: &[BenchTrendPoint],
    metric: impl Fn(&BenchTrendPoint) -> f64,
) -> usize {
    let mut streak = 0usize;
    for pair in points.windows(2).rev() {
        let prev = metric(&pair[0]);
        let curr = metric(&pair[1]);
        if curr + TREND_FLOAT_EPS < prev {
            streak += 1;
        } else {
            break;
        }
    }
    streak
}

fn format_sanitized_preview(items: &[String], max_shown: usize) -> String {
    let shown: Vec<String> = items
        .iter()
        .take(max_shown)
        .map(|s| sanitize_hud_text(s))
        .collect();
    if items.len() > max_shown {
        format!("{} (+{} more)", shown.join(", "), items.len() - max_shown)
    } else {
        shown.join(", ")
    }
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

fn default_true() -> bool {
    true
}

/// Per-category trend progression across a multi-run benchmark series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrendCategorySummary {
    pub category: String,
    pub runs_observed: usize,
    pub first_pass_at_1_pct: f64,
    pub latest_pass_at_1_pct: f64,
    pub pass_at_1_delta_pp: f64,
    pub first_pass_all_pct: f64,
    pub latest_pass_all_pct: f64,
    pub pass_all_delta_pp: f64,
    pub min_pass_at_1_pct: f64,
    pub max_pass_at_1_pct: f64,
    #[serde(default)]
    pub first_p95_latency_us: u64,
    #[serde(default)]
    pub latest_p95_latency_us: u64,
    #[serde(default)]
    pub p95_latency_delta_us: i64,
    #[serde(default)]
    pub first_vision_tokens: u64,
    #[serde(default)]
    pub latest_vision_tokens: u64,
    #[serde(default)]
    pub vision_tokens_delta: i64,
    #[serde(default)]
    pub peak_pass_at_1_drop_pp: f64,
    #[serde(default)]
    pub peak_pass_all_drop_pp: f64,
    /// Trailing consecutive `Pass@1` drops (`curr + TREND_FLOAT_EPS < prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_pass_at_1_drops: usize,
    /// Trailing consecutive `Pass^k` drops (`curr + TREND_FLOAT_EPS < prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_pass_all_drops: usize,
    /// Trailing consecutive `p95_latency_us` increases (`curr > prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_p95_latency_increases: usize,
    /// Trailing consecutive `vision_tokens` increases (`curr > prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_vision_tokens_increases: usize,
    #[serde(default = "default_true")]
    pub present_in_latest: bool,
}

impl Default for TrendCategorySummary {
    fn default() -> Self {
        Self {
            category: String::new(),
            runs_observed: 0,
            first_pass_at_1_pct: 0.0,
            latest_pass_at_1_pct: 0.0,
            pass_at_1_delta_pp: 0.0,
            first_pass_all_pct: 0.0,
            latest_pass_all_pct: 0.0,
            pass_all_delta_pp: 0.0,
            min_pass_at_1_pct: 0.0,
            max_pass_at_1_pct: 0.0,
            first_p95_latency_us: 0,
            latest_p95_latency_us: 0,
            p95_latency_delta_us: 0,
            first_vision_tokens: 0,
            latest_vision_tokens: 0,
            vision_tokens_delta: 0,
            peak_pass_at_1_drop_pp: 0.0,
            peak_pass_all_drop_pp: 0.0,
            consecutive_pass_at_1_drops: 0,
            consecutive_pass_all_drops: 0,
            consecutive_p95_latency_increases: 0,
            consecutive_vision_tokens_increases: 0,
            present_in_latest: true,
        }
    }
}

/// Per-suite trend progression across a multi-run benchmark pack series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrendSuiteSummary {
    pub suite_name: String,
    pub runs_observed: usize,
    pub first_pass_at_1_pct: f64,
    pub latest_pass_at_1_pct: f64,
    pub pass_at_1_delta_pp: f64,
    pub first_pass_all_pct: f64,
    pub latest_pass_all_pct: f64,
    pub pass_all_delta_pp: f64,
    pub min_pass_at_1_pct: f64,
    pub max_pass_at_1_pct: f64,
    #[serde(default)]
    pub first_p95_latency_us: u64,
    #[serde(default)]
    pub latest_p95_latency_us: u64,
    #[serde(default)]
    pub p95_latency_delta_us: i64,
    #[serde(default)]
    pub first_vision_tokens: u64,
    #[serde(default)]
    pub latest_vision_tokens: u64,
    #[serde(default)]
    pub vision_tokens_delta: i64,
    #[serde(default)]
    pub first_transport_errors: u64,
    #[serde(default)]
    pub latest_transport_errors: u64,
    #[serde(default)]
    pub transport_errors_delta: i64,
    #[serde(default)]
    pub peak_pass_at_1_drop_pp: f64,
    #[serde(default)]
    pub peak_pass_all_drop_pp: f64,
    /// Trailing consecutive `Pass@1` drops (`curr + TREND_FLOAT_EPS < prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_pass_at_1_drops: usize,
    /// Trailing consecutive `Pass^k` drops (`curr + TREND_FLOAT_EPS < prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_pass_all_drops: usize,
    /// Trailing consecutive `p95_latency_us` increases (`curr > prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_p95_latency_increases: usize,
    /// Trailing consecutive `total_vision_tokens` increases (`curr > prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_vision_tokens_increases: usize,
    /// Trailing consecutive `transport_errors` increases (`curr > prev`) across observed runs with `total_tasks > 0`.
    #[serde(default)]
    pub consecutive_transport_errors_increases: usize,
    #[serde(default = "default_true")]
    pub present_in_latest: bool,
}

impl Default for TrendSuiteSummary {
    fn default() -> Self {
        Self {
            suite_name: String::new(),
            runs_observed: 0,
            first_pass_at_1_pct: 0.0,
            latest_pass_at_1_pct: 0.0,
            pass_at_1_delta_pp: 0.0,
            first_pass_all_pct: 0.0,
            latest_pass_all_pct: 0.0,
            pass_all_delta_pp: 0.0,
            min_pass_at_1_pct: 0.0,
            max_pass_at_1_pct: 0.0,
            first_p95_latency_us: 0,
            latest_p95_latency_us: 0,
            p95_latency_delta_us: 0,
            first_vision_tokens: 0,
            latest_vision_tokens: 0,
            vision_tokens_delta: 0,
            first_transport_errors: 0,
            latest_transport_errors: 0,
            transport_errors_delta: 0,
            peak_pass_at_1_drop_pp: 0.0,
            peak_pass_all_drop_pp: 0.0,
            consecutive_pass_at_1_drops: 0,
            consecutive_pass_all_drops: 0,
            consecutive_p95_latency_increases: 0,
            consecutive_vision_tokens_increases: 0,
            consecutive_transport_errors_increases: 0,
            present_in_latest: true,
        }
    }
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
    #[serde(default)]
    pub peak_pass_at_1_drop_pp: f64,
    #[serde(default)]
    pub peak_pass_all_drop_pp: f64,
    #[serde(default)]
    pub consecutive_pass_at_1_drops: usize,
    #[serde(default)]
    pub consecutive_pass_all_drops: usize,
    #[serde(default)]
    pub consecutive_p95_latency_increases: usize,
    #[serde(default)]
    pub consecutive_vision_tokens_increases: usize,
    #[serde(default)]
    pub consecutive_p50_latency_increases: usize,
    #[serde(default)]
    pub consecutive_transport_errors_increases: usize,
    pub flaky_tasks: Vec<FlakyTaskSummary>,
    #[serde(default)]
    pub category_trends: Vec<TrendCategorySummary>,
    #[serde(default)]
    pub suite_trends: Vec<TrendSuiteSummary>,
    #[serde(default)]
    pub removed_suites: Vec<String>,
    #[serde(default)]
    pub removed_categories: Vec<String>,
    #[serde(default)]
    pub removed_tasks: Vec<String>,
    #[serde(default)]
    pub added_suites: Vec<String>,
    #[serde(default)]
    pub added_categories: Vec<String>,
    #[serde(default)]
    pub added_tasks: Vec<String>,
}

struct CategoryTrendAcc {
    runs_observed: usize,
    first_pass_at_1_pct: f64,
    latest_pass_at_1_pct: f64,
    first_pass_all_pct: f64,
    latest_pass_all_pct: f64,
    min_pass_at_1_pct: f64,
    max_pass_at_1_pct: f64,
    max_pass_all_pct: f64,
    first_p95_latency_us: u64,
    latest_p95_latency_us: u64,
    first_vision_tokens: u64,
    latest_vision_tokens: u64,
    consecutive_pass_at_1_drops: usize,
    consecutive_pass_all_drops: usize,
    consecutive_p95_latency_increases: usize,
    consecutive_vision_tokens_increases: usize,
}

impl CategoryTrendAcc {
    fn new(row: &BenchBreakdownRow) -> Self {
        Self {
            runs_observed: 1,
            first_pass_at_1_pct: row.pass_at_1_pct,
            latest_pass_at_1_pct: row.pass_at_1_pct,
            first_pass_all_pct: row.pass_all_pct,
            latest_pass_all_pct: row.pass_all_pct,
            min_pass_at_1_pct: row.pass_at_1_pct,
            max_pass_at_1_pct: row.pass_at_1_pct,
            max_pass_all_pct: row.pass_all_pct,
            first_p95_latency_us: row.p95_latency_us,
            latest_p95_latency_us: row.p95_latency_us,
            first_vision_tokens: row.vision_tokens,
            latest_vision_tokens: row.vision_tokens,
            consecutive_pass_at_1_drops: 0,
            consecutive_pass_all_drops: 0,
            consecutive_p95_latency_increases: 0,
            consecutive_vision_tokens_increases: 0,
        }
    }

    fn record(&mut self, row: &BenchBreakdownRow) {
        if row.pass_at_1_pct + TREND_FLOAT_EPS < self.latest_pass_at_1_pct {
            self.consecutive_pass_at_1_drops = self.consecutive_pass_at_1_drops.saturating_add(1);
        } else {
            self.consecutive_pass_at_1_drops = 0;
        }
        if row.pass_all_pct + TREND_FLOAT_EPS < self.latest_pass_all_pct {
            self.consecutive_pass_all_drops = self.consecutive_pass_all_drops.saturating_add(1);
        } else {
            self.consecutive_pass_all_drops = 0;
        }
        if row.p95_latency_us > self.latest_p95_latency_us {
            self.consecutive_p95_latency_increases =
                self.consecutive_p95_latency_increases.saturating_add(1);
        } else {
            self.consecutive_p95_latency_increases = 0;
        }
        if row.vision_tokens > self.latest_vision_tokens {
            self.consecutive_vision_tokens_increases =
                self.consecutive_vision_tokens_increases.saturating_add(1);
        } else {
            self.consecutive_vision_tokens_increases = 0;
        }
        self.runs_observed = self.runs_observed.saturating_add(1);
        self.latest_pass_at_1_pct = row.pass_at_1_pct;
        self.latest_pass_all_pct = row.pass_all_pct;
        if row.pass_at_1_pct < self.min_pass_at_1_pct {
            self.min_pass_at_1_pct = row.pass_at_1_pct;
        }
        if row.pass_at_1_pct > self.max_pass_at_1_pct {
            self.max_pass_at_1_pct = row.pass_at_1_pct;
        }
        if row.pass_all_pct > self.max_pass_all_pct {
            self.max_pass_all_pct = row.pass_all_pct;
        }
        self.latest_p95_latency_us = row.p95_latency_us;
        self.latest_vision_tokens = row.vision_tokens;
    }
}

fn record_run_category_rows(
    rows: &[BenchBreakdownRow],
    category_history: &mut BTreeMap<String, CategoryTrendAcc>,
) -> Result<(), BenchDiffError> {
    for row in rows {
        if row.total_tasks == 0 {
            continue;
        }
        if let Some(acc) = category_history.get_mut(&row.label) {
            acc.record(row);
        } else {
            if category_history.len() >= MAX_TREND_CATEGORIES {
                return Err(BenchDiffError::IncompatibleReports(format!(
                    "benchmark trend exceeds maximum unique category cap ({MAX_TREND_CATEGORIES})"
                )));
            }
            category_history.insert(row.label.clone(), CategoryTrendAcc::new(row));
        }
    }
    Ok(())
}

struct SuiteTrendAcc {
    runs_observed: usize,
    first_pass_at_1_pct: f64,
    latest_pass_at_1_pct: f64,
    first_pass_all_pct: f64,
    latest_pass_all_pct: f64,
    min_pass_at_1_pct: f64,
    max_pass_at_1_pct: f64,
    max_pass_all_pct: f64,
    first_p95_latency_us: u64,
    latest_p95_latency_us: u64,
    first_vision_tokens: u64,
    latest_vision_tokens: u64,
    first_transport_errors: u64,
    latest_transport_errors: u64,
    consecutive_pass_at_1_drops: usize,
    consecutive_pass_all_drops: usize,
    consecutive_p95_latency_increases: usize,
    consecutive_vision_tokens_increases: usize,
    consecutive_transport_errors_increases: usize,
}

impl SuiteTrendAcc {
    fn new(suite: &LiveBenchReport) -> Self {
        Self {
            runs_observed: 1,
            first_pass_at_1_pct: suite.pass_at_1_pct,
            latest_pass_at_1_pct: suite.pass_at_1_pct,
            first_pass_all_pct: suite.pass_all_pct,
            latest_pass_all_pct: suite.pass_all_pct,
            min_pass_at_1_pct: suite.pass_at_1_pct,
            max_pass_at_1_pct: suite.pass_at_1_pct,
            max_pass_all_pct: suite.pass_all_pct,
            first_p95_latency_us: suite.p95_latency_us,
            latest_p95_latency_us: suite.p95_latency_us,
            first_vision_tokens: suite.total_vision_tokens,
            latest_vision_tokens: suite.total_vision_tokens,
            first_transport_errors: suite.transport_errors,
            latest_transport_errors: suite.transport_errors,
            consecutive_pass_at_1_drops: 0,
            consecutive_pass_all_drops: 0,
            consecutive_p95_latency_increases: 0,
            consecutive_vision_tokens_increases: 0,
            consecutive_transport_errors_increases: 0,
        }
    }

    fn record(&mut self, suite: &LiveBenchReport) {
        if suite.pass_at_1_pct + TREND_FLOAT_EPS < self.latest_pass_at_1_pct {
            self.consecutive_pass_at_1_drops = self.consecutive_pass_at_1_drops.saturating_add(1);
        } else {
            self.consecutive_pass_at_1_drops = 0;
        }
        if suite.pass_all_pct + TREND_FLOAT_EPS < self.latest_pass_all_pct {
            self.consecutive_pass_all_drops = self.consecutive_pass_all_drops.saturating_add(1);
        } else {
            self.consecutive_pass_all_drops = 0;
        }
        if suite.p95_latency_us > self.latest_p95_latency_us {
            self.consecutive_p95_latency_increases =
                self.consecutive_p95_latency_increases.saturating_add(1);
        } else {
            self.consecutive_p95_latency_increases = 0;
        }
        if suite.total_vision_tokens > self.latest_vision_tokens {
            self.consecutive_vision_tokens_increases =
                self.consecutive_vision_tokens_increases.saturating_add(1);
        } else {
            self.consecutive_vision_tokens_increases = 0;
        }
        if suite.transport_errors > self.latest_transport_errors {
            self.consecutive_transport_errors_increases = self
                .consecutive_transport_errors_increases
                .saturating_add(1);
        } else {
            self.consecutive_transport_errors_increases = 0;
        }
        self.runs_observed = self.runs_observed.saturating_add(1);
        self.latest_pass_at_1_pct = suite.pass_at_1_pct;
        self.latest_pass_all_pct = suite.pass_all_pct;
        if suite.pass_at_1_pct < self.min_pass_at_1_pct {
            self.min_pass_at_1_pct = suite.pass_at_1_pct;
        }
        if suite.pass_at_1_pct > self.max_pass_at_1_pct {
            self.max_pass_at_1_pct = suite.pass_at_1_pct;
        }
        if suite.pass_all_pct > self.max_pass_all_pct {
            self.max_pass_all_pct = suite.pass_all_pct;
        }
        self.latest_p95_latency_us = suite.p95_latency_us;
        self.latest_vision_tokens = suite.total_vision_tokens;
        self.latest_transport_errors = suite.transport_errors;
    }
}

fn record_run_suite_rows(
    suites: &[LiveBenchReport],
    suite_history: &mut BTreeMap<String, SuiteTrendAcc>,
) -> Result<(), BenchDiffError> {
    for suite in suites {
        if suite.total_tasks == 0 {
            continue;
        }
        if let Some(acc) = suite_history.get_mut(&suite.suite_name) {
            acc.record(suite);
        } else {
            if suite_history.len() >= MAX_TREND_SUITES {
                return Err(BenchDiffError::IncompatibleReports(format!(
                    "benchmark trend exceeds maximum unique suite cap ({MAX_TREND_SUITES})"
                )));
            }
            suite_history.insert(suite.suite_name.clone(), SuiteTrendAcc::new(suite));
        }
    }
    Ok(())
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
    let mut category_history: BTreeMap<String, CategoryTrendAcc> = BTreeMap::new();
    let mut suite_history: BTreeMap<String, SuiteTrendAcc> = BTreeMap::new();
    let mut first_tasks: BTreeSet<(Option<String>, String)> = BTreeSet::new();
    let mut latest_tasks: BTreeSet<(Option<String>, String)> = BTreeSet::new();
    let mut first_categories: BTreeSet<String> = BTreeSet::new();
    let mut latest_categories: BTreeSet<String> = BTreeSet::new();
    let mut first_suites: BTreeSet<String> = BTreeSet::new();
    let mut latest_suites: BTreeSet<String> = BTreeSet::new();
    let last_idx = paths.len() - 1;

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
                    if idx == 0 {
                        first_tasks.insert((None, r.id.clone()));
                    }
                    if idx == last_idx {
                        latest_tasks.insert((None, r.id.clone()));
                    }
                }
                let run_rows = derive_category_rows_from_report(&report);
                record_run_category_rows(&run_rows, &mut category_history)?;
                for row in &run_rows {
                    if row.total_tasks == 0 {
                        continue;
                    }
                    if idx == 0 {
                        first_categories.insert(row.label.clone());
                    }
                    if idx == last_idx {
                        latest_categories.insert(row.label.clone());
                    }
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
                        if idx == 0 {
                            first_tasks.insert((Some(suite.suite_name.clone()), r.id.clone()));
                        }
                        if idx == last_idx {
                            latest_tasks.insert((Some(suite.suite_name.clone()), r.id.clone()));
                        }
                    }
                }
                let run_rows = derive_pack_category_rows(&pack);
                record_run_category_rows(&run_rows, &mut category_history)?;
                for row in &run_rows {
                    if row.total_tasks == 0 {
                        continue;
                    }
                    if idx == 0 {
                        first_categories.insert(row.label.clone());
                    }
                    if idx == last_idx {
                        latest_categories.insert(row.label.clone());
                    }
                }
                record_run_suite_rows(&pack.suites, &mut suite_history)?;
                for suite in &pack.suites {
                    if suite.total_tasks == 0 {
                        continue;
                    }
                    if idx == 0 {
                        first_suites.insert(suite.suite_name.clone());
                    }
                    if idx == last_idx {
                        latest_suites.insert(suite.suite_name.clone());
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
    let mut max_pass_all_pct = first.pass_all_pct;
    let mut min_p95_latency_us = first.p95_latency_us;
    let mut max_p95_latency_us = first.p95_latency_us;
    for p in &points[1..] {
        if p.pass_at_1_pct < min_pass_at_1_pct {
            min_pass_at_1_pct = p.pass_at_1_pct;
        }
        if p.pass_at_1_pct > max_pass_at_1_pct {
            max_pass_at_1_pct = p.pass_at_1_pct;
        }
        if p.pass_all_pct > max_pass_all_pct {
            max_pass_all_pct = p.pass_all_pct;
        }
        if p.p95_latency_us < min_p95_latency_us {
            min_p95_latency_us = p.p95_latency_us;
        }
        if p.p95_latency_us > max_p95_latency_us {
            max_p95_latency_us = p.p95_latency_us;
        }
    }
    let peak_pass_at_1_drop_pp = (max_pass_at_1_pct - last.pass_at_1_pct).max(0.0);
    let peak_pass_all_drop_pp = (max_pass_all_pct - last.pass_all_pct).max(0.0);
    let consecutive_pass_at_1_drops = trailing_drop_streak_for(&points, |p| p.pass_at_1_pct);
    let consecutive_pass_all_drops = trailing_drop_streak_for(&points, |p| p.pass_all_pct);
    let consecutive_p95_latency_increases =
        trailing_u64_increase_streak_for(&points, |p| p.p95_latency_us);
    let consecutive_vision_tokens_increases =
        trailing_u64_increase_streak_for(&points, |p| p.total_vision_tokens);
    let consecutive_p50_latency_increases =
        trailing_u64_increase_streak_for(&points, |p| p.p50_latency_us);
    let consecutive_transport_errors_increases =
        trailing_u64_increase_streak_for(&points, |p| p.total_transport_errors);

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

    let category_trends: Vec<TrendCategorySummary> = category_history
        .into_iter()
        .map(|(category, acc)| {
            let present_in_latest = latest_categories.contains(&category);
            TrendCategorySummary {
                category,
                runs_observed: acc.runs_observed,
                first_pass_at_1_pct: acc.first_pass_at_1_pct,
                latest_pass_at_1_pct: acc.latest_pass_at_1_pct,
                pass_at_1_delta_pp: acc.latest_pass_at_1_pct - acc.first_pass_at_1_pct,
                first_pass_all_pct: acc.first_pass_all_pct,
                latest_pass_all_pct: acc.latest_pass_all_pct,
                pass_all_delta_pp: acc.latest_pass_all_pct - acc.first_pass_all_pct,
                min_pass_at_1_pct: acc.min_pass_at_1_pct,
                max_pass_at_1_pct: acc.max_pass_at_1_pct,
                first_p95_latency_us: acc.first_p95_latency_us,
                latest_p95_latency_us: acc.latest_p95_latency_us,
                p95_latency_delta_us: saturating_u64_delta(
                    acc.latest_p95_latency_us,
                    acc.first_p95_latency_us,
                ),
                first_vision_tokens: acc.first_vision_tokens,
                latest_vision_tokens: acc.latest_vision_tokens,
                vision_tokens_delta: saturating_u64_delta(
                    acc.latest_vision_tokens,
                    acc.first_vision_tokens,
                ),
                peak_pass_at_1_drop_pp: (acc.max_pass_at_1_pct - acc.latest_pass_at_1_pct).max(0.0),
                peak_pass_all_drop_pp: (acc.max_pass_all_pct - acc.latest_pass_all_pct).max(0.0),
                consecutive_pass_at_1_drops: acc.consecutive_pass_at_1_drops,
                consecutive_pass_all_drops: acc.consecutive_pass_all_drops,
                consecutive_p95_latency_increases: acc.consecutive_p95_latency_increases,
                consecutive_vision_tokens_increases: acc.consecutive_vision_tokens_increases,
                present_in_latest,
            }
        })
        .collect();

    let suite_trends: Vec<TrendSuiteSummary> = suite_history
        .into_iter()
        .map(|(suite_name, acc)| {
            let present_in_latest = latest_suites.contains(&suite_name);
            TrendSuiteSummary {
                suite_name,
                runs_observed: acc.runs_observed,
                first_pass_at_1_pct: acc.first_pass_at_1_pct,
                latest_pass_at_1_pct: acc.latest_pass_at_1_pct,
                pass_at_1_delta_pp: acc.latest_pass_at_1_pct - acc.first_pass_at_1_pct,
                first_pass_all_pct: acc.first_pass_all_pct,
                latest_pass_all_pct: acc.latest_pass_all_pct,
                pass_all_delta_pp: acc.latest_pass_all_pct - acc.first_pass_all_pct,
                min_pass_at_1_pct: acc.min_pass_at_1_pct,
                max_pass_at_1_pct: acc.max_pass_at_1_pct,
                first_p95_latency_us: acc.first_p95_latency_us,
                latest_p95_latency_us: acc.latest_p95_latency_us,
                p95_latency_delta_us: saturating_u64_delta(
                    acc.latest_p95_latency_us,
                    acc.first_p95_latency_us,
                ),
                first_vision_tokens: acc.first_vision_tokens,
                latest_vision_tokens: acc.latest_vision_tokens,
                vision_tokens_delta: saturating_u64_delta(
                    acc.latest_vision_tokens,
                    acc.first_vision_tokens,
                ),
                first_transport_errors: acc.first_transport_errors,
                latest_transport_errors: acc.latest_transport_errors,
                transport_errors_delta: saturating_u64_delta(
                    acc.latest_transport_errors,
                    acc.first_transport_errors,
                ),
                peak_pass_at_1_drop_pp: (acc.max_pass_at_1_pct - acc.latest_pass_at_1_pct).max(0.0),
                peak_pass_all_drop_pp: (acc.max_pass_all_pct - acc.latest_pass_all_pct).max(0.0),
                consecutive_pass_at_1_drops: acc.consecutive_pass_at_1_drops,
                consecutive_pass_all_drops: acc.consecutive_pass_all_drops,
                consecutive_p95_latency_increases: acc.consecutive_p95_latency_increases,
                consecutive_vision_tokens_increases: acc.consecutive_vision_tokens_increases,
                consecutive_transport_errors_increases: acc.consecutive_transport_errors_increases,
                present_in_latest,
            }
        })
        .collect();

    let removed_suites: Vec<String> = first_suites.difference(&latest_suites).cloned().collect();
    let removed_categories: Vec<String> = first_categories
        .difference(&latest_categories)
        .cloned()
        .collect();
    let mut removed_tasks: Vec<String> = first_tasks
        .difference(&latest_tasks)
        .map(|(suite_name, id)| match suite_name {
            Some(suite) => format!("{suite}::{id}"),
            None => id.clone(),
        })
        .collect();
    removed_tasks.sort();
    let added_suites: Vec<String> = latest_suites.difference(&first_suites).cloned().collect();
    let added_categories: Vec<String> = latest_categories
        .difference(&first_categories)
        .cloned()
        .collect();
    let mut added_tasks: Vec<String> = latest_tasks
        .difference(&first_tasks)
        .map(|(suite_name, id)| match suite_name {
            Some(suite) => format!("{suite}::{id}"),
            None => id.clone(),
        })
        .collect();
    added_tasks.sort();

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
        peak_pass_at_1_drop_pp,
        peak_pass_all_drop_pp,
        consecutive_pass_at_1_drops,
        consecutive_pass_all_drops,
        consecutive_p95_latency_increases,
        consecutive_vision_tokens_increases,
        consecutive_p50_latency_increases,
        consecutive_transport_errors_increases,
        flaky_tasks,
        category_trends,
        suite_trends,
        removed_suites,
        removed_categories,
        removed_tasks,
        added_suites,
        added_categories,
        added_tasks,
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
        "- **Range:** Pass@1 `{:.1}%..={:.1}%`, p95 `{}us..={}us`, Peak Pass@1 Drawdown `{:.1}pp`, Peak Pass^{} Drawdown `{:.1}pp`",
        report.min_pass_at_1_pct,
        report.max_pass_at_1_pct,
        report.min_p95_latency_us,
        report.max_p95_latency_us,
        report.peak_pass_at_1_drop_pp,
        report.trials,
        report.peak_pass_all_drop_pp
    );
    let _ = writeln!(
        md,
        "- **Trailing Drop Streak:** Pass@1 `{}`, Pass^{} `{}` | **Increase Streak:** p50 `{}`, p95 `{}`, Vision `{}`, Transport `{}`",
        report.consecutive_pass_at_1_drops,
        report.trials,
        report.consecutive_pass_all_drops,
        report.consecutive_p50_latency_increases,
        report.consecutive_p95_latency_increases,
        report.consecutive_vision_tokens_increases,
        report.consecutive_transport_errors_increases
    );
    if !report.suite_trends.is_empty() {
        let _ = writeln!(md);
        let _ = writeln!(md, "### Suite Trends");
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "| Suite | Runs | First Pass@1 | Latest Pass@1 | Pass@1 Δ | Peak Pass@1 Drop | First Pass^{} | Latest Pass^{} | Pass^{} Δ | Peak Pass^{} Drop | p95 Δ | Vision Δ | Transport Δ | Drop Streak | Inc Streak |",
            report.trials, report.trials, report.trials, report.trials
        );
        let _ = writeln!(
            md,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for st in &report.suite_trends {
            let _ = writeln!(
                md,
                "| {} | {} | {:.1}% | {:.1}% | {:+.1}pp | {:.1}pp | {:.1}% | {:.1}% | {:+.1}pp | {:.1}pp | {:+}us | {:+} | {:+} | {}/{} | {}/{}/{} |",
                sanitize_markdown_cell(&st.suite_name),
                st.runs_observed,
                st.first_pass_at_1_pct,
                st.latest_pass_at_1_pct,
                st.pass_at_1_delta_pp,
                st.peak_pass_at_1_drop_pp,
                st.first_pass_all_pct,
                st.latest_pass_all_pct,
                st.pass_all_delta_pp,
                st.peak_pass_all_drop_pp,
                st.p95_latency_delta_us,
                st.vision_tokens_delta,
                st.transport_errors_delta,
                st.consecutive_pass_at_1_drops,
                st.consecutive_pass_all_drops,
                st.consecutive_p95_latency_increases,
                st.consecutive_vision_tokens_increases,
                st.consecutive_transport_errors_increases
            );
        }
    }
    if !report.category_trends.is_empty() {
        let _ = writeln!(md);
        let _ = writeln!(md, "### Category Trends");
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "| Category | Runs | First Pass@1 | Latest Pass@1 | Pass@1 Δ | Peak Pass@1 Drop | First Pass^{} | Latest Pass^{} | Pass^{} Δ | Peak Pass^{} Drop | p95 Δ | Vision Δ | Drop Streak | Inc Streak |",
            report.trials, report.trials, report.trials, report.trials
        );
        let _ = writeln!(
            md,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for ct in &report.category_trends {
            let _ = writeln!(
                md,
                "| {} | {} | {:.1}% | {:.1}% | {:+.1}pp | {:.1}pp | {:.1}% | {:.1}% | {:+.1}pp | {:.1}pp | {:+}us | {:+} | {}/{} | {}/{} |",
                sanitize_markdown_cell(&ct.category),
                ct.runs_observed,
                ct.first_pass_at_1_pct,
                ct.latest_pass_at_1_pct,
                ct.pass_at_1_delta_pp,
                ct.peak_pass_at_1_drop_pp,
                ct.first_pass_all_pct,
                ct.latest_pass_all_pct,
                ct.pass_all_delta_pp,
                ct.peak_pass_all_drop_pp,
                ct.p95_latency_delta_us,
                ct.vision_tokens_delta,
                ct.consecutive_pass_at_1_drops,
                ct.consecutive_pass_all_drops,
                ct.consecutive_p95_latency_increases,
                ct.consecutive_vision_tokens_increases
            );
        }
    }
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
    if !report.removed_suites.is_empty()
        || !report.removed_categories.is_empty()
        || !report.removed_tasks.is_empty()
    {
        let _ = writeln!(md);
        let _ = writeln!(md, "### Coverage Loss");
        let _ = writeln!(md);
        if !report.removed_suites.is_empty() {
            let names: Vec<String> = report
                .removed_suites
                .iter()
                .map(|s| format!("`{}`", sanitize_markdown_cell(s)))
                .collect();
            let _ = writeln!(
                md,
                "- **Removed Suites ({}):** {}",
                report.removed_suites.len(),
                names.join(", ")
            );
        }
        if !report.removed_categories.is_empty() {
            let names: Vec<String> = report
                .removed_categories
                .iter()
                .map(|s| format!("`{}`", sanitize_markdown_cell(s)))
                .collect();
            let _ = writeln!(
                md,
                "- **Removed Categories ({}):** {}",
                report.removed_categories.len(),
                names.join(", ")
            );
        }
        if !report.removed_tasks.is_empty() {
            let names: Vec<String> = report
                .removed_tasks
                .iter()
                .map(|s| format!("`{}`", sanitize_markdown_cell(s)))
                .collect();
            let _ = writeln!(
                md,
                "- **Removed Tasks ({}):** {}",
                report.removed_tasks.len(),
                names.join(", ")
            );
        }
    }
    if !report.added_suites.is_empty()
        || !report.added_categories.is_empty()
        || !report.added_tasks.is_empty()
    {
        let _ = writeln!(md);
        let _ = writeln!(md, "### Coverage Additions");
        let _ = writeln!(md);
        if !report.added_suites.is_empty() {
            let names: Vec<String> = report
                .added_suites
                .iter()
                .map(|s| format!("`{}`", sanitize_markdown_cell(s)))
                .collect();
            let _ = writeln!(
                md,
                "- **Added Suites ({}):** {}",
                report.added_suites.len(),
                names.join(", ")
            );
        }
        if !report.added_categories.is_empty() {
            let names: Vec<String> = report
                .added_categories
                .iter()
                .map(|s| format!("`{}`", sanitize_markdown_cell(s)))
                .collect();
            let _ = writeln!(
                md,
                "- **Added Categories ({}):** {}",
                report.added_categories.len(),
                names.join(", ")
            );
        }
        if !report.added_tasks.is_empty() {
            let names: Vec<String> = report
                .added_tasks
                .iter()
                .map(|s| format!("`{}`", sanitize_markdown_cell(s)))
                .collect();
            let _ = writeln!(
                md,
                "- **Added Tasks ({}):** {}",
                report.added_tasks.len(),
                names.join(", ")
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

#[cfg(test)]
mod scoped_streak_eps_tests {
    use super::{CategoryTrendAcc, SuiteTrendAcc, TREND_FLOAT_EPS};
    use crate::bench_live::{
        BenchBreakdownRow, BenchExecutionMode, BenchLayerTelemetry, LiveBenchReport,
        SkydiveBaselineComparison,
    };

    fn make_row(pass_at_1_pct: f64, pass_all_pct: f64) -> BenchBreakdownRow {
        BenchBreakdownRow {
            label: "Work".to_string(),
            total_tasks: 10,
            pass_at_1_count: 10,
            pass_at_1_pct,
            pass_all_count: 10,
            pass_all_pct,
            p50_latency_us: 50,
            p95_latency_us: 100,
            vision_tokens: 0,
        }
    }

    fn make_suite(pass_at_1_pct: f64, pass_all_pct: f64) -> LiveBenchReport {
        LiveBenchReport {
            suite_name: "s1".to_string(),
            execution_mode: BenchExecutionMode::Replay,
            trials: 2,
            total_tasks: 10,
            pass_at_1_count: 10,
            pass_at_1_pct,
            pass_all_count: 10,
            pass_all_pct,
            p50_latency_us: 50,
            p95_latency_us: 100,
            total_vision_tokens: 0,
            safety_blocks: 0,
            mid_task_steers: 0,
            transport_errors: 0,
            layer_telemetry: BenchLayerTelemetry::default(),
            suite_breakdown: Vec::new(),
            category_breakdown: Vec::new(),
            skydive_index_baseline: SkydiveBaselineComparison {
                pass_at_1_delta_vs_skydive: 0.0,
                pass_all_delta_vs_skydive: 0.0,
                pass_at_1_delta_vs_flashcua: 0.0,
                pass_all_delta_vs_flashcua: 0.0,
            },
            results: Vec::new(),
        }
    }

    #[test]
    fn category_and_suite_acc_respect_trend_float_eps_boundary() {
        // Category: drop > eps increments streak; drop < eps resets streak to 0.
        let mut cat = CategoryTrendAcc::new(&make_row(100.0, 100.0));
        assert_eq!(cat.consecutive_pass_at_1_drops, 0);
        assert_eq!(cat.consecutive_pass_all_drops, 0);

        // Sub-epsilon drops must NOT increment streak
        cat.record(&make_row(
            100.0 - 0.5 * TREND_FLOAT_EPS,
            100.0 - 0.5 * TREND_FLOAT_EPS,
        ));
        assert_eq!(cat.consecutive_pass_at_1_drops, 0);
        assert_eq!(cat.consecutive_pass_all_drops, 0);

        // Above-epsilon drops increment streak
        let base_p1 = cat.latest_pass_at_1_pct;
        let base_pa = cat.latest_pass_all_pct;
        cat.record(&make_row(
            base_p1 - 2.0 * TREND_FLOAT_EPS,
            base_pa - 2.0 * TREND_FLOAT_EPS,
        ));
        assert_eq!(cat.consecutive_pass_at_1_drops, 1);
        assert_eq!(cat.consecutive_pass_all_drops, 1);

        // Sub-epsilon drop on Pass@1 resets Pass@1 streak while above-eps drop on Pass^k extends it
        let p1 = cat.latest_pass_at_1_pct;
        let pa = cat.latest_pass_all_pct;
        cat.record(&make_row(
            p1 - 0.5 * TREND_FLOAT_EPS,
            pa - 2.0 * TREND_FLOAT_EPS,
        ));
        assert_eq!(cat.consecutive_pass_at_1_drops, 0);
        assert_eq!(cat.consecutive_pass_all_drops, 2);

        // Suite: symmetric verification for both Pass@1 and Pass^k
        let mut suite = SuiteTrendAcc::new(&make_suite(100.0, 100.0));
        assert_eq!(suite.consecutive_pass_at_1_drops, 0);
        assert_eq!(suite.consecutive_pass_all_drops, 0);

        suite.record(&make_suite(
            100.0 - 0.5 * TREND_FLOAT_EPS,
            100.0 - 0.5 * TREND_FLOAT_EPS,
        ));
        assert_eq!(suite.consecutive_pass_at_1_drops, 0);
        assert_eq!(suite.consecutive_pass_all_drops, 0);

        let sp1 = suite.latest_pass_at_1_pct;
        let spa = suite.latest_pass_all_pct;
        suite.record(&make_suite(
            sp1 - 2.0 * TREND_FLOAT_EPS,
            spa - 2.0 * TREND_FLOAT_EPS,
        ));
        assert_eq!(suite.consecutive_pass_at_1_drops, 1);
        assert_eq!(suite.consecutive_pass_all_drops, 1);

        let sp1 = suite.latest_pass_at_1_pct;
        let spa = suite.latest_pass_all_pct;
        suite.record(&make_suite(
            sp1 - 2.0 * TREND_FLOAT_EPS,
            spa - 0.5 * TREND_FLOAT_EPS,
        ));
        assert_eq!(suite.consecutive_pass_at_1_drops, 2);
        assert_eq!(suite.consecutive_pass_all_drops, 0);
    }
}
