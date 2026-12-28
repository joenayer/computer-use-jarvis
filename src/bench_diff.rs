//! Baseline comparison and fail-closed regression gate for `--bench-live`.
//!
//! Loads a previously exported [`LiveBenchReport`] JSON artifact with strict
//! path/symlink/TOCTOU/size/invariant checks, computes metric and per-task
//! deltas against a fresh run, evaluates configurable [`RegressionThresholds`],
//! and renders sanitized Markdown diff tables for CI and Skydive Index tracking.

#[cfg(unix)]
use crate::bench_live::unix_no_follow_nonblock_flags;
use crate::bench_live::{
    BenchBreakdownRow, BenchReportFormat, LiveBenchReport, LiveBenchTaskResult, MAX_BENCH_TRIALS,
    is_invisible_or_bidi, sanitize_markdown_cell, validate_safe_file_path,
    write_atomic_export_file,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fmt::Write as _;
use std::fs::{Metadata, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Hard cap on baseline JSON report size (4 MiB).
pub const MAX_BASELINE_REPORT_BYTES: u64 = 4 * 1024 * 1024;

/// Hard cap on regression thresholds policy JSON file size (64 KiB).
pub const MAX_THRESHOLDS_FILE_BYTES: u64 = 64 * 1024;

/// Hard cap on category breakdown rows accepted in a report.
pub const MAX_CATEGORY_BREAKDOWN_ROWS: usize = 32;

/// Floating-point comparison tolerance preventing IEEE-754 boundary false positives.
const FLOAT_EPS: f64 = 1e-9;

/// Errors returned when loading a baseline report or evaluating regression gates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchDiffError {
    InvalidPath(String),
    Io(String),
    FileTooLarge { size_bytes: u64, limit_bytes: u64 },
    InvalidJson(String),
    InvalidReport(String),
    IncompatibleReports(String),
    InvalidThreshold(String),
}

impl fmt::Display for BenchDiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(msg) => write!(f, "invalid path: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::FileTooLarge {
                size_bytes,
                limit_bytes,
            } => write!(
                f,
                "file size {size_bytes} bytes exceeds cap of {limit_bytes} bytes"
            ),
            Self::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            Self::InvalidReport(msg) => write!(f, "invalid benchmark report: {msg}"),
            Self::IncompatibleReports(msg) => write!(f, "incompatible benchmark reports: {msg}"),
            Self::InvalidThreshold(msg) => write!(f, "invalid regression threshold: {msg}"),
        }
    }
}

impl std::error::Error for BenchDiffError {}

/// Fail-closed regression tolerances used by [`compare_bench_reports`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionThresholds {
    /// Maximum allowed drop in `pass@1` percentage points (default `0.0`).
    pub max_pass_at_1_drop_pp: f64,
    /// Maximum allowed drop in `pass^K` percentage points (default `0.0`).
    pub max_pass_all_drop_pp: f64,
    /// Maximum allowed increase in transport errors (default `0`).
    pub max_transport_error_increase: u64,
    /// Maximum allowed increase in total vision tokens (default `0`).
    pub max_vision_token_increase: u64,
    /// Optional upper bound on `current.p95_latency_us / baseline.p95_latency_us`
    /// (must be `>= 1.0` when set; also flags `0us -> >0us` regressions).
    #[serde(default)]
    pub max_p95_latency_ratio: Option<f64>,
    /// Optional maximum allowed drop in any individual category's `pass@1`
    /// percentage points (catches masked category regressions where overall
    /// pass@1 stays flat while one category degrades).
    #[serde(default)]
    pub max_category_pass_at_1_drop_pp: Option<f64>,
    /// Optional maximum allowed drop in any individual category's `pass^K`
    /// percentage points (catches masked per-category flakiness where `pass@1`
    /// stays flat while multi-trial reliability degrades).
    #[serde(default)]
    pub max_category_pass_all_drop_pp: Option<f64>,
    /// Optional maximum allowed ratio of current to baseline `p95` latency
    /// for any individual category (catches masked per-category latency spikes;
    /// requires populated baseline category latencies — a `0us -> >0us` jump
    /// fails closed regardless of `max_ratio`).
    #[serde(default)]
    pub max_category_p95_latency_ratio: Option<f64>,
    /// Optional maximum allowed increase in `vision_tokens` for any individual
    /// category (catches masked per-category vision token regressions).
    #[serde(default)]
    pub max_category_vision_token_increase: Option<u64>,
    /// When `true`, treat any category present in the baseline but absent from
    /// the current run as a regression (prevents silent coverage drops).
    #[serde(default)]
    pub fail_on_removed_category: bool,
    /// When `true`, treat any suite present in the baseline pack but absent from
    /// the current pack as a regression (prevents dropping overlapping-category suites).
    #[serde(default)]
    pub fail_on_removed_suite: bool,
    /// When `true`, treat any task present in the baseline suite but absent from
    /// the current suite as a regression (prevents silent single-task coverage drops).
    #[serde(default)]
    pub fail_on_removed_task: bool,
}

impl Default for RegressionThresholds {
    fn default() -> Self {
        Self {
            max_pass_at_1_drop_pp: 0.0,
            max_pass_all_drop_pp: 0.0,
            max_transport_error_increase: 0,
            max_vision_token_increase: 0,
            max_p95_latency_ratio: None,
            max_category_pass_at_1_drop_pp: None,
            max_category_pass_all_drop_pp: None,
            max_category_p95_latency_ratio: None,
            max_category_vision_token_increase: None,
            fail_on_removed_category: false,
            fail_on_removed_suite: false,
            fail_on_removed_task: false,
        }
    }
}

impl RegressionThresholds {
    /// Validate threshold bounds (fail-closed on `NaN`, `Inf`, out-of-range drops, or ratio `< 1.0`).
    pub fn validate(&self) -> Result<(), BenchDiffError> {
        if !self.max_pass_at_1_drop_pp.is_finite()
            || !(0.0..=100.0).contains(&self.max_pass_at_1_drop_pp)
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_pass_at_1_drop_pp must be finite in 0.0..=100.0".to_string(),
            ));
        }
        if !self.max_pass_all_drop_pp.is_finite()
            || !(0.0..=100.0).contains(&self.max_pass_all_drop_pp)
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_pass_all_drop_pp must be finite in 0.0..=100.0".to_string(),
            ));
        }
        if let Some(ratio) = self.max_p95_latency_ratio
            && (!ratio.is_finite() || ratio < 1.0)
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_p95_latency_ratio must be finite and >= 1.0".to_string(),
            ));
        }
        if let Some(cat_drop) = self.max_category_pass_at_1_drop_pp
            && (!cat_drop.is_finite() || !(0.0..=100.0).contains(&cat_drop))
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_category_pass_at_1_drop_pp must be finite in 0.0..=100.0".to_string(),
            ));
        }
        if let Some(cat_all_drop) = self.max_category_pass_all_drop_pp
            && (!cat_all_drop.is_finite() || !(0.0..=100.0).contains(&cat_all_drop))
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_category_pass_all_drop_pp must be finite in 0.0..=100.0".to_string(),
            ));
        }
        if let Some(cat_ratio) = self.max_category_p95_latency_ratio
            && (!cat_ratio.is_finite() || cat_ratio < 1.0)
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_category_p95_latency_ratio must be finite and >= 1.0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Optional CLI overrides layered on top of a loaded [`RegressionThresholds`]
/// policy file (`--thresholds-file <path.json>`).
///
/// Only fields explicitly supplied on the command line are `Some(...)`; omitted
/// fields preserve the value loaded from the policy file. On the CLI, boolean
/// removal gates (`--fail-on-removed-category`, `--fail-on-removed-suite`,
/// `--fail-on-removed-task`) are tighten-only (`Some(true)`) so ad-hoc CLI flags
/// cannot accidentally disable a checked-in CI coverage gate.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThresholdOverrides {
    #[serde(default)]
    pub max_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_transport_error_increase: Option<u64>,
    #[serde(default)]
    pub max_vision_token_increase: Option<u64>,
    #[serde(default)]
    pub max_p95_latency_ratio: Option<f64>,
    #[serde(default)]
    pub max_category_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_category_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_category_p95_latency_ratio: Option<f64>,
    #[serde(default)]
    pub max_category_vision_token_increase: Option<u64>,
    #[serde(default)]
    pub fail_on_removed_category: Option<bool>,
    #[serde(default)]
    pub fail_on_removed_suite: Option<bool>,
    #[serde(default)]
    pub fail_on_removed_task: Option<bool>,
}

impl ThresholdOverrides {
    /// Returns `true` when no individual threshold flag was explicitly supplied.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Return a new [`RegressionThresholds`] starting from `base` and applying
    /// every `Some(...)` override present on `self`.
    #[must_use]
    pub fn apply_to(&self, base: &RegressionThresholds) -> RegressionThresholds {
        let mut out = base.clone();
        if let Some(v) = self.max_pass_at_1_drop_pp {
            out.max_pass_at_1_drop_pp = v;
        }
        if let Some(v) = self.max_pass_all_drop_pp {
            out.max_pass_all_drop_pp = v;
        }
        if let Some(v) = self.max_transport_error_increase {
            out.max_transport_error_increase = v;
        }
        if let Some(v) = self.max_vision_token_increase {
            out.max_vision_token_increase = v;
        }
        if let Some(v) = self.max_p95_latency_ratio {
            out.max_p95_latency_ratio = Some(v);
        }
        if let Some(v) = self.max_category_pass_at_1_drop_pp {
            out.max_category_pass_at_1_drop_pp = Some(v);
        }
        if let Some(v) = self.max_category_pass_all_drop_pp {
            out.max_category_pass_all_drop_pp = Some(v);
        }
        if let Some(v) = self.max_category_p95_latency_ratio {
            out.max_category_p95_latency_ratio = Some(v);
        }
        if let Some(v) = self.max_category_vision_token_increase {
            out.max_category_vision_token_increase = Some(v);
        }
        if let Some(v) = self.fail_on_removed_category {
            out.fail_on_removed_category = v;
        }
        if let Some(v) = self.fail_on_removed_suite {
            out.fail_on_removed_suite = v;
        }
        if let Some(v) = self.fail_on_removed_task {
            out.fail_on_removed_task = v;
        }
        out
    }
}

/// Strict on-disk schema for `--thresholds-file <path.json>` policy files.
///
/// Rejects unknown or misspelled fields (`deny_unknown_fields`) so a typo in a
/// CI policy file fails closed instead of silently falling back to defaults.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegressionThresholdsFile {
    #[serde(default)]
    max_pass_at_1_drop_pp: f64,
    #[serde(default)]
    max_pass_all_drop_pp: f64,
    #[serde(default)]
    max_transport_error_increase: u64,
    #[serde(default)]
    max_vision_token_increase: u64,
    #[serde(default)]
    max_p95_latency_ratio: Option<f64>,
    #[serde(default)]
    max_category_pass_at_1_drop_pp: Option<f64>,
    #[serde(default)]
    max_category_pass_all_drop_pp: Option<f64>,
    #[serde(default)]
    max_category_p95_latency_ratio: Option<f64>,
    #[serde(default)]
    max_category_vision_token_increase: Option<u64>,
    #[serde(default)]
    fail_on_removed_category: bool,
    #[serde(default)]
    fail_on_removed_suite: bool,
    #[serde(default)]
    fail_on_removed_task: bool,
}

impl From<RegressionThresholdsFile> for RegressionThresholds {
    fn from(file: RegressionThresholdsFile) -> Self {
        Self {
            max_pass_at_1_drop_pp: file.max_pass_at_1_drop_pp,
            max_pass_all_drop_pp: file.max_pass_all_drop_pp,
            max_transport_error_increase: file.max_transport_error_increase,
            max_vision_token_increase: file.max_vision_token_increase,
            max_p95_latency_ratio: file.max_p95_latency_ratio,
            max_category_pass_at_1_drop_pp: file.max_category_pass_at_1_drop_pp,
            max_category_pass_all_drop_pp: file.max_category_pass_all_drop_pp,
            max_category_p95_latency_ratio: file.max_category_p95_latency_ratio,
            max_category_vision_token_increase: file.max_category_vision_token_increase,
            fail_on_removed_category: file.fail_on_removed_category,
            fail_on_removed_suite: file.fail_on_removed_suite,
            fail_on_removed_task: file.fail_on_removed_task,
        }
    }
}

/// Per-category delta between a baseline and current benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryBaselineDiff {
    pub category: String,
    pub baseline_tasks: usize,
    pub current_tasks: usize,
    pub pass_at_1_delta_pp: f64,
    pub pass_all_delta_pp: f64,
    pub p50_latency_delta_us: i128,
    pub p95_latency_delta_us: i128,
    /// Baseline category `p95` latency in microseconds (defaults to `0` when
    /// deserializing legacy pre-Slice-24 diff JSON).
    #[serde(default)]
    pub baseline_p95_latency_us: u64,
    /// Current category `p95` latency in microseconds (defaults to `0` when
    /// deserializing legacy pre-Slice-24 diff JSON).
    #[serde(default)]
    pub current_p95_latency_us: u64,
    pub vision_tokens_delta: i128,
}

impl CategoryBaselineDiff {
    /// Compute `current_p95_latency_us / baseline_p95_latency_us`.
    ///
    /// Returns `Some(1.0)` when both baseline and current are `0us`, and `None`
    /// when baseline is `0us` and current is `> 0us` (undefined spike).
    #[must_use]
    pub fn p95_latency_ratio(&self) -> Option<f64> {
        if self.baseline_p95_latency_us == 0 {
            if self.current_p95_latency_us == 0 {
                Some(1.0)
            } else {
                None
            }
        } else {
            Some(self.current_p95_latency_us as f64 / self.baseline_p95_latency_us as f64)
        }
    }
}

/// Structured diff between a baseline [`LiveBenchReport`] and a current run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchBaselineDiff {
    pub baseline_suite_name: String,
    pub current_suite_name: String,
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
    pub newly_failing_tasks: Vec<String>,
    pub newly_passing_tasks: Vec<String>,
    #[serde(default)]
    pub newly_failing_pass_at_1_tasks: Vec<String>,
    #[serde(default)]
    pub newly_passing_pass_at_1_tasks: Vec<String>,
    #[serde(default)]
    pub added_tasks: Vec<String>,
    #[serde(default)]
    pub removed_tasks: Vec<String>,
    pub regressed: bool,
    pub regression_reasons: Vec<String>,
}

fn validate_bounded_json_path(
    path: &Path,
    limit_bytes: u64,
    label: &str,
) -> Result<Metadata, BenchDiffError> {
    validate_safe_file_path(path, label).map_err(BenchDiffError::InvalidPath)?;
    let meta = std::fs::symlink_metadata(path)
        .map_err(|err| BenchDiffError::Io(format!("failed to inspect {label} file: {err}")))?;
    if meta.file_type().is_symlink() {
        return Err(BenchDiffError::InvalidPath(format!(
            "{label} path cannot be a symlink"
        )));
    }
    if !meta.file_type().is_file() {
        return Err(BenchDiffError::InvalidPath(format!(
            "{label} path must be a regular file"
        )));
    }
    if meta.len() > limit_bytes {
        return Err(BenchDiffError::FileTooLarge {
            size_bytes: meta.len(),
            limit_bytes,
        });
    }
    Ok(meta)
}

pub(crate) fn validate_report_invariants(
    report: &LiveBenchReport,
    label: &str,
) -> Result<(), BenchDiffError> {
    if report.suite_name.trim().is_empty() {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report has empty suite_name"
        )));
    }
    if report.trials == 0 || report.trials > MAX_BENCH_TRIALS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report trials {} must be in 1..={MAX_BENCH_TRIALS}",
            report.trials
        )));
    }
    if !report.pass_at_1_pct.is_finite() || !(0.0..=100.0).contains(&report.pass_at_1_pct) {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_at_1_pct must be finite in 0.0..=100.0"
        )));
    }
    if !report.pass_all_pct.is_finite() || !(0.0..=100.0).contains(&report.pass_all_pct) {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_all_pct must be finite in 0.0..=100.0"
        )));
    }
    if report.total_tasks != report.results.len() {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report total_tasks ({}) does not match results.len() ({})",
            report.total_tasks,
            report.results.len()
        )));
    }
    if report.pass_at_1_count > report.total_tasks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_at_1_count ({}) exceeds total_tasks ({})",
            report.pass_at_1_count, report.total_tasks
        )));
    }
    if report.pass_all_count > report.total_tasks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_all_count ({}) exceeds total_tasks ({})",
            report.pass_all_count, report.total_tasks
        )));
    }
    if report.pass_all_count > report.pass_at_1_count {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_all_count ({}) exceeds pass_at_1_count ({})",
            report.pass_all_count, report.pass_at_1_count
        )));
    }
    if report.p50_latency_us > report.p95_latency_us {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report p50_latency_us ({}) exceeds p95_latency_us ({})",
            report.p50_latency_us, report.p95_latency_us
        )));
    }
    let mut seen_ids = HashSet::with_capacity(report.results.len());
    let mut actual_pass_at_1 = 0usize;
    let mut actual_pass_all = 0usize;
    for res in &report.results {
        if res.id.trim().is_empty() {
            return Err(BenchDiffError::InvalidReport(format!(
                "{label} report contains a task with empty id"
            )));
        }
        if !seen_ids.insert(res.id.as_str()) {
            return Err(BenchDiffError::InvalidReport(format!(
                "{label} report contains duplicate task id '{}'",
                sanitize_markdown_cell(&res.id)
            )));
        }
        if res.pass_at_1 {
            actual_pass_at_1 = actual_pass_at_1.saturating_add(1);
        }
        if res.pass_all {
            actual_pass_all = actual_pass_all.saturating_add(1);
        }
    }
    if actual_pass_at_1 != report.pass_at_1_count {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_at_1_count ({}) does not match results ({actual_pass_at_1})",
            report.pass_at_1_count
        )));
    }
    if actual_pass_all != report.pass_all_count {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_all_count ({}) does not match results ({actual_pass_all})",
            report.pass_all_count
        )));
    }
    let (expected_p1_pct, expected_pall_pct) = if report.total_tasks == 0 {
        (0.0, 0.0)
    } else {
        (
            (report.pass_at_1_count as f64 / report.total_tasks as f64) * 100.0,
            (report.pass_all_count as f64 / report.total_tasks as f64) * 100.0,
        )
    };
    if (report.pass_at_1_pct - expected_p1_pct).abs() > FLOAT_EPS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_at_1_pct ({}) does not match count/total ({expected_p1_pct})",
            report.pass_at_1_pct
        )));
    }
    if (report.pass_all_pct - expected_pall_pct).abs() > FLOAT_EPS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{label} report pass_all_pct ({}) does not match count/total ({expected_pall_pct})",
            report.pass_all_pct
        )));
    }
    if !report.category_breakdown.is_empty() {
        let expected_rows = derive_category_rows_from_results(&report.results);
        validate_category_breakdown_rows(
            &report.category_breakdown,
            &expected_rows,
            report.total_tasks,
            report.pass_at_1_count,
            report.pass_all_count,
            report.total_vision_tokens,
            &format!("{label} report"),
        )?;
    }
    Ok(())
}

pub(crate) fn validate_category_breakdown_rows(
    rows: &[BenchBreakdownRow],
    expected_rows: &[BenchBreakdownRow],
    expected_total_tasks: usize,
    expected_pass_at_1: usize,
    expected_pass_all: usize,
    expected_vision_tokens: u64,
    scope: &str,
) -> Result<(), BenchDiffError> {
    if rows.len() > MAX_CATEGORY_BREAKDOWN_ROWS {
        return Err(BenchDiffError::InvalidReport(format!(
            "{scope} category_breakdown exceeds maximum limit of {MAX_CATEGORY_BREAKDOWN_ROWS} rows"
        )));
    }
    let mut cat_sum_tasks = 0usize;
    let mut cat_sum_pass_at_1 = 0usize;
    let mut cat_sum_pass_all = 0usize;
    let mut cat_sum_vision = 0u64;
    let mut seen_cats = HashSet::with_capacity(rows.len());
    for row in rows {
        if row.label.trim().is_empty()
            || row.label != row.label.trim()
            || row
                .label
                .chars()
                .any(|c| c.is_control() || is_invisible_or_bidi(c))
        {
            return Err(BenchDiffError::InvalidReport(format!(
                "{scope} category_breakdown row has invalid label"
            )));
        }
        if !seen_cats.insert(row.label.as_str()) {
            return Err(BenchDiffError::InvalidReport(format!(
                "{scope} category_breakdown contains duplicate category '{}'",
                sanitize_markdown_cell(&row.label)
            )));
        }
        if row.total_tasks == 0
            || row.pass_at_1_count > row.total_tasks
            || row.pass_all_count > row.pass_at_1_count
            || row.p50_latency_us > row.p95_latency_us
            || !row.pass_at_1_pct.is_finite()
            || !(0.0..=100.0).contains(&row.pass_at_1_pct)
            || !row.pass_all_pct.is_finite()
            || !(0.0..=100.0).contains(&row.pass_all_pct)
        {
            return Err(BenchDiffError::InvalidReport(format!(
                "{scope} category_breakdown row '{}' has inconsistent metrics",
                sanitize_markdown_cell(&row.label)
            )));
        }
        let expected_row_p1 = (row.pass_at_1_count as f64 / row.total_tasks as f64) * 100.0;
        let expected_row_pall = (row.pass_all_count as f64 / row.total_tasks as f64) * 100.0;
        if (row.pass_at_1_pct - expected_row_p1).abs() > FLOAT_EPS
            || (row.pass_all_pct - expected_row_pall).abs() > FLOAT_EPS
        {
            return Err(BenchDiffError::InvalidReport(format!(
                "{scope} category_breakdown row '{}' percentage does not match count/total",
                sanitize_markdown_cell(&row.label)
            )));
        }
        cat_sum_tasks = cat_sum_tasks.saturating_add(row.total_tasks);
        cat_sum_pass_at_1 = cat_sum_pass_at_1.saturating_add(row.pass_at_1_count);
        cat_sum_pass_all = cat_sum_pass_all.saturating_add(row.pass_all_count);
        cat_sum_vision = cat_sum_vision
            .checked_add(row.vision_tokens)
            .ok_or_else(|| {
                BenchDiffError::InvalidReport(format!(
                    "{scope} category_breakdown vision_tokens sum overflowed u64"
                ))
            })?;
    }
    if cat_sum_tasks != expected_total_tasks {
        return Err(BenchDiffError::InvalidReport(format!(
            "{scope} category_breakdown task sum ({cat_sum_tasks}) does not match total_tasks ({expected_total_tasks})"
        )));
    }
    if cat_sum_pass_at_1 != expected_pass_at_1 {
        return Err(BenchDiffError::InvalidReport(format!(
            "{scope} category_breakdown pass_at_1 sum ({cat_sum_pass_at_1}) does not match pass_at_1_count ({expected_pass_at_1})"
        )));
    }
    if cat_sum_pass_all != expected_pass_all {
        return Err(BenchDiffError::InvalidReport(format!(
            "{scope} category_breakdown pass_all sum ({cat_sum_pass_all}) does not match pass_all_count ({expected_pass_all})"
        )));
    }
    if cat_sum_vision != expected_vision_tokens {
        return Err(BenchDiffError::InvalidReport(format!(
            "{scope} category_breakdown vision_tokens sum ({cat_sum_vision}) does not match total_vision_tokens ({expected_vision_tokens})"
        )));
    }
    let expected_map: BTreeMap<&str, &BenchBreakdownRow> = expected_rows
        .iter()
        .map(|r| (r.label.as_str(), r))
        .collect();
    if rows.len() != expected_map.len() {
        return Err(BenchDiffError::InvalidReport(format!(
            "{scope} category_breakdown category count ({}) does not match underlying results ({})",
            rows.len(),
            expected_map.len()
        )));
    }
    for row in rows {
        let Some(exp) = expected_map.get(row.label.as_str()) else {
            return Err(BenchDiffError::InvalidReport(format!(
                "{scope} category_breakdown contains unexpected category '{}'",
                sanitize_markdown_cell(&row.label)
            )));
        };
        if row.total_tasks != exp.total_tasks
            || row.pass_at_1_count != exp.pass_at_1_count
            || row.pass_all_count != exp.pass_all_count
            || row.vision_tokens != exp.vision_tokens
        {
            return Err(BenchDiffError::InvalidReport(format!(
                "{scope} category_breakdown row '{}' does not match underlying results",
                sanitize_markdown_cell(&row.label)
            )));
        }
    }
    Ok(())
}

#[derive(Default)]
struct DerivedCatAcc {
    total: usize,
    pass_at_1: usize,
    pass_all: usize,
    vision: u64,
    p50s: Vec<u64>,
    p95s: Vec<u64>,
}

pub(crate) fn derive_category_rows_from_results(
    results: &[LiveBenchTaskResult],
) -> Vec<BenchBreakdownRow> {
    let mut grouped: BTreeMap<String, DerivedCatAcc> = BTreeMap::new();
    for res in results {
        let entry = grouped.entry(format!("{:?}", res.category)).or_default();
        entry.total = entry.total.saturating_add(1);
        if res.pass_at_1 {
            entry.pass_at_1 = entry.pass_at_1.saturating_add(1);
        }
        if res.pass_all {
            entry.pass_all = entry.pass_all.saturating_add(1);
        }
        let task_vision = u64::from(res.vision_tokens).saturating_mul(u64::from(res.total_trials));
        entry.vision = entry.vision.saturating_add(task_vision);
        entry.p50s.push(res.p50_latency_us);
        entry.p95s.push(res.p95_latency_us);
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

pub(crate) fn derive_category_rows_from_report(report: &LiveBenchReport) -> Vec<BenchBreakdownRow> {
    if !report.category_breakdown.is_empty() {
        return report.category_breakdown.clone();
    }
    derive_category_rows_from_results(&report.results)
}

pub(crate) fn compute_category_diffs(
    baseline_rows: &[BenchBreakdownRow],
    current_rows: &[BenchBreakdownRow],
) -> (Vec<CategoryBaselineDiff>, Vec<String>, Vec<String>) {
    let base_map: BTreeMap<&str, &BenchBreakdownRow> = baseline_rows
        .iter()
        .map(|r| (r.label.as_str(), r))
        .collect();
    let curr_map: BTreeMap<&str, &BenchBreakdownRow> =
        current_rows.iter().map(|r| (r.label.as_str(), r)).collect();
    let mut diffs = Vec::new();
    let mut added_categories = Vec::new();
    let mut removed_categories = Vec::new();
    for (cat, base) in &base_map {
        if let Some(curr) = curr_map.get(cat) {
            diffs.push(CategoryBaselineDiff {
                category: (*cat).to_string(),
                baseline_tasks: base.total_tasks,
                current_tasks: curr.total_tasks,
                pass_at_1_delta_pp: curr.pass_at_1_pct - base.pass_at_1_pct,
                pass_all_delta_pp: curr.pass_all_pct - base.pass_all_pct,
                p50_latency_delta_us: i128::from(curr.p50_latency_us)
                    - i128::from(base.p50_latency_us),
                p95_latency_delta_us: i128::from(curr.p95_latency_us)
                    - i128::from(base.p95_latency_us),
                baseline_p95_latency_us: base.p95_latency_us,
                current_p95_latency_us: curr.p95_latency_us,
                vision_tokens_delta: i128::from(curr.vision_tokens)
                    - i128::from(base.vision_tokens),
            });
        } else {
            removed_categories.push((*cat).to_string());
        }
    }
    for cat in curr_map.keys() {
        if !base_map.contains_key(cat) {
            added_categories.push((*cat).to_string());
        }
    }
    (diffs, added_categories, removed_categories)
}

pub(crate) fn evaluate_category_regressions(
    category_diffs: &[CategoryBaselineDiff],
    removed_categories: &[String],
    thresholds: &RegressionThresholds,
    trials: u8,
    scope_prefix: &str,
    reasons: &mut Vec<String>,
) {
    if let Some(max_drop) = thresholds.max_category_pass_at_1_drop_pp {
        for cdiff in category_diffs {
            if -cdiff.pass_at_1_delta_pp > max_drop + FLOAT_EPS {
                reasons.push(format!(
                    "{scope_prefix}category {} pass@1 dropped by {:.2}pp (allowed drop <= {:.2}pp)",
                    sanitize_markdown_cell(&cdiff.category),
                    -cdiff.pass_at_1_delta_pp,
                    max_drop
                ));
            }
        }
    }
    if let Some(max_all_drop) = thresholds.max_category_pass_all_drop_pp {
        for cdiff in category_diffs {
            if -cdiff.pass_all_delta_pp > max_all_drop + FLOAT_EPS {
                reasons.push(format!(
                    "{scope_prefix}category {} pass^{trials} dropped by {:.2}pp (allowed drop <= {:.2}pp)",
                    sanitize_markdown_cell(&cdiff.category),
                    -cdiff.pass_all_delta_pp,
                    max_all_drop
                ));
            }
        }
    }
    if let Some(max_ratio) = thresholds.max_category_p95_latency_ratio {
        for cdiff in category_diffs {
            match cdiff.p95_latency_ratio() {
                None => {
                    reasons.push(format!(
                        "{scope_prefix}category {} p95 latency regressed from 0us to {}us (max ratio {:.3}x)",
                        sanitize_markdown_cell(&cdiff.category),
                        cdiff.current_p95_latency_us,
                        max_ratio
                    ));
                }
                Some(ratio) if ratio.is_nan() || ratio > max_ratio + FLOAT_EPS => {
                    reasons.push(format!(
                        "{scope_prefix}category {} p95 latency ratio {:.3}x ({}us vs {}us) exceeds {:.3}x",
                        sanitize_markdown_cell(&cdiff.category),
                        ratio,
                        cdiff.current_p95_latency_us,
                        cdiff.baseline_p95_latency_us,
                        max_ratio
                    ));
                }
                Some(_) => {}
            }
        }
    }
    if let Some(max_vision_inc) = thresholds.max_category_vision_token_increase {
        for cdiff in category_diffs {
            if cdiff.vision_tokens_delta > i128::from(max_vision_inc) {
                reasons.push(format!(
                    "{scope_prefix}category {} vision_tokens increased by +{} (allowed <= +{max_vision_inc})",
                    sanitize_markdown_cell(&cdiff.category),
                    cdiff.vision_tokens_delta
                ));
            }
        }
    }
    if thresholds.fail_on_removed_category {
        for cat in removed_categories {
            reasons.push(format!(
                "{scope_prefix}category {} was removed from benchmark results",
                sanitize_markdown_cell(cat)
            ));
        }
    }
}

pub(crate) fn append_category_diffs_markdown(
    md: &mut String,
    trials: u8,
    category_diffs: &[CategoryBaselineDiff],
    added_categories: &[String],
    removed_categories: &[String],
) {
    if !category_diffs.is_empty() {
        let _ = writeln!(md, "\n### Per-Category Deltas\n");
        let _ = writeln!(
            md,
            "| Category | Tasks (Base -> Curr) | Pass@1 Delta | Pass^{trials} Delta | p95 Delta | Vision Delta |"
        );
        let _ = writeln!(md, "| --- | ---: | ---: | ---: | ---: | ---: |");
        for cdiff in category_diffs {
            let _ = writeln!(
                md,
                "| {} | {} -> {} | {:+.2}pp | {:+.2}pp | {:+}us | {:+} |",
                sanitize_markdown_cell(&cdiff.category),
                cdiff.baseline_tasks,
                cdiff.current_tasks,
                cdiff.pass_at_1_delta_pp,
                cdiff.pass_all_delta_pp,
                cdiff.p95_latency_delta_us,
                cdiff.vision_tokens_delta,
            );
        }
    }
    append_sanitized_task_list(md, "Added Categories", added_categories);
    append_sanitized_task_list(md, "Removed Categories", removed_categories);
}

fn read_bounded_json_file(
    path: &Path,
    limit_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, BenchDiffError> {
    let _pre_meta = validate_bounded_json_path(path, limit_bytes, label)?;

    let mut open_opts = OpenOptions::new();
    open_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.custom_flags(unix_no_follow_nonblock_flags());
    }
    let file = open_opts
        .open(path)
        .map_err(|err| BenchDiffError::Io(format!("failed to open {label} file: {err}")))?;

    let open_meta = file
        .metadata()
        .map_err(|err| BenchDiffError::Io(format!("failed to stat opened {label} file: {err}")))?;
    if !open_meta.is_file() {
        return Err(BenchDiffError::InvalidPath(format!(
            "opened {label} descriptor is not a regular file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != _pre_meta.dev() || open_meta.ino() != _pre_meta.ino() {
            return Err(BenchDiffError::InvalidPath(format!(
                "{label} file changed during open (TOCTOU mismatch)"
            )));
        }
    }
    if open_meta.len() > limit_bytes {
        return Err(BenchDiffError::FileTooLarge {
            size_bytes: open_meta.len(),
            limit_bytes,
        });
    }

    let mut buf = Vec::with_capacity((open_meta.len() as usize).min(64 * 1024));
    file.take(limit_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| BenchDiffError::Io(format!("failed to read {label} file: {err}")))?;
    if (buf.len() as u64) > limit_bytes {
        return Err(BenchDiffError::FileTooLarge {
            size_bytes: buf.len() as u64,
            limit_bytes,
        });
    }
    Ok(buf)
}

pub(crate) fn read_bounded_report_bytes(
    path: &Path,
    label: &str,
) -> Result<Vec<u8>, BenchDiffError> {
    read_bounded_json_file(path, MAX_BASELINE_REPORT_BYTES, label)
}

pub(crate) fn read_bounded_thresholds_bytes(
    path: &Path,
    label: &str,
) -> Result<Vec<u8>, BenchDiffError> {
    read_bounded_json_file(path, MAX_THRESHOLDS_FILE_BYTES, label)
}

pub(crate) fn read_bounded_baseline_bytes(path: &Path) -> Result<Vec<u8>, BenchDiffError> {
    read_bounded_report_bytes(path, "baseline")
}

/// Load and validate a regression thresholds policy JSON file (`--thresholds-file`).
///
/// Fails closed on unsafe paths, symlinks, TOCTOU swaps, files exceeding
/// [`MAX_THRESHOLDS_FILE_BYTES`], malformed JSON, unknown fields, or out-of-range
/// threshold values.
pub fn load_regression_thresholds_file(
    path: &Path,
) -> Result<RegressionThresholds, BenchDiffError> {
    let buf = read_bounded_json_file(path, MAX_THRESHOLDS_FILE_BYTES, "thresholds policy")?;
    let parsed: RegressionThresholdsFile = serde_json::from_slice(&buf)
        .map_err(|err| BenchDiffError::InvalidJson(format!("thresholds policy JSON: {err}")))?;
    let thresholds = RegressionThresholds::from(parsed);
    thresholds.validate()?;
    Ok(thresholds)
}

/// Resolve the effective [`RegressionThresholds`] by optionally loading a policy
/// file and layering explicit CLI [`ThresholdOverrides`] on top.
pub fn resolve_effective_thresholds(
    thresholds_file: Option<&Path>,
    cli_thresholds: &RegressionThresholds,
    overrides: &ThresholdOverrides,
) -> Result<RegressionThresholds, BenchDiffError> {
    let effective = match thresholds_file {
        Some(path) => {
            let base = load_regression_thresholds_file(path)?;
            overrides.apply_to(&base)
        }
        None => cli_thresholds.clone(),
    };
    effective.validate()?;
    Ok(effective)
}

/// Load and validate a previously exported [`LiveBenchReport`] JSON file.
///
/// Fails closed on empty paths, trailing slashes, `..` traversal, symlinks
/// (target or any ancestor, enforced via `O_NOFOLLOW | O_NONBLOCK` + post-open
/// `fstat` identity verification on Unix), non-regular files, files exceeding
/// [`MAX_BASELINE_REPORT_BYTES`], malformed JSON, or invalid report invariants.
pub fn load_bench_report_file(path: &Path) -> Result<LiveBenchReport, BenchDiffError> {
    let buf = read_bounded_baseline_bytes(path)?;
    let report: LiveBenchReport =
        serde_json::from_slice(&buf).map_err(|err| BenchDiffError::InvalidJson(err.to_string()))?;
    validate_report_invariants(&report, "baseline")?;
    Ok(report)
}

/// Compare a `current` [`LiveBenchReport`] against a `baseline` report using
/// `thresholds`.
///
/// Fails closed if `thresholds` are invalid, either report violates structural
/// invariants, or `baseline.trials != current.trials`.
pub fn compare_bench_reports(
    baseline: &LiveBenchReport,
    current: &LiveBenchReport,
    thresholds: &RegressionThresholds,
) -> Result<BenchBaselineDiff, BenchDiffError> {
    thresholds.validate()?;
    validate_report_invariants(baseline, "baseline")?;
    validate_report_invariants(current, "current")?;

    if baseline.trials != current.trials {
        return Err(BenchDiffError::IncompatibleReports(format!(
            "baseline trials ({}) != current trials ({}); re-run with matching --trials",
            baseline.trials, current.trials
        )));
    }

    let pass_at_1_delta_pp = current.pass_at_1_pct - baseline.pass_at_1_pct;
    let pass_all_delta_pp = current.pass_all_pct - baseline.pass_all_pct;
    let p50_latency_delta_us =
        i128::from(current.p50_latency_us) - i128::from(baseline.p50_latency_us);
    let p95_latency_delta_us =
        i128::from(current.p95_latency_us) - i128::from(baseline.p95_latency_us);
    let vision_tokens_delta =
        i128::from(current.total_vision_tokens) - i128::from(baseline.total_vision_tokens);
    let safety_blocks_delta =
        i128::from(current.safety_blocks) - i128::from(baseline.safety_blocks);
    let transport_errors_delta =
        i128::from(current.transport_errors) - i128::from(baseline.transport_errors);

    let baseline_tasks: BTreeMap<&str, (bool, bool)> = baseline
        .results
        .iter()
        .map(|r| (r.id.as_str(), (r.pass_at_1, r.pass_all)))
        .collect();
    let current_ids: HashSet<&str> = current.results.iter().map(|r| r.id.as_str()).collect();

    let mut newly_failing_tasks = Vec::new();
    let mut newly_passing_tasks = Vec::new();
    let mut newly_failing_pass_at_1_tasks = Vec::new();
    let mut newly_passing_pass_at_1_tasks = Vec::new();
    let mut added_tasks = Vec::new();
    let mut removed_tasks = Vec::new();

    for res in &current.results {
        match baseline_tasks.get(res.id.as_str()) {
            Some(&(was_pass_at_1, was_pass_all)) => {
                if was_pass_all && !res.pass_all {
                    newly_failing_tasks.push(res.id.clone());
                } else if !was_pass_all && res.pass_all {
                    newly_passing_tasks.push(res.id.clone());
                }
                if was_pass_at_1 && !res.pass_at_1 {
                    newly_failing_pass_at_1_tasks.push(res.id.clone());
                } else if !was_pass_at_1 && res.pass_at_1 {
                    newly_passing_pass_at_1_tasks.push(res.id.clone());
                }
            }
            None => added_tasks.push(res.id.clone()),
        }
    }
    for &base_id in baseline_tasks.keys() {
        if !current_ids.contains(base_id) {
            removed_tasks.push(base_id.to_string());
        }
    }

    newly_failing_tasks.sort();
    newly_passing_tasks.sort();
    newly_failing_pass_at_1_tasks.sort();
    newly_passing_pass_at_1_tasks.sort();
    added_tasks.sort();
    removed_tasks.sort();

    let mut regression_reasons = Vec::new();
    if pass_at_1_delta_pp < -(thresholds.max_pass_at_1_drop_pp + FLOAT_EPS) {
        regression_reasons.push(format!(
            "pass@1 dropped by {:.1}pp (allowed drop <= {:.1}pp)",
            -pass_at_1_delta_pp, thresholds.max_pass_at_1_drop_pp
        ));
    }
    if pass_all_delta_pp < -(thresholds.max_pass_all_drop_pp + FLOAT_EPS) {
        regression_reasons.push(format!(
            "pass^{} dropped by {:.1}pp (allowed drop <= {:.1}pp)",
            current.trials, -pass_all_delta_pp, thresholds.max_pass_all_drop_pp
        ));
    }
    let max_allowed_errors = baseline
        .transport_errors
        .saturating_add(thresholds.max_transport_error_increase);
    if current.transport_errors > max_allowed_errors {
        regression_reasons.push(format!(
            "transport_errors increased from {} to {} (allowed increase <= {})",
            baseline.transport_errors,
            current.transport_errors,
            thresholds.max_transport_error_increase
        ));
    }
    let max_allowed_vision = baseline
        .total_vision_tokens
        .saturating_add(thresholds.max_vision_token_increase);
    if current.total_vision_tokens > max_allowed_vision {
        regression_reasons.push(format!(
            "vision_tokens increased from {} to {} (allowed increase <= {})",
            baseline.total_vision_tokens,
            current.total_vision_tokens,
            thresholds.max_vision_token_increase
        ));
    }
    if let Some(max_ratio) = thresholds.max_p95_latency_ratio {
        if baseline.p95_latency_us == 0 && current.p95_latency_us > 0 {
            regression_reasons.push(format!(
                "p95_latency increased from 0us to {}us (ratio undefined; exceeded max {:.2}x)",
                current.p95_latency_us, max_ratio
            ));
        } else if baseline.p95_latency_us > 0 {
            let ratio = (current.p95_latency_us as f64) / (baseline.p95_latency_us as f64);
            if ratio > max_ratio + FLOAT_EPS {
                regression_reasons.push(format!(
                    "p95_latency ratio {:.2}x ({}us -> {}us) exceeded max {:.2}x",
                    ratio, baseline.p95_latency_us, current.p95_latency_us, max_ratio
                ));
            }
        }
    }

    let base_cat_rows = derive_category_rows_from_report(baseline);
    let curr_cat_rows = derive_category_rows_from_report(current);
    let (category_diffs, added_categories, removed_categories) =
        compute_category_diffs(&base_cat_rows, &curr_cat_rows);
    evaluate_category_regressions(
        &category_diffs,
        &removed_categories,
        thresholds,
        current.trials,
        "",
        &mut regression_reasons,
    );
    if thresholds.fail_on_removed_task {
        for task_id in &removed_tasks {
            regression_reasons.push(format!(
                "task {} was removed from benchmark results",
                sanitize_markdown_cell(task_id)
            ));
        }
    }

    let regressed = !regression_reasons.is_empty();
    Ok(BenchBaselineDiff {
        baseline_suite_name: baseline.suite_name.clone(),
        current_suite_name: current.suite_name.clone(),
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
        newly_failing_tasks,
        newly_passing_tasks,
        newly_failing_pass_at_1_tasks,
        newly_passing_pass_at_1_tasks,
        added_tasks,
        removed_tasks,
        regressed,
        regression_reasons,
    })
}

fn append_sanitized_task_list(md: &mut String, heading: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    md.push_str(&format!("\n### {heading}\n\n"));
    for item in items {
        md.push_str(&format!("- `{}`\n", sanitize_markdown_cell(item)));
    }
}

/// Render a [`BenchBaselineDiff`] as a sanitized Markdown section.
#[must_use]
pub fn render_baseline_diff_markdown(diff: &BenchBaselineDiff) -> String {
    let base_name = sanitize_markdown_cell(&diff.baseline_suite_name);
    let curr_name = sanitize_markdown_cell(&diff.current_suite_name);
    let verdict = if diff.regressed {
        "REGRESSION DETECTED"
    } else {
        "PASS"
    };
    let mut md = String::with_capacity(512);
    md.push_str("\n## Baseline Regression Diff\n\n");
    md.push_str(&format!(
        "- **Status:** `{verdict}`\n- **Comparison:** `{base_name}` (trials={}) -> `{curr_name}` (trials={})\n\n",
        diff.baseline_trials, diff.current_trials
    ));
    md.push_str("| Metric | Delta |\n| --- | ---: |\n");
    md.push_str(&format!("| Pass@1 | {:+.1}pp |\n", diff.pass_at_1_delta_pp));
    md.push_str(&format!(
        "| Pass^{} | {:+.1}pp |\n",
        diff.current_trials, diff.pass_all_delta_pp
    ));
    md.push_str(&format!(
        "| p50 Latency | {:+}us |\n",
        diff.p50_latency_delta_us
    ));
    md.push_str(&format!(
        "| p95 Latency | {:+}us |\n",
        diff.p95_latency_delta_us
    ));
    md.push_str(&format!(
        "| Vision Tokens | {:+} |\n",
        diff.vision_tokens_delta
    ));
    md.push_str(&format!(
        "| Safety Blocks | {:+} |\n",
        diff.safety_blocks_delta
    ));
    md.push_str(&format!(
        "| Transport Errors | {:+} |\n",
        diff.transport_errors_delta
    ));

    append_category_diffs_markdown(
        &mut md,
        diff.current_trials,
        &diff.category_diffs,
        &diff.added_categories,
        &diff.removed_categories,
    );

    if !diff.regression_reasons.is_empty() {
        md.push_str("\n### Regression Reasons\n\n");
        for reason in &diff.regression_reasons {
            md.push_str(&format!("- {}\n", sanitize_markdown_cell(reason)));
        }
    }
    append_sanitized_task_list(
        &mut md,
        "Newly Failing Tasks (Pass^K)",
        &diff.newly_failing_tasks,
    );
    append_sanitized_task_list(
        &mut md,
        "Newly Passing Tasks (Pass^K)",
        &diff.newly_passing_tasks,
    );
    append_sanitized_task_list(
        &mut md,
        "Newly Failing Tasks (Pass@1)",
        &diff.newly_failing_pass_at_1_tasks,
    );
    append_sanitized_task_list(
        &mut md,
        "Newly Passing Tasks (Pass@1)",
        &diff.newly_passing_pass_at_1_tasks,
    );
    append_sanitized_task_list(&mut md, "Added Tasks", &diff.added_tasks);
    append_sanitized_task_list(&mut md, "Removed Tasks", &diff.removed_tasks);
    md
}

fn strip_cur_dir_components(path: &Path) -> PathBuf {
    let mut cleaned = PathBuf::new();
    for comp in path.components() {
        if !matches!(comp, std::path::Component::CurDir) {
            cleaned.push(comp.as_os_str());
        }
    }
    if cleaned.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        cleaned
    }
}

fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str()
            && let Some(stripped) = s.strip_prefix(r"\\?\")
        {
            return PathBuf::from(stripped);
        }
    }
    path
}

fn normalize_path_for_collision(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return strip_windows_verbatim_prefix(canonical);
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let norm_parent = match std::fs::canonicalize(parent) {
        Ok(canonical) => strip_windows_verbatim_prefix(canonical),
        Err(_) => strip_cur_dir_components(parent),
    };
    let joined = match path.file_name() {
        Some(name) => norm_parent.join(name),
        None => norm_parent,
    };
    strip_cur_dir_components(&joined)
}

#[cfg(any(windows, target_os = "macos"))]
fn normalized_paths_equal(a: &Path, b: &Path) -> bool {
    a == b
        || a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
}

#[cfg(not(any(windows, target_os = "macos")))]
fn normalized_paths_equal(a: &Path, b: &Path) -> bool {
    a == b
}

/// Ensure an export destination `target` (such as `--diff-out`) does not
/// resolve to the same file as any of the labeled `others` paths (such as
/// `--out`, `--compare-baseline`, or `--thresholds-file`).
pub fn ensure_distinct_export_path(target: &Path, others: &[(&str, &Path)]) -> Result<(), String> {
    let norm_target = normalize_path_for_collision(target);
    for (label, other) in others {
        if target == *other
            || normalized_paths_equal(&norm_target, &normalize_path_for_collision(other))
        {
            return Err(format!(
                "export target collides with {label} path; use a distinct output file"
            ));
        }
    }
    Ok(())
}

/// Export a standalone [`BenchBaselineDiff`] atomically as JSON or Markdown.
pub fn export_baseline_diff(
    diff: &BenchBaselineDiff,
    path: &Path,
    format: BenchReportFormat,
) -> Result<(), String> {
    let payload = match format {
        BenchReportFormat::Json => serde_json::to_string_pretty(diff)
            .map_err(|err| format!("failed to serialize baseline diff as JSON: {err}"))?,
        BenchReportFormat::Markdown => render_baseline_diff_markdown(diff)
            .trim_start_matches('\n')
            .to_string(),
    };
    write_atomic_export_file(path, payload.as_bytes())
}
