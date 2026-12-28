//! Baseline comparison and fail-closed regression gate for `--bench-live`.
//!
//! Loads a previously exported [`LiveBenchReport`] JSON artifact with strict
//! path/symlink/size/invariant checks, computes metric and per-task deltas
//! against a fresh run, evaluates configurable [`RegressionThresholds`], and
//! renders sanitized Markdown diff tables for CI and Skydive Index tracking.

use crate::bench_live::{LiveBenchReport, MAX_BENCH_TRIALS, sanitize_markdown_cell};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path};

/// Hard cap on baseline JSON report size (4 MiB).
pub const MAX_BASELINE_REPORT_BYTES: u64 = 4 * 1024 * 1024;

/// Errors returned when loading a baseline report or evaluating regression gates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchDiffError {
    InvalidPath(String),
    Io(String),
    FileTooLarge { size_bytes: u64, limit_bytes: u64 },
    InvalidJson(String),
    InvalidReport(String),
    InvalidThreshold(String),
}

impl fmt::Display for BenchDiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(msg) => write!(f, "invalid baseline path: {msg}"),
            Self::Io(msg) => write!(f, "baseline I/O error: {msg}"),
            Self::FileTooLarge {
                size_bytes,
                limit_bytes,
            } => write!(
                f,
                "baseline report size {size_bytes} bytes exceeds cap of {limit_bytes} bytes"
            ),
            Self::InvalidJson(msg) => write!(f, "invalid baseline report JSON: {msg}"),
            Self::InvalidReport(msg) => write!(f, "invalid baseline report: {msg}"),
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
    /// when `baseline.p95_latency_us > 0` (must be `>= 1.0` when set).
    #[serde(default)]
    pub max_p95_latency_ratio: Option<f64>,
}

impl Default for RegressionThresholds {
    fn default() -> Self {
        Self {
            max_pass_at_1_drop_pp: 0.0,
            max_pass_all_drop_pp: 0.0,
            max_transport_error_increase: 0,
            max_vision_token_increase: 0,
            max_p95_latency_ratio: None,
        }
    }
}

impl RegressionThresholds {
    /// Validate threshold bounds (fail-closed on `NaN`, `Inf`, negative drops, or ratio `< 1.0`).
    pub fn validate(&self) -> Result<(), BenchDiffError> {
        if !self.max_pass_at_1_drop_pp.is_finite() || self.max_pass_at_1_drop_pp < 0.0 {
            return Err(BenchDiffError::InvalidThreshold(
                "max_pass_at_1_drop_pp must be finite and >= 0.0".to_string(),
            ));
        }
        if !self.max_pass_all_drop_pp.is_finite() || self.max_pass_all_drop_pp < 0.0 {
            return Err(BenchDiffError::InvalidThreshold(
                "max_pass_all_drop_pp must be finite and >= 0.0".to_string(),
            ));
        }
        if let Some(ratio) = self.max_p95_latency_ratio
            && (!ratio.is_finite() || ratio < 1.0)
        {
            return Err(BenchDiffError::InvalidThreshold(
                "max_p95_latency_ratio must be finite and >= 1.0".to_string(),
            ));
        }
        Ok(())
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
    pub newly_failing_tasks: Vec<String>,
    pub newly_passing_tasks: Vec<String>,
    pub regressed: bool,
    pub regression_reasons: Vec<String>,
}

fn validate_baseline_path(path: &Path) -> Result<u64, BenchDiffError> {
    if path.as_os_str().is_empty() {
        return Err(BenchDiffError::InvalidPath(
            "baseline path cannot be empty".to_string(),
        ));
    }
    let raw = path.as_os_str().to_string_lossy();
    if raw.ends_with('/') || raw.ends_with('\\') {
        return Err(BenchDiffError::InvalidPath(
            "baseline path cannot end with a directory separator".to_string(),
        ));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(BenchDiffError::InvalidPath(
            "baseline path cannot contain parent directory traversal ('..')".to_string(),
        ));
    }
    if path.file_name().is_none() {
        return Err(BenchDiffError::InvalidPath(
            "baseline path must include a file name".to_string(),
        ));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() || ancestor.parent().is_none() {
                continue;
            }
            let anc_meta = std::fs::symlink_metadata(ancestor).map_err(|err| {
                BenchDiffError::Io(format!(
                    "baseline parent directory '{}' is not accessible: {err}",
                    ancestor.display()
                ))
            })?;
            if anc_meta.file_type().is_symlink() {
                return Err(BenchDiffError::InvalidPath(format!(
                    "baseline path ancestor '{}' cannot be a symlink",
                    ancestor.display()
                )));
            }
            if !anc_meta.file_type().is_dir() {
                return Err(BenchDiffError::InvalidPath(format!(
                    "baseline parent '{}' is not a directory",
                    ancestor.display()
                )));
            }
        }
    }
    let meta = std::fs::symlink_metadata(path)
        .map_err(|err| BenchDiffError::Io(format!("failed to inspect baseline file: {err}")))?;
    if meta.file_type().is_symlink() {
        return Err(BenchDiffError::InvalidPath(
            "baseline path cannot be a symlink".to_string(),
        ));
    }
    if !meta.file_type().is_file() {
        return Err(BenchDiffError::InvalidPath(
            "baseline path must be a regular file".to_string(),
        ));
    }
    if meta.len() > MAX_BASELINE_REPORT_BYTES {
        return Err(BenchDiffError::FileTooLarge {
            size_bytes: meta.len(),
            limit_bytes: MAX_BASELINE_REPORT_BYTES,
        });
    }
    Ok(meta.len())
}

fn validate_report_invariants(report: &LiveBenchReport, label: &str) -> Result<(), BenchDiffError> {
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
    Ok(())
}

/// Load and validate a previously exported [`LiveBenchReport`] JSON file.
///
/// Fails closed on empty paths, trailing slashes, `..` traversal, symlinks
/// (target or any ancestor), non-regular files, files exceeding
/// [`MAX_BASELINE_REPORT_BYTES`], malformed JSON, or invalid report invariants.
pub fn load_bench_report_file(path: &Path) -> Result<LiveBenchReport, BenchDiffError> {
    let expected_len = validate_baseline_path(path)?;
    let file = File::open(path)
        .map_err(|err| BenchDiffError::Io(format!("failed to open baseline file: {err}")))?;
    let mut buf = Vec::with_capacity((expected_len as usize).min(64 * 1024));
    file.take(MAX_BASELINE_REPORT_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| BenchDiffError::Io(format!("failed to read baseline file: {err}")))?;
    if (buf.len() as u64) > MAX_BASELINE_REPORT_BYTES {
        return Err(BenchDiffError::FileTooLarge {
            size_bytes: buf.len() as u64,
            limit_bytes: MAX_BASELINE_REPORT_BYTES,
        });
    }
    let report: LiveBenchReport =
        serde_json::from_slice(&buf).map_err(|err| BenchDiffError::InvalidJson(err.to_string()))?;
    validate_report_invariants(&report, "baseline")?;
    Ok(report)
}

/// Compare a `current` [`LiveBenchReport`] against a `baseline` report using
/// `thresholds`.
pub fn compare_bench_reports(
    baseline: &LiveBenchReport,
    current: &LiveBenchReport,
    thresholds: &RegressionThresholds,
) -> Result<BenchBaselineDiff, BenchDiffError> {
    thresholds.validate()?;
    validate_report_invariants(baseline, "baseline")?;
    validate_report_invariants(current, "current")?;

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

    let baseline_tasks: BTreeMap<&str, bool> = baseline
        .results
        .iter()
        .map(|r| (r.id.as_str(), r.pass_all))
        .collect();
    let mut newly_failing_tasks = Vec::new();
    let mut newly_passing_tasks = Vec::new();
    for res in &current.results {
        if let Some(&was_pass_all) = baseline_tasks.get(res.id.as_str()) {
            if was_pass_all && !res.pass_all {
                newly_failing_tasks.push(res.id.clone());
            } else if !was_pass_all && res.pass_all {
                newly_passing_tasks.push(res.id.clone());
            }
        }
    }
    newly_failing_tasks.sort();
    newly_failing_tasks.dedup();
    newly_passing_tasks.sort();
    newly_passing_tasks.dedup();

    let mut regression_reasons = Vec::new();
    if pass_at_1_delta_pp < -thresholds.max_pass_at_1_drop_pp {
        regression_reasons.push(format!(
            "pass@1 dropped by {:.1}pp (allowed drop <= {:.1}pp)",
            -pass_at_1_delta_pp, thresholds.max_pass_at_1_drop_pp
        ));
    }
    if pass_all_delta_pp < -thresholds.max_pass_all_drop_pp {
        regression_reasons.push(format!(
            "pass^K dropped by {:.1}pp (allowed drop <= {:.1}pp)",
            -pass_all_delta_pp, thresholds.max_pass_all_drop_pp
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
    if let Some(max_ratio) = thresholds.max_p95_latency_ratio
        && baseline.p95_latency_us > 0
    {
        let ratio = (current.p95_latency_us as f64) / (baseline.p95_latency_us as f64);
        if ratio > max_ratio {
            regression_reasons.push(format!(
                "p95_latency ratio {:.2}x ({}us -> {}us) exceeded max {:.2}x",
                ratio, baseline.p95_latency_us, current.p95_latency_us, max_ratio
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
        newly_failing_tasks,
        newly_passing_tasks,
        regressed,
        regression_reasons,
    })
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
    md.push_str(&format!("| Pass^K | {:+.1}pp |\n", diff.pass_all_delta_pp));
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

    if !diff.regression_reasons.is_empty() {
        md.push_str("\n### Regression Reasons\n\n");
        for reason in &diff.regression_reasons {
            md.push_str(&format!("- {}\n", sanitize_markdown_cell(reason)));
        }
    }
    if !diff.newly_failing_tasks.is_empty() {
        md.push_str("\n### Newly Failing Tasks\n\n");
        for id in &diff.newly_failing_tasks {
            md.push_str(&format!("- `{}`\n", sanitize_markdown_cell(id)));
        }
    }
    if !diff.newly_passing_tasks.is_empty() {
        md.push_str("\n### Newly Passing Tasks\n\n");
        for id in &diff.newly_passing_tasks {
            md.push_str(&format!("- `{}`\n", sanitize_markdown_cell(id)));
        }
    }
    md
}
