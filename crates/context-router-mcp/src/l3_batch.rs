//! L3 compound `batch` escalation compiler, secret-redacting delta prompt builder,
//! and fail-closed per-step pre-scanner.
//!
//! When L1 reflexes and L2 streaming RIL cannot satisfy a complex multi-step voice
//! request, L3 plans up to [`MAX_L3_BATCH_STEPS`] MCP steps that execute atomically
//! in a single `computer-use-mini` `batch` tool call after passing per-step
//! grounding and safety verification.

use crate::grounding::VisibleControl;
use crate::privacy::redact_sensitive_snapshot;
use crate::safety::{IrreversibleCategory, SafetyVerdict, TargetUiContext, evaluate_tool_call};
use crate::{DEFAULT_L3_MODEL, DeltaContext, McpToolCall, compile_batch};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum steps permitted in a single L3 compound `batch` plan (`computer-use-mini` cap).
pub const MAX_L3_BATCH_STEPS: usize = 32;

/// Hard upper bound on raw L3 JSON response size before deserialization (64 KiB).
pub const MAX_L3_RESPONSE_BYTES: usize = 64 * 1024;

/// Maximum length of a sanitized L3 plan summary shown on HUD/telemetry.
pub const MAX_L3_SUMMARY_CHARS: usize = 160;

/// Structured multi-step plan returned by an L3 planner before pre-scan compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L3BatchPlan {
    pub steps: Vec<McpToolCall>,
    #[serde(default)]
    pub summary: Option<String>,
}

/// Text-only, secret-redacted L3 escalation prompt (guaranteed 0 vision tokens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct L3BatchPrompt {
    pub model: String,
    pub prompt: String,
    pub vision_tokens: u32,
}

/// Fail-closed pre-scan verdict for an [`L3BatchPlan`].
#[derive(Debug, Clone, PartialEq)]
pub enum L3BatchPreScan {
    Ready {
        batch_call: McpToolCall,
        step_count: usize,
        ui_ctx: Option<TargetUiContext>,
        summary: String,
    },
    RequireConfirmation {
        batch_call: McpToolCall,
        step_count: usize,
        ui_ctx: Option<TargetUiContext>,
        category: IrreversibleCategory,
        reason: String,
        summary: String,
    },
    Blocked {
        reason: String,
    },
}

fn sanitize_summary(raw: Option<&str>, step_count: usize) -> String {
    let cleaned: String = raw
        .unwrap_or("")
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_L3_SUMMARY_CHARS)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        format!("L3 batch ({step_count} steps)")
    } else {
        trimmed.to_string()
    }
}

/// Strip a single optional markdown JSON code fence wrapper if present.
fn strip_optional_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(body) = after_lang.strip_suffix("```") {
            return body.trim();
        }
    }
    trimmed
}

/// Parse a bounded JSON [`L3BatchPlan`] from raw L3 model output.
///
/// Rejects payloads larger than [`MAX_L3_RESPONSE_BYTES`] before deserializing.
pub fn parse_l3_batch_json(raw: &str) -> Result<L3BatchPlan, String> {
    if raw.len() > MAX_L3_RESPONSE_BYTES {
        return Err(format!(
            "L3 response size {} bytes exceeds cap {} bytes",
            raw.len(),
            MAX_L3_RESPONSE_BYTES
        ));
    }
    let body = strip_optional_json_fence(raw);
    if body.is_empty() {
        return Err("L3 response payload is empty".to_string());
    }
    let mut plan: L3BatchPlan =
        serde_json::from_str(body).map_err(|e| format!("invalid L3 batch JSON: {e}"))?;
    plan.summary = plan
        .summary
        .as_deref()
        .map(|s| {
            s.chars()
                .filter(|c| !c.is_control())
                .take(MAX_L3_SUMMARY_CHARS)
                .collect::<String>()
                .trim()
                .to_string()
        })
        .filter(|s| !s.is_empty());
    Ok(plan)
}

/// Build a text-only, secret-redacted L3 escalation prompt combining the utterance,
/// semantic DOM snapshot, and pre-fetched [`DeltaContext`]. Always emits `vision_tokens = 0`.
#[must_use]
pub fn build_l3_delta_prompt(
    utterance: &str,
    raw_snapshot: &str,
    delta: &DeltaContext,
    custom_mask_patterns: &[&str],
) -> L3BatchPrompt {
    let (redacted_utterance, _) = redact_sensitive_snapshot(utterance, custom_mask_patterns);
    let (redacted_snapshot, _) = redact_sensitive_snapshot(raw_snapshot, custom_mask_patterns);

    let mut sections = vec![
        format!("GOAL:\n{redacted_utterance}"),
        format!("SEMANTIC_SNAPSHOT:\n{redacted_snapshot}"),
    ];

    if let Some(tabs) = delta.tabs_summary.as_deref() {
        let (redacted, _) = redact_sensitive_snapshot(tabs, custom_mask_patterns);
        if !redacted.trim().is_empty() {
            sections.push(format!("TABS_DELTA:\n{redacted}"));
        }
    }
    if let Some(desktop) = delta.desktop_summary.as_deref() {
        let (redacted, _) = redact_sensitive_snapshot(desktop, custom_mask_patterns);
        if !redacted.trim().is_empty() {
            sections.push(format!("DESKTOP_DELTA:\n{redacted}"));
        }
    }
    if let Some(diff) = delta.snapshot_diff.as_deref() {
        let (redacted, _) = redact_sensitive_snapshot(diff, custom_mask_patterns);
        if !redacted.trim().is_empty() {
            sections.push(format!("SNAPSHOT_DIFF:\n{redacted}"));
        }
    }

    sections.push(format!(
        "OUTPUT_CONTRACT:\nReturn JSON {{\"summary\": \"...\", \"steps\": [{{\"tool\": \"...\", \"arguments\": {{...}}}}]}} with 1..={MAX_L3_BATCH_STEPS} non-nested steps."
    ));

    L3BatchPrompt {
        model: DEFAULT_L3_MODEL.to_string(),
        prompt: sections.join("\n\n"),
        vision_tokens: 0,
    }
}

fn resolve_l3_step_ui_context(
    step: &McpToolCall,
    controls: &[VisibleControl],
) -> Result<Option<TargetUiContext>, String> {
    if step.tool != "browser_act" {
        return Ok(None);
    }
    let action = step
        .arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("");
    let requires_grounded_target = matches!(
        action,
        "click" | "double_click" | "right_click" | "type" | "fill"
    );
    let Some(idx_val) = step.arguments.get("index") else {
        if requires_grounded_target {
            return Err(format!(
                "ungrounded L3 browser_act `{action}` missing target index"
            ));
        }
        return Ok(None);
    };
    let Some(idx) = idx_val.as_u64().and_then(|v| u32::try_from(v).ok()) else {
        return Err(format!(
            "ungrounded L3 browser_act `{action}` has non-u32 target index"
        ));
    };
    let Some(ctrl) = controls.iter().find(|c| c.index == idx) else {
        return Err(format!(
            "ungrounded L3 browser_act `{action}` index [{idx}] not present in visible controls"
        ));
    };
    Ok(Some(TargetUiContext {
        control_label: Some(ctrl.label.clone()),
        nearby_text: ctrl.nearby_text.clone(),
    }))
}

/// Pre-scan every step of an [`L3BatchPlan`] fail-closed and compile a single
/// compound `computer-use-mini` `batch` [`McpToolCall`].
#[must_use]
pub fn compile_verified_l3_batch(
    plan: &L3BatchPlan,
    controls: &[VisibleControl],
) -> L3BatchPreScan {
    if plan.steps.is_empty() {
        return L3BatchPreScan::Blocked {
            reason: "L3 batch plan cannot be empty".to_string(),
        };
    }
    if plan.steps.len() > MAX_L3_BATCH_STEPS {
        return L3BatchPreScan::Blocked {
            reason: format!(
                "L3 batch plan has {} steps, exceeding limit {MAX_L3_BATCH_STEPS}",
                plan.steps.len()
            ),
        };
    }

    let mut worst_confirm: Option<(IrreversibleCategory, String, Option<TargetUiContext>)> = None;
    let mut grounded_labels: Vec<String> = Vec::new();

    for (idx, step) in plan.steps.iter().enumerate() {
        if step.tool.trim().is_empty() {
            return L3BatchPreScan::Blocked {
                reason: format!("L3 batch step {} has empty tool name", idx + 1),
            };
        }
        if step.tool == "batch" {
            return L3BatchPreScan::Blocked {
                reason: format!("nested `batch` tool is forbidden at L3 step {}", idx + 1),
            };
        }

        let step_ui_ctx = match resolve_l3_step_ui_context(step, controls) {
            Ok(ctx) => ctx,
            Err(reason) => return L3BatchPreScan::Blocked { reason },
        };

        match evaluate_tool_call(step, step_ui_ctx.as_ref()) {
            SafetyVerdict::Block { reason } => {
                return L3BatchPreScan::Blocked { reason };
            }
            SafetyVerdict::RequireConfirmation { category, reason } => {
                if worst_confirm
                    .as_ref()
                    .is_none_or(|(cur, _, _)| category.severity() > cur.severity())
                {
                    worst_confirm = Some((category, reason, step_ui_ctx));
                }
            }
            SafetyVerdict::Allow => {
                if let Some(label) = step_ui_ctx
                    .as_ref()
                    .and_then(|c| c.control_label.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    grounded_labels.push(label.to_string());
                }
            }
        }
    }

    let batch_call = match compile_batch(plan.steps.clone()) {
        Ok(call) => call,
        Err(reason) => return L3BatchPreScan::Blocked { reason },
    };

    let step_count = plan.steps.len();
    let summary = sanitize_summary(plan.summary.as_deref(), step_count);

    if let Some((category, reason, worst_ctx)) = worst_confirm {
        let ui_ctx = worst_ctx.or_else(|| {
            if grounded_labels.is_empty() {
                None
            } else {
                Some(TargetUiContext {
                    control_label: Some(grounded_labels.join(" | ")),
                    nearby_text: None,
                })
            }
        });
        return L3BatchPreScan::RequireConfirmation {
            batch_call,
            step_count,
            ui_ctx,
            category,
            reason,
            summary,
        };
    }

    let ui_ctx = if grounded_labels.is_empty() {
        None
    } else {
        Some(TargetUiContext {
            control_label: Some(grounded_labels.join(" | ")),
            nearby_text: None,
        })
    };

    L3BatchPreScan::Ready {
        batch_call,
        step_count,
        ui_ctx,
        summary,
    }
}
