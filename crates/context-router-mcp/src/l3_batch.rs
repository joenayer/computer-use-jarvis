//! L3 compound `batch` escalation compiler, secret-redacting delta prompt builder,
//! and fail-closed per-step pre-scanner.
//!
//! When L1 reflexes and L2 streaming RIL cannot satisfy a complex multi-step voice
//! request, L3 plans up to [`MAX_L3_BATCH_STEPS`] MCP steps that execute atomically
//! in a single `computer-use-mini` `batch` tool call after passing per-step
//! grounding and safety verification.

use crate::grounding::VisibleControl;
use crate::l2_stream::{escape_untrusted_snapshot_tags, is_invisible_tag_char};
use crate::privacy::redact_sensitive_snapshot;
use crate::safety::{IrreversibleCategory, SafetyVerdict, TargetUiContext, evaluate_tool_call};
use crate::url_resolver::validate_safe_url;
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

fn sanitize_summary_text(raw: &str, custom_mask_patterns: &[&str]) -> Option<String> {
    let (redacted, _) = redact_sensitive_snapshot(raw, custom_mask_patterns);
    let cleaned: String = redacted
        .chars()
        .filter(|&c| !c.is_control() && !is_invisible_tag_char(c))
        .take(MAX_L3_SUMMARY_CHARS)
        .collect();
    let trimmed = cleaned.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn redact_and_sanitize_summary(raw: Option<&str>, step_count: usize) -> String {
    raw.and_then(|s| sanitize_summary_text(s, &[]))
        .unwrap_or_else(|| format!("L3 batch ({step_count} steps)"))
}

/// Strip a single optional markdown JSON code fence wrapper if present.
/// Accepts optional leading/inner UTF-8 BOMs and requires whitespace or newline
/// immediately after an optional case-insensitive `json` tag.
fn strip_optional_json_fence(raw: &str) -> Result<&str, String> {
    let trimmed = raw.trim().trim_start_matches('\u{FEFF}').trim();
    let Some(rest) = trimmed.strip_prefix("```") else {
        return Ok(trimmed);
    };
    let Some(body_with_tag) = rest.strip_suffix("```") else {
        return Err("unclosed markdown JSON code fence in L3 response".to_string());
    };
    let body = if body_with_tag
        .get(..4)
        .is_some_and(|tag| tag.eq_ignore_ascii_case("json"))
    {
        let after_tag = &body_with_tag[4..];
        if after_tag.starts_with(char::is_whitespace) {
            after_tag
        } else {
            return Err("invalid markdown JSON fence info-string in L3 response".to_string());
        }
    } else if body_with_tag.starts_with(char::is_whitespace) {
        body_with_tag
    } else {
        return Err("unsupported markdown fence language in L3 response".to_string());
    };
    Ok(body.trim().trim_start_matches('\u{FEFF}').trim())
}

/// Parse a bounded JSON [`L3BatchPlan`] from raw L3 model output.
///
/// Rejects payloads larger than [`MAX_L3_RESPONSE_BYTES`] before deserializing.
pub fn parse_l3_batch_json(raw: &str) -> Result<L3BatchPlan, String> {
    parse_l3_batch_json_with_masks(raw, &[])
}

/// Parse a bounded JSON [`L3BatchPlan`] from raw L3 model output, redacting both
/// built-in secrets and caller `custom_mask_patterns` from `plan.summary`.
///
/// Rejects payloads larger than [`MAX_L3_RESPONSE_BYTES`] before deserializing.
pub fn parse_l3_batch_json_with_masks(
    raw: &str,
    custom_mask_patterns: &[&str],
) -> Result<L3BatchPlan, String> {
    if raw.len() > MAX_L3_RESPONSE_BYTES {
        return Err(format!(
            "L3 response size {} bytes exceeds cap {} bytes",
            raw.len(),
            MAX_L3_RESPONSE_BYTES
        ));
    }
    let body = strip_optional_json_fence(raw)?;
    if body.is_empty() {
        return Err("L3 response payload is empty".to_string());
    }
    let mut plan: L3BatchPlan =
        serde_json::from_str(body).map_err(|e| format!("invalid L3 batch JSON: {e}"))?;
    plan.summary = plan
        .summary
        .as_deref()
        .and_then(|s| sanitize_summary_text(s, custom_mask_patterns));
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
    let escaped_utterance = escape_untrusted_snapshot_tags(&redacted_utterance);
    let (redacted_snapshot, _) = redact_sensitive_snapshot(raw_snapshot, custom_mask_patterns);
    let escaped_snapshot = escape_untrusted_snapshot_tags(&redacted_snapshot);

    let mut sections = vec![
        format!("GOAL:\n{escaped_utterance}"),
        format!(
            "SEMANTIC_SNAPSHOT:\n<untrusted_snapshot>\n{escaped_snapshot}\n</untrusted_snapshot>"
        ),
    ];

    if let Some(tabs) = delta.tabs_summary.as_deref() {
        let (redacted, _) = redact_sensitive_snapshot(tabs, custom_mask_patterns);
        if !redacted.trim().is_empty() {
            let escaped = escape_untrusted_snapshot_tags(&redacted);
            sections.push(format!(
                "TABS_DELTA:\n<untrusted_snapshot>\n{escaped}\n</untrusted_snapshot>"
            ));
        }
    }
    if let Some(desktop) = delta.desktop_summary.as_deref() {
        let (redacted, _) = redact_sensitive_snapshot(desktop, custom_mask_patterns);
        if !redacted.trim().is_empty() {
            let escaped = escape_untrusted_snapshot_tags(&redacted);
            sections.push(format!(
                "DESKTOP_DELTA:\n<untrusted_snapshot>\n{escaped}\n</untrusted_snapshot>"
            ));
        }
    }
    if let Some(diff) = delta.snapshot_diff.as_deref() {
        let (redacted, _) = redact_sensitive_snapshot(diff, custom_mask_patterns);
        if !redacted.trim().is_empty() && redacted.trim() != redacted_snapshot.trim() {
            let escaped = escape_untrusted_snapshot_tags(&redacted);
            sections.push(format!(
                "SNAPSHOT_DIFF:\n<untrusted_snapshot>\n{escaped}\n</untrusted_snapshot>"
            ));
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
    if !step.tool.trim().eq_ignore_ascii_case("browser_act") {
        return Ok(None);
    }
    let action = step
        .arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let requires_grounded_target = matches!(
        action.as_str(),
        "click"
            | "double_click"
            | "right_click"
            | "type"
            | "fill"
            | "submit"
            | "drag"
            | "select"
            | "hover"
            | "scroll_into_view"
            | "focus"
            | "clear"
            | "check"
            | "uncheck"
            | "toggle"
            | "upload"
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
        control_role: ctrl.role.clone(),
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

    match serde_json::to_vec(&plan.steps) {
        Ok(encoded) if encoded.len() <= MAX_L3_RESPONSE_BYTES => {}
        Ok(encoded) => {
            return L3BatchPreScan::Blocked {
                reason: format!(
                    "L3 batch serialized size {} bytes exceeds cap {} bytes",
                    encoded.len(),
                    MAX_L3_RESPONSE_BYTES
                ),
            };
        }
        Err(err) => {
            return L3BatchPreScan::Blocked {
                reason: format!("L3 batch serialization failed: {err}"),
            };
        }
    }

    let mut confirm_category: Option<IrreversibleCategory> = None;
    let mut confirm_reasons: Vec<String> = Vec::new();
    let mut confirm_labels: Vec<String> = Vec::new();
    let mut confirm_nearby: Vec<String> = Vec::new();
    let mut confirm_roles: Vec<String> = Vec::new();
    let mut any_unverified_confirm = false;
    let mut grounded_labels: Vec<String> = Vec::new();
    let mut grounded_roles: Vec<String> = Vec::new();
    let mut normalized_steps: Vec<McpToolCall> = Vec::with_capacity(plan.steps.len());

    for (idx, step) in plan.steps.iter().enumerate() {
        let trimmed_tool = step.tool.trim();
        if trimmed_tool.is_empty() {
            return L3BatchPreScan::Blocked {
                reason: format!("L3 batch step {} has empty tool name", idx + 1),
            };
        }
        if step
            .tool
            .chars()
            .any(|c| c.is_control() || is_invisible_tag_char(c))
            || trimmed_tool.chars().any(char::is_whitespace)
        {
            return L3BatchPreScan::Blocked {
                reason: format!(
                    "L3 batch step {} has invalid whitespace, control, or invisible characters in tool name",
                    idx + 1
                ),
            };
        }
        if trimmed_tool.eq_ignore_ascii_case("batch") {
            return L3BatchPreScan::Blocked {
                reason: format!("nested `batch` tool is forbidden at L3 step {}", idx + 1),
            };
        }
        if !matches!(step.arguments, Value::Object(_) | Value::Null) {
            return L3BatchPreScan::Blocked {
                reason: format!(
                    "L3 batch step {} arguments must be a JSON object or null",
                    idx + 1
                ),
            };
        }

        let canonical_tool = trimmed_tool.to_ascii_lowercase();
        let mut normalized_args = step.arguments.clone();
        if let Value::Object(ref mut map) = normalized_args
            && let Some(Value::String(action)) = map.get("action")
        {
            let trimmed_action = action.trim();
            if action
                .chars()
                .any(|c| c.is_control() || is_invisible_tag_char(c))
                || trimmed_action.chars().any(char::is_whitespace)
            {
                return L3BatchPreScan::Blocked {
                    reason: format!(
                        "L3 batch step {} has invalid whitespace, control, or invisible characters in action",
                        idx + 1
                    ),
                };
            }
            let canonical_action = trimmed_action.to_ascii_lowercase();
            map.insert("action".to_string(), Value::String(canonical_action));
        }

        let normalized_step = McpToolCall::new(canonical_tool, normalized_args);

        // Defense-in-depth URL validation for L3-generated `browser_act(navigate)` calls.
        if normalized_step.tool == "browser_act"
            && normalized_step
                .arguments
                .get("action")
                .and_then(Value::as_str)
                == Some("navigate")
        {
            let Some(url) = normalized_step.arguments.get("url").and_then(Value::as_str) else {
                return L3BatchPreScan::Blocked {
                    reason: "L3 browser_act(navigate) missing required url string".to_string(),
                };
            };
            if let Err(err) = validate_safe_url(url) {
                return L3BatchPreScan::Blocked {
                    reason: format!("unsafe L3 navigate url blocked: {err}"),
                };
            }
        }

        let step_ui_ctx = match resolve_l3_step_ui_context(&normalized_step, controls) {
            Ok(ctx) => ctx,
            Err(reason) => return L3BatchPreScan::Blocked { reason },
        };

        match evaluate_tool_call(&normalized_step, step_ui_ctx.as_ref()) {
            SafetyVerdict::Block { reason } => {
                return L3BatchPreScan::Blocked { reason };
            }
            SafetyVerdict::RequireConfirmation { category, reason } => {
                if let Some(existing) = confirm_category {
                    if existing != category {
                        return L3BatchPreScan::Blocked {
                            reason: format!(
                                "multi-category irreversible L3 batch forbidden ({existing:?} + {category:?}); split into separate turns"
                            ),
                        };
                    }
                } else {
                    confirm_category = Some(category);
                }
                confirm_reasons.push(reason);
                match step_ui_ctx {
                    Some(ctx) => {
                        if let Some(label) = ctx
                            .control_label
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            confirm_labels.push(label.to_string());
                        }
                        if let Some(nearby) = ctx
                            .nearby_text
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            confirm_nearby.push(nearby.to_string());
                        }
                        if let Some(role) = ctx
                            .control_role
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            confirm_roles.push(role.to_string());
                        }
                    }
                    None => {
                        any_unverified_confirm = true;
                    }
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
                if let Some(role) = step_ui_ctx
                    .as_ref()
                    .and_then(|c| c.control_role.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    grounded_roles.push(role.to_string());
                }
            }
        }
        normalized_steps.push(normalized_step);
    }

    let step_count = normalized_steps.len();
    let batch_call = match compile_batch(normalized_steps) {
        Ok(call) => call,
        Err(reason) => return L3BatchPreScan::Blocked { reason },
    };

    let summary = redact_and_sanitize_summary(plan.summary.as_deref(), step_count);

    if let Some(category) = confirm_category {
        // Never fall back to unrelated `Allow` step labels when a confirmation-requiring
        // step had no `TargetUiContext` (e.g., `desktop_act` click or `fs_write(overwrite)`),
        // because `safety::evaluate_recursive` applies the batch `ui_ctx` to every step.
        let ui_ctx = if any_unverified_confirm
            || (confirm_labels.is_empty() && confirm_nearby.is_empty() && confirm_roles.is_empty())
        {
            None
        } else {
            Some(TargetUiContext {
                control_label: (!confirm_labels.is_empty()).then(|| confirm_labels.join(" | ")),
                nearby_text: (!confirm_nearby.is_empty()).then(|| confirm_nearby.join(" | ")),
                control_role: (!confirm_roles.is_empty()).then(|| confirm_roles.join(" | ")),
            })
        };
        return L3BatchPreScan::RequireConfirmation {
            batch_call,
            step_count,
            ui_ctx,
            category,
            reason: confirm_reasons.join("; "),
            summary,
        };
    }

    let ui_ctx = if grounded_labels.is_empty() && grounded_roles.is_empty() {
        None
    } else {
        Some(TargetUiContext {
            control_label: (!grounded_labels.is_empty()).then(|| grounded_labels.join(" | ")),
            nearby_text: None,
            control_role: (!grounded_roles.is_empty()).then(|| grounded_roles.join(" | ")),
        })
    };

    L3BatchPreScan::Ready {
        batch_call,
        step_count,
        ui_ctx,
        summary,
    }
}
