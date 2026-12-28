//! 3-layer latency router for `computer-use-jarvis`:
//! - L1 (`<50ms`, zero LLM): mechanical local reflexes
//! - L2 (`<450ms` target): compact `<10-token` RIL-to-MCP streaming compiler
//! - L3 (`GPT-6.3 Astra (low)`): escalation + multi-step `batch` envelope
//!
//! Every tool call passes through [`safety::guard_tool_call`] before dispatch.

pub mod captcha;
pub mod config;
pub mod grounding;
pub mod l2_live;
pub mod l2_stream;
pub mod l3_batch;
pub mod l3_live;
mod live_common;
pub mod mcp_client;
pub mod privacy;
pub mod reflex;
pub mod ril;
pub mod safety;
pub mod streaming;
pub mod url_resolver;
pub mod verifier;

pub use config::{
    DEFAULT_L2_MODEL, DEFAULT_L3_MODEL, MAX_CUSTOM_MASK_PATTERN_BYTES, MAX_CUSTOM_MASK_PATTERNS,
    McpEndpointConfig, parse_mask_patterns_env,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// A compiled MCP tool invocation targeting `computer-use-mini`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolCall {
    pub tool: String,
    pub arguments: Value,
}

impl McpToolCall {
    #[must_use]
    pub fn new(tool: impl Into<String>, arguments: Value) -> Self {
        Self {
            tool: tool.into(),
            arguments,
        }
    }
}

/// Pre-fetched delta semantic context attached to L3 escalations while speaking.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaContext {
    pub tabs_summary: Option<String>,
    pub desktop_summary: Option<String>,
    pub snapshot_diff: Option<String>,
}

/// Routing result produced by the 3-layer latency stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "layer", rename_all = "snake_case")]
pub enum RouteDecision {
    L1Reflex {
        tool_call: McpToolCall,
    },
    L2Ril {
        raw_ril: String,
        tool_call: McpToolCall,
    },
    L3Escalate {
        model: String,
        prompt: String,
        context: DeltaContext,
    },
    Blocked {
        reason: String,
    },
}

/// Build a compound `computer-use-mini` `batch` tool call after checking every step.
pub fn compile_batch(steps: Vec<McpToolCall>) -> Result<McpToolCall, String> {
    if steps.is_empty() {
        return Err("batch cannot be empty".to_string());
    }
    if steps.len() > 32 {
        return Err("batch exceeds computer-use-mini 32-step limit".to_string());
    }
    let mut encoded = Vec::with_capacity(steps.len());
    for (idx, step) in steps.iter().enumerate() {
        safety::guard_tool_call(step)?;
        encoded.push(json!({
            "id": format!("s{}", idx + 1),
            "tool": step.tool,
            "arguments": step.arguments,
        }));
    }
    Ok(McpToolCall::new("batch", json!({ "steps": encoded })))
}

/// Route an utterance or compact RIL command through L1 -> L2 -> L3 with fail-closed safety.
#[must_use]
pub fn route_input(input: &str, context: Option<DeltaContext>) -> RouteDecision {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return RouteDecision::Blocked {
            reason: "empty command".to_string(),
        };
    }

    if let Some(call) = reflex::match_reflex(trimmed) {
        return match safety::guard_tool_call(&call) {
            Ok(()) => RouteDecision::L1Reflex { tool_call: call },
            Err(reason) => RouteDecision::Blocked { reason },
        };
    }

    if let Ok(call) = ril::compile_ril(trimmed) {
        return match safety::guard_tool_call(&call) {
            Ok(()) => RouteDecision::L2Ril {
                raw_ril: trimmed.to_string(),
                tool_call: call,
            },
            Err(reason) => RouteDecision::Blocked { reason },
        };
    }

    RouteDecision::L3Escalate {
        model: DEFAULT_L3_MODEL.to_string(),
        prompt: trimmed.to_string(),
        context: context.unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_l1_reflex_l2_ril_and_l3_escalate() {
        match route_input("close tab", None) {
            RouteDecision::L1Reflex { tool_call } => assert_eq!(tool_call.tool, "browser_tabs"),
            other => panic!("expected L1Reflex, got {other:?}"),
        }

        match route_input("c 12", None) {
            RouteDecision::L2Ril { tool_call, .. } => assert_eq!(tool_call.tool, "browser_act"),
            other => panic!("expected L2Ril, got {other:?}"),
        }

        match route_input("find the latest invoice and save it to Downloads", None) {
            RouteDecision::L3Escalate { model, .. } => assert_eq!(model, DEFAULT_L3_MODEL),
            other => panic!("expected L3Escalate, got {other:?}"),
        }
    }

    #[test]
    fn blocks_destructive_ril_shell_call() {
        match route_input("sh \"rm -rf /tmp/test\"", None) {
            RouteDecision::Blocked { reason } => assert!(reason.contains("rm -rf")),
            other => panic!("expected Blocked, got {other:?}"),
        }
    }

    #[test]
    fn batch_enforces_safety_and_limit() {
        let safe_step = McpToolCall::new("browser_act", json!({ "action": "click", "index": 4 }));
        let batch = compile_batch(vec![safe_step.clone()]).expect("safe batch compiles");
        assert_eq!(batch.tool, "batch");

        let bad_step = McpToolCall::new("shell_exec", json!({ "command": "sudo reboot" }));
        assert!(compile_batch(vec![safe_step, bad_step]).is_err());
    }
}
