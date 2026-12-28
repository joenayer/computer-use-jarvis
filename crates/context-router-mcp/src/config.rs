//! Runtime configuration loaded exclusively from environment variables.
//! No private URLs, tokens, or personal filesystem paths are hardcoded.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Default L2 fast non-reasoning RIL model identifier.
pub const DEFAULT_L2_MODEL: &str = "qwen3.5-9b-instruct";

/// Default L3 escalation model specified by the approved V1 architecture.
pub const DEFAULT_L3_MODEL: &str = "gpt-6.3-astra-low";

/// Runtime MCP and L2 endpoint configuration.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpEndpointConfig {
    /// Value of `JARVIS_MCP_URL` pointing to a `computer-use-mini` daemon.
    pub mcp_url: Option<String>,
    /// Optional Bearer auth token loaded from `JARVIS_MCP_AUTH_TOKEN` (redacted in `Debug`, omitted from `Serialize`).
    #[serde(skip_serializing)]
    pub mcp_auth_token: Option<String>,
    /// Optional `JARVIS_L2_ENDPOINT` for a fast non-reasoning RIL model.
    pub l2_endpoint: Option<String>,
    /// Optional Bearer API key loaded from `JARVIS_L2_API_KEY` (redacted in `Debug`, omitted from `Serialize`).
    #[serde(skip_serializing)]
    pub l2_api_key: Option<String>,
    /// Model identifier for L2 streaming RIL (`JARVIS_L2_MODEL` or [`DEFAULT_L2_MODEL`]).
    pub l2_model: String,
    /// Optional `JARVIS_L3_ENDPOINT` for an OpenAI-compatible L3 compound batch planner.
    pub l3_endpoint: Option<String>,
    /// Optional Bearer API key loaded from `JARVIS_L3_API_KEY` (redacted in `Debug`, omitted from `Serialize`).
    #[serde(skip_serializing)]
    pub l3_api_key: Option<String>,
    /// Model identifier for L3 escalation (`JARVIS_L3_MODEL` or [`DEFAULT_L3_MODEL`]).
    pub l3_model: String,
}

impl fmt::Debug for McpEndpointConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpEndpointConfig")
            .field("mcp_url", &self.mcp_url)
            .field(
                "mcp_auth_token",
                &self.mcp_auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("l2_endpoint", &self.l2_endpoint)
            .field(
                "l2_api_key",
                &self.l2_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("l2_model", &self.l2_model)
            .field("l3_endpoint", &self.l3_endpoint)
            .field(
                "l3_api_key",
                &self.l3_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("l3_model", &self.l3_model)
            .finish()
    }
}

impl McpEndpointConfig {
    #[must_use]
    pub fn from_env() -> Self {
        let mcp_url = std::env::var("JARVIS_MCP_URL")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let mcp_auth_token = std::env::var("JARVIS_MCP_AUTH_TOKEN")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l2_endpoint = std::env::var("JARVIS_L2_ENDPOINT")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l2_api_key = std::env::var("JARVIS_L2_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l2_model = std::env::var("JARVIS_L2_MODEL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_L2_MODEL.to_string());
        let l3_endpoint = std::env::var("JARVIS_L3_ENDPOINT")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l3_api_key = std::env::var("JARVIS_L3_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l3_model = std::env::var("JARVIS_L3_MODEL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_L3_MODEL.to_string());
        Self {
            mcp_url,
            mcp_auth_token,
            l2_endpoint,
            l2_api_key,
            l2_model,
            l3_endpoint,
            l3_api_key,
            l3_model,
        }
    }
}
