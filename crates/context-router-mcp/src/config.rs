//! Runtime configuration loaded exclusively from environment variables.
//! No private URLs, tokens, or personal filesystem paths are hardcoded.

use serde::{Deserialize, Serialize};

/// Default L3 escalation model specified by the approved V1 architecture.
pub const DEFAULT_L3_MODEL: &str = "gpt-6.3-astra-low";

/// Runtime MCP and L2 endpoint configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpEndpointConfig {
    /// Value of `JARVIS_MCP_URL` pointing to a `computer-use-mini` daemon.
    pub mcp_url: Option<String>,
    /// Optional `JARVIS_L2_ENDPOINT` for a fast non-reasoning RIL model.
    pub l2_endpoint: Option<String>,
    /// Model identifier for L3 escalation (`JARVIS_L3_MODEL` or [`DEFAULT_L3_MODEL`]).
    pub l3_model: String,
}

impl McpEndpointConfig {
    #[must_use]
    pub fn from_env() -> Self {
        let mcp_url = std::env::var("JARVIS_MCP_URL")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l2_endpoint = std::env::var("JARVIS_L2_ENDPOINT")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let l3_model = std::env::var("JARVIS_L3_MODEL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_L3_MODEL.to_string());
        Self {
            mcp_url,
            l2_endpoint,
            l3_model,
        }
    }
}
