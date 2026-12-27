//! Live `rmcp 3.17.0` (`default-features = false`) MCP client wiring to
//! `computer-use-mini` with fail-closed safety, target-bound single-use confirmation
//! gating, and pre-action focus/idempotency verification.

use crate::safety::{
    ConfirmationChallenge, ConfirmationGate, SafetyVerdict, TargetUiContext,
    compute_action_fingerprint, compute_origin_bound_fingerprint, evaluate_tool_call,
    guard_tool_call,
};
use crate::verifier::{ActionVerifier, FocusExpectation, PreActionFailure, UiFrameSnapshot};
use crate::{DeltaContext, McpToolCall};
use rmcp::ServiceExt;
use rmcp::model::CallToolRequestParams;
use rmcp::service::{RoleClient, RunningService};
use rmcp::transport::StreamableHttpClientTransport;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt;
use std::future::Future;
use std::pin::Pin;

/// Default maximum frame age (ms) enforced by [`GuardedMcpClient`].
pub const DEFAULT_MAX_FRAME_AGE_MS: u64 = 1_500;

/// Normalized text result returned by an MCP tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolOutput {
    pub text: String,
    pub is_error: bool,
}

/// Low-level transport error from the MCP client layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpError {
    InvalidArguments(String),
    Transport(String),
}

impl fmt::Display for McpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArguments(msg) => write!(f, "invalid MCP arguments: {msg}"),
            Self::Transport(msg) => write!(f, "MCP transport error: {msg}"),
        }
    }
}

impl std::error::Error for McpError {}

/// High-level error returned by [`GuardedMcpClient::dispatch`] and [`GuardedMcpClient::dispatch_verified`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchError {
    Blocked(String),
    ConfirmationRequired(ConfirmationChallenge),
    PreActionFailed(PreActionFailure),
    Transport(McpError),
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blocked(reason) => write!(f, "blocked by safety gate: {reason}"),
            Self::ConfirmationRequired(ch) => write!(
                f,
                "confirmation required ({}): say `{}` for {}",
                ch.id, ch.expected_phrase, ch.target_summary
            ),
            Self::PreActionFailed(err) => write!(f, "pre-action check failed: {err:?}"),
            Self::Transport(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for DispatchError {}

/// Pluggable async MCP transport contract (live `rmcp` or deterministic test double).
pub trait McpTransport: Send + Sync {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>>;

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>>;
}

/// Live Streamable HTTP MCP client backed by `rmcp 3.17.0` (`default-features = false`).
pub struct RmcpStreamableClient {
    service: RunningService<RoleClient, ()>,
}

impl RmcpStreamableClient {
    /// Connect to a `computer-use-mini` Streamable HTTP MCP endpoint (e.g. `JARVIS_MCP_URL`).
    pub async fn connect(uri: impl Into<String>) -> Result<Self, McpError> {
        let transport = StreamableHttpClientTransport::from_uri(uri.into());
        let service = ().serve(transport).await.map_err(|e| McpError::Transport(e.to_string()))?;
        Ok(Self { service })
    }
}

impl McpTransport for RmcpStreamableClient {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async move {
            let tools = self
                .service
                .peer()
                .list_all_tools()
                .await
                .map_err(|e| McpError::Transport(e.to_string()))?;
            Ok(tools.into_iter().map(|t| t.name.into_owned()).collect())
        })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let tool_name = call.tool.clone();
        let args_val = call.arguments.clone();
        Box::pin(async move {
            let mut params = CallToolRequestParams::new(tool_name);
            match args_val {
                Value::Object(map) => {
                    params = params.with_arguments(map);
                }
                Value::Null => {}
                other => {
                    return Err(McpError::InvalidArguments(format!(
                        "expected JSON object for tool arguments, got {other}"
                    )));
                }
            }

            let res = self
                .service
                .peer()
                .call_tool(params)
                .await
                .map_err(|e| McpError::Transport(e.to_string()))?;

            let text = res
                .content
                .iter()
                .filter_map(|c| c.as_text().map(|t| t.text.as_str()))
                .collect::<Vec<_>>()
                .join("\n");

            Ok(McpToolOutput {
                text,
                is_error: res.is_error.unwrap_or(false),
            })
        })
    }
}

/// Verification context supplied to [`GuardedMcpClient::dispatch_verified`].
#[derive(Debug, Clone)]
pub struct VerifiedDispatchContext<'a> {
    pub ui_ctx: Option<&'a TargetUiContext>,
    pub expected_focus: &'a FocusExpectation,
    pub current_snapshot: &'a UiFrameSnapshot,
    pub now_ms: u64,
    pub idempotent: bool,
    pub approval_token: Option<&'a str>,
}

/// Fail-closed MCP client wrapper ensuring every dispatched tool call passes
/// safety screening, target-bound single-use confirmation, and optional
/// pre-action focus/freshness/idempotency verification.
#[derive(Debug)]
pub struct GuardedMcpClient<T: McpTransport> {
    transport: T,
    gate: ConfirmationGate,
    verifier: ActionVerifier,
}

impl<T: McpTransport> GuardedMcpClient<T> {
    #[must_use]
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            gate: ConfirmationGate::default(),
            verifier: ActionVerifier::new(DEFAULT_MAX_FRAME_AGE_MS),
        }
    }

    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    #[must_use]
    pub const fn verifier(&self) -> &ActionVerifier {
        &self.verifier
    }

    /// List available tool names exposed by the connected MCP server.
    pub async fn list_tools(&self) -> Result<Vec<String>, McpError> {
        self.transport.list_tools().await
    }

    /// Confirm a pending irreversible-action challenge via spoken voice phrase.
    pub fn confirm_voice_phrase(
        &mut self,
        challenge_id: &str,
        spoken_phrase: &str,
    ) -> Result<String, String> {
        self.gate.verify_and_consume(challenge_id, spoken_phrase)
    }

    /// Dispatch a tool call after fail-closed safety and target-bound confirmation verification.
    pub async fn dispatch(
        &mut self,
        call: &McpToolCall,
        ui_ctx: Option<&TargetUiContext>,
        approval_token: Option<&str>,
    ) -> Result<McpToolOutput, DispatchError> {
        let fingerprint = compute_action_fingerprint(call, ui_ctx);
        match evaluate_tool_call(call, ui_ctx) {
            SafetyVerdict::Allow => {}
            SafetyVerdict::Block { reason } => return Err(DispatchError::Blocked(reason)),
            SafetyVerdict::RequireConfirmation { category, reason } => {
                let approved = approval_token
                    .is_some_and(|tok| self.gate.take_approved_token(tok, category, &fingerprint));
                if !approved {
                    let summary = ui_ctx
                        .and_then(|c| c.control_label.as_deref().or(c.nearby_text.as_deref()))
                        .unwrap_or(&reason);
                    let challenge = self.gate.issue(category, summary, fingerprint);
                    return Err(DispatchError::ConfirmationRequired(challenge));
                }
            }
        }

        self.transport
            .call_tool_raw(call)
            .await
            .map_err(DispatchError::Transport)
    }

    /// Dispatch a UI tool call with full pre-action freshness, focus-ownership,
    /// non-idempotent deduplication, and fail-closed confirmation checks.
    ///
    /// Pre-action checks run BEFORE consuming any approval token so local
    /// stale-frame or focus-drift errors do not burn a valid user confirmation.
    pub async fn dispatch_verified(
        &mut self,
        call: &McpToolCall,
        ctx: &VerifiedDispatchContext<'_>,
    ) -> Result<McpToolOutput, DispatchError> {
        let fingerprint = compute_origin_bound_fingerprint(
            call,
            ctx.ui_ctx,
            Some(ctx.current_snapshot.active_window.as_str()),
            ctx.current_snapshot.active_tab_id.as_deref(),
            ctx.current_snapshot.url.as_deref(),
        );
        self.verifier
            .check_pre_action(
                ctx.expected_focus,
                ctx.current_snapshot,
                ctx.now_ms,
                &fingerprint,
                ctx.idempotent,
            )
            .map_err(DispatchError::PreActionFailed)?;

        match evaluate_tool_call(call, ctx.ui_ctx) {
            SafetyVerdict::Allow => {}
            SafetyVerdict::Block { reason } => return Err(DispatchError::Blocked(reason)),
            SafetyVerdict::RequireConfirmation { category, reason } => {
                let approved = ctx
                    .approval_token
                    .is_some_and(|tok| self.gate.take_approved_token(tok, category, &fingerprint));
                if !approved {
                    let summary = ctx
                        .ui_ctx
                        .and_then(|c| c.control_label.as_deref().or(c.nearby_text.as_deref()))
                        .unwrap_or(&reason);
                    let challenge = self.gate.issue(category, summary, fingerprint);
                    return Err(DispatchError::ConfirmationRequired(challenge));
                }
            }
        }

        self.verifier
            .observe_frame_seq(ctx.current_snapshot.frame_seq);
        if !ctx.idempotent {
            self.verifier.record_non_idempotent_dispatch(fingerprint);
        }

        self.transport
            .call_tool_raw(call)
            .await
            .map_err(DispatchError::Transport)
    }

    /// Fetch semantic delta context (`browser_tabs`, `desktop_observe`,
    /// `browser_snapshot(since="latest")`) without burning vision tokens.
    ///
    /// Allows partial degradation when 1–2 legs fail, ignores `is_error == true`
    /// outputs, and returns `Err` when all 3 legs fail so outages are never masked.
    pub async fn fetch_delta_context(&self) -> Result<DeltaContext, McpError> {
        let tabs_call = McpToolCall::new("browser_tabs", json!({ "action": "list" }));
        let desktop_call = McpToolCall::new("desktop_observe", json!({ "mode": "window" }));
        let snap_call = McpToolCall::new("browser_snapshot", json!({ "since": "latest" }));

        for call in [&tabs_call, &desktop_call, &snap_call] {
            guard_tool_call(call).map_err(McpError::InvalidArguments)?;
        }

        let (tabs, desktop, snap) = tokio::join!(
            self.transport.call_tool_raw(&tabs_call),
            self.transport.call_tool_raw(&desktop_call),
            self.transport.call_tool_raw(&snap_call),
        );

        let tabs_summary = extract_valid_summary(tabs);
        let desktop_summary = extract_valid_summary(desktop);
        let snapshot_diff = extract_valid_summary(snap);

        if tabs_summary.is_none() && desktop_summary.is_none() && snapshot_diff.is_none() {
            return Err(McpError::Transport(
                "all delta context calls failed or returned tool errors".to_string(),
            ));
        }

        Ok(DeltaContext {
            tabs_summary,
            desktop_summary,
            snapshot_diff,
        })
    }
}

fn extract_valid_summary(res: Result<McpToolOutput, McpError>) -> Option<String> {
    match res {
        Ok(out) if !out.is_error => Some(out.text),
        _ => None,
    }
}
