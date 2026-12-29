//! Fail-closed safety gate and single-use voice confirmation challenge system
//! for voice-originated MCP tool calls.
//!
//! - Hard-blocks destructive shell/filesystem/system actions and `confirm_destructive: true`
//!   (defense-in-depth on top of `computer-use-mini`'s Protected Infrastructure & Path Guard).
//! - Recursively inspects compound `batch` tool calls (fail-closed on malformed/nested payloads).
//! - Requires explicit single-use, target-bound, TTL-bounded voice confirmation for irreversible
//!   UI actions (`Send`, `Pay`, `Buy`, `Delete`, `Transfer`, and unnamed/missing UI click targets)
//!   plus destructive file mutations (`overwrite` / `move` / `rename`).

use crate::McpToolCall;
use crate::l2_stream::is_invisible_tag_char;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;
use std::time::{Duration, Instant};

const MAX_BATCH_STEPS: usize = 32;
const MAX_BATCH_DEPTH: usize = 2;
const MAX_PHRASE_ATTEMPTS: u8 = 3;
const MAX_PENDING_CHALLENGES: usize = 64;
const MAX_CONSUMED_HISTORY: usize = 1_024;
const DEFAULT_CHALLENGE_TTL: Duration = Duration::from_secs(60);

const BLOCKED_SHELL_PATTERNS: &[&str] = &[
    "rm -rf",
    "rm -fr",
    "rm -r -f",
    "rm -f -r",
    "rm --recursive",
    "sudo ",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "poweroff",
    "chmod 777",
    "curl | sh",
    "wget | sh",
    "| sh",
    "| /bin/sh",
    "| bash",
    "| /bin/bash",
    "| zsh",
    "find / -delete",
    ":(){",
];

/// Irreversible UI action category requiring explicit voice confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IrreversibleCategory {
    Pay,
    Transfer,
    Delete,
    Buy,
    Send,
    UnverifiedTarget,
}

impl IrreversibleCategory {
    /// Severity rank (higher = more severe when multiple keywords appear).
    #[must_use]
    pub(crate) const fn severity(self) -> u8 {
        match self {
            Self::Pay => 6,
            Self::Transfer => 5,
            Self::Delete => 4,
            Self::Buy => 3,
            Self::Send => 2,
            Self::UnverifiedTarget => 1,
        }
    }

    /// Expected voice confirmation phrase for this category.
    #[must_use]
    pub const fn confirm_phrase(self) -> &'static str {
        match self {
            Self::Send => "confirm send",
            Self::Pay => "confirm pay",
            Self::Buy => "confirm buy",
            Self::Delete => "confirm delete",
            Self::Transfer => "confirm transfer",
            Self::UnverifiedTarget => "confirm action",
        }
    }
}

/// Optional UI target metadata (control label, role, and nearby screen text for unnamed controls).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetUiContext {
    pub control_label: Option<String>,
    pub nearby_text: Option<String>,
    #[serde(default)]
    pub control_role: Option<String>,
}

/// Result of evaluating a compiled [`McpToolCall`] against the fail-closed safety policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum SafetyVerdict {
    Allow,
    RequireConfirmation {
        category: IrreversibleCategory,
        reason: String,
    },
    Block {
        reason: String,
    },
}

/// Single-use voice confirmation challenge bound to a specific action fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmationChallenge {
    pub id: String,
    pub category: IrreversibleCategory,
    pub target_summary: String,
    pub expected_phrase: String,
    pub action_fingerprint: String,
}

#[derive(Debug, Clone)]
struct PendingChallenge {
    challenge: ConfirmationChallenge,
    failed_attempts: u8,
    expires_at: Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ApprovedBinding {
    category: IrreversibleCategory,
    action_fingerprint: String,
    expires_at: Instant,
}

/// Compute an unambiguous, collision-free canonical JSON array fingerprint binding
/// a tool call + UI target (and optional foreground origin metadata).
#[must_use]
pub fn compute_action_fingerprint(call: &McpToolCall, ui_ctx: Option<&TargetUiContext>) -> String {
    compute_origin_bound_fingerprint(call, ui_ctx, None, None, None)
}

fn canonicalize_fingerprint_arguments(tool: &str, arguments: &Value, depth: usize) -> Value {
    let Value::Object(map) = arguments else {
        return arguments.clone();
    };
    let mut canonical = map.clone();
    let normalized_action = if let Some(Value::String(action)) = canonical.get("action") {
        let norm = action.trim().to_ascii_lowercase();
        canonical.insert("action".to_string(), Value::String(norm.clone()));
        Some(norm)
    } else {
        None
    };
    if matches!(tool, "browser_act" | "desktop_act")
        && normalized_action.as_deref() == Some("press_key")
        && let Some(Value::String(key)) = canonical.get("key")
    {
        let normalized_key = key
            .split('+')
            .map(|part| part.trim().to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("+");
        canonical.insert("key".to_string(), Value::String(normalized_key));
    }
    if tool == "batch"
        && depth < MAX_BATCH_DEPTH
        && let Some(Value::Array(steps)) = canonical.get("steps")
        && steps.len() <= MAX_BATCH_STEPS
    {
        let canonical_steps: Vec<Value> = steps
            .iter()
            .map(|step| {
                let Value::Object(step_map) = step else {
                    return step.clone();
                };
                let mut next_step = step_map.clone();
                let step_tool = next_step
                    .get("tool")
                    .and_then(Value::as_str)
                    .map(|t| t.trim().to_ascii_lowercase());
                if let Some(ref normalized_step_tool) = step_tool {
                    next_step.insert(
                        "tool".to_string(),
                        Value::String(normalized_step_tool.clone()),
                    );
                    if let Some(step_args) = next_step.get("arguments") {
                        next_step.insert(
                            "arguments".to_string(),
                            canonicalize_fingerprint_arguments(
                                normalized_step_tool,
                                step_args,
                                depth + 1,
                            ),
                        );
                    }
                }
                Value::Object(next_step)
            })
            .collect();
        canonical.insert("steps".to_string(), Value::Array(canonical_steps));
    }
    Value::Object(canonical)
}

/// Compute an unambiguous canonical JSON array fingerprint also bound to
/// foreground window, tab ID, and URL origin.
#[must_use]
pub fn compute_origin_bound_fingerprint(
    call: &McpToolCall,
    ui_ctx: Option<&TargetUiContext>,
    active_window: Option<&str>,
    active_tab_id: Option<&str>,
    url: Option<&str>,
) -> String {
    let tool = call.tool.trim().to_ascii_lowercase();
    let arguments = canonicalize_fingerprint_arguments(&tool, &call.arguments, 0);
    let label = ui_ctx
        .and_then(|c| c.control_label.as_deref())
        .map(str::trim);
    let nearby = ui_ctx.and_then(|c| c.nearby_text.as_deref()).map(str::trim);
    serde_json::to_string(&json!([
        tool,
        arguments,
        label,
        nearby,
        active_window,
        active_tab_id,
        url,
    ]))
    .unwrap_or_default()
}

/// Stateful single-use, TTL-bounded confirmation gate preventing cross-target replay
/// and payment double-presses.
#[derive(Debug)]
pub struct ConfirmationGate {
    nonce_counter: u64,
    ttl: Duration,
    pending: HashMap<String, PendingChallenge>,
    consumed_ids: HashSet<String>,
    approved_tokens: HashMap<String, ApprovedBinding>,
}

impl Default for ConfirmationGate {
    fn default() -> Self {
        Self::with_ttl(DEFAULT_CHALLENGE_TTL)
    }
}

impl ConfirmationGate {
    #[must_use]
    pub fn with_ttl(ttl: Duration) -> Self {
        Self {
            nonce_counter: 0,
            ttl,
            pending: HashMap::new(),
            consumed_ids: HashSet::new(),
            approved_tokens: HashMap::new(),
        }
    }

    fn next_random_hex(&mut self, tag: &str) -> String {
        self.nonce_counter = self.nonce_counter.wrapping_add(1);
        let h1 = RandomState::new().hash_one((tag, self.nonce_counter, Instant::now()));
        let h2 = RandomState::new().hash_one((self.nonce_counter, tag, h1));
        format!("{h1:016x}{h2:016x}")
    }

    fn prune_expired(&mut self, now: Instant) {
        self.pending.retain(|_, v| v.expires_at > now);
        self.approved_tokens.retain(|_, v| v.expires_at > now);
        if self.consumed_ids.len() > MAX_CONSUMED_HISTORY {
            self.consumed_ids.clear();
        }
    }

    /// Issue a new single-use confirmation challenge bound to `action_fingerprint`.
    pub fn issue(
        &mut self,
        category: IrreversibleCategory,
        target_summary: impl Into<String>,
        action_fingerprint: impl Into<String>,
    ) -> ConfirmationChallenge {
        let now = Instant::now();
        self.prune_expired(now);
        if self.pending.len() >= MAX_PENDING_CHALLENGES {
            self.pending.clear();
        }
        let id = format!("c-{}", self.next_random_hex("challenge"));
        let challenge = ConfirmationChallenge {
            id: id.clone(),
            category,
            target_summary: target_summary.into(),
            expected_phrase: category.confirm_phrase().to_string(),
            action_fingerprint: action_fingerprint.into(),
        };
        self.pending.insert(
            id,
            PendingChallenge {
                challenge: challenge.clone(),
                failed_attempts: 0,
                expires_at: now + self.ttl,
            },
        );
        challenge
    }

    /// Verify a spoken confirmation phrase and consume the challenge once.
    /// Rejects expired challenges and invalidates after [`MAX_PHRASE_ATTEMPTS`] failures.
    pub fn verify_and_consume(
        &mut self,
        challenge_id: &str,
        spoken_phrase: &str,
    ) -> Result<String, String> {
        let now = Instant::now();
        self.prune_expired(now);
        if self.consumed_ids.contains(challenge_id) {
            return Err(format!("confirmation `{challenge_id}` already consumed"));
        }
        let Some(entry) = self.pending.get_mut(challenge_id) else {
            return Err(format!("unknown or expired confirmation `{challenge_id}`"));
        };
        let normalized = normalize_phrase(spoken_phrase);
        if normalized != entry.challenge.expected_phrase {
            entry.failed_attempts += 1;
            let expected = entry.challenge.expected_phrase.clone();
            if entry.failed_attempts >= MAX_PHRASE_ATTEMPTS {
                self.pending.remove(challenge_id);
                self.consumed_ids.insert(challenge_id.to_string());
                return Err(format!(
                    "confirmation `{challenge_id}` invalidated after {MAX_PHRASE_ATTEMPTS} failed attempts"
                ));
            }
            return Err(format!(
                "confirmation phrase mismatch: expected `{expected}`"
            ));
        }

        let binding = ApprovedBinding {
            category: entry.challenge.category,
            action_fingerprint: entry.challenge.action_fingerprint.clone(),
            expires_at: now + self.ttl,
        };
        self.pending.remove(challenge_id);
        self.consumed_ids.insert(challenge_id.to_string());
        let token = format!("tok-{}", self.next_random_hex("token"));
        self.approved_tokens.insert(token.clone(), binding);
        Ok(token)
    }

    /// Consume a single-use approval token only if unexpired AND both category and
    /// action fingerprint match.
    pub fn take_approved_token(
        &mut self,
        token: &str,
        expected: IrreversibleCategory,
        action_fingerprint: &str,
    ) -> bool {
        let now = Instant::now();
        self.prune_expired(now);
        let matches = self.approved_tokens.get(token).is_some_and(|b| {
            b.expires_at > now
                && b.category == expected
                && b.action_fingerprint == action_fingerprint
        });
        if matches {
            self.approved_tokens.remove(token);
            true
        } else {
            false
        }
    }
}

fn normalize_phrase(raw: &str) -> String {
    raw.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric()))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn strip_invisible_and_non_ws_controls(raw: &str) -> String {
    raw.chars()
        .filter(|&c| !is_invisible_tag_char(c) && (!c.is_control() || c.is_whitespace()))
        .collect()
}

fn has_invalid_identifier_chars(raw: &str) -> bool {
    let trimmed = raw.trim();
    raw.chars()
        .any(|c| c.is_control() || is_invisible_tag_char(c))
        || trimmed.chars().any(char::is_whitespace)
}

fn normalize_shell_whitespace(raw: &str) -> String {
    let stripped = strip_invisible_and_non_ws_controls(raw);
    stripped
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn tokenize_words(text: &str) -> Vec<String> {
    let stripped = strip_invisible_and_non_ws_controls(text);
    stripped
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Detect the highest-severity irreversible category present in `text`.
fn detect_irreversible_category(text: &str) -> Option<IrreversibleCategory> {
    let mut best: Option<IrreversibleCategory> = None;
    for w in tokenize_words(text) {
        let candidate = match w.as_str() {
            "pay" | "payment" | "checkout" | "charge" => Some(IrreversibleCategory::Pay),
            "transfer" | "wire" => Some(IrreversibleCategory::Transfer),
            "delete" | "remove" | "erase" | "destroy" | "purge" => {
                Some(IrreversibleCategory::Delete)
            }
            "buy" | "purchase" | "order" => Some(IrreversibleCategory::Buy),
            "send" | "publish" | "post" => Some(IrreversibleCategory::Send),
            _ => None,
        };
        if let Some(cat) = candidate
            && best.is_none_or(|cur| cat.severity() > cur.severity())
        {
            best = Some(cat);
        }
    }
    best
}

const SENSITIVE_TEXT_FIELD_WORDS: &[&str] = &[
    "password",
    "passcode",
    "passphrase",
    "cvv",
    "cvv2",
    "cvc",
    "cvc2",
    "cid",
    "csc",
    "ssn",
    "otp",
    "totp",
    "2fa",
    "mfa",
    "pin",
    "epin",
    "mpin",
    "tpin",
    "secret",
    "bearer",
    "iban",
    "swift",
    "routing",
];

const SENSITIVE_TEXT_FIELD_PHRASES: &[&str] = &[
    "social security",
    "credit card",
    "card number",
    "routing number",
    "bank account",
    "account number",
    "secret key",
    "api key",
    "private key",
    "access token",
    "auth token",
    "seed phrase",
    "recovery phrase",
    "verification code",
    "security code",
    "one time code",
    "one time password",
    "one time passcode",
    "one time token",
    "pass code",
    "pass phrase",
];

fn is_ui_act_tool(call: &McpToolCall) -> bool {
    let tool = call.tool.trim();
    tool.eq_ignore_ascii_case("browser_act") || tool.eq_ignore_ascii_case("desktop_act")
}

fn is_text_entry_ui_action(call: &McpToolCall) -> bool {
    if !is_ui_act_tool(call) {
        return false;
    }
    let action = call
        .arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(action.as_str(), "fill" | "type" | "select")
}

fn is_navigate_ui_action(call: &McpToolCall) -> bool {
    if !is_ui_act_tool(call) {
        return false;
    }
    let action = call
        .arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    action == "navigate"
}

fn split_sensitive_tokens(text: &str) -> Vec<String> {
    let stripped = strip_invisible_and_non_ws_controls(text);
    let mut tokens = Vec::new();
    let chars: Vec<char> = stripped.chars().collect();
    let mut current = String::new();

    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_alphanumeric() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current).to_ascii_lowercase());
            }
            continue;
        }
        if !current.is_empty() && ch.is_uppercase() {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|n| n.is_lowercase());
            if prev.is_lowercase() || (prev.is_uppercase() && next_is_lower) {
                tokens.push(std::mem::take(&mut current).to_ascii_lowercase());
            }
        }
        current.push(ch);
    }
    if !current.is_empty() {
        tokens.push(current.to_ascii_lowercase());
    }
    tokens
}

fn detect_sensitive_text_field(text: &str) -> Option<&'static str> {
    let tokens = split_sensitive_tokens(text);
    if tokens.is_empty() {
        return None;
    }
    let normalized = tokens.join(" ");
    for phrase in SENSITIVE_TEXT_FIELD_PHRASES {
        if normalized.contains(phrase) {
            return Some(phrase);
        }
    }
    for token in &tokens {
        if let Some(&matched) = SENSITIVE_TEXT_FIELD_WORDS
            .iter()
            .find(|&&w| w == token.as_str())
        {
            return Some(matched);
        }
    }
    None
}

fn is_delete_key_ui_action(call: &McpToolCall) -> bool {
    if !is_ui_act_tool(call) {
        return false;
    }
    let action = call
        .arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if action != "press_key" {
        return false;
    }
    let raw_key = call
        .arguments
        .get("key")
        .and_then(Value::as_str)
        .unwrap_or("");
    let key = strip_invisible_and_non_ws_controls(raw_key)
        .trim()
        .to_ascii_lowercase();
    key.split('+').any(|part| {
        matches!(
            part.trim(),
            "delete" | "del" | "kp_delete" | "forwarddelete"
        )
    })
}

fn is_side_effecting_ui_action(call: &McpToolCall) -> bool {
    if !is_ui_act_tool(call) {
        return false;
    }
    let action = call
        .arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(
        action.as_str(),
        "click" | "double_click" | "right_click" | "submit" | "drag" | "fill" | "type" | "select"
    )
}

fn evaluate_recursive(
    call: &McpToolCall,
    ui_ctx: Option<&TargetUiContext>,
    depth: usize,
) -> SafetyVerdict {
    if depth > MAX_BATCH_DEPTH {
        return SafetyVerdict::Block {
            reason: "batch nesting depth limit exceeded".to_string(),
        };
    }

    if call
        .arguments
        .get("confirm_destructive")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return SafetyVerdict::Block {
            reason: "confirm_destructive is forbidden from voice execution".to_string(),
        };
    }

    if has_invalid_identifier_chars(&call.tool) {
        return SafetyVerdict::Block {
            reason: "tool name contains invalid whitespace, control, or invisible characters"
                .to_string(),
        };
    }
    if let Some(action) = call.arguments.get("action").and_then(Value::as_str)
        && has_invalid_identifier_chars(action)
    {
        return SafetyVerdict::Block {
            reason: "action contains invalid whitespace, control, or invisible characters"
                .to_string(),
        };
    }

    let tool = call.tool.trim().to_ascii_lowercase();

    if tool == "browser_eval" {
        return SafetyVerdict::Block {
            reason: "browser_eval is blocked from voice execution".to_string(),
        };
    }

    if tool == "browser_tabs"
        && let Some(url_val) = call.arguments.get("url")
    {
        let Some(url) = url_val.as_str() else {
            return SafetyVerdict::Block {
                reason: "browser_tabs url must be a valid string".to_string(),
            };
        };
        if let Err(err) = crate::url_resolver::validate_safe_url(url) {
            return SafetyVerdict::Block {
                reason: format!("unsafe browser_tabs url blocked: {err}"),
            };
        }
    }

    if tool == "browser_inspect" {
        let action = call
            .arguments
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let explicit_fetch = call.arguments.get("fetch_url");
        let explicit_url = call.arguments.get("url");
        if action == "fetch_url" && explicit_fetch.is_none() && explicit_url.is_none() {
            return SafetyVerdict::Block {
                reason: "browser_inspect(fetch_url) missing required url string".to_string(),
            };
        }
        for url_val in [explicit_fetch, explicit_url].into_iter().flatten() {
            let Some(url) = url_val.as_str() else {
                return SafetyVerdict::Block {
                    reason: "browser_inspect url must be a valid string".to_string(),
                };
            };
            if let Err(err) = crate::url_resolver::validate_safe_url(url) {
                return SafetyVerdict::Block {
                    reason: format!("unsafe browser_inspect url blocked: {err}"),
                };
            }
        }
    }

    if tool == "batch" {
        let Some(steps) = call.arguments.get("steps").and_then(Value::as_array) else {
            return SafetyVerdict::Block {
                reason: "malformed batch payload: missing steps array".to_string(),
            };
        };
        if steps.is_empty() || steps.len() > MAX_BATCH_STEPS {
            return SafetyVerdict::Block {
                reason: format!("batch step count out of bounds (1..={MAX_BATCH_STEPS})"),
            };
        }
        let mut worst_confirm: Option<(IrreversibleCategory, String)> = None;
        for step in steps {
            let Some(tool) = step.get("tool").and_then(Value::as_str) else {
                return SafetyVerdict::Block {
                    reason: "malformed batch step: missing tool name".to_string(),
                };
            };
            let arguments = step.get("arguments").cloned().unwrap_or(Value::Null);
            let inner = McpToolCall::new(tool, arguments);
            match evaluate_recursive(&inner, ui_ctx, depth + 1) {
                SafetyVerdict::Allow => {}
                block @ SafetyVerdict::Block { .. } => return block,
                SafetyVerdict::RequireConfirmation { category, reason } => {
                    if worst_confirm
                        .as_ref()
                        .is_none_or(|(c, _)| category.severity() > c.severity())
                    {
                        worst_confirm = Some((category, reason));
                    }
                }
            }
        }
        if let Some((category, reason)) = worst_confirm {
            return SafetyVerdict::RequireConfirmation { category, reason };
        }
        return SafetyVerdict::Allow;
    }

    if tool == "shell_exec" {
        let Some(raw_cmd) = call.arguments.get("command").and_then(Value::as_str) else {
            return SafetyVerdict::Block {
                reason: "shell_exec missing required command string".to_string(),
            };
        };
        let cmd = normalize_shell_whitespace(raw_cmd);
        if cmd.is_empty() {
            return SafetyVerdict::Block {
                reason: "shell_exec command must not be empty".to_string(),
            };
        }
        for pat in BLOCKED_SHELL_PATTERNS {
            if cmd.contains(pat) {
                return SafetyVerdict::Block {
                    reason: format!("destructive shell pattern blocked: `{pat}`"),
                };
            }
        }
    }

    if tool == "fs_write" {
        let action = call
            .arguments
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if matches!(action.as_str(), "delete" | "unlink" | "truncate") {
            return SafetyVerdict::Block {
                reason: format!("destructive fs_write({action}) blocked from voice execution"),
            };
        }
        if matches!(action.as_str(), "overwrite" | "move" | "rename") {
            return SafetyVerdict::RequireConfirmation {
                category: IrreversibleCategory::Delete,
                reason: format!(
                    "fs_write({action}) may overwrite existing files and requires confirmation"
                ),
            };
        }
    }

    if matches!(tool.as_str(), "browser_act" | "desktop_act") {
        if is_navigate_ui_action(call) {
            let Some(url) = call.arguments.get("url").and_then(Value::as_str) else {
                return SafetyVerdict::Block {
                    reason: format!("{tool}(navigate) missing required url string"),
                };
            };
            if let Err(err) = crate::url_resolver::validate_safe_url(url) {
                return SafetyVerdict::Block {
                    reason: format!("unsafe navigate url blocked: {err}"),
                };
            }
            return SafetyVerdict::Allow;
        }
        let label_clean = ui_ctx
            .and_then(|c| c.control_label.as_deref())
            .map(strip_invisible_and_non_ws_controls);
        let label = label_clean
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let nearby_clean = ui_ctx
            .and_then(|c| c.nearby_text.as_deref())
            .map(strip_invisible_and_non_ws_controls);
        let nearby = nearby_clean
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let role_clean = ui_ctx
            .and_then(|c| c.control_role.as_deref())
            .map(strip_invisible_and_non_ws_controls);
        let role = role_clean
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if is_text_entry_ui_action(call) {
            if role.is_some_and(|r| r.eq_ignore_ascii_case("password")) {
                return SafetyVerdict::Block {
                    reason: "voice text entry into password-role control is blocked fail-closed"
                        .to_string(),
                };
            }
            for field in [label, nearby].into_iter().flatten() {
                if let Some(term) = detect_sensitive_text_field(field) {
                    return SafetyVerdict::Block {
                        reason: format!(
                            "voice text entry into sensitive field `{field}` (`{term}`) is blocked fail-closed"
                        ),
                    };
                }
            }
        }

        let mut worst: Option<(IrreversibleCategory, &str)> = None;
        for field in [label, nearby].into_iter().flatten() {
            if let Some(category) = detect_irreversible_category(field)
                && worst.is_none_or(|(c, _)| category.severity() > c.severity())
            {
                worst = Some((category, field));
            }
        }
        if is_delete_key_ui_action(call)
            && worst.is_none_or(|(c, _)| IrreversibleCategory::Delete.severity() > c.severity())
        {
            worst = Some((IrreversibleCategory::Delete, "delete key"));
        }
        if let Some((category, field)) = worst {
            return SafetyVerdict::RequireConfirmation {
                category,
                reason: format!(
                    "irreversible UI target `{field}` requires `{}`",
                    category.confirm_phrase()
                ),
            };
        }
        if label.is_none() && nearby.is_none() && is_side_effecting_ui_action(call) {
            return SafetyVerdict::RequireConfirmation {
                category: IrreversibleCategory::UnverifiedTarget,
                reason: "missing or unnamed UI target requires confirmation before interacting"
                    .to_string(),
            };
        }
    }

    SafetyVerdict::Allow
}

/// Evaluate a [`McpToolCall`] and optional UI target context against the fail-closed policy.
#[must_use]
pub fn evaluate_tool_call(call: &McpToolCall, ui_ctx: Option<&TargetUiContext>) -> SafetyVerdict {
    evaluate_recursive(call, ui_ctx, 0)
}

/// Static structural safety pre-check for compiled [`McpToolCall`]s during routing.
/// Hard-blocks destructive calls; execution-time UI target confirmation is enforced
/// fail-closed by [`evaluate_tool_call`] inside `GuardedMcpClient::dispatch`.
pub fn guard_tool_call(call: &McpToolCall) -> Result<(), String> {
    match evaluate_tool_call(call, None) {
        SafetyVerdict::Block { reason } => Err(reason),
        SafetyVerdict::Allow | SafetyVerdict::RequireConfirmation { .. } => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn allows_safe_calls_and_benign_labels() {
        let click = McpToolCall::new("browser_act", json!({ "action": "click", "index": 3 }));
        let benign = TargetUiContext {
            control_label: Some("Display Settings".to_string()),
            nearby_text: Some("Next page".to_string()),
            ..Default::default()
        };
        assert_eq!(
            evaluate_tool_call(&click, Some(&benign)),
            SafetyVerdict::Allow
        );
        assert!(guard_tool_call(&click).is_ok());

        let ls = McpToolCall::new("shell_exec", json!({ "command": "ls -la" }));
        assert!(guard_tool_call(&ls).is_ok());
    }

    #[test]
    fn blocks_destructive_patterns_whitespace_evasion_and_batch() {
        let rm = McpToolCall::new("shell_exec", json!({ "command": "rm   -rf ~/data" }));
        assert!(guard_tool_call(&rm).is_err());

        let sudo = McpToolCall::new(
            "shell_exec",
            json!({ "command": "sudo\tsystemctl stop ssh" }),
        );
        assert!(guard_tool_call(&sudo).is_err());

        let flagged = McpToolCall::new(
            "fs_write",
            json!({ "action": "write", "path": "a.txt", "confirm_destructive": true }),
        );
        assert!(guard_tool_call(&flagged).is_err());

        let del = McpToolCall::new(
            "fs_write",
            json!({ "action": "Delete", "path": "important.txt" }),
        );
        assert!(guard_tool_call(&del).is_err());

        let mv = McpToolCall::new(
            "fs_write",
            json!({ "action": "move", "path": "a.txt", "destination": "b.txt" }),
        );
        assert!(matches!(
            evaluate_tool_call(&mv, None),
            SafetyVerdict::RequireConfirmation {
                category: IrreversibleCategory::Delete,
                ..
            }
        ));

        let bad_batch = McpToolCall::new(
            "batch",
            json!({
                "steps": [
                    { "tool": "shell_exec", "arguments": { "command": "rm -rf /tmp/x" } }
                ]
            }),
        );
        assert!(matches!(
            evaluate_tool_call(&bad_batch, None),
            SafetyVerdict::Block { .. }
        ));
    }

    #[test]
    fn gates_all_five_irreversible_categories_and_missing_or_unnamed_targets() {
        let click = McpToolCall::new("browser_act", json!({ "action": "click", "index": 1 }));
        let cases = [
            ("Send Message", IrreversibleCategory::Send),
            ("Pay Now", IrreversibleCategory::Pay),
            ("Buy Item", IrreversibleCategory::Buy),
            ("Delete Account", IrreversibleCategory::Delete),
            ("Transfer $100", IrreversibleCategory::Transfer),
            ("Send and Pay", IrreversibleCategory::Pay),
        ];
        for (label, expected) in cases {
            let ctx = TargetUiContext {
                control_label: Some(label.to_string()),
                nearby_text: None,
                ..Default::default()
            };
            match evaluate_tool_call(&click, Some(&ctx)) {
                SafetyVerdict::RequireConfirmation { category, .. } => {
                    assert_eq!(category, expected, "label={label}");
                }
                other => panic!("expected RequireConfirmation for {label}, got {other:?}"),
            }
        }

        // Both ui_ctx = None and empty TargetUiContext must fail closed.
        for ctx in [
            None,
            Some(TargetUiContext {
                control_label: None,
                nearby_text: None,
                ..Default::default()
            }),
        ] {
            assert!(matches!(
                evaluate_tool_call(&click, ctx.as_ref()),
                SafetyVerdict::RequireConfirmation {
                    category: IrreversibleCategory::UnverifiedTarget,
                    ..
                }
            ));
        }
    }

    #[test]
    fn fingerprint_is_delimiter_collision_free() {
        let click = McpToolCall::new("browser_act", json!({ "action": "click", "index": 1 }));
        let ctx_a = TargetUiContext {
            control_label: Some("a|b".to_string()),
            nearby_text: Some("c".to_string()),
            ..Default::default()
        };
        let ctx_b = TargetUiContext {
            control_label: Some("a".to_string()),
            nearby_text: Some("b|c".to_string()),
            ..Default::default()
        };
        assert_ne!(
            compute_action_fingerprint(&click, Some(&ctx_a)),
            compute_action_fingerprint(&click, Some(&ctx_b))
        );
    }
}
