//! Streaming early-action policy: dispatches strictly reversible non-destructive
//! reflexes on stable partial transcripts while holding clicks, navigation, and
//! confirmation-gated actions until `is_final == true`, and honoring instant
//! multilingual barge-in aborts.

use crate::McpToolCall;
use crate::grounding::{GroundingResult, VisibleControl, ground_voice_command};
use crate::reflex::match_reflex;
use crate::safety::{IrreversibleCategory, SafetyVerdict, TargetUiContext, evaluate_tool_call};
use crate::url_resolver::resolve_voice_url;
use serde::{Deserialize, Serialize};

/// Default minimum transcript stability (ms) before early-action dispatch.
pub const DEFAULT_MIN_STABILITY_MS: u32 = 150;

const BARGE_IN_KEYWORDS: &[&str] = &[
    "stop",
    "abort",
    "cancel",
    "wait",
    "halt",
    "never mind",
    "nevermind",
    "hold on",
    "parar",
    "stopp",
    "arrête",
    "arrete",
    "стоп",
    "停止",
];

const UI_TARGETED_PREFIXES: &[&str] = &[
    "double click on ",
    "double click ",
    "double-click on ",
    "double-click ",
    "right click on ",
    "right click ",
    "right-click on ",
    "right-click ",
    "context menu on ",
    "open context menu on ",
    "click on ",
    "click ",
    "press on ",
    "press ",
    "tap on ",
    "tap ",
    "select ",
    "choose ",
    "pick ",
    "check ",
    "uncheck ",
    "toggle ",
    "enable ",
    "disable ",
    "hover over ",
    "hover on ",
    "hover ",
    "mouse over ",
    "point at ",
    "point to ",
    "clear out ",
    "clear ",
    "empty out ",
    "empty ",
    "scroll down to ",
    "scroll up to ",
    "scroll to ",
    "focus on ",
    "focus ",
    "hit ",
    "type ",
    "enter ",
    "put ",
    "fill ",
    "set ",
    "search ",
];

const NEGATION_LEADERS: &[&str] = &["don't ", "dont ", "do not ", "never "];

const DANGLING_TAIL_WORDS: &[&str] = &[
    "and", "then", "or", "but", "not", "don't", "dont", "except", "instead", "to", "the", "on",
    "in", "into", "with", "for", "from", "over", "at",
];

/// Streaming transcript update emitted by `audio-stt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptChunk {
    pub text: String,
    pub is_final: bool,
    pub stability_ms: u32,
}

/// Decision produced by [`StreamingPolicy::evaluate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StreamingDecision {
    Abort {
        reason: String,
    },
    WaitForStability {
        remaining_ms: u32,
    },
    HoldUntilFinal {
        reason: String,
    },
    DispatchEarly {
        tool_call: McpToolCall,
        ui_ctx: Option<TargetUiContext>,
    },
    DispatchFinal {
        tool_call: McpToolCall,
        ui_ctx: Option<TargetUiContext>,
    },
    RequireConfirmation {
        tool_call: McpToolCall,
        ui_ctx: Option<TargetUiContext>,
        category: IrreversibleCategory,
        reason: String,
    },
    EscalateL3 {
        prompt: String,
    },
    Blocked {
        reason: String,
    },
}

/// Configurable streaming early-action gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingPolicy {
    pub min_stability_ms: u32,
}

impl Default for StreamingPolicy {
    fn default() -> Self {
        Self {
            min_stability_ms: DEFAULT_MIN_STABILITY_MS,
        }
    }
}

fn match_barge_in_segment(segment_lower: &str) -> Option<&'static str> {
    for phrase in BARGE_IN_KEYWORDS {
        if *phrase == "停止" || phrase.contains(' ') {
            if segment_lower.contains(phrase) {
                return Some(phrase);
            }
        } else if segment_lower
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w == *phrase)
        {
            return Some(phrase);
        }
    }
    None
}

const VOICE_LEAD_IN_PHRASES: &[&[&str]] = &[
    &["hey", "jarvis"],
    &["ok", "jarvis"],
    &["okay", "jarvis"],
    &["jarvis"],
    &["can", "you", "please"],
    &["could", "you", "please"],
    &["would", "you", "please"],
    &["will", "you", "please"],
    &["can", "you"],
    &["could", "you"],
    &["would", "you"],
    &["will", "you"],
    &["go", "ahead", "and"],
    &["please"],
];

fn is_lead_in_delimiter(c: char) -> bool {
    matches!(c, ',' | ':' | ';' | '!' | '?' | '.' | '—')
}

fn strip_leading_phrase<'a>(input: &'a str, words: &[&str]) -> Option<&'a str> {
    let mut rest = input.trim_start();
    for (idx, word) in words.iter().enumerate() {
        if idx > 0 {
            let trimmed =
                rest.trim_start_matches(|c: char| c.is_whitespace() || is_lead_in_delimiter(c));
            if trimmed.len() == rest.len() {
                return None;
            }
            rest = trimmed;
        }
        if rest.len() < word.len()
            || !rest.is_char_boundary(word.len())
            || !rest[..word.len()].eq_ignore_ascii_case(word)
        {
            return None;
        }
        rest = &rest[word.len()..];
        if idx + 1 < words.len() {
            if !rest
                .chars()
                .next()
                .is_some_and(|c| c.is_whitespace() || is_lead_in_delimiter(c))
            {
                return None;
            }
        } else if let Some(next_ch) = rest.chars().next()
            && !next_ch.is_whitespace()
            && !is_lead_in_delimiter(next_ch)
        {
            return None;
        }
    }
    Some(rest.trim_start_matches(|c: char| c.is_whitespace() || is_lead_in_delimiter(c)))
}

/// Strip leading conversational wake words (`"hey jarvis"`, `"ok jarvis"`, `"jarvis"`)
/// and politeness fillers (`"please"`, `"can/could/would/will you [please]"`, `"go ahead and"`)
/// without allocating and while preserving word boundaries (`"pleasant"` and `"jarvis2"` are untouched).
#[must_use]
pub fn strip_voice_lead_in(raw: &str) -> &str {
    let mut current = raw.trim();
    loop {
        let mut matched = false;
        for phrase in VOICE_LEAD_IN_PHRASES {
            if let Some(rest) = strip_leading_phrase(current, phrase)
                && rest.len() < current.len()
            {
                current = rest;
                matched = true;
                break;
            }
        }
        if !matched || current.is_empty() {
            break;
        }
    }
    current.trim()
}

/// Detect multilingual barge-in / abort keywords while ignoring UI-targeted
/// commands such as `"click Stop Recording"` unless followed by a trailing
/// interrupt clause (e.g. `"click Save, stop"`).
#[must_use]
pub fn contains_barge_in(text: &str) -> Option<&'static str> {
    let command = strip_voice_lead_in(text);
    if command.is_empty() {
        return None;
    }
    let lower = command
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();

    // If the user explicitly targets a UI control (e.g. "click Stop Recording"
    // or "click Cancel Order"), only trigger barge-in when a trailing clause
    // after punctuation interrupts the command (e.g. "click Save, stop").
    if UI_TARGETED_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        if let Some((_, trailing)) = lower
            .rsplit_once([',', ';', '—'])
            .or_else(|| lower.rsplit_once(" - "))
        {
            return match_barge_in_segment(trailing);
        }
        return None;
    }

    match_barge_in_segment(&lower)
}

fn starts_with_negation(text: &str) -> bool {
    let lower = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    NEGATION_LEADERS.iter().any(|p| lower.starts_with(p))
}

fn ends_with_dangling_word(text: &str) -> bool {
    let Some(last) = text
        .trim()
        .trim_end_matches(['.', '!', '?', ','])
        .split_whitespace()
        .last()
    else {
        return false;
    };
    let lower = last.to_lowercase();
    DANGLING_TAIL_WORDS.contains(&lower.as_str())
}

/// Only strictly reversible, state-preserving view/tab reflexes are eligible for
/// early dispatch on partial transcripts. All `click`, `navigate`, and `ctrl+r`
/// actions wait for `is_final == true` to eliminate premature-action errors.
fn is_reversible_early_action(call: &McpToolCall) -> bool {
    match call.tool.as_str() {
        "browser_act" => {
            let action = call
                .arguments
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            match action {
                "scroll" => true,
                "press_key" => matches!(
                    call.arguments
                        .get("key")
                        .and_then(serde_json::Value::as_str),
                    Some("ctrl+tab" | "ctrl+shift+tab" | "alt+left" | "alt+right")
                ),
                _ => false,
            }
        }
        "browser_tabs" => {
            call.arguments
                .get("action")
                .and_then(serde_json::Value::as_str)
                == Some("new")
        }
        _ => false,
    }
}

impl StreamingPolicy {
    /// Evaluate a partial or final transcript chunk against local reflexes,
    /// local URL resolution, and zero-LLM visible-control grounding.
    #[must_use]
    pub fn evaluate(
        &self,
        chunk: &TranscriptChunk,
        controls: &[VisibleControl],
    ) -> StreamingDecision {
        let trimmed = chunk.text.trim();
        if trimmed.is_empty() {
            return StreamingDecision::HoldUntilFinal {
                reason: "empty transcript chunk".to_string(),
            };
        }

        let command = strip_voice_lead_in(trimmed);
        if command.is_empty() {
            return if chunk.is_final {
                StreamingDecision::EscalateL3 {
                    prompt: trimmed.to_string(),
                }
            } else {
                StreamingDecision::HoldUntilFinal {
                    reason: "wake word or politeness lead-in awaiting command".to_string(),
                }
            };
        }

        // 1. Instant multilingual barge-in / abort overrides everything, even at 0ms stability.
        if let Some(kw) = contains_barge_in(command) {
            return StreamingDecision::Abort {
                reason: format!("voice barge-in detected (`{kw}`)"),
            };
        }

        // 1b. Explicitly negated commands ("don't click delete") abort fail-closed.
        if starts_with_negation(command) {
            return StreamingDecision::Abort {
                reason: "negated command aborted".to_string(),
            };
        }

        // 2. Partial transcripts ending on a dangling conjunction/modifier always hold.
        if !chunk.is_final && ends_with_dangling_word(command) {
            return StreamingDecision::HoldUntilFinal {
                reason: "transcript ends on incomplete clause".to_string(),
            };
        }

        // 3. Resolve candidate zero-LLM action: URL -> visible control -> mechanical reflex.
        //    Errors and ambiguous control matches terminate fail-closed (never fall through).
        let resolved: Option<(McpToolCall, Option<TargetUiContext>)> =
            match resolve_voice_url(command, None) {
                Ok(Some(url_call)) => Some((url_call, None)),
                Err(err) => {
                    return StreamingDecision::Blocked {
                        reason: err.to_string(),
                    };
                }
                Ok(None) => match ground_voice_command(command, controls) {
                    GroundingResult::Grounded(action) => {
                        Some((action.tool_call, Some(action.ui_ctx)))
                    }
                    GroundingResult::Ambiguous { candidates } => {
                        if chunk.is_final {
                            return StreamingDecision::EscalateL3 {
                                prompt: format!(
                                    "{trimmed} (disambiguate {} matching controls)",
                                    candidates.len()
                                ),
                            };
                        }
                        return StreamingDecision::HoldUntilFinal {
                            reason: "ambiguous visible control match".to_string(),
                        };
                    }
                    GroundingResult::NoMatch => match_reflex(command).map(|c| (c, None)),
                },
            };

        let Some((call, ui_ctx)) = resolved else {
            return if chunk.is_final {
                StreamingDecision::EscalateL3 {
                    prompt: trimmed.to_string(),
                }
            } else {
                StreamingDecision::HoldUntilFinal {
                    reason: "awaiting final transcript for L2/L3 routing".to_string(),
                }
            };
        };

        // 4. Exhaustive fail-closed safety evaluation (Block / RequireConfirmation / Allow).
        match evaluate_tool_call(&call, ui_ctx.as_ref()) {
            SafetyVerdict::Block { reason } => StreamingDecision::Blocked { reason },
            SafetyVerdict::RequireConfirmation { category, reason } => {
                if chunk.is_final {
                    StreamingDecision::RequireConfirmation {
                        tool_call: call,
                        ui_ctx,
                        category,
                        reason,
                    }
                } else {
                    StreamingDecision::HoldUntilFinal {
                        reason: format!("confirmation-gated action held until final ({reason})"),
                    }
                }
            }
            SafetyVerdict::Allow => {
                if chunk.is_final {
                    return StreamingDecision::DispatchFinal {
                        tool_call: call,
                        ui_ctx,
                    };
                }

                if !is_reversible_early_action(&call) {
                    return StreamingDecision::HoldUntilFinal {
                        reason: "state-changing action held until final transcript".to_string(),
                    };
                }

                if chunk.stability_ms < self.min_stability_ms {
                    return StreamingDecision::WaitForStability {
                        remaining_ms: self.min_stability_ms - chunk.stability_ms,
                    };
                }

                StreamingDecision::DispatchEarly {
                    tool_call: call,
                    ui_ctx,
                }
            }
        }
    }
}
