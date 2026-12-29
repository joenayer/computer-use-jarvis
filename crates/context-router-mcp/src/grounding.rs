//! Zero-LLM visible-control grounding (`<50ms`, 0 LLM tokens).
//!
//! Parses semantic accessibility/DOM snapshots from `computer-use-mini`
//! (`browser_snapshot`) and grounds direct voice commands like `"click Save"`
//! or `"open Settings"` with fail-closed ambiguity rejection, negation safety,
//! duplicate-index protection, and `TargetUiContext` attachment for downstream
//! confirmation gating.

use crate::McpToolCall;
use crate::safety::TargetUiContext;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;

const ACTION_PREFIXES: &[&str] = &[
    "click on ",
    "click ",
    "press on ",
    "press ",
    "tap on ",
    "tap ",
    "select ",
    "focus on ",
    "focus ",
    "open ",
    "hit ",
];

const FILL_VALUE_FIRST_PREFIXES: &[&str] = &["type ", "enter ", "put "];
const FILL_FIELD_WITH_PREFIXES: &[&str] = &["fill out ", "fill in ", "fill "];
const FILL_FIELD_TO_PREFIXES: &[&str] = &["set "];
const SEARCH_PREFIXES: &[&str] = &["search for ", "search "];
const SELECT_PREFIXES: &[&str] = &["select ", "choose ", "pick "];
const TOGGLE_PREFIXES: &[&str] = &["check ", "uncheck ", "toggle ", "enable ", "disable "];

const FILLABLE_ROLES: &[&str] = &[
    "textbox",
    "searchbox",
    "input",
    "textarea",
    "combobox",
    "spinbutton",
    "email",
    "tel",
    "url",
    "number",
    "password",
];

const SELECTABLE_ROLES: &[&str] = &["combobox", "listbox", "select", "menu", "textbox"];

const TOGGLE_ROLES: &[&str] = &[
    "checkbox",
    "switch",
    "radio",
    "menuitemcheckbox",
    "menuitemradio",
];

const FIELD_SUFFIXES: &[&str] = &[" textbox", " field", " input", " box", " bar"];
const SELECT_SUFFIXES: &[&str] = &[
    " dropdown",
    " listbox",
    " combobox",
    " select",
    " menu",
    " list",
    " field",
    " box",
];
const TOGGLE_SUFFIXES: &[&str] = &[" checkbox", " switch", " toggle", " radio", " option"];

const SEARCH_LABEL_WORDS: &[&str] = &["search", "find", "query"];

const NEGATION_PREFIXES: &[&str] = &["don't ", "dont ", "do not ", "never ", "not "];

/// High-risk words that must NEVER be silently absorbed by a partial subset match
/// (e.g. `"click save"` must never match `"Don't Save"` or `"Save and Delete"`).
const SENSITIVE_DIFFERENTIATOR_WORDS: &[&str] = &[
    "don't", "dont", "not", "never", "delete", "remove", "erase", "destroy", "pay", "buy",
    "purchase", "send", "transfer", "cancel", "discard",
];

/// A single interactive control parsed from a semantic `browser_snapshot` line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibleControl {
    pub index: u32,
    pub role: Option<String>,
    pub label: String,
    pub nearby_text: Option<String>,
}

/// A uniquely grounded zero-LLM UI action paired with its [`TargetUiContext`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedAction {
    pub tool_call: McpToolCall,
    pub ui_ctx: TargetUiContext,
    pub control: VisibleControl,
    pub match_score: u8,
}

/// Result of attempting zero-LLM grounding against visible snapshot controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GroundingResult {
    Grounded(GroundedAction),
    /// Multiple controls tied for best match; fail closed rather than guessing.
    Ambiguous {
        candidates: Vec<VisibleControl>,
    },
    NoMatch,
}

fn sanitize_control_text(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parse `computer-use-mini` semantic snapshot lines (`[N] role "label"` or `[N] label`)
/// into structured [`VisibleControl`] entries.
///
/// Rejects malformed/unterminated quotes, sanitizes control characters, and drops
/// duplicate control indices fail-closed so untrusted DOM text cannot spoof indices.
#[must_use]
pub fn parse_snapshot_controls(snapshot: &str) -> Vec<VisibleControl> {
    let mut controls = Vec::new();
    let mut seen_indices = HashSet::new();

    for raw_line in snapshot.lines() {
        let line = raw_line.trim();
        let Some(after_open) = line.strip_prefix('[') else {
            continue;
        };
        let Some((idx_str, rest)) = after_open.split_once(']') else {
            continue;
        };
        let Ok(index) = idx_str.trim().parse::<u32>() else {
            continue;
        };
        if !seen_indices.insert(index) {
            continue;
        }
        let rest = rest.trim();
        if rest.is_empty() {
            continue;
        }

        let Some((role, label, nearby_text)) = parse_role_and_label(rest) else {
            continue;
        };
        if label.is_empty() {
            continue;
        }
        controls.push(VisibleControl {
            index,
            role,
            label,
            nearby_text,
        });
    }
    controls
}

fn parse_role_and_label(rest: &str) -> Option<(Option<String>, String, Option<String>)> {
    if let Some(quote_pos) = rest.find('"') {
        let before = sanitize_control_text(&rest[..quote_pos]);
        let role = (!before.is_empty()).then(|| before.to_ascii_lowercase());
        let after_quote = &rest[quote_pos + 1..];
        let mut label = String::new();
        let mut escaped = false;
        let mut end_byte = None;
        for (byte_idx, ch) in after_quote.char_indices() {
            if escaped {
                label.push(ch);
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
                continue;
            }
            if ch == '"' {
                end_byte = Some(byte_idx);
                break;
            }
            label.push(ch);
        }
        // Fail closed on malformed/truncated snapshot lines with unterminated quotes.
        let close_pos = end_byte?;
        let cleaned_label = sanitize_control_text(&label);
        let nearby = {
            let raw_nearby = sanitize_control_text(&after_quote[close_pos + 1..]);
            (!raw_nearby.is_empty()).then_some(raw_nearby)
        };
        return Some((role, cleaned_label, nearby));
    }

    let cleaned = sanitize_control_text(rest);
    Some((None, cleaned, None))
}

fn normalize_text(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn tokenize_words(raw: &str) -> Vec<String> {
    raw.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn is_negated_utterance(lower: &str) -> bool {
    NEGATION_PREFIXES.iter().any(|p| lower.starts_with(p))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrdinalSelector {
    Index(usize),
    Last,
}

const ORDINAL_PREFIXES: &[(&str, OrdinalSelector)] = &[
    ("first ", OrdinalSelector::Index(0)),
    ("1st ", OrdinalSelector::Index(0)),
    ("second ", OrdinalSelector::Index(1)),
    ("2nd ", OrdinalSelector::Index(1)),
    ("third ", OrdinalSelector::Index(2)),
    ("3rd ", OrdinalSelector::Index(2)),
    ("fourth ", OrdinalSelector::Index(3)),
    ("4th ", OrdinalSelector::Index(3)),
    ("fifth ", OrdinalSelector::Index(4)),
    ("5th ", OrdinalSelector::Index(4)),
    ("last ", OrdinalSelector::Last),
];

fn strip_leading_ordinal(text: &str) -> (Option<OrdinalSelector>, &str) {
    let trimmed = text.trim();
    for (prefix, ord) in ORDINAL_PREFIXES {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let rest = rest.trim();
            if !rest.is_empty() {
                return (Some(*ord), rest);
            }
        }
    }
    (None, trimmed)
}

enum OrdinalSelection {
    Selected(VisibleControl),
    Ambiguous(Vec<VisibleControl>),
    NoMatch,
}

fn select_match_with_ordinal(
    mut best_matches: Vec<VisibleControl>,
    ordinal: Option<OrdinalSelector>,
) -> OrdinalSelection {
    if best_matches.is_empty() {
        return OrdinalSelection::NoMatch;
    }
    if let Some(ord) = ordinal {
        return match ord {
            OrdinalSelector::Index(idx) => {
                if idx < best_matches.len() {
                    OrdinalSelection::Selected(best_matches.swap_remove(idx))
                } else {
                    OrdinalSelection::NoMatch
                }
            }
            OrdinalSelector::Last => best_matches
                .pop()
                .map_or(OrdinalSelection::NoMatch, OrdinalSelection::Selected),
        };
    }
    if best_matches.len() == 1 {
        OrdinalSelection::Selected(best_matches.remove(0))
    } else {
        OrdinalSelection::Ambiguous(best_matches)
    }
}

fn finish_grounded(
    selection: OrdinalSelection,
    match_score: u8,
    build_tool_call: impl FnOnce(&VisibleControl) -> McpToolCall,
) -> GroundingResult {
    match selection {
        OrdinalSelection::Selected(control) => {
            let tool_call = build_tool_call(&control);
            let ui_ctx = TargetUiContext {
                control_label: Some(control.label.clone()),
                nearby_text: control.nearby_text.clone(),
                control_role: control.role.clone(),
            };
            GroundingResult::Grounded(GroundedAction {
                tool_call,
                ui_ctx,
                control,
                match_score,
            })
        }
        OrdinalSelection::Ambiguous(candidates) => GroundingResult::Ambiguous { candidates },
        OrdinalSelection::NoMatch => GroundingResult::NoMatch,
    }
}

fn extract_target_query(utterance: &str) -> Option<(Option<OrdinalSelector>, String)> {
    let trimmed = utterance.trim().trim_end_matches(['.', '!', '?']).trim();
    let lower = trimmed.to_lowercase();
    if is_negated_utterance(&lower) {
        return None;
    }
    for prefix in ACTION_PREFIXES {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let rest_trimmed = rest.trim();
            if is_negated_utterance(rest_trimmed) {
                return None;
            }
            let after_the = rest_trimmed
                .strip_prefix("the ")
                .unwrap_or(rest_trimmed)
                .trim();
            let (ordinal, after_ord) = strip_leading_ordinal(after_the);
            let cleaned = after_ord
                .trim_end_matches(" button")
                .trim_end_matches(" link")
                .trim();
            if !cleaned.is_empty() {
                return Some((ordinal, normalize_text(cleaned)));
            }
        }
    }
    None
}

fn has_unasked_sensitive_differentiator(query_words: &[String], label_words: &[String]) -> bool {
    label_words.iter().any(|lw| {
        SENSITIVE_DIFFERENTIATOR_WORDS.contains(&lw.as_str()) && !query_words.contains(lw)
    })
}

fn score_control(query_norm: &str, query_words: &[String], control: &VisibleControl) -> u8 {
    let label_norm = normalize_text(&control.label);
    if label_norm == query_norm {
        return 100;
    }
    let label_words = tokenize_words(&control.label);
    if query_words.is_empty() || label_words.is_empty() {
        return 0;
    }
    if label_words == query_words {
        return 95;
    }
    if has_unasked_sensitive_differentiator(query_words, &label_words) {
        return 0;
    }
    // Require >= 50% word coverage for non-exact matches so short queries do not
    // accidentally hijack unrelated long labels.
    if query_words.len() * 2 < label_words.len() {
        return 0;
    }
    if label_words.starts_with(query_words) {
        return 80;
    }
    if query_words.iter().all(|qw| label_words.contains(qw)) {
        return 60;
    }
    0
}

fn is_fillable_control(control: &VisibleControl) -> bool {
    match control.role.as_deref() {
        None => true,
        Some(role) => FILLABLE_ROLES.iter().any(|r| r.eq_ignore_ascii_case(role)),
    }
}

fn is_selectable_control(control: &VisibleControl) -> bool {
    match control.role.as_deref() {
        None => true,
        Some(role) => SELECTABLE_ROLES
            .iter()
            .any(|r| r.eq_ignore_ascii_case(role)),
    }
}

fn is_toggle_control(control: &VisibleControl) -> bool {
    match control.role.as_deref() {
        None => true,
        Some(role) => TOGGLE_ROLES.iter().any(|r| r.eq_ignore_ascii_case(role)),
    }
}

fn strip_prefix_ascii_ci<'a>(raw: &'a str, prefix: &str) -> Option<&'a str> {
    if raw.len() >= prefix.len() && raw.is_char_boundary(prefix.len()) {
        let head = &raw[..prefix.len()];
        if head.eq_ignore_ascii_case(prefix) {
            return Some(&raw[prefix.len()..]);
        }
    }
    None
}

fn is_apostrophe_at(raw: &str, idx: usize) -> bool {
    let prev_alnum = raw[..idx]
        .chars()
        .next_back()
        .is_some_and(char::is_alphanumeric);
    let next_alnum = raw[idx + 1..]
        .chars()
        .next()
        .is_some_and(char::is_alphanumeric);
    prev_alnum && next_alnum
}

fn split_first_delimiter_ci<'a>(raw: &'a str, delim: &str) -> Option<(&'a str, &'a str)> {
    let mut in_quote: Option<char> = None;
    for (idx, ch) in raw.char_indices() {
        if let Some(q) = in_quote {
            if ch == q && (q != '\'' || !is_apostrophe_at(raw, idx)) {
                in_quote = None;
            }
            continue;
        }
        if ch == '"' || (ch == '\'' && !is_apostrophe_at(raw, idx)) {
            in_quote = Some(ch);
            continue;
        }
        let end = idx + delim.len();
        if end <= raw.len()
            && raw.is_char_boundary(end)
            && raw[idx..end].eq_ignore_ascii_case(delim)
        {
            return Some((&raw[..idx], &raw[end..]));
        }
    }
    None
}

fn split_last_delimiter_ci<'a>(raw: &'a str, delim: &str) -> Option<(&'a str, &'a str)> {
    let mut found = None;
    let mut in_quote: Option<char> = None;
    for (idx, ch) in raw.char_indices() {
        if let Some(q) = in_quote {
            if ch == q && (q != '\'' || !is_apostrophe_at(raw, idx)) {
                in_quote = None;
            }
            continue;
        }
        if ch == '"' || (ch == '\'' && !is_apostrophe_at(raw, idx)) {
            in_quote = Some(ch);
            continue;
        }
        let end = idx + delim.len();
        if end <= raw.len()
            && raw.is_char_boundary(end)
            && raw[idx..end].eq_ignore_ascii_case(delim)
        {
            found = Some((&raw[..idx], &raw[end..]));
        }
    }
    found
}

fn is_single_quoted_span(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 {
        return false;
    }
    let quote = match bytes[0] {
        b'"' if bytes[bytes.len() - 1] == b'"' => '"',
        b'\'' if bytes[bytes.len() - 1] == b'\'' => '\'',
        _ => return false,
    };
    let last_idx = raw.len() - 1;
    for (idx, ch) in raw.char_indices().skip(1) {
        if idx == last_idx {
            return ch == quote;
        }
        if ch == quote && (quote != '\'' || !is_apostrophe_at(raw, idx)) {
            return false;
        }
    }
    false
}

fn strip_matching_quotes(raw: &str) -> &str {
    if is_single_quoted_span(raw) {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

fn clean_fill_value(raw: &str) -> Option<String> {
    let no_ctrl: String = raw.chars().filter(|c| !c.is_control()).collect();
    let trimmed = no_ctrl.trim();
    let unquoted = strip_matching_quotes(trimmed).trim();
    if unquoted.is_empty() {
        None
    } else {
        Some(unquoted.to_string())
    }
}

fn clean_target_with_suffixes(
    raw: &str,
    suffixes: &[&str],
) -> Option<(Option<OrdinalSelector>, String)> {
    let trimmed = raw.trim().trim_end_matches(['.', '!', '?']).trim();
    let lower = trimmed.to_lowercase();
    if is_negated_utterance(&lower) {
        return None;
    }
    let after_the = lower.strip_prefix("the ").unwrap_or(&lower).trim();
    let (ordinal, mut cleaned) = strip_leading_ordinal(after_the);
    loop {
        let mut stripped_any = false;
        for suffix in suffixes {
            if let Some(stripped) = cleaned.strip_suffix(suffix) {
                let candidate = stripped.trim();
                if !candidate.is_empty() {
                    cleaned = candidate;
                    stripped_any = true;
                    break;
                }
            }
        }
        if !stripped_any {
            break;
        }
    }
    if cleaned.is_empty() {
        None
    } else {
        Some((ordinal, normalize_text(cleaned)))
    }
}

fn clean_field_target(raw: &str) -> Option<(Option<OrdinalSelector>, String)> {
    clean_target_with_suffixes(raw, FIELD_SUFFIXES)
}

enum ParsedFillCommand {
    Targeted {
        ordinal: Option<OrdinalSelector>,
        field_query: String,
        value: String,
    },
    Search {
        value: String,
    },
}

const COMPOUND_STEP_MARKERS: &[&str] = &[
    " and then ",
    " and click ",
    " and press ",
    " and tap ",
    " and open ",
    " and submit ",
    " and type ",
    " and fill ",
    " and enter ",
    " and put ",
    " and set ",
    " and search ",
    " and select ",
    " and choose ",
    " and pick ",
    " and check ",
    " and uncheck ",
    " and toggle ",
    " then click ",
    " then press ",
    " then tap ",
    " then open ",
    " then submit ",
    " then type ",
    " then fill ",
    " then enter ",
    " then put ",
    " then set ",
    " then search ",
    " then select ",
    " then choose ",
    " then pick ",
    " then check ",
    " then uncheck ",
    " then toggle ",
];

fn looks_like_unquoted_compound_step(raw: &str) -> bool {
    let trimmed = raw.trim();
    if is_single_quoted_span(trimmed) {
        return false;
    }
    let lower = trimmed.to_lowercase();
    lower.starts_with("and ")
        || lower.starts_with("then ")
        || COMPOUND_STEP_MARKERS.iter().any(|m| lower.contains(m))
}

fn extract_fill_command(utterance: &str) -> Option<ParsedFillCommand> {
    let trimmed = utterance.trim().trim_end_matches(['.', '?']).trim();
    let lower = trimmed.to_lowercase();
    if is_negated_utterance(&lower) {
        return None;
    }

    for prefix in FILL_VALUE_FIRST_PREFIXES {
        if let Some(rest) = strip_prefix_ascii_ci(trimmed, prefix) {
            let split = split_last_delimiter_ci(rest, " into ")
                .or_else(|| split_last_delimiter_ci(rest, " in "));
            if let Some((raw_val, raw_field)) = split {
                if looks_like_unquoted_compound_step(raw_val)
                    || looks_like_unquoted_compound_step(raw_field)
                {
                    return None;
                }
                let value = clean_fill_value(raw_val)?;
                let (ordinal, field_query) = clean_field_target(raw_field)?;
                return Some(ParsedFillCommand::Targeted {
                    ordinal,
                    field_query,
                    value,
                });
            }
            return None;
        }
    }

    for prefix in FILL_FIELD_WITH_PREFIXES {
        if let Some(rest) = strip_prefix_ascii_ci(trimmed, prefix) {
            let (raw_field, raw_val) = split_first_delimiter_ci(rest, " with ")?;
            if looks_like_unquoted_compound_step(raw_field)
                || looks_like_unquoted_compound_step(raw_val)
            {
                return None;
            }
            let (ordinal, field_query) = clean_field_target(raw_field)?;
            let value = clean_fill_value(raw_val)?;
            return Some(ParsedFillCommand::Targeted {
                ordinal,
                field_query,
                value,
            });
        }
    }

    for prefix in FILL_FIELD_TO_PREFIXES {
        if let Some(rest) = strip_prefix_ascii_ci(trimmed, prefix) {
            let (raw_field, raw_val) = split_first_delimiter_ci(rest, " to ")?;
            if looks_like_unquoted_compound_step(raw_field)
                || looks_like_unquoted_compound_step(raw_val)
            {
                return None;
            }
            let (ordinal, field_query) = clean_field_target(raw_field)?;
            let value = clean_fill_value(raw_val)?;
            return Some(ParsedFillCommand::Targeted {
                ordinal,
                field_query,
                value,
            });
        }
    }

    for prefix in SEARCH_PREFIXES {
        if let Some(rest) = strip_prefix_ascii_ci(trimmed, prefix) {
            if (*prefix == "search " && rest.trim().eq_ignore_ascii_case("for"))
                || looks_like_unquoted_compound_step(rest)
            {
                return None;
            }
            let value = clean_fill_value(rest)?;
            return Some(ParsedFillCommand::Search { value });
        }
    }

    None
}

fn score_search_control(control: &VisibleControl) -> u8 {
    if control
        .role
        .as_deref()
        .is_some_and(|r| r.eq_ignore_ascii_case("searchbox"))
    {
        return 100;
    }
    let words = tokenize_words(&control.label);
    if words
        .iter()
        .any(|w| SEARCH_LABEL_WORDS.contains(&w.as_str()))
    {
        return 80;
    }
    0
}

fn ground_select_command(utterance: &str, controls: &[VisibleControl]) -> Option<GroundingResult> {
    let trimmed = utterance.trim().trim_end_matches(['.', '?']).trim();
    let lower = trimmed.to_lowercase();
    if is_negated_utterance(&lower) {
        return None;
    }
    let rest = SELECT_PREFIXES
        .iter()
        .find_map(|p| strip_prefix_ascii_ci(trimmed, p))?;
    let (raw_val, raw_field) = split_last_delimiter_ci(rest, " from ")
        .or_else(|| split_last_delimiter_ci(rest, " in "))?;
    if looks_like_unquoted_compound_step(raw_val) || looks_like_unquoted_compound_step(raw_field) {
        return Some(GroundingResult::NoMatch);
    }
    let value = match clean_fill_value(raw_val) {
        Some(v) => v,
        None => return Some(GroundingResult::NoMatch),
    };
    let (ordinal, field_query) = match clean_target_with_suffixes(raw_field, SELECT_SUFFIXES) {
        Some(t) => t,
        None => return Some(GroundingResult::NoMatch),
    };
    let query_words = tokenize_words(&field_query);
    let mut best_score = 0u8;
    let mut best_matches: Vec<VisibleControl> = Vec::new();
    for ctrl in controls.iter().filter(|c| is_selectable_control(c)) {
        let score = score_control(&field_query, &query_words, ctrl);
        if score == 0 {
            continue;
        }
        if score > best_score {
            best_score = score;
            best_matches.clear();
            best_matches.push(ctrl.clone());
        } else if score == best_score {
            best_matches.push(ctrl.clone());
        }
    }
    Some(finish_grounded(
        select_match_with_ordinal(best_matches, ordinal),
        best_score,
        |control| {
            McpToolCall::new(
                "browser_act",
                json!({ "action": "select", "index": control.index, "value": value }),
            )
        },
    ))
}

fn ground_toggle_command(utterance: &str, controls: &[VisibleControl]) -> Option<GroundingResult> {
    let trimmed = utterance.trim().trim_end_matches(['.', '!', '?']).trim();
    let lower = trimmed.to_lowercase();
    if is_negated_utterance(&lower) {
        return None;
    }
    let rest = TOGGLE_PREFIXES
        .iter()
        .find_map(|p| strip_prefix_ascii_ci(trimmed, p))?;
    if looks_like_unquoted_compound_step(rest) {
        return Some(GroundingResult::NoMatch);
    }
    let (ordinal, target_query) = match clean_target_with_suffixes(rest, TOGGLE_SUFFIXES) {
        Some(t) => t,
        None => return Some(GroundingResult::NoMatch),
    };
    let query_words = tokenize_words(&target_query);
    let mut best_score = 0u8;
    let mut best_matches: Vec<VisibleControl> = Vec::new();
    for ctrl in controls.iter().filter(|c| is_toggle_control(c)) {
        let score = score_control(&target_query, &query_words, ctrl);
        if score == 0 {
            continue;
        }
        if score > best_score {
            best_score = score;
            best_matches.clear();
            best_matches.push(ctrl.clone());
        } else if score == best_score {
            best_matches.push(ctrl.clone());
        }
    }
    Some(finish_grounded(
        select_match_with_ordinal(best_matches, ordinal),
        best_score,
        |control| {
            McpToolCall::new(
                "browser_act",
                json!({ "action": "click", "index": control.index }),
            )
        },
    ))
}

fn ground_fill_command(utterance: &str, controls: &[VisibleControl]) -> Option<GroundingResult> {
    let parsed = extract_fill_command(utterance)?;
    let (ordinal, value, best_score, best_matches) = match parsed {
        ParsedFillCommand::Targeted {
            ordinal,
            field_query,
            value,
        } => {
            let query_words = tokenize_words(&field_query);
            let mut best_score = 0u8;
            let mut best_matches: Vec<VisibleControl> = Vec::new();
            for ctrl in controls.iter().filter(|c| is_fillable_control(c)) {
                let score = score_control(&field_query, &query_words, ctrl);
                if score == 0 {
                    continue;
                }
                if score > best_score {
                    best_score = score;
                    best_matches.clear();
                    best_matches.push(ctrl.clone());
                } else if score == best_score {
                    best_matches.push(ctrl.clone());
                }
            }
            (ordinal, value, best_score, best_matches)
        }
        ParsedFillCommand::Search { value } => {
            let mut best_score = 0u8;
            let mut best_matches: Vec<VisibleControl> = Vec::new();
            for ctrl in controls.iter().filter(|c| is_fillable_control(c)) {
                let score = score_search_control(ctrl);
                if score == 0 {
                    continue;
                }
                if score > best_score {
                    best_score = score;
                    best_matches.clear();
                    best_matches.push(ctrl.clone());
                } else if score == best_score {
                    best_matches.push(ctrl.clone());
                }
            }
            (None, value, best_score, best_matches)
        }
    };

    Some(finish_grounded(
        select_match_with_ordinal(best_matches, ordinal),
        best_score,
        |control| {
            McpToolCall::new(
                "browser_act",
                json!({ "action": "fill", "index": control.index, "text": value }),
            )
        },
    ))
}

/// Ground a direct voice command (e.g. `"click Save"`, `"fill Email with ada@example.com"`,
/// `"select Canada from Country"`, `"check Dark Mode"`, or `"search for rust"`) against
/// visible snapshot controls without calling any LLM.
#[must_use]
pub fn ground_voice_command(utterance: &str, controls: &[VisibleControl]) -> GroundingResult {
    if let Some(select_result) = ground_select_command(utterance, controls) {
        return select_result;
    }
    if let Some(fill_result) = ground_fill_command(utterance, controls) {
        return fill_result;
    }
    if let Some(toggle_result) = ground_toggle_command(utterance, controls) {
        return toggle_result;
    }

    let Some((ordinal, query_norm)) = extract_target_query(utterance) else {
        return GroundingResult::NoMatch;
    };
    let query_words = tokenize_words(&query_norm);

    let mut best_score = 0u8;
    let mut best_matches: Vec<VisibleControl> = Vec::new();

    for ctrl in controls {
        let score = score_control(&query_norm, &query_words, ctrl);
        if score == 0 {
            continue;
        }
        if score > best_score {
            best_score = score;
            best_matches.clear();
            best_matches.push(ctrl.clone());
        } else if score == best_score {
            best_matches.push(ctrl.clone());
        }
    }

    finish_grounded(
        select_match_with_ordinal(best_matches, ordinal),
        best_score,
        |control| {
            McpToolCall::new(
                "browser_act",
                json!({ "action": "click", "index": control.index }),
            )
        },
    )
}
