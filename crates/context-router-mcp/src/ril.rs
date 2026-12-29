//! L2 compact RIL (Real-time Interaction Language) to MCP compiler.
//!
//! Replaces ~50-token JSON tool wrappers with `<10-token` shorthand:
//! - `c <ref>` -> click element
//! - `dc <ref>` -> double-click element
//! - `rc <ref>` -> right-click element
//! - `h <ref>` -> hover over element
//! - `sv <ref>` -> scroll element into view
//! - `clr <ref>` -> clear element (`fill` with empty string)
//! - `t <ref> "<text>"` -> fill element (plus streaming chunk helper)
//! - `sel <ref> "<value>"` -> select dropdown/combobox option
//! - `k <key>` -> press key / chord
//! - `s <up|down|left|right> [amount]` -> scroll
//! - `u "<url>"` -> navigate
//! - `sh "<cmd>"` -> shell_exec (checked by `safety::guard_tool_call`)
//! - `b <tab_id>` -> switch browser tab
//! - `esc` / `enter` / `tab` -> zero-argument keys

use crate::McpToolCall;
use serde_json::json;

/// Parse a quoted string argument starting with `"`.
fn parse_quoted(input: &str) -> Result<String, String> {
    let trimmed = input.trim();
    let Some(rest) = trimmed.strip_prefix('"') else {
        return Err("expected opening double quote".to_string());
    };
    let mut out = String::new();
    let mut escaped = false;
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                other => out.push(other),
            }
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            if chars.as_str().trim().is_empty() {
                return Ok(out);
            }
            return Err("unexpected trailing characters after closing quote".to_string());
        }
        out.push(ch);
    }
    Err("unterminated quoted string".to_string())
}

/// Split `input` at the first whitespace character into `(head, trimmed_tail)`.
fn split_first_ws(input: &str) -> Option<(&str, &str)> {
    let idx = input.find(char::is_whitespace)?;
    let head = &input[..idx];
    let tail = input[idx..].trim_start();
    if head.is_empty() || tail.is_empty() {
        return None;
    }
    Some((head, tail))
}

/// Compile a single complete RIL command line into a [`McpToolCall`].
pub fn compile_ril(line: &str) -> Result<McpToolCall, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err("empty RIL line".to_string());
    }

    match trimmed {
        "esc" => {
            return Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "press_key", "key": "escape" }),
            ));
        }
        "enter" => {
            return Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "press_key", "key": "enter" }),
            ));
        }
        "tab" => {
            return Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "press_key", "key": "tab" }),
            ));
        }
        _ => {}
    }

    let (op, rest) = match split_first_ws(trimmed) {
        Some((o, r)) => (o, r),
        None => return Err(format!("unknown RIL opcode: {trimmed}")),
    };

    match op {
        "c" | "dc" | "rc" | "h" | "sv" => {
            let index: u32 = rest
                .parse()
                .map_err(|_| format!("invalid element ref for `{op}`: {rest}"))?;
            let action = match op {
                "c" => "click",
                "dc" => "double_click",
                "rc" => "right_click",
                "h" => "hover",
                _ => "scroll_into_view",
            };
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": action, "index": index }),
            ))
        }
        "clr" => {
            let index: u32 = rest
                .parse()
                .map_err(|_| format!("invalid element ref for `clr`: {rest}"))?;
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "fill", "index": index, "text": "" }),
            ))
        }
        "t" => {
            let (ref_str, text_part) =
                split_first_ws(rest).ok_or_else(|| "expected `t <ref> \"<text>\"`".to_string())?;
            let index: u32 = ref_str
                .parse()
                .map_err(|_| format!("invalid element ref for `t`: {ref_str}"))?;
            let value = parse_quoted(text_part)?;
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "fill", "index": index, "text": value }),
            ))
        }
        "sel" => {
            let (ref_str, value_part) = split_first_ws(rest)
                .ok_or_else(|| "expected `sel <ref> \"<value>\"`".to_string())?;
            let index: u32 = ref_str
                .parse()
                .map_err(|_| format!("invalid element ref for `sel`: {ref_str}"))?;
            let value = parse_quoted(value_part)?;
            if value.trim().is_empty() {
                return Err("empty select value for `sel`".to_string());
            }
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "select", "index": index, "value": value }),
            ))
        }
        "k" => {
            if rest.is_empty()
                || rest.chars().any(|c| {
                    c.is_whitespace()
                        || c.is_control()
                        || crate::l2_stream::is_invisible_tag_char(c)
                        || matches!(c, '"' | '\'')
                })
            {
                return Err(format!("invalid key argument: {rest}"));
            }
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "press_key", "key": rest }),
            ))
        }
        "s" => {
            let mut parts = rest.split_whitespace();
            let dir = parts
                .next()
                .ok_or_else(|| "expected scroll direction".to_string())?;
            if !matches!(dir, "up" | "down" | "left" | "right") {
                return Err(format!("invalid scroll direction: {dir}"));
            }
            let amount: u32 = match parts.next() {
                Some(a) => a
                    .parse()
                    .map_err(|_| format!("invalid scroll amount: {a}"))?,
                None => 400,
            };
            if let Some(extra) = parts.next() {
                return Err(format!("unexpected trailing scroll argument: {extra}"));
            }
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "scroll", "direction": dir, "amount": amount }),
            ))
        }
        "u" => {
            let url = parse_quoted(rest)?;
            Ok(McpToolCall::new(
                "browser_act",
                json!({ "action": "navigate", "url": url }),
            ))
        }
        "sh" => {
            let command = parse_quoted(rest)?;
            Ok(McpToolCall::new(
                "shell_exec",
                json!({ "command": command }),
            ))
        }
        "b" => {
            if rest.is_empty()
                || rest.chars().any(|c| {
                    c.is_whitespace()
                        || c.is_control()
                        || crate::l2_stream::is_invisible_tag_char(c)
                })
            {
                return Err(format!("invalid tab id: {rest}"));
            }
            Ok(McpToolCall::new(
                "browser_tabs",
                json!({ "action": "switch", "tab_id": rest }),
            ))
        }
        _ => Err(format!("unknown RIL opcode: {op}")),
    }
}

/// Extract a streaming typing delta from an incomplete `t <ref> "<partial` RIL stream.
/// Enables live typing before the closing quote arrives.
#[must_use]
pub fn compile_ril_stream_chunk(partial: &str) -> Option<(u32, String)> {
    let (op, rest) = split_first_ws(partial.trim_start())?;
    if op != "t" {
        return None;
    }
    let (ref_str, after_ref) = split_first_ws(rest)?;
    let index: u32 = ref_str.parse().ok()?;
    let body = after_ref.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    let mut chars = body.chars();
    while let Some(ch) = chars.next() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                other => out.push(other),
            }
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            if !chars.as_str().trim().is_empty() {
                return None;
            }
            break;
        }
        out.push(ch);
    }
    if out.is_empty() {
        return None;
    }
    Some((index, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_core_ril_commands() {
        let click = compile_ril("c 12").expect("click compiles");
        assert_eq!(click.tool, "browser_act");
        assert_eq!(click.arguments["action"], "click");
        assert_eq!(click.arguments["index"], 12);

        let fill = compile_ril("t 5 \"hello world\"").expect("fill compiles");
        assert_eq!(fill.arguments["text"], "hello world");

        let scroll = compile_ril("s down 600").expect("scroll compiles");
        assert_eq!(scroll.arguments["amount"], 600);

        let nav = compile_ril("u \"https://example.com\"").expect("nav compiles");
        assert_eq!(nav.arguments["url"], "https://example.com");

        let key = compile_ril("esc").expect("esc compiles");
        assert_eq!(key.arguments["key"], "escape");

        let tab = compile_ril("b tab-42").expect("tab switch compiles");
        assert_eq!(tab.tool, "browser_tabs");
        assert_eq!(tab.arguments["tab_id"], "tab-42");
    }

    #[test]
    fn streams_partial_typing_before_closing_quote() {
        assert_eq!(
            compile_ril_stream_chunk("t 7 \"hel"),
            Some((7, "hel".to_string()))
        );
        assert_eq!(
            compile_ril_stream_chunk("t 7 \"hello\""),
            Some((7, "hello".to_string()))
        );
        assert_eq!(compile_ril_stream_chunk("t 7 \""), None);
    }

    #[test]
    fn rejects_malformed_ril() {
        assert!(compile_ril("c nope").is_err());
        assert!(compile_ril("s sideways").is_err());
        assert!(compile_ril("t 3 unterminated").is_err());
        assert!(compile_ril("unknown 1").is_err());
    }
}
