//! L1 zero-LLM local reflex matcher (`<50ms` target).

use crate::McpToolCall;
use serde_json::json;

/// Match common mechanical voice commands directly to `computer-use-mini` tool calls.
#[must_use]
pub fn match_reflex(utterance: &str) -> Option<McpToolCall> {
    let normalized = utterance
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches(['.', '!', '?'])
        .to_string();

    let call = match normalized.as_str() {
        "scroll down" | "page down" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "down", "amount": 500 }),
        ),
        "scroll up" | "page up" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "up", "amount": 500 }),
        ),
        "close tab" | "close this tab" => {
            McpToolCall::new("browser_tabs", json!({ "action": "close" }))
        }
        "new tab" | "open new tab" => McpToolCall::new("browser_tabs", json!({ "action": "new" })),
        "next tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+tab" }),
        ),
        "previous tab" | "prev tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+shift+tab" }),
        ),
        "go back" | "back" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "alt+left" }),
        ),
        "go forward" | "forward" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "alt+right" }),
        ),
        "refresh" | "reload" | "refresh page" | "reload page" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+r" }),
        ),
        "copy" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+c" }),
        ),
        "paste" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+v" }),
        ),
        "undo" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+z" }),
        ),
        "enter" | "submit" | "press enter" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "enter" }),
        ),
        "escape" | "cancel" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "escape" }),
        ),
        "mute" | "unmute" | "toggle mute" => McpToolCall::new(
            "shell_exec",
            json!({ "command": "pactl set-sink-mute @DEFAULT_SINK@ toggle" }),
        ),
        _ => {
            if let Some(app) = normalized.strip_prefix("switch to ") {
                let app = app.trim();
                if app.is_empty() {
                    return None;
                }
                return Some(McpToolCall::new(
                    "desktop_act",
                    json!({ "action": "focus_window", "title": app }),
                ));
            }
            return None;
        }
    };

    Some(call)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_mechanical_commands() {
        let scroll = match_reflex("Scroll down!").expect("scroll matched");
        assert_eq!(scroll.tool, "browser_act");
        assert_eq!(scroll.arguments["direction"], "down");

        let tab = match_reflex("close tab").expect("close tab matched");
        assert_eq!(tab.tool, "browser_tabs");
        assert_eq!(tab.arguments["action"], "close");

        let focus = match_reflex("switch to Chrome").expect("focus matched");
        assert_eq!(focus.tool, "desktop_act");
        assert_eq!(focus.arguments["title"], "chrome");
    }

    #[test]
    fn returns_none_for_open_ended_tasks() {
        assert!(match_reflex("summarize the last three emails about Q4").is_none());
    }
}
