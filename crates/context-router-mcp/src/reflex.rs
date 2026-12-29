//! L1 zero-LLM local reflex matcher (`<50ms` target).

use crate::McpToolCall;
use serde_json::json;

/// Match common mechanical voice commands directly to `computer-use-mini` tool calls.
#[must_use]
pub fn match_reflex(utterance: &str) -> Option<McpToolCall> {
    let stripped = crate::streaming::strip_voice_lead_in(utterance);
    if stripped.is_empty() {
        return None;
    }
    let trimmed = stripped.trim().trim_end_matches(['.', '!', '?']).trim();
    let normalized = trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();

    let call = match normalized.as_str() {
        "scroll down" | "page down" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "down", "amount": 500 }),
        ),
        "scroll up" | "page up" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "up", "amount": 500 }),
        ),
        "scroll left" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "left", "amount": 500 }),
        ),
        "scroll right" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "right", "amount": 500 }),
        ),
        "scroll down a lot" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "down", "amount": 1200 }),
        ),
        "scroll up a lot" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "up", "amount": 1200 }),
        ),
        "scroll down a little" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "down", "amount": 200 }),
        ),
        "scroll up a little" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "up", "amount": 200 }),
        ),
        "scroll left a lot" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "left", "amount": 1200 }),
        ),
        "scroll right a lot" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "right", "amount": 1200 }),
        ),
        "scroll left a little" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "left", "amount": 200 }),
        ),
        "scroll right a little" => McpToolCall::new(
            "browser_act",
            json!({ "action": "scroll", "direction": "right", "amount": 200 }),
        ),
        "scroll to top"
        | "scroll to the top"
        | "scroll to top of page"
        | "scroll to top of the page"
        | "scroll to the top of the page"
        | "scroll up to top"
        | "scroll up to the top"
        | "scroll up to top of page"
        | "scroll up to top of the page"
        | "scroll up to the top of the page"
        | "top of page"
        | "go to top" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "home" }),
        ),
        "scroll to bottom"
        | "scroll to the bottom"
        | "scroll to bottom of page"
        | "scroll to bottom of the page"
        | "scroll to the bottom of the page"
        | "scroll down to bottom"
        | "scroll down to the bottom"
        | "scroll down to bottom of page"
        | "scroll down to bottom of the page"
        | "scroll down to the bottom of the page"
        | "bottom of page"
        | "go to bottom" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "end" }),
        ),
        "zoom in" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+equal" }),
        ),
        "zoom out" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+minus" }),
        ),
        "reset zoom" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+0" }),
        ),
        "close tab" | "close this tab" => {
            McpToolCall::new("browser_tabs", json!({ "action": "close" }))
        }
        "new tab" | "open new tab" => McpToolCall::new("browser_tabs", json!({ "action": "new" })),
        "duplicate tab" => McpToolCall::new("browser_tabs", json!({ "action": "duplicate" })),
        "reopen tab" | "reopen closed tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+shift+t" }),
        ),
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
        "hard refresh" | "hard reload" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+shift+r" }),
        ),
        "focus address bar" | "address bar" | "url bar" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+l" }),
        ),
        "open history" | "show history" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+h" }),
        ),
        "open downloads" | "show downloads" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+j" }),
        ),
        "bookmark page" | "bookmark this page" | "add bookmark" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+d" }),
        ),
        "fullscreen" | "full screen" | "toggle fullscreen" | "toggle full screen" => {
            McpToolCall::new(
                "browser_act",
                json!({ "action": "press_key", "key": "f11" }),
            )
        }
        "arrow up" | "up arrow" | "press up arrow" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "arrowup" }),
        ),
        "arrow down" | "down arrow" | "press down arrow" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "arrowdown" }),
        ),
        "arrow left" | "left arrow" | "press left arrow" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "arrowleft" }),
        ),
        "arrow right" | "right arrow" | "press right arrow" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "arrowright" }),
        ),
        "delete key" | "press delete key" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "delete" }),
        ),
        "home key" | "press home key" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "home" }),
        ),
        "end key" | "press end key" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "end" }),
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
        "redo" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+shift+z" }),
        ),
        "select all" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+a" }),
        ),
        "find on page" | "find in page" | "open find" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+f" }),
        ),
        "find next" | "next match" => {
            McpToolCall::new("browser_act", json!({ "action": "press_key", "key": "f3" }))
        }
        "find previous" | "previous match" | "prev match" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "shift+f3" }),
        ),
        "new window" | "open new window" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+n" }),
        ),
        "new incognito window"
        | "open incognito window"
        | "new private window"
        | "open private window" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+shift+n" }),
        ),
        "open devtools" | "open dev tools" | "developer tools" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "f12" }),
        ),
        "cut" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+x" }),
        ),
        "save page" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+s" }),
        ),
        "print page" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+p" }),
        ),
        "next field" | "press tab" | "tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "tab" }),
        ),
        "previous field" | "prev field" | "shift tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "shift+tab" }),
        ),
        "press space" | "spacebar" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "space" }),
        ),
        "press backspace" | "backspace" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "backspace" }),
        ),
        "switch to tab 1" | "tab 1" | "first tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+1" }),
        ),
        "switch to tab 2" | "tab 2" | "second tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+2" }),
        ),
        "switch to tab 3" | "tab 3" | "third tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+3" }),
        ),
        "switch to tab 4" | "tab 4" | "fourth tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+4" }),
        ),
        "switch to tab 5" | "tab 5" | "fifth tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+5" }),
        ),
        "switch to tab 6" | "tab 6" | "sixth tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+6" }),
        ),
        "switch to tab 7" | "tab 7" | "seventh tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+7" }),
        ),
        "switch to tab 8" | "tab 8" | "eighth tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+8" }),
        ),
        "switch to tab 9" | "tab 9" | "ninth tab" | "last tab" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "ctrl+9" }),
        ),
        "enter" | "submit" | "press enter" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "enter" }),
        ),
        "escape" | "esc" | "press escape" | "press esc" | "cancel" => McpToolCall::new(
            "browser_act",
            json!({ "action": "press_key", "key": "escape" }),
        ),
        "mute" | "unmute" | "toggle mute" => McpToolCall::new(
            "shell_exec",
            json!({ "command": "pactl set-sink-mute @DEFAULT_SINK@ toggle" }),
        ),
        _ => {
            if let Some(raw_app) = ["switch window to ", "focus window ", "switch to "]
                .into_iter()
                .find_map(|prefix| normalized.strip_prefix(prefix))
            {
                let raw_app = raw_app.trim();
                if crate::grounding::looks_like_unquoted_compound_step(raw_app) {
                    return None;
                }
                let app = raw_app.strip_prefix("the ").unwrap_or(raw_app).trim();
                if app.is_empty()
                    || app == "the"
                    || app == "tab"
                    || app.starts_with("tab ")
                    || !app.chars().any(char::is_alphanumeric)
                {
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
