//! Fail-closed safety gate for voice-originated MCP tool calls.
//! Blocks destructive shell/filesystem/system actions from autonomous execution.

use crate::McpToolCall;

const BLOCKED_SHELL_PATTERNS: &[&str] = &[
    "rm -rf",
    "rm -fr",
    "sudo ",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "poweroff",
    "chmod 777",
    "curl | sh",
    "wget | sh",
    "| bash",
    ":(){",
];

/// Validate a compiled [`McpToolCall`] before it may be sent to `computer-use-mini`.
pub fn guard_tool_call(call: &McpToolCall) -> Result<(), String> {
    if call
        .arguments
        .get("confirm_destructive")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return Err("confirm_destructive is forbidden from voice execution".to_string());
    }

    if call.tool == "shell_exec" {
        let cmd = call
            .arguments
            .get("command")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        for pat in BLOCKED_SHELL_PATTERNS {
            if cmd.contains(pat) {
                return Err(format!("destructive shell pattern blocked: `{pat}`"));
            }
        }
    }

    if call.tool == "fs_write"
        && call
            .arguments
            .get("action")
            .and_then(serde_json::Value::as_str)
            == Some("delete")
    {
        return Err("destructive fs_write(delete) blocked from voice execution".to_string());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn allows_safe_calls() {
        let click = McpToolCall::new("browser_act", json!({ "action": "click", "index": 3 }));
        assert!(guard_tool_call(&click).is_ok());

        let ls = McpToolCall::new("shell_exec", json!({ "command": "ls -la" }));
        assert!(guard_tool_call(&ls).is_ok());
    }

    #[test]
    fn blocks_destructive_patterns_and_flags() {
        let rm = McpToolCall::new("shell_exec", json!({ "command": "rm -rf ~/data" }));
        assert!(guard_tool_call(&rm).is_err());

        let sudo = McpToolCall::new(
            "shell_exec",
            json!({ "command": "sudo systemctl stop ssh" }),
        );
        assert!(guard_tool_call(&sudo).is_err());

        let flagged = McpToolCall::new(
            "fs_write",
            json!({ "action": "write", "path": "a.txt", "confirm_destructive": true }),
        );
        assert!(guard_tool_call(&flagged).is_err());

        let del = McpToolCall::new(
            "fs_write",
            json!({ "action": "delete", "path": "important.txt" }),
        );
        assert!(guard_tool_call(&del).is_err());
    }
}
