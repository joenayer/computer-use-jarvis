# AGENTS.md

Rules and conventions for AI coding agents and human contributors working on `computer-use-jarvis`.

## Repository Rules

1. **Public Repo Hygiene (Zero Leaks):** This repository is **PUBLIC** (`MIT OR Apache-2.0`). Never commit secrets, tokens, API keys, `.env` files, private business URLs, internal IPs, local model binaries, or personal paths (e.g. `/home/<user>`).
2. **AI Model & Harness Attribution:** Every commit message, pull request description, and automated repository action MUST identify the AI model and harness used (e.g., `Agent: <Model> via <Harness>`).
3. **Architecture Discipline:** Follow the 4-crate V1 layout documented in `ARCHITECTURE.md` (`audio-stt`, `hotkey-abort`, `context-router-mcp`, `hud-overlay`). Do not collapse crates or add speculative frameworks without an ADR or explicit user approval.
4. **Safety Is Fail-Closed:** All voice-originated L1, L2, and L3 tool calls MUST pass through `jarvis_context_router_mcp::safety::guard_tool_call`. Never auto-set `confirm_destructive: true`.
5. **Security Pinning:** When wiring live MCP transport in Phase 2, pin `rmcp = { version = "3.17.0", default-features = false }` to avoid `RUSTSEC-2026-0543`.
6. **Zero Unsafe Code:** Workspace lints enforce `unsafe_code = "forbid"`.
7. **Minimal Dependencies:** Keep the dependency graph lean so builds remain fast on both Linux and Windows 11 (`cargo-xwin`).

## Mandatory Verification Before Commit / PR

```bash
./scripts/check-guardrails.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Never claim completion without running and quoting real command output.
