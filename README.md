# Computer Use Jarvis

A lightweight, pure-Rust voice thin-client companion for [`computer-use-mini`](https://github.com/joenayer/computer-use-mini).

It replaces multi-turn pixel-screenshot loops with a **3-layer latency stack** built around semantic DOM/accessibility diffs, a compact `<10-token` RIL-to-MCP compiler, and fail-closed voice safety guards:

1. **L1 — Local Reflexes (`<50 ms`, zero LLM):** Mechanical commands (*scroll down, close tab, next tab, go back, switch to Chrome, mute, copy, paste, stop*) compile directly into `computer-use-mini` tool calls with zero cloud round-trip.
2. **L2 — RIL Streaming Compiler (`<450 ms` target):** Translates compact shorthand commands (`c 12`, `t 12 "hello"`, `k enter`, `s down 400`, `sh "ls"`) into typed MCP calls, with streaming partial text emission so typing can start before a full JSON payload closes.
3. **L3 — Escalation + `batch` (`GPT-6.3 Astra (low)`):** Ambiguous, visual, or multi-step tasks pre-fetch delta semantic context (`browser_tabs` + `desktop_observe` + `browser_snapshot(since="latest")`) and emit a single multi-step `batch` payload.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `crates/audio-stt` | Local STT/VAD config & backend trait (`moonshine-base-en-int8`, `parakeet-v2-int8`, `silero_vad.onnx` via `sherpa-onnx-cli`), PipeWire/cross-platform capture contract. |
| `crates/hotkey-abort` | Push-to-talk lifecycle and **double-Esc instant abort** kill switch (`AbortLatch`). |
| `crates/context-router-mcp` | 3-layer latency router (L1 reflexes, L2 RIL compiler + streaming typer, L3 escalation + `batch`), fail-closed destructive voice safety guard, and env-driven MCP endpoint config. |
| `crates/hud-overlay` | Cross-platform HUD state machine (`Idle` → `Listening` → `Routing` → `Executing` → `Aborted`/`Blocked`) and latency telemetry renderer. |

## Quick Start (Phase 1 Foundation)

```bash
cargo test --workspace
cargo run -- --demo "close tab"
cargo run -- --demo "c 12"
cargo run -- --demo "pull the latest invoice and save it to Downloads"
```

### Environment Configuration

No endpoints, keys, or user paths are hardcoded. Configure runtime paths via environment variables:

- `JARVIS_MODELS_DIR`: Directory containing `moonshine-base-en-int8/`, `parakeet-v2-int8/`, and `silero_vad.onnx`.
- `JARVIS_MCP_URL`: Target `computer-use-mini` MCP endpoint URL.
- `JARVIS_L2_ENDPOINT`: Optional local/fast L2 OpenAI-compatible endpoint for RIL generation.

## Safety

Every L1, L2, and L3 action passes through `safety::guard_tool_call` before execution. Destructive shell/filesystem operations (`rm -rf`, `sudo`, `mkfs`, `dd`, `shutdown`, `reboot`, `confirm_destructive: true`, piped remote scripts, etc.) are **blocked** from autonomous voice execution.

## Status

**Phase 1 — Foundation scaffolded.** Core workspace crates, 3-layer routing, RIL compiler + streaming emitter, safety guard, double-Esc abort latch, HUD state machine, CLI demo runner, CI, and guardrails are live. Live PipeWire capture, `rmcp 3.17.0` (`default-features = false`) transport wiring, and live L2/L3 model calls are scoped for Phase 2.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
