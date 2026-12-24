# Architecture (Approved V1 Spec)

`computer-use-jarvis` is a pure-Rust, 4-crate voice thin-client companion to `computer-use-mini`.

## Goals

- Sub-second perceived responsiveness without multi-hundred-dollar monthly subscriptions or GPU-cluster requirements.
- Reuse semantic DOM/accessibility references (`browser_snapshot(since="latest")`, `desktop_observe`, `browser_tabs`) and `computer-use-mini`'s 32-step `batch` instead of burning 2,000+ vision tokens per click.
- Cross-platform core targeting Linux (Ubuntu / PipeWire) and Windows 11 (`cargo-xwin`).
- Fail-closed voice safety: destructive commands are stripped/blocked before reaching the MCP daemon.

## 3-Layer Latency Architecture

```text
Voice / Text Input
  │
  ├─► [L1] Local Reflexes (<50ms, zero LLM)
  │        Matches mechanical commands -> immediate MCP tool call
  │
  ├─► [L2] Compact RIL-to-MCP Compiler (<450ms target)
  │        Fast non-reasoning model emits <10-token shorthand
  │        Compiles locally in Rust + streams text input live
  │
  └─► [L3] Escalation + Batch (GPT-6.3 Astra low)
           Pre-fetched delta context (tabs + desktop + snapshot diff)
           Single compound `batch` call collapses multi-turn ping-pong
  │
  ▼
safety::guard_tool_call (fail-closed destructive voice gate)
  │
  ▼
computer-use-mini MCP Server (rmcp 3.17.0, default-features = false)
```

## RIL Shorthand Grammar (V1)

| Syntax | Compiled MCP Tool | Notes |
| :--- | :--- | :--- |
| `c <ref>` | `browser_act` (`click`) | Element index from `browser_snapshot`. |
| `dc <ref>` | `browser_act` (`double_click`) | Double-click ref. |
| `rc <ref>` | `browser_act` (`right_click`) | Context click ref. |
| `t <ref> "<text>"` | `browser_act` (`fill` / stream `type`) | Supports streaming partial chunks via `compile_ril_stream_chunk`. |
| `k <key>` | `browser_act` (`press_key`) | Single key or chord (e.g. `enter`, `ctrl+l`). |
| `s <up\|down\|left\|right> [amount]` | `browser_act` (`scroll`) | Default amount `400`. |
| `u "<url>"` | `browser_act` (`navigate`) | Navigates active tab. |
| `sh "<cmd>"` | `shell_exec` | Subject to `safety::guard_tool_call`. |
| `b <tab_id>` | `browser_tabs` (`switch`) | Switches active browser tab. |
| `esc` / `enter` / `tab` | `browser_act` (`press_key`) | Zero-argument key shortcuts. |

## Dependency & Security Pinning

- Phase 1 uses only `serde` and `serde_json` to keep compile times, binary size, and attack surface minimal.
- Phase 2 MCP transport MUST pin **`rmcp = { version = "3.17.0", default-features = false }`** (with explicit minimal features only) to avoid `RUSTSEC-2026-0543`.
- Local LLM endpoints should **never** point the L2 fast layer at reasoning-enabled or domain-LoRA-tuned models.

## Crate Boundaries

- `crates/audio-stt`: Model path resolution (`JARVIS_MODELS_DIR`), VAD endpointing state machine, `SttBackend` trait, `sherpa-onnx-cli` command builder.
- `crates/hotkey-abort`: Push-to-talk event handling and double-Esc `AbortLatch` kill switch (default 450ms window).
- `crates/context-router-mcp`: L1 reflex router, L2 RIL parser/compiler/streamer, L3 escalation & `batch` envelope builder, `safety` destructive-command guard, env-driven `McpEndpointConfig`.
- `crates/hud-overlay`: State machine, latency telemetry struct, and `HudSink` rendering trait.
