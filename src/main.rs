use jarvis_audio_stt::{ModelPaths, ModelProfile};
use jarvis_context_router_mcp::{McpEndpointConfig, RouteDecision, route_input};
use jarvis_hud_overlay::{ConsoleHudSink, HudSink, HudState, LatencyTelemetry};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        println!("computer-use-jarvis v{}", env!("CARGO_PKG_VERSION"));
        println!("Usage: computer-use-jarvis --demo <utterance or RIL command>");
        println!("       computer-use-jarvis --doctor");
        return;
    }

    if args[0] == "--doctor" {
        let cfg = McpEndpointConfig::from_env();
        let models = ModelPaths::from_env(ModelProfile::MoonshineBaseEnInt8);
        println!(
            "mcp_url={}",
            cfg.mcp_url.as_deref().unwrap_or("<unset: JARVIS_MCP_URL>")
        );
        println!(
            "l2_endpoint={}",
            cfg.l2_endpoint
                .as_deref()
                .unwrap_or("<unset: JARVIS_L2_ENDPOINT>")
        );
        println!(
            "models_dir={}",
            models
                .as_ref()
                .map(|m| m.models_dir.display().to_string())
                .unwrap_or_else(|| "<unset: JARVIS_MODELS_DIR>".to_string())
        );
        return;
    }

    let input = if args[0] == "--demo" {
        args[1..].join(" ")
    } else {
        args.join(" ")
    };

    let start = Instant::now();
    let decision = route_input(&input, None);
    let elapsed_ms = u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX);

    let mut sink = ConsoleHudSink::default();
    let (state, telemetry) = match &decision {
        RouteDecision::L1Reflex { tool_call } => (
            HudState::Executing {
                layer: "L1".to_string(),
                summary: tool_call.tool.clone(),
            },
            LatencyTelemetry {
                l1_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
        RouteDecision::L2Ril { tool_call, .. } => (
            HudState::Executing {
                layer: "L2".to_string(),
                summary: tool_call.tool.clone(),
            },
            LatencyTelemetry {
                l2_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
        RouteDecision::L3Escalate { model, .. } => (
            HudState::Executing {
                layer: "L3".to_string(),
                summary: format!("escalate({model})"),
            },
            LatencyTelemetry {
                l3_ms: elapsed_ms,
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
        RouteDecision::Blocked { reason } => (
            HudState::Blocked {
                reason: reason.clone(),
            },
            LatencyTelemetry {
                total_ms: elapsed_ms,
                ..LatencyTelemetry::default()
            },
        ),
    };

    sink.render(&state, Some(&telemetry));
    if let Some(line) = sink.last_line {
        println!("{line}");
    }
    if let Ok(json) = serde_json::to_string_pretty(&decision) {
        println!("{json}");
    }
}
