use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{JarvisOrchestrator, OrchestratorConfig};
use jarvis_audio_stt::capture::{
    AudioCaptureConfig, ResamplingPcmCapture, ScriptedMicSource, TARGET_SAMPLE_RATE_HZ,
};
use jarvis_audio_stt::streaming_stt::{
    SherpaCliSttBackend, StreamingSttConfig, StreamingSttSession,
};
use jarvis_audio_stt::{MockSttBackend, ModelPaths, ModelProfile, SttBackend, VadEndpointer};
use jarvis_context_router_mcp::grounding::VisibleControl;
use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveClient, L2LiveError};
use jarvis_context_router_mcp::l2_stream::L2StreamEvent;
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::{McpEndpointConfig, McpToolCall};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, KeyCode, RawKeyEvent, VirtualHotkeyDriver,
};
use jarvis_hotkey_abort::{AbortSignal, HotkeyEvent, SharedAbortLatch};
use jarvis_hud_overlay::surface::{DpiScale, ManagedHudOverlay};
use std::f32::consts::PI;
use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct NoopTransport;

impl McpTransport for NoopTransport {
    fn list_tools(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + '_>> {
        Box::pin(async { Ok(vec!["browser_act".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        let tool = call.tool.clone();
        Box::pin(async move {
            Ok(McpToolOutput {
                text: format!("ok:{tool}"),
                is_error: false,
            })
        })
    }
}

async fn spawn_mock_http_server(
    response_bytes: Vec<u8>,
    chunk_size: usize,
    chunk_delay_ms: u64,
) -> (String, tokio::sync::oneshot::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback mock server");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = tokio::sync::oneshot::channel();

    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = vec![0u8; 8192];
            let n = stream.read(&mut req_buf).await.unwrap_or(0);
            let req_str = String::from_utf8_lossy(&req_buf[..n]).to_string();
            let _ = tx.send(req_str);

            for chunk in response_bytes.chunks(chunk_size.max(1)) {
                if stream.write_all(chunk).await.is_err() {
                    break;
                }
                let _ = stream.flush().await;
                if chunk_delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(chunk_delay_ms)).await;
                }
            }
            let _ = stream.shutdown().await;
        }
    });

    (format!("http://{addr}/v1/chat/completions"), rx)
}

#[tokio::test]
async fn l2_live_client_streams_sse_ril_with_redaction_and_dns_pinning() {
    let sse_body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"t 4 \\\"hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo world\\\"\\n\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"c 7\\n\"}}]}\n\n",
        "data: [DONE]\n\n"
    );
    let http_resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse_body}"
    );
    let (url, req_rx) = spawn_mock_http_server(http_resp.into_bytes(), 19, 0).await;

    let cfg = L2ClientConfig::new(&url, "qwen3.5-9b-instruct")
        .expect("valid L2 config")
        .with_api_key("test-l2-secret-key-999")
        .expect("valid API key");

    let client = L2LiveClient::connect(cfg).await.expect("connect pinned L2");
    let controls = vec![
        VisibleControl {
            index: 4,
            role: Some("textbox".to_string()),
            label: "Search".to_string(),
            nearby_text: Some("Header search".to_string()),
        },
        VisibleControl {
            index: 7,
            role: Some("button".to_string()),
            label: "Submit".to_string(),
            nearby_text: Some("Search form".to_string()),
        },
    ];
    let abort = AbortSignal::new();
    let mut streamed = Vec::new();

    let events = client
        .stream_ril_with_callback(
            "type hello world and search",
            "[4] textbox \"Search\"\n[5] password \"Password\" value=\"super-secret-pw\"\n[7] button \"Submit\"",
            &controls,
            &[],
            &abort,
            |ev| streamed.push(ev.clone()),
        )
        .await
        .expect("stream succeeds");

    assert_eq!(events, streamed);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, L2StreamEvent::TypingDelta { index: 4, .. })),
        "expected incremental TypingDelta, got {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            L2StreamEvent::CompiledCall { call, .. }
                if call.tool == "browser_act"
                    && call.arguments["action"] == "fill"
                    && call.arguments["value"] == "hello world"
        )),
        "expected compiled type call, got {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            L2StreamEvent::CompiledCall { call, .. }
                if call.tool == "browser_act" && call.arguments["action"] == "click" && call.arguments["index"] == 7
        )),
        "expected compiled click call, got {events:?}"
    );
    assert!(matches!(events.last(), Some(L2StreamEvent::Done)));

    let raw_req = req_rx.await.expect("captured HTTP request");
    assert!(
        raw_req.contains("authorization: Bearer test-l2-secret-key-999")
            || raw_req.contains("Authorization: Bearer test-l2-secret-key-999"),
        "expected Bearer header in request: {raw_req}"
    );
    assert!(
        !raw_req.contains("super-secret-pw"),
        "raw password must be redacted before leaving host: {raw_req}"
    );
    assert!(raw_req.contains("<untrusted_snapshot>"));
}

#[tokio::test]
async fn l2_live_client_rejects_ssrf_redirects_bad_keys_oversized_streams_and_honors_abort() {
    assert!(
        L2ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "m")
            .unwrap()
            .with_api_key("Bearer bad")
            .is_err()
    );
    assert!(
        L2ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "m")
            .unwrap()
            .with_api_key("bad\r\nX-Injected: 1")
            .is_err()
    );

    let ssrf_cfg = L2ClientConfig::new("https://169.254.169.254/v1/chat/completions", "m").unwrap();
    assert!(L2LiveClient::connect(ssrf_cfg).await.is_err());

    let redir_resp =
        b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest\r\nContent-Length: 0\r\n\r\n"
            .to_vec();
    let (redir_url, _rx) = spawn_mock_http_server(redir_resp, 64, 0).await;
    let redir_client = L2LiveClient::connect(L2ClientConfig::new(&redir_url, "m").unwrap())
        .await
        .expect("connect loopback");
    let abort = AbortSignal::new();
    let err = redir_client
        .stream_ril_events("scroll down", "", &[], &[], &abort)
        .await
        .expect_err("302 must be rejected");
    assert!(matches!(err, L2LiveError::HttpStatus(302, _)));

    let huge_payload = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {}\n\n",
        "x".repeat(4096)
    );
    let (huge_url, _rx2) = spawn_mock_http_server(huge_payload.into_bytes(), 256, 0).await;
    let mut small_cfg = L2ClientConfig::new(&huge_url, "m").unwrap();
    small_cfg.max_sse_bytes = 512;
    let small_client = L2LiveClient::connect(small_cfg)
        .await
        .expect("connect loopback");
    let err = small_client
        .stream_ril_events("scroll down", "", &[], &[], &abort)
        .await
        .expect_err("oversized stream must fail closed");
    assert!(matches!(err, L2LiveError::StreamTooLarge { .. }));

    abort.trigger();
    let err = small_client
        .stream_ril_events("scroll down", "", &[], &[], &abort)
        .await
        .expect_err("aborted signal must short-circuit");
    assert!(matches!(err, L2LiveError::Aborted));
}

#[test]
fn l2_config_debug_and_serialize_never_leak_api_key() {
    let secret = "sk-live-secret-token-xyz";
    let cfg = L2ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "m")
        .unwrap()
        .with_api_key(secret)
        .unwrap();
    let dbg = format!("{cfg:?}");
    let json = serde_json::to_string(&cfg).expect("serialize L2ClientConfig");
    assert!(!dbg.contains(secret));
    assert!(dbg.contains("[REDACTED]"));
    assert!(!json.contains(secret));

    let mcp_cfg = McpEndpointConfig {
        mcp_url: Some("http://127.0.0.1:8080/mcp".to_string()),
        mcp_auth_token: Some("mcp-secret".to_string()),
        l2_endpoint: Some("http://127.0.0.1:8081/v1/chat/completions".to_string()),
        l2_api_key: Some(secret.to_string()),
        l2_model: "qwen3.5-9b-instruct".to_string(),
        l3_model: "gpt-6.3-astra-low".to_string(),
    };
    let mcp_dbg = format!("{mcp_cfg:?}");
    let mcp_json = serde_json::to_string(&mcp_cfg).expect("serialize McpEndpointConfig");
    assert!(!mcp_dbg.contains(secret));
    assert!(!mcp_json.contains(secret));
}

#[test]
fn shared_abort_latch_keeps_hotkey_router_and_orchestrator_in_sync() {
    let shared = SharedAbortLatch::new(Duration::from_millis(450));
    let ptt = HotkeyBinding::parse("Ctrl+Space").expect("parse binding");
    let mut router = GlobalHotkeyRouter::with_shared_latch(ptt.clone(), shared.clone());
    let orch_cfg = OrchestratorConfig::default();
    let orchestrator = JarvisOrchestrator::with_shared_abort_latch(
        NoopTransport,
        ManagedHudOverlay::new(orch_cfg.hud_layout, DpiScale::new(1.0).unwrap()),
        orch_cfg.clone(),
        shared.clone(),
    );

    let t0 = Instant::now();
    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Escape,
            modifiers: vec![],
            pressed: true,
            is_repeat: false,
            at: t0,
        }),
        Some(HotkeyEvent::EscPressed)
    );
    assert!(!orchestrator.abort_signal().is_aborted());

    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Escape,
            modifiers: vec![],
            pressed: true,
            is_repeat: false,
            at: t0 + Duration::from_millis(120),
        }),
        Some(HotkeyEvent::AbortTriggered)
    );
    assert!(orchestrator.abort_signal().is_aborted());

    // Wiring LiveVoicePipeline with a SharedAbortLatch keeps both ends synchronized
    // without double-counting a single Esc press as double-Esc.
    let shared2 = SharedAbortLatch::new(Duration::from_millis(450));
    let router2 = GlobalHotkeyRouter::with_shared_latch(ptt, shared2.clone());
    let orch2 = JarvisOrchestrator::with_shared_abort_latch(
        NoopTransport,
        ManagedHudOverlay::new(orch_cfg.hud_layout, DpiScale::new(1.0).unwrap()),
        orch_cfg,
        shared2,
    );
    let pipeline = LiveVoicePipeline::new(
        VirtualHotkeyDriver::new(),
        router2,
        ScriptedMicSource::new("test-mic", AudioCaptureConfig::default(), Vec::new()),
        StreamingSttSession::new(
            MockSttBackend::new(ModelProfile::MoonshineBaseEnInt8, "scroll down"),
            VadEndpointer::new(0.02, 2),
            StreamingSttConfig::default(),
        )
        .expect("construct streaming stt"),
        orch2,
        LiveSessionConfig::default(),
    );
    pipeline.abort_signal().trigger();
    assert!(pipeline.orchestrator().abort_signal().is_aborted());
}

#[test]
fn resampler_low_pass_filter_attenuates_high_frequency_aliasing_at_48khz() {
    let cfg = AudioCaptureConfig::new(48_000, 1, 20, 48_000).expect("48kHz mono config");

    // 1. Voice-band 1 kHz sine wave should pass with strong RMS amplitude.
    let mut cap_voice = ResamplingPcmCapture::new(cfg);
    let voice_48k: Vec<f32> = (0..4800)
        .map(|i| 0.8 * (2.0 * PI * 1_000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let voice_frames = cap_voice.push_interleaved_f32(&voice_48k).unwrap();
    let voice_out: Vec<i16> = voice_frames
        .into_iter()
        .flat_map(|f| f.samples.into_iter())
        .collect();
    let voice_rms = rms_i16(&voice_out[160..]);

    // 2. Out-of-band 20 kHz sine wave (above 8 kHz Nyquist of 16 kHz) would alias
    //    to 4 kHz without anti-aliasing; the Butterworth LPF must strongly attenuate it.
    let mut cap_alias = ResamplingPcmCapture::new(cfg);
    let alias_48k: Vec<f32> = (0..4800)
        .map(|i| 0.8 * (2.0 * PI * 20_000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let alias_frames = cap_alias.push_interleaved_f32(&alias_48k).unwrap();
    let alias_out: Vec<i16> = alias_frames
        .into_iter()
        .flat_map(|f| f.samples.into_iter())
        .collect();
    let alias_rms = rms_i16(&alias_out[160..]);

    assert!(
        voice_rms > 15_000.0,
        "1 kHz voice-band tone should pass cleanly, got rms={voice_rms}"
    );
    assert!(
        alias_rms < voice_rms * 0.15,
        "20 kHz out-of-band tone must be strongly attenuated (alias_rms={alias_rms}, voice_rms={voice_rms})"
    );

    // Atomic BufferOverflow leaves filter and pending buffer state untouched.
    let small_cfg =
        AudioCaptureConfig::new(48_000, 1, 20, TARGET_SAMPLE_RATE_HZ as usize / 10).unwrap();
    let mut cap_small = ResamplingPcmCapture::new(small_cfg);
    let ok_chunk = vec![0.25f32; 480];
    let _ = cap_small.push_interleaved_f32(&ok_chunk).unwrap();
    let before_pending = cap_small.pending_samples();
    let huge_chunk = vec![0.9f32; 48_000];
    assert!(cap_small.push_interleaved_f32(&huge_chunk).is_err());
    assert_eq!(cap_small.pending_samples(), before_pending);
}

fn rms_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

#[test]
fn sherpa_cli_backend_drains_large_stdout_without_deadlock_and_kills_on_timeout() {
    let temp_root =
        std::env::temp_dir().join(format!("jarvis-slice7-stt-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_root);
    let model_dir = temp_root.join("model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    let vad_file = temp_root.join("silero_vad.onnx");
    std::fs::write(&vad_file, b"mock-vad").expect("write vad file");

    let paths = ModelPaths {
        profile: ModelProfile::MoonshineBaseEnInt8,
        models_dir: temp_root.clone(),
        model_dir,
        vad_model: vad_file,
    };

    #[cfg(unix)]
    let (flood_bin, slow_bin) = {
        use std::os::unix::fs::PermissionsExt;
        let flood = temp_root.join("mock-flood.sh");
        std::fs::write(
            &flood,
            "#!/bin/sh\nawk 'BEGIN { for (i=0; i<1200; i++) printf \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\" }'\n",
        )
        .expect("write flood script");
        std::fs::set_permissions(&flood, std::fs::Permissions::from_mode(0o755)).unwrap();

        let slow = temp_root.join("mock-slow.sh");
        std::fs::write(&slow, "#!/bin/sh\nexec sleep 5\n").expect("write slow script");
        std::fs::set_permissions(&slow, std::fs::Permissions::from_mode(0o755)).unwrap();
        (flood, slow)
    };

    #[cfg(windows)]
    let (flood_bin, slow_bin) = {
        let flood = temp_root.join("mock-flood.cmd");
        std::fs::write(
            &flood,
            "@echo off\r\npowershell -NoProfile -Command \"[Console]::Out.Write(('A' * 75000))\"\r\n",
        )
        .expect("write flood cmd");
        let slow = temp_root.join("mock-slow.cmd");
        std::fs::write(
            &slow,
            "@echo off\r\npowershell -NoProfile -Command \"Start-Sleep -Seconds 5\"\r\n",
        )
        .expect("write slow cmd");
        (flood, slow)
    };

    let pcm = vec![1200i16; 320];

    let mut flood_backend =
        SherpaCliSttBackend::new(flood_bin, paths.clone(), Duration::from_secs(5));
    let start = Instant::now();
    let err = flood_backend
        .transcribe_pcm(&pcm)
        .expect_err("oversized stdout must fail closed");
    assert!(
        err.to_lowercase().contains("max size") || err.to_lowercase().contains("exceeded"),
        "expected oversized stdout error (not timeout), got: {err}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(4),
        "stdout drain should finish well before timeout"
    );

    let mut slow_backend = SherpaCliSttBackend::new(slow_bin, paths, Duration::from_millis(150));
    let err = slow_backend
        .transcribe_pcm(&pcm)
        .expect_err("slow child must time out");
    assert!(
        err.to_lowercase().contains("timed out"),
        "expected timeout error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&temp_root);
}
