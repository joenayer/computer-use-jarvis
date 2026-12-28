use computer_use_jarvis::live_session::{LiveSessionConfig, LiveVoicePipeline};
use computer_use_jarvis::orchestrator::{
    JarvisOrchestrator, OrchestratorConfig, OrchestratorOutcome,
};
use jarvis_audio_stt::capture::{
    AudioCaptureConfig, AudioCaptureError, MAX_CAPTURE_BUFFER_SAMPLES, PcmFrame,
    ResamplingPcmCapture, ScriptedMicSource, TARGET_SAMPLE_RATE_HZ, detect_default_input_backend,
};
use jarvis_audio_stt::streaming_stt::{
    SherpaCliSttBackend, StreamingSttConfig, StreamingSttSession, encode_wav_pcm16_mono,
};
use jarvis_audio_stt::{
    MockSttBackend, ModelPaths, ModelProfile, SttBackend, TranscriptEvent, VadEndpointer,
};
use jarvis_context_router_mcp::McpToolCall;
use jarvis_context_router_mcp::mcp_client::{McpError, McpToolOutput, McpTransport};
use jarvis_context_router_mcp::verifier::{PostActionVerdict, UiFrameSnapshot};
use jarvis_hotkey_abort::global_hotkey::{
    GlobalHotkeyRouter, HotkeyBinding, HotkeyError, KeyCode, Modifier, OsHotkeyDriver, RawKeyEvent,
    VirtualHotkeyDriver, detect_hotkey_backend,
};
use jarvis_hotkey_abort::{AbortLatch, HotkeyEvent};
use jarvis_hud_overlay::dodge::{DodgeOutcome, HudAnchor, HudLayout, ScreenRect};
use jarvis_hud_overlay::surface::{
    DpiScale, HudOverlaySurface, MAX_HUD_HISTORY, MAX_HUD_LINE_CHARS, ManagedHudOverlay,
    detect_overlay_platform, sanitize_hud_text,
};
use jarvis_hud_overlay::{HudSink, HudState};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct SequenceSttBackend {
    outputs: VecDeque<String>,
}

impl SequenceSttBackend {
    fn new(outputs: &[&str]) -> Self {
        Self {
            outputs: outputs.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

impl SttBackend for SequenceSttBackend {
    fn profile(&self) -> ModelProfile {
        ModelProfile::MoonshineBaseEnInt8
    }

    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String> {
        if pcm_i16.is_empty() {
            return Ok(TranscriptEvent::Cancelled);
        }
        let next = self
            .outputs
            .pop_front()
            .unwrap_or_else(|| "scroll down".to_string());
        Ok(TranscriptEvent::Final(next))
    }
}

struct RecordingMockTransport {
    calls: Arc<AtomicUsize>,
}

impl McpTransport for RecordingMockTransport {
    fn list_tools<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, McpError>> + Send + 'a>> {
        Box::pin(async { Ok(vec!["browser_act".to_string()]) })
    }

    fn call_tool_raw(
        &self,
        call: &McpToolCall,
    ) -> Pin<Box<dyn Future<Output = Result<McpToolOutput, McpError>> + Send + '_>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let summary = format!("ok:{}", call.tool);
        Box::pin(async move {
            Ok(McpToolOutput {
                text: summary,
                is_error: false,
            })
        })
    }
}

#[test]
fn pcm_resampler_downmixes_clamps_non_finite_and_bounds_buffer() {
    assert!(AudioCaptureConfig::new(0, 1, 20, 16_000).is_err());
    assert!(AudioCaptureConfig::new(48_000, 0, 20, 16_000).is_err());
    assert!(AudioCaptureConfig::new(48_000, 1, 20, MAX_CAPTURE_BUFFER_SAMPLES + 1).is_err());

    // 48 kHz stereo -> 16 kHz mono, 20ms frame = 320 output samples (960 stereo pairs = 1920 floats)
    let cfg = AudioCaptureConfig::new(48_000, 2, 20, 640).expect("valid config");
    let mut capture = ResamplingPcmCapture::new(cfg);

    let mut stereo = vec![0.5_f32; 1920];
    stereo[0] = f32::NAN;
    stereo[1] = f32::INFINITY;
    stereo[2] = f32::NEG_INFINITY;
    stereo[3] = 2.5;
    stereo[4] = -2.5;

    let frames = capture
        .push_interleaved_f32(&stereo)
        .expect("resampling succeeds");
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
    assert_eq!(frames[0].samples.len(), 320);
    assert!(frames[0].rms_energy > 0.1 && frames[0].rms_energy <= 1.0);

    // Second frame fills max_samples (640), third overflows atomically without mutating count
    let _ = capture.push_interleaved_f32(&stereo).expect("fits cap");
    assert_eq!(capture.total_emitted_samples(), 640);
    let err = capture
        .push_interleaved_f32(&stereo)
        .expect_err("must reject overflow");
    assert_eq!(err, AudioCaptureError::BufferOverflow);
    assert_eq!(capture.total_emitted_samples(), 640);

    // i16::MIN round-trips symmetrically at 16 kHz mono
    let cfg_16k = AudioCaptureConfig::new(16_000, 1, 20, 640).expect("16k cfg");
    let mut cap_16k = ResamplingPcmCapture::new(cfg_16k);
    let min_frames = cap_16k
        .push_interleaved_i16(&[i16::MIN; 320])
        .expect("i16::MIN round-trip");
    assert_eq!(min_frames[0].samples[0], i16::MIN);

    // Non-integer 44.1 kHz -> 16 kHz multi-chunk cross-boundary interpolation stays continuous
    let cfg_44k = AudioCaptureConfig::new(44_100, 1, 20, 16_000).expect("44.1k cfg");
    let mut cap_44k = ResamplingPcmCapture::new(cfg_44k);
    let mut total_out = 0usize;
    for _ in 0..4 {
        let emitted = cap_44k
            .push_interleaved_f32(&vec![0.25_f32; 441])
            .expect("44.1k chunk");
        total_out += emitted.iter().map(|f| f.samples.len()).sum::<usize>();
        for f in emitted {
            assert!(f.samples.iter().all(|&s| (s - 8192).abs() <= 2));
        }
    }
    assert!(total_out >= 320);

    let _backend = detect_default_input_backend();
}

#[test]
fn streaming_stt_emits_partials_tracks_stability_flushes_on_eos_overflow_and_aborts() {
    let backend = SequenceSttBackend::new(&["scroll", "scroll down", "scroll down", "scroll down"]);
    let vad = VadEndpointer::new(0.2, 2);
    let cfg = StreamingSttConfig {
        frame_ms: 20,
        partial_stride_frames: 1,
        max_utterance_samples: 16_000 * 5,
    };
    let mut session = StreamingSttSession::new(backend, vad, cfg).expect("valid session");

    let speech = PcmFrame::from_mono_i16(vec![16_000; 320], TARGET_SAMPLE_RATE_HZ);
    let silence = PcmFrame::from_mono_i16(vec![0; 320], TARGET_SAMPLE_RATE_HZ);

    let c1 = session
        .push_frame(&speech, false)
        .expect("partial 1")
        .expect("emits partial 1");
    assert_eq!(c1.text, "scroll");
    assert!(!c1.is_final);
    assert_eq!(c1.stability_ms, 0);

    let c2 = session
        .push_frame(&speech, false)
        .expect("partial 2")
        .expect("emits partial 2");
    assert_eq!(c2.text, "scroll down");
    assert_eq!(c2.stability_ms, 0);

    let c3 = session
        .push_frame(&speech, false)
        .expect("partial 3")
        .expect("emits partial 3");
    assert_eq!(c3.text, "scroll down");
    assert!(c3.stability_ms >= 20);

    // 2 silence frames close utterance
    assert!(
        session
            .push_frame(&silence, false)
            .expect("sil 1")
            .is_none()
    );
    let final_chunk = session
        .push_frame(&silence, false)
        .expect("sil 2")
        .expect("final on EOS");
    assert!(final_chunk.is_final);
    assert_eq!(final_chunk.text, "scroll down");

    // Overflow flush preserves the triggering speech frame in the next utterance buffer
    let mut bounded = StreamingSttSession::new(
        SequenceSttBackend::new(&["first part", "second part"]),
        VadEndpointer::new(0.2, 2),
        StreamingSttConfig {
            frame_ms: 20,
            partial_stride_frames: 10,
            max_utterance_samples: 640,
        },
    )
    .expect("bounded session");
    let oversized = PcmFrame::from_mono_i16(vec![16_000; 641], TARGET_SAMPLE_RATE_HZ);
    assert!(bounded.push_frame(&oversized, false).is_err());
    assert!(bounded.push_frame(&speech, false).expect("f1").is_none());
    assert!(bounded.push_frame(&speech, false).expect("f2").is_none());
    let flushed = bounded
        .push_frame(&speech, false)
        .expect("overflow flush")
        .expect("flushed first utterance");
    assert!(flushed.is_final);
    assert_eq!(flushed.text, "first part");
    assert_eq!(bounded.buffered_samples(), 320);

    // Aborted frame clears buffer and yields None
    assert!(
        bounded
            .push_frame(&speech, true)
            .expect("aborted")
            .is_none()
    );
    assert_eq!(bounded.buffered_samples(), 0);
    assert!(bounded.flush(true).expect("aborted flush").is_none());
}

#[test]
fn wav_encoder_and_sherpa_cli_backend_validate_paths_and_format_riff() {
    let samples = [0_i16, 16_384, -16_384];
    let wav = encode_wav_pcm16_mono(&samples, TARGET_SAMPLE_RATE_HZ).expect("wav encode");
    assert_eq!(wav.len(), 44 + samples.len() * 2);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        16_000
    );
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 6);

    // Missing model directory fails closed before spawning any subprocess
    let paths = ModelPaths::from_dir(
        "/nonexistent-jarvis-models-dir",
        ModelProfile::MoonshineBaseEnInt8,
    );
    let mut sherpa = SherpaCliSttBackend::new("sherpa-onnx-cli", paths, Duration::from_secs(5));
    let err = sherpa
        .transcribe_pcm(&samples)
        .expect_err("missing model dir must fail closed");
    assert!(err.to_lowercase().contains("model"));

    // Existing model_dir but missing vad_model file also fails closed
    let existing_dir = std::env::temp_dir();
    let missing_vad = ModelPaths {
        models_dir: existing_dir.clone(),
        profile: ModelProfile::MoonshineBaseEnInt8,
        model_dir: existing_dir.clone(),
        vad_model: existing_dir.join("definitely-missing-silero-vad-jarvis.onnx"),
    };
    let mut sherpa_vad =
        SherpaCliSttBackend::new("sherpa-onnx-cli", missing_vad, Duration::from_secs(5));
    let vad_err = sherpa_vad
        .transcribe_pcm(&samples)
        .expect_err("missing vad_model must fail closed");
    assert!(vad_err.to_lowercase().contains("vad"));
}

#[test]
fn global_hotkey_router_parses_chords_debounces_repeats_and_always_aborts_on_double_esc() {
    let binding = HotkeyBinding::parse("ctrl+CTRL+space").expect("valid chord");
    assert_eq!(binding.modifiers, vec![Modifier::Ctrl]);
    assert_eq!(binding.key, KeyCode::Space);

    assert_eq!(
        HotkeyBinding::parse("Escape").unwrap_err(),
        HotkeyError::ReservedAbortKey
    );
    assert!(HotkeyBinding::parse("").is_err());

    let mut router = GlobalHotkeyRouter::new(binding, AbortLatch::default());
    let signal = router.abort_signal();
    let t0 = Instant::now();

    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![Modifier::Ctrl],
            pressed: true,
            is_repeat: false,
            at: t0,
        }),
        Some(HotkeyEvent::PushToTalkDown)
    );
    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![Modifier::Ctrl],
            pressed: true,
            is_repeat: true,
            at: t0 + Duration::from_millis(30),
        }),
        None
    );

    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Escape,
            modifiers: vec![Modifier::Shift],
            pressed: true,
            is_repeat: false,
            at: t0 + Duration::from_millis(50),
        }),
        Some(HotkeyEvent::EscPressed)
    );
    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Escape,
            modifiers: vec![Modifier::Shift],
            pressed: true,
            is_repeat: true,
            at: t0 + Duration::from_millis(90),
        }),
        None
    );
    assert!(!signal.is_aborted());

    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Escape,
            modifiers: vec![Modifier::Shift],
            pressed: true,
            is_repeat: false,
            at: t0 + Duration::from_millis(140),
        }),
        Some(HotkeyEvent::AbortTriggered)
    );
    assert!(signal.is_aborted());

    router.process_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: true,
        is_repeat: false,
        at: t0 + Duration::from_millis(500),
    });
    assert_eq!(
        router.process_raw(RawKeyEvent {
            key: KeyCode::Space,
            modifiers: vec![],
            pressed: false,
            is_repeat: false,
            at: t0 + Duration::from_millis(650),
        }),
        Some(HotkeyEvent::PushToTalkUp)
    );

    let _platform = detect_hotkey_backend();
}

#[test]
fn managed_hud_overlay_sanitizes_ansi_c1_bidi_scales_dpi_and_restores_anchor() {
    assert!(DpiScale::new(f32::NAN).is_err());
    assert!(DpiScale::new(0.0).is_err());
    assert!(DpiScale::new(8.0).is_err());
    let dpi = DpiScale::new(2.0).expect("valid 2x DPI");

    // 7-bit CSI, 8-bit C1 CSI/OSC, 7-bit DCS/charset, BiDi RLO/LRI, and zero-width chars
    let dirty = "Bank\x1b[31m\u{009B}2J\u{009D}0;evil\u{009C}\x1bPdcs\x1b\\\x1b(B\u{202E}spoof\u{2066}\u{200B}\r\nAlert\x07";
    let sanitized = sanitize_hud_text(dirty);
    assert!(!sanitized.contains('\x1b'));
    assert!(!sanitized.contains('\u{009B}'));
    assert!(!sanitized.contains('\u{009D}'));
    assert!(!sanitized.contains("evil"));
    assert!(!sanitized.contains("dcs"));
    assert!(!sanitized.contains('\u{202E}'));
    assert!(!sanitized.contains('\u{2066}'));
    assert!(!sanitized.contains('\u{200B}'));
    assert!(sanitized.contains("Bank"));
    assert!(sanitized.contains("Alert"));

    // Bounded length cap prevents unbounded memory in history frames
    let huge = "A".repeat(MAX_HUD_LINE_CHARS + 200);
    assert_eq!(sanitize_hud_text(&huge).chars().count(), MAX_HUD_LINE_CHARS);

    let layout = HudLayout::new(
        ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        320,
        48,
        16,
        HudAnchor::TopCenter,
    );
    let mut overlay = ManagedHudOverlay::new(layout, dpi);
    assert_eq!(overlay.current_frame().rect.width, 640);
    assert_eq!(overlay.current_frame().rect.height, 96);

    overlay.render(
        &HudState::Routing {
            transcript: "open \x1b[2Jevil".to_string(),
        },
        None,
    );
    assert!(!overlay.current_frame().rendered_line.contains('\x1b'));

    // apply_dodge updates both visibility/anchor AND frame.state
    overlay.apply_dodge(DodgeOutcome::TemporarilyHidden {
        restore_anchor: HudAnchor::TopCenter,
    });
    assert!(!overlay.current_frame().visible);
    assert_eq!(overlay.current_frame().state, HudState::TemporarilyHidden);

    overlay.restore_anchor();
    assert!(overlay.current_frame().visible);
    assert_eq!(overlay.current_frame().anchor, HudAnchor::TopCenter);
    assert_eq!(overlay.current_frame().state, HudState::Idle);

    for i in 0..(MAX_HUD_HISTORY + 10) {
        overlay.render(
            &HudState::Routing {
                transcript: format!("cmd {i}"),
            },
            None,
        );
    }
    assert_eq!(overlay.history().len(), MAX_HUD_HISTORY);

    let _platform = detect_overlay_platform();
}

#[tokio::test]
async fn live_voice_pipeline_wires_hotkey_audio_stt_orchestrator_and_hud_end_to_end() {
    assert!(LiveSessionConfig::new(0, 10).is_err());
    assert!(LiveSessionConfig::new(10, 0).is_err());
    let session_cfg = LiveSessionConfig::new(64, 256).expect("valid session config");

    let calls = Arc::new(AtomicUsize::new(0));
    let transport = RecordingMockTransport {
        calls: Arc::clone(&calls),
    };

    let ptt = HotkeyBinding::parse("Ctrl+Space").expect("ptt");
    let t0 = Instant::now();
    let mut driver = VirtualHotkeyDriver::new();
    driver.register(&ptt).expect("register");
    driver.push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: true,
        is_repeat: false,
        at: t0,
    });
    driver.push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: false,
        is_repeat: false,
        at: t0 + Duration::from_millis(80),
    });

    let capture_cfg = AudioCaptureConfig::new(16_000, 1, 20, 16_000 * 5).expect("cfg");
    let speech = PcmFrame::from_mono_i16(vec![16_000; 320], TARGET_SAMPLE_RATE_HZ);
    let silence = PcmFrame::from_mono_i16(vec![0; 320], TARGET_SAMPLE_RATE_HZ);
    let mic = ScriptedMicSource::new(
        "virtual-mic",
        capture_cfg,
        vec![speech.clone(), speech, silence.clone(), silence],
    );

    let stt = StreamingSttSession::new(
        MockSttBackend::new(ModelProfile::MoonshineBaseEnInt8, "scroll down"),
        VadEndpointer::new(0.2, 2),
        StreamingSttConfig::default(),
    )
    .expect("stt");

    let layout = HudLayout::new(
        ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        320,
        48,
        16,
        HudAnchor::TopCenter,
    );
    let hud = ManagedHudOverlay::new(layout, DpiScale::default());
    let orch = JarvisOrchestrator::new(transport, hud, OrchestratorConfig::default());

    let mut pipeline = LiveVoicePipeline::new(
        driver,
        GlobalHotkeyRouter::new(ptt, AbortLatch::default()),
        mic,
        stt,
        orch,
        session_cfg,
    );

    let live_after = UiFrameSnapshot {
        frame_seq: 99,
        captured_at_ms: 1025,
        active_window: "Chrome".to_string(),
        active_tab_id: None,
        url: None,
        dom_hash: "scrolled-dom-v2".to_string(),
    };
    let outcome = pipeline
        .step_turn("Chrome", "[1] button \"Next\"", 1000, || live_after.clone())
        .await
        .expect("turn outcome");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(matches!(
        outcome,
        OrchestratorOutcome::Executed {
            post_verdict: Some(PostActionVerdict::VerifiedChanged),
            ..
        }
    ));
    assert!(pipeline.hud().current_frame().visible);

    // Double-Esc followed by a queued PTT-down in the same burst: trailing PTT-down
    // must be discarded so the abort latch stays tripped instead of silently resetting!
    let calls_before = calls.load(Ordering::SeqCst);
    pipeline.hotkey_driver_mut().push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: true,
        is_repeat: false,
        at: t0 + Duration::from_secs(2),
    });
    pipeline.hotkey_driver_mut().push_raw(RawKeyEvent {
        key: KeyCode::Escape,
        modifiers: vec![],
        pressed: true,
        is_repeat: false,
        at: t0 + Duration::from_millis(2050),
    });
    pipeline.hotkey_driver_mut().push_raw(RawKeyEvent {
        key: KeyCode::Escape,
        modifiers: vec![],
        pressed: true,
        is_repeat: false,
        at: t0 + Duration::from_millis(2150),
    });
    pipeline.hotkey_driver_mut().push_raw(RawKeyEvent {
        key: KeyCode::Space,
        modifiers: vec![Modifier::Ctrl],
        pressed: true,
        is_repeat: false,
        at: t0 + Duration::from_millis(2160),
    });
    let aborted = pipeline
        .step_turn("Chrome", "[1] button \"Next\"", 2000, || live_after.clone())
        .await
        .expect("aborted turn");
    assert_eq!(calls.load(Ordering::SeqCst), calls_before);
    assert!(matches!(aborted, OrchestratorOutcome::Aborted { .. }));
    assert!(matches!(
        pipeline.hud().current_frame().state,
        HudState::Stopped { .. }
    ));

    // Next turn with no fresh PTT must STILL see aborted latch (queued PTT was discarded)
    let still_aborted = pipeline
        .step_turn("Chrome", "[1] button \"Next\"", 2500, || live_after.clone())
        .await
        .expect("still aborted");
    assert!(matches!(still_aborted, OrchestratorOutcome::Aborted { .. }));
    assert_eq!(calls.load(Ordering::SeqCst), calls_before);
}
