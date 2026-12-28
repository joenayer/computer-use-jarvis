//! Local speech-to-text (STT) and VAD configuration, endpointing state machine,
//! and pluggable backend traits for `computer-use-jarvis`.

pub mod capture;
pub mod native_mic;
pub mod streaming_stt;

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Supported local STT model profiles backed by `sherpa-onnx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelProfile {
    /// Fast English INT8 model tuned for low-latency voice commands.
    MoonshineBaseEnInt8,
    /// Higher-accuracy NeMo Parakeet TDT 0.6B v2 INT8 model.
    ParakeetV2Int8,
}

impl ModelProfile {
    /// Expected subdirectory name under the configured models directory.
    #[must_use]
    pub const fn dir_name(self) -> &'static str {
        match self {
            Self::MoonshineBaseEnInt8 => "moonshine-base-en-int8",
            Self::ParakeetV2Int8 => "parakeet-v2-int8",
        }
    }
}

/// Resolved filesystem paths for local STT and Silero VAD assets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPaths {
    pub models_dir: PathBuf,
    pub profile: ModelProfile,
    pub model_dir: PathBuf,
    pub vad_model: PathBuf,
}

impl ModelPaths {
    /// Build model paths from a base directory and selected profile.
    #[must_use]
    pub fn from_dir(models_dir: impl AsRef<Path>, profile: ModelProfile) -> Self {
        let base = models_dir.as_ref().to_path_buf();
        let model_dir = base.join(profile.dir_name());
        let vad_model = base.join("silero_vad.onnx");
        Self {
            models_dir: base,
            profile,
            model_dir,
            vad_model,
        }
    }

    /// Resolve paths from `JARVIS_MODELS_DIR` if set.
    #[must_use]
    pub fn from_env(profile: ModelProfile) -> Option<Self> {
        let dir = std::env::var_os("JARVIS_MODELS_DIR")?;
        Some(Self::from_dir(dir, profile))
    }

    /// Build command-line arguments for invoking `sherpa-onnx-cli` offline on a WAV file.
    #[must_use]
    pub fn sherpa_cli_args(&self, wav_path: &Path) -> Vec<String> {
        vec![
            "offline".to_string(),
            format!("--model-dir={}", self.model_dir.display()),
            format!("--vad-model={}", self.vad_model.display()),
            wav_path.display().to_string(),
        ]
    }
}

/// Voice activity detector (VAD) state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VadState {
    Silence,
    Speech,
}

/// Simple hysteresis endpointing state machine driven by energy frames.
#[derive(Debug, Clone)]
pub struct VadEndpointer {
    speech_threshold: f32,
    min_silence_frames: usize,
    state: VadState,
    silence_frames: usize,
}

impl VadEndpointer {
    #[must_use]
    pub const fn new(speech_threshold: f32, min_silence_frames: usize) -> Self {
        Self {
            speech_threshold,
            min_silence_frames,
            state: VadState::Silence,
            silence_frames: 0,
        }
    }

    /// Current detector state.
    #[must_use]
    pub const fn state(&self) -> VadState {
        self.state
    }

    /// Consecutive trailing silence frames observed while in [`VadState::Speech`].
    #[must_use]
    pub const fn silence_frames(&self) -> usize {
        self.silence_frames
    }

    /// Process a single normalized frame energy in `[0.0, 1.0]`.
    /// Returns `true` on the frame that closes an utterance (end-of-speech).
    pub fn push_energy(&mut self, energy: f32) -> bool {
        let active = energy >= self.speech_threshold;
        match self.state {
            VadState::Silence => {
                if active {
                    self.state = VadState::Speech;
                    self.silence_frames = 0;
                }
                false
            }
            VadState::Speech => {
                if active {
                    self.silence_frames = 0;
                    false
                } else {
                    self.silence_frames += 1;
                    if self.silence_frames >= self.min_silence_frames {
                        self.state = VadState::Silence;
                        self.silence_frames = 0;
                        true
                    } else {
                        false
                    }
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.state = VadState::Silence;
        self.silence_frames = 0;
    }
}

/// Streaming transcript event emitted to the router and HUD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TranscriptEvent {
    Partial(String),
    Final(String),
    Cancelled,
}

/// Pluggable STT backend contract (PipeWire/WASAPI + sherpa-onnx in Phase 2).
pub trait SttBackend {
    fn profile(&self) -> ModelProfile;
    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String>;
}

/// Deterministic mock backend for offline unit tests and CLI smoke tests.
#[derive(Debug, Clone)]
pub struct MockSttBackend {
    profile: ModelProfile,
    canned: String,
}

impl MockSttBackend {
    #[must_use]
    pub fn new(profile: ModelProfile, canned: impl Into<String>) -> Self {
        Self {
            profile,
            canned: canned.into(),
        }
    }
}

impl SttBackend for MockSttBackend {
    fn profile(&self) -> ModelProfile {
        self.profile
    }

    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String> {
        if pcm_i16.is_empty() {
            return Ok(TranscriptEvent::Cancelled);
        }
        Ok(TranscriptEvent::Final(self.canned.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_paths_resolve_expected_layout() {
        let paths = ModelPaths::from_dir("/opt/models", ModelProfile::MoonshineBaseEnInt8);
        assert_eq!(
            paths.model_dir,
            PathBuf::from("/opt/models/moonshine-base-en-int8")
        );
        assert_eq!(
            paths.vad_model,
            PathBuf::from("/opt/models/silero_vad.onnx")
        );
        let args = paths.sherpa_cli_args(Path::new("/tmp/utterance.wav"));
        assert_eq!(args[0], "offline");
        assert!(args[1].contains("moonshine-base-en-int8"));
        assert!(args[2].contains("silero_vad.onnx"));
    }

    #[test]
    fn vad_endpointer_closes_utterance_after_silence_window() {
        let mut vad = VadEndpointer::new(0.2, 3);
        assert!(!vad.push_energy(0.05));
        assert_eq!(vad.state(), VadState::Silence);

        assert!(!vad.push_energy(0.6));
        assert_eq!(vad.state(), VadState::Speech);

        assert!(!vad.push_energy(0.05));
        assert!(!vad.push_energy(0.05));
        assert!(vad.push_energy(0.05));
        assert_eq!(vad.state(), VadState::Silence);
    }

    #[test]
    fn mock_stt_returns_cancelled_for_empty_audio() {
        let mut stt = MockSttBackend::new(ModelProfile::ParakeetV2Int8, "close tab");
        assert_eq!(stt.transcribe_pcm(&[]), Ok(TranscriptEvent::Cancelled));
        assert_eq!(
            stt.transcribe_pcm(&[12, 34, 56]),
            Ok(TranscriptEvent::Final("close tab".to_string()))
        );
    }
}
