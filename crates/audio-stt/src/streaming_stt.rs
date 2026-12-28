//! Streaming STT session driver (VAD-gated partial/final transcript chunks with
//! stability tracking and instant abort cancellation) plus a hardened local
//! `sherpa-onnx-cli` subprocess adapter and pure-Rust RIFF/WAVE PCM16 encoder.

use crate::capture::{MAX_CAPTURE_BUFFER_SAMPLES, PcmFrame, TARGET_SAMPLE_RATE_HZ};
use crate::{ModelPaths, ModelProfile, SttBackend, TranscriptEvent, VadEndpointer, VadState};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::RandomState;
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Maximum stdout bytes accepted from a local STT subprocess (64 KiB).
pub const MAX_STT_STDOUT_BYTES: usize = 64 * 1024;

static TEMP_WAV_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Streaming transcript chunk emitted by [`StreamingSttSession`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttStreamChunk {
    pub text: String,
    pub is_final: bool,
    pub stability_ms: u32,
    pub audio_ms: u32,
}

/// Configuration for [`StreamingSttSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingSttConfig {
    pub frame_ms: u16,
    pub partial_stride_frames: usize,
    pub max_utterance_samples: usize,
}

impl Default for StreamingSttConfig {
    fn default() -> Self {
        Self {
            frame_ms: 20,
            partial_stride_frames: 5,
            max_utterance_samples: TARGET_SAMPLE_RATE_HZ as usize * 15,
        }
    }
}

/// Drives an [`SttBackend`] incrementally from incoming [`PcmFrame`] chunks,
/// tracking partial transcript stability for streaming early action and flushing
/// cleanly on end-of-speech or push-to-talk release.
#[derive(Debug)]
pub struct StreamingSttSession<B: SttBackend> {
    backend: B,
    vad: VadEndpointer,
    config: StreamingSttConfig,
    utterance_pcm: Vec<i16>,
    frames_since_partial: usize,
    last_partial_text: Option<String>,
    stability_ms: u32,
}

impl<B: SttBackend> StreamingSttSession<B> {
    pub fn new(backend: B, vad: VadEndpointer, config: StreamingSttConfig) -> Result<Self, String> {
        if !(10..=100).contains(&config.frame_ms) {
            return Err("frame_ms must be in 10..=100".to_string());
        }
        if config.partial_stride_frames == 0 {
            return Err("partial_stride_frames must be >= 1".to_string());
        }
        if config.max_utterance_samples == 0
            || config.max_utterance_samples > MAX_CAPTURE_BUFFER_SAMPLES
        {
            return Err(format!(
                "max_utterance_samples must be in 1..={MAX_CAPTURE_BUFFER_SAMPLES}"
            ));
        }
        Ok(Self {
            backend,
            vad,
            config,
            utterance_pcm: Vec::new(),
            frames_since_partial: 0,
            last_partial_text: None,
            stability_ms: 0,
        })
    }

    /// Clear buffered PCM, VAD state, and stability tracking.
    pub fn reset(&mut self) {
        self.utterance_pcm.clear();
        self.vad.reset();
        self.frames_since_partial = 0;
        self.last_partial_text = None;
        self.stability_ms = 0;
    }

    #[must_use]
    pub fn buffered_samples(&self) -> usize {
        self.utterance_pcm.len()
    }

    /// Feed a single 16 kHz mono [`PcmFrame`]. Immediately clears state and
    /// returns `Ok(None)` when `aborted` is `true`.
    /// When appending `frame` would exceed `max_utterance_samples`, flushes the
    /// buffered utterance first and re-seeds the new utterance with `frame` if
    /// it carries active speech.
    pub fn push_frame(
        &mut self,
        frame: &PcmFrame,
        aborted: bool,
    ) -> Result<Option<SttStreamChunk>, String> {
        if aborted {
            self.reset();
            return Ok(None);
        }
        if frame.sample_rate_hz != TARGET_SAMPLE_RATE_HZ {
            return Err(format!(
                "expected {TARGET_SAMPLE_RATE_HZ} Hz PCM frame, got {} Hz",
                frame.sample_rate_hz
            ));
        }
        if frame.samples.len() > self.config.max_utterance_samples {
            return Err(format!(
                "PCM frame ({} samples) exceeds max_utterance_samples ({})",
                frame.samples.len(),
                self.config.max_utterance_samples
            ));
        }

        let end_of_speech = self.vad.push_energy(frame.rms_energy);
        if self.vad.state() == VadState::Silence && !end_of_speech && self.utterance_pcm.is_empty()
        {
            return Ok(None);
        }

        if self.utterance_pcm.len().saturating_add(frame.samples.len())
            > self.config.max_utterance_samples
        {
            let flushed = self.flush(false)?;
            let _ = self.vad.push_energy(frame.rms_energy);
            if self.vad.state() == VadState::Speech {
                self.utterance_pcm.extend_from_slice(&frame.samples);
            }
            return Ok(flushed);
        }
        self.utterance_pcm.extend_from_slice(&frame.samples);

        if end_of_speech {
            return self.flush(false);
        }

        if self.vad.silence_frames() > 0 {
            return Ok(None);
        }

        self.frames_since_partial = self.frames_since_partial.saturating_add(1);
        if self.frames_since_partial < self.config.partial_stride_frames {
            return Ok(None);
        }
        let stride_ms = u32::from(self.config.frame_ms)
            .saturating_mul(u32::try_from(self.frames_since_partial).unwrap_or(u32::MAX));
        self.frames_since_partial = 0;

        let event = self.backend.transcribe_pcm(&self.utterance_pcm)?;
        match event {
            TranscriptEvent::Partial(text) | TranscriptEvent::Final(text) => {
                let trimmed = text.trim().to_string();
                if trimmed.is_empty() {
                    return Ok(None);
                }
                if self.last_partial_text.as_deref() == Some(trimmed.as_str()) {
                    self.stability_ms = self.stability_ms.saturating_add(stride_ms);
                } else {
                    self.last_partial_text = Some(trimmed.clone());
                    self.stability_ms = 0;
                }
                Ok(Some(SttStreamChunk {
                    text: trimmed,
                    is_final: false,
                    stability_ms: self.stability_ms,
                    audio_ms: self.audio_ms(),
                }))
            }
            TranscriptEvent::Cancelled => Ok(None),
        }
    }

    /// Force-finalize any buffered utterance (e.g. on `PushToTalkUp`).
    pub fn flush(&mut self, aborted: bool) -> Result<Option<SttStreamChunk>, String> {
        if aborted || self.utterance_pcm.is_empty() {
            self.reset();
            return Ok(None);
        }
        let audio_ms = self.audio_ms();
        let prev_partial = self.last_partial_text.clone();
        let prev_stability = self.stability_ms;
        let event = self.backend.transcribe_pcm(&self.utterance_pcm)?;
        self.reset();
        match event {
            TranscriptEvent::Final(text) | TranscriptEvent::Partial(text) => {
                let trimmed = text.trim().to_string();
                if trimmed.is_empty() {
                    Ok(None)
                } else {
                    let stability_ms = if prev_partial.as_deref() == Some(trimmed.as_str()) {
                        prev_stability
                    } else {
                        0
                    };
                    Ok(Some(SttStreamChunk {
                        text: trimmed,
                        is_final: true,
                        stability_ms,
                        audio_ms,
                    }))
                }
            }
            TranscriptEvent::Cancelled => Ok(None),
        }
    }

    fn audio_ms(&self) -> u32 {
        let ms = (self.utterance_pcm.len() as u64).saturating_mul(1000)
            / u64::from(TARGET_SAMPLE_RATE_HZ);
        u32::try_from(ms).unwrap_or(u32::MAX)
    }
}

/// Encode mono 16-bit PCM samples as a standard 44-byte-header RIFF/WAVE file.
pub fn encode_wav_pcm16_mono(samples: &[i16], sample_rate_hz: u32) -> Result<Vec<u8>, String> {
    if sample_rate_hz == 0 {
        return Err("sample_rate_hz must be non-zero".to_string());
    }
    let data_bytes_usize = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| "PCM payload length overflow".to_string())?;
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| "PCM payload exceeds 4 GiB RIFF limit".to_string())?;
    let riff_size = 36_u32
        .checked_add(data_bytes)
        .ok_or_else(|| "RIFF chunk size overflow".to_string())?;
    let byte_rate = sample_rate_hz
        .checked_mul(2)
        .ok_or_else(|| "WAV byte rate overflow".to_string())?;

    let mut out = Vec::with_capacity(44 + data_bytes_usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}

struct TempWavGuard {
    path: PathBuf,
}

impl Drop for TempWavGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn validate_path_no_nul(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        if path.as_os_str().as_bytes().contains(&0) {
            return Err("path contains forbidden NUL byte".to_string());
        }
    }
    #[cfg(not(unix))]
    {
        if path.to_string_lossy().contains('\0') {
            return Err("path contains forbidden NUL byte".to_string());
        }
    }
    Ok(())
}

fn generate_entropy_hex() -> String {
    let seq = TEMP_WAV_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u32(std::process::id());
    h1.write_u64(seq);
    h1.write_u128(nanos);
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u64(h1.finish());
    h2.write_u128(nanos ^ u128::from(seq));
    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

fn create_exclusive_temp_wav(wav_bytes: &[u8]) -> Result<(PathBuf, TempWavGuard), String> {
    let dir = std::env::temp_dir();
    for _ in 0..8 {
        let candidate = dir.join(format!("jarvis-stt-{}.wav", generate_entropy_hex()));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(mut file) => {
                let guard = TempWavGuard {
                    path: candidate.clone(),
                };
                write_all_and_flush(&mut file, wav_bytes)?;
                return Ok((candidate, guard));
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!("failed to create exclusive temporary WAV: {err}"));
            }
        }
    }
    Err("failed to allocate unique temporary WAV path after 8 attempts".to_string())
}

fn write_all_and_flush(file: &mut File, bytes: &[u8]) -> Result<(), String> {
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|err| format!("failed to write temporary WAV: {err}"))
}

/// Live local `sherpa-onnx-cli` subprocess adapter implementing [`SttBackend`].
/// Invokes the binary directly without a shell, writes PCM to an exclusive
/// `0600` high-entropy temp WAV cleaned up via RAII drop guard, drains stdout
/// concurrently to prevent pipe deadlocks, and bounds execution time and output size.
#[derive(Debug, Clone)]
pub struct SherpaCliSttBackend {
    binary: PathBuf,
    paths: ModelPaths,
    timeout: Duration,
}

impl SherpaCliSttBackend {
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>, paths: ModelPaths, timeout: Duration) -> Self {
        Self {
            binary: binary.into(),
            paths,
            timeout: timeout.max(Duration::from_millis(100)),
        }
    }
}

impl SttBackend for SherpaCliSttBackend {
    fn profile(&self) -> ModelProfile {
        self.paths.profile
    }

    fn transcribe_pcm(&mut self, pcm_i16: &[i16]) -> Result<TranscriptEvent, String> {
        if pcm_i16.is_empty() {
            return Ok(TranscriptEvent::Cancelled);
        }
        validate_path_no_nul(&self.binary)?;
        validate_path_no_nul(&self.paths.model_dir)?;
        validate_path_no_nul(&self.paths.vad_model)?;

        if !self.paths.model_dir.is_dir() {
            return Err(format!(
                "local STT model directory not found: {}",
                self.paths.model_dir.display()
            ));
        }
        if !self.paths.vad_model.is_file() {
            return Err(format!(
                "local STT VAD model file not found: {}",
                self.paths.vad_model.display()
            ));
        }

        let wav_bytes = encode_wav_pcm16_mono(pcm_i16, TARGET_SAMPLE_RATE_HZ)?;
        let (temp_path, _guard) = create_exclusive_temp_wav(&wav_bytes)?;

        let args = self.paths.sherpa_cli_args(&temp_path);
        let mut child = Command::new(&self.binary)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| format!("failed to spawn sherpa-onnx-cli: {err}"))?;

        let stdout_pipe = child.stdout.take();
        let reader_handle = std::thread::spawn(move || -> Result<(Vec<u8>, bool), String> {
            let Some(mut stdout) = stdout_pipe else {
                return Ok((Vec::new(), false));
            };
            let mut captured = Vec::new();
            let mut chunk = [0_u8; 4096];
            let mut overflowed = false;
            loop {
                match stdout.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if captured.len() <= MAX_STT_STDOUT_BYTES {
                            let remaining = (MAX_STT_STDOUT_BYTES + 1) - captured.len();
                            let to_copy = n.min(remaining);
                            captured.extend_from_slice(&chunk[..to_copy]);
                        }
                        if captured.len() > MAX_STT_STDOUT_BYTES {
                            overflowed = true;
                        }
                    }
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) => return Err(format!("failed reading STT stdout: {err}")),
                }
            }
            Ok((captured, overflowed))
        });

        let deadline = Instant::now() + self.timeout;
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        kill_child_tree(&mut child);
                        let _ = reader_handle.join();
                        return Err("sherpa-onnx-cli timed out".to_string());
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    kill_child_tree(&mut child);
                    let _ = reader_handle.join();
                    return Err(format!("failed waiting on sherpa-onnx-cli: {err}"));
                }
            }
        };

        let (buf, overflowed) = reader_handle
            .join()
            .map_err(|_| "STT stdout reader thread panicked".to_string())??;

        if !exit_status.success() {
            return Err(format!("sherpa-onnx-cli exited with status {exit_status}"));
        }
        if overflowed {
            return Err(format!(
                "sherpa-onnx-cli stdout exceeded {MAX_STT_STDOUT_BYTES} byte cap"
            ));
        }

        let text = String::from_utf8_lossy(&buf).trim().to_string();
        if text.is_empty() {
            Ok(TranscriptEvent::Cancelled)
        } else {
            Ok(TranscriptEvent::Final(text))
        }
    }
}

fn kill_child_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/PID", &pid, "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}
