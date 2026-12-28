//! Live microphone PCM capture abstraction, mono downmixing, linear 16 kHz
//! resampling with cross-chunk interpolation, bounded buffer enforcement, and
//! cross-platform backend probing.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;

/// Canonical STT target sample rate (16 kHz mono PCM16).
pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;

/// Minimum accepted hardware capture sample rate (8 kHz).
pub const MIN_INPUT_SAMPLE_RATE_HZ: u32 = 8_000;

/// Maximum accepted hardware capture sample rate (192 kHz).
pub const MAX_INPUT_SAMPLE_RATE_HZ: u32 = 192_000;

/// Maximum accepted input channel count.
pub const MAX_INPUT_CHANNELS: u16 = 8;

/// Hard cap on buffered 16 kHz samples per capture session (30 seconds) to
/// prevent unbounded memory growth if push-to-talk is held or stuck.
pub const MAX_CAPTURE_BUFFER_SAMPLES: usize = (TARGET_SAMPLE_RATE_HZ as usize) * 30;

/// Native audio backend detected for the current host OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AudioBackendKind {
    PipeWire,
    Alsa,
    Wasapi,
    CoreAudio,
    Virtual,
}

impl AudioBackendKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PipeWire => "pipewire",
            Self::Alsa => "alsa",
            Self::Wasapi => "wasapi",
            Self::CoreAudio => "coreaudio",
            Self::Virtual => "virtual",
        }
    }
}

/// Detect the preferred native audio input backend for the current OS without
/// opening hardware devices (safe in headless CI environments).
#[must_use]
pub fn detect_default_input_backend() -> AudioBackendKind {
    #[cfg(target_os = "windows")]
    {
        AudioBackendKind::Wasapi
    }
    #[cfg(target_os = "macos")]
    {
        AudioBackendKind::CoreAudio
    }
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("PIPEWIRE_REMOTE").is_some()
            || std::env::var_os("XDG_RUNTIME_DIR")
                .map(|dir| std::path::PathBuf::from(dir).join("pipewire-0").exists())
                .unwrap_or(false)
        {
            AudioBackendKind::PipeWire
        } else {
            AudioBackendKind::Alsa
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        AudioBackendKind::Virtual
    }
}

/// Errors returned by audio capture configuration or PCM framing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioCaptureError {
    InvalidConfig(String),
    DeviceUnavailable(String),
    BufferOverflow,
    Aborted,
}

impl fmt::Display for AudioCaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid audio capture config: {msg}"),
            Self::DeviceUnavailable(msg) => write!(f, "audio input device unavailable: {msg}"),
            Self::BufferOverflow => write!(f, "audio capture buffer exceeded max sample cap"),
            Self::Aborted => write!(f, "audio capture aborted"),
        }
    }
}

impl std::error::Error for AudioCaptureError {}

/// Validated configuration for live PCM capture and resampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioCaptureConfig {
    pub input_sample_rate_hz: u32,
    pub channels: u16,
    pub frame_ms: u16,
    pub max_samples: usize,
}

impl AudioCaptureConfig {
    /// Construct a validated capture configuration.
    pub fn new(
        input_sample_rate_hz: u32,
        channels: u16,
        frame_ms: u16,
        max_samples: usize,
    ) -> Result<Self, AudioCaptureError> {
        if !(MIN_INPUT_SAMPLE_RATE_HZ..=MAX_INPUT_SAMPLE_RATE_HZ).contains(&input_sample_rate_hz) {
            return Err(AudioCaptureError::InvalidConfig(format!(
                "input_sample_rate_hz must be in {MIN_INPUT_SAMPLE_RATE_HZ}..={MAX_INPUT_SAMPLE_RATE_HZ}"
            )));
        }
        if channels == 0 || channels > MAX_INPUT_CHANNELS {
            return Err(AudioCaptureError::InvalidConfig(format!(
                "channels must be in 1..={MAX_INPUT_CHANNELS}"
            )));
        }
        if !(10..=100).contains(&frame_ms) {
            return Err(AudioCaptureError::InvalidConfig(
                "frame_ms must be in 10..=100".to_string(),
            ));
        }
        let samples_per_frame = (TARGET_SAMPLE_RATE_HZ as usize * usize::from(frame_ms)) / 1000;
        if max_samples < samples_per_frame || max_samples > MAX_CAPTURE_BUFFER_SAMPLES {
            return Err(AudioCaptureError::InvalidConfig(format!(
                "max_samples must be in {samples_per_frame}..={MAX_CAPTURE_BUFFER_SAMPLES}"
            )));
        }
        Ok(Self {
            input_sample_rate_hz,
            channels,
            frame_ms,
            max_samples,
        })
    }

    /// Number of 16 kHz mono samples in one output frame.
    #[must_use]
    pub const fn output_frame_samples(&self) -> usize {
        (TARGET_SAMPLE_RATE_HZ as usize * self.frame_ms as usize) / 1000
    }
}

impl Default for AudioCaptureConfig {
    fn default() -> Self {
        Self {
            input_sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            channels: 1,
            frame_ms: 20,
            max_samples: TARGET_SAMPLE_RATE_HZ as usize * 15,
        }
    }
}

/// Normalized 16 kHz mono PCM16 audio frame with precomputed RMS energy in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcmFrame {
    pub samples: Vec<i16>,
    pub sample_rate_hz: u32,
    pub rms_energy: f32,
}

impl PcmFrame {
    /// Wrap mono `i16` samples and compute normalized RMS energy in `[0.0, 1.0]`.
    #[must_use]
    pub fn from_mono_i16(samples: Vec<i16>, sample_rate_hz: u32) -> Self {
        let rms_energy = compute_rms_energy(&samples);
        Self {
            samples,
            sample_rate_hz,
            rms_energy,
        }
    }
}

/// Compute normalized RMS energy in `[0.0, 1.0]` for mono PCM16 samples.
#[must_use]
pub fn compute_rms_energy(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / 32_768.0;
            norm * norm
        })
        .sum();
    let rms = (sum_sq / (samples.len() as f64)).sqrt();
    if rms.is_finite() {
        (rms as f32).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Sanitize a floating-point audio sample (`NaN`/`Inf` -> `0.0`, clamped to `[-1.0, 1.0]`).
#[inline]
fn sanitize_f32_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Convert a sanitized `[-1.0, 1.0]` float sample to `i16` PCM with asymmetric
/// negative scaling so `-1.0` round-trips cleanly to `i16::MIN` (`-32768`).
#[inline]
fn f32_to_i16(sample: f32) -> i16 {
    let clamped = sanitize_f32_sample(sample);
    let scaled = if clamped < 0.0 {
        (clamped * 32_768.0).round()
    } else {
        (clamped * 32_767.0).round()
    };
    (scaled as i32).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// 2nd-order Butterworth low-pass anti-aliasing biquad applied prior to linear
/// decimation whenever `input_sample_rate_hz > TARGET_SAMPLE_RATE_HZ`.
#[derive(Debug, Clone, Copy)]
struct LowPassBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    initialized: bool,
}

impl LowPassBiquad {
    fn for_decimation(input_sample_rate_hz: u32) -> Option<Self> {
        if input_sample_rate_hz <= TARGET_SAMPLE_RATE_HZ {
            return None;
        }
        // Cutoff at 0.40 * TARGET_SAMPLE_RATE_HZ (6.4 kHz, below 8 kHz Nyquist of 16 kHz)
        // preserves the 300 Hz - 3.4 kHz voice band while strongly attenuating >8 kHz aliases.
        let fs = input_sample_rate_hz as f64;
        let fc = 0.40 * f64::from(TARGET_SAMPLE_RATE_HZ);
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / std::f64::consts::SQRT_2;

        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = b0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Some(Self {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
            z1: 0.0,
            z2: 0.0,
            initialized: false,
        })
    }

    fn process(&mut self, x: f32) -> f32 {
        if !self.initialized {
            // Initialize Direct Form II Transposed state at steady-state DC for `x`
            // so stream start / constant levels do not introduce a click transient.
            self.z2 = (self.b2 - self.a2) * x;
            self.z1 = (1.0 - self.b0) * x;
            self.initialized = true;
        }
        let y = self.b0 * x + self.z1;
        let new_z1 = self.b1 * x - self.a1 * y + self.z2;
        let new_z2 = self.b2 * x - self.a2 * y;
        self.z1 = new_z1;
        self.z2 = new_z2;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.initialized = false;
    }
}

/// Pure-Rust stereo/multi-channel downmixer and linear 16 kHz resampler with
/// 2nd-order Butterworth anti-aliasing pre-filtering, continuous cross-chunk
/// interpolation, and strict bounded buffering.
#[derive(Debug, Clone)]
pub struct ResamplingPcmCapture {
    config: AudioCaptureConfig,
    pending_out: Vec<i16>,
    total_emitted_samples: usize,
    fractional_pos: f64,
    last_mono_sample: Option<f32>,
    anti_alias_lpf: Option<LowPassBiquad>,
}

impl ResamplingPcmCapture {
    #[must_use]
    pub fn new(config: AudioCaptureConfig) -> Self {
        let anti_alias_lpf = LowPassBiquad::for_decimation(config.input_sample_rate_hz);
        Self {
            config,
            pending_out: Vec::with_capacity(config.output_frame_samples() * 2),
            total_emitted_samples: 0,
            fractional_pos: 0.0,
            last_mono_sample: None,
            anti_alias_lpf,
        }
    }

    #[must_use]
    pub const fn config(&self) -> &AudioCaptureConfig {
        &self.config
    }

    #[must_use]
    pub const fn total_emitted_samples(&self) -> usize {
        self.total_emitted_samples
    }

    #[must_use]
    pub fn pending_samples(&self) -> usize {
        self.pending_out.len()
    }

    /// Reset buffered audio and session sample counters for a new utterance.
    pub fn reset(&mut self) {
        self.pending_out.clear();
        self.total_emitted_samples = 0;
        self.fractional_pos = 0.0;
        self.last_mono_sample = None;
        if let Some(ref mut lpf) = self.anti_alias_lpf {
            lpf.reset();
        }
    }

    fn projected_output_samples(&self, mono_len: usize) -> usize {
        if mono_len == 0 {
            return 0;
        }
        let step = f64::from(self.config.input_sample_rate_hz) / f64::from(TARGET_SAMPLE_RATE_HZ);
        let last_idx = if self.last_mono_sample.is_some() {
            mono_len
        } else {
            mono_len - 1
        };
        let last_idx_f64 = last_idx as f64;
        if self.fractional_pos > last_idx_f64 {
            return 0;
        }
        (((last_idx_f64 - self.fractional_pos) / step).floor() as usize).saturating_add(1)
    }

    fn ensure_capacity_for(&self, mono_len: usize) -> Result<(), AudioCaptureError> {
        let projected = self.projected_output_samples(mono_len);
        let used = self
            .total_emitted_samples
            .saturating_add(self.pending_out.len());
        if used.saturating_add(projected) > self.config.max_samples {
            return Err(AudioCaptureError::BufferOverflow);
        }
        Ok(())
    }

    /// Downmix interleaved `f32` hardware samples to mono, linearly resample to
    /// 16 kHz, and emit complete [`PcmFrame`] chunks while enforcing `max_samples`.
    /// Trailing incomplete frames (`interleaved.len() % channels != 0`) are ignored.
    pub fn push_interleaved_f32(
        &mut self,
        interleaved: &[f32],
    ) -> Result<Vec<PcmFrame>, AudioCaptureError> {
        let channels = usize::from(self.config.channels);
        let frame_count = interleaved.len() / channels;
        if frame_count == 0 {
            return Ok(Vec::new());
        }
        self.ensure_capacity_for(frame_count)?;

        let mut mono = Vec::with_capacity(frame_count);
        for chunk in interleaved.chunks_exact(channels) {
            let mut acc = 0.0_f32;
            for &s in chunk {
                acc += sanitize_f32_sample(s);
            }
            mono.push(acc / (channels as f32));
        }

        self.resample_mono(&mono)
    }

    /// Downmix interleaved `i16` hardware samples to mono, linearly resample to
    /// 16 kHz, and emit complete [`PcmFrame`] chunks while enforcing `max_samples`.
    /// Trailing incomplete frames (`interleaved.len() % channels != 0`) are ignored.
    pub fn push_interleaved_i16(
        &mut self,
        interleaved: &[i16],
    ) -> Result<Vec<PcmFrame>, AudioCaptureError> {
        let channels = usize::from(self.config.channels);
        let frame_count = interleaved.len() / channels;
        if frame_count == 0 {
            return Ok(Vec::new());
        }
        self.ensure_capacity_for(frame_count)?;

        let mut mono = Vec::with_capacity(frame_count);
        for chunk in interleaved.chunks_exact(channels) {
            let mut acc = 0.0_f32;
            for &s in chunk {
                acc += f32::from(s) / 32_768.0;
            }
            mono.push((acc / (channels as f32)).clamp(-1.0, 1.0));
        }

        self.resample_mono(&mono)
    }

    fn resample_mono(&mut self, mono: &[f32]) -> Result<Vec<PcmFrame>, AudioCaptureError> {
        // Run anti-aliasing low-pass filter on a local copy of filter state so
        // BufferOverflow leaves `self.anti_alias_lpf` completely untouched.
        let mut staged_lpf = self.anti_alias_lpf;
        let filtered_storage: Vec<f32>;
        let filtered: &[f32] = if let Some(ref mut lpf) = staged_lpf {
            filtered_storage = mono.iter().map(|&s| lpf.process(s)).collect();
            &filtered_storage
        } else {
            mono
        };

        let step = f64::from(self.config.input_sample_rate_hz) / f64::from(TARGET_SAMPLE_RATE_HZ);
        let frame_len = self.config.output_frame_samples();
        let prev = self.last_mono_sample;
        let last_idx = if prev.is_some() {
            filtered.len()
        } else {
            filtered.len() - 1
        };
        let last_idx_f64 = last_idx as f64;

        let sample_at = |virtual_idx: usize| -> f32 {
            match prev {
                Some(p) => {
                    if virtual_idx == 0 {
                        p
                    } else {
                        filtered[virtual_idx - 1]
                    }
                }
                None => filtered[virtual_idx],
            }
        };

        let mut pos = self.fractional_pos;
        let mut staged = Vec::new();
        while pos <= last_idx_f64 {
            let idx = pos.floor() as usize;
            let frac = (pos - (idx as f64)) as f32;
            let s0 = sample_at(idx);
            let s1 = if idx < last_idx {
                sample_at(idx + 1)
            } else {
                s0
            };
            let interpolated = s0 + (s1 - s0) * frac;
            if self
                .total_emitted_samples
                .saturating_add(self.pending_out.len())
                .saturating_add(staged.len())
                >= self.config.max_samples
            {
                return Err(AudioCaptureError::BufferOverflow);
            }
            staged.push(f32_to_i16(interpolated));
            pos += step;
        }

        self.pending_out.extend_from_slice(&staged);
        self.fractional_pos = pos - last_idx_f64;
        self.last_mono_sample = filtered.last().copied();
        self.anti_alias_lpf = staged_lpf;

        let mut frames = Vec::new();
        while self.pending_out.len() >= frame_len {
            let chunk: Vec<i16> = self.pending_out.drain(..frame_len).collect();
            self.total_emitted_samples = self.total_emitted_samples.saturating_add(chunk.len());
            frames.push(PcmFrame::from_mono_i16(chunk, TARGET_SAMPLE_RATE_HZ));
        }
        Ok(frames)
    }
}

/// Trait implemented by live OS microphone drivers and deterministic test sources.
pub trait AudioCaptureSource {
    fn config(&self) -> &AudioCaptureConfig;
    fn device_name(&self) -> &str;
    fn read_frame(&mut self) -> Result<Option<PcmFrame>, AudioCaptureError>;
}

/// Deterministic queue-backed audio source for offline tests and `--bench` dry-runs.
#[derive(Debug, Clone)]
pub struct ScriptedMicSource {
    device: String,
    config: AudioCaptureConfig,
    frames: VecDeque<PcmFrame>,
}

impl ScriptedMicSource {
    #[must_use]
    pub fn new(
        device: impl Into<String>,
        config: AudioCaptureConfig,
        frames: Vec<PcmFrame>,
    ) -> Self {
        Self {
            device: device.into(),
            config,
            frames: frames.into_iter().collect(),
        }
    }

    pub fn push_frame(&mut self, frame: PcmFrame) {
        self.frames.push_back(frame);
    }
}

impl AudioCaptureSource for ScriptedMicSource {
    fn config(&self) -> &AudioCaptureConfig {
        &self.config
    }

    fn device_name(&self) -> &str {
        &self.device
    }

    fn read_frame(&mut self) -> Result<Option<PcmFrame>, AudioCaptureError> {
        Ok(self.frames.pop_front())
    }
}
