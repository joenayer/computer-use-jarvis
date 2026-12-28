//! Native OS microphone capture command builder, PATH binary probe,
//! bounded PCM16 little-endian stream reader, and safe drop-guarded child
//! process capture driver (100% safe Rust, zero `unsafe`).

use crate::capture::{
    AudioBackendKind, AudioCaptureConfig, AudioCaptureError, PcmFrame, ResamplingPcmCapture,
};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};

/// Maximum raw read chunk size per iteration (64 KiB) to bound memory usage
/// while streaming live PCM from a microphone pipe.
pub const MAX_PCM_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Structured command specification for capturing raw signed 16-bit
/// little-endian PCM audio on the host OS without shell interpolation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeMicBackendSpec {
    pub backend: AudioBackendKind,
    pub program: String,
    pub args: Vec<String>,
    pub sample_rate_hz: u32,
    pub channels: u16,
}

/// Build the validated OS-native microphone capture command for `backend`.
///
/// Rejects `AudioBackendKind::Virtual` with [`AudioCaptureError::DeviceUnavailable`].
pub fn build_native_mic_command(
    backend: AudioBackendKind,
    config: &AudioCaptureConfig,
) -> Result<NativeMicBackendSpec, AudioCaptureError> {
    let rate = config.input_sample_rate_hz.to_string();
    let channels = config.channels.to_string();

    let (program, args) = match backend {
        AudioBackendKind::PipeWire => (
            "pw-record".to_string(),
            vec![
                "--format".to_string(),
                "s16".to_string(),
                "--rate".to_string(),
                rate,
                "--channels".to_string(),
                channels,
                "-".to_string(),
            ],
        ),
        AudioBackendKind::Alsa => (
            "arecord".to_string(),
            vec![
                "-q".to_string(),
                "-f".to_string(),
                "S16_LE".to_string(),
                "-r".to_string(),
                rate,
                "-c".to_string(),
                channels,
                "-t".to_string(),
                "raw".to_string(),
                "-".to_string(),
            ],
        ),
        AudioBackendKind::Wasapi => (
            "ffmpeg".to_string(),
            vec![
                "-hide_banner".to_string(),
                "-loglevel".to_string(),
                "error".to_string(),
                "-f".to_string(),
                "dshow".to_string(),
                "-i".to_string(),
                "audio=default".to_string(),
                "-f".to_string(),
                "s16le".to_string(),
                "-ar".to_string(),
                rate,
                "-ac".to_string(),
                channels,
                "pipe:1".to_string(),
            ],
        ),
        AudioBackendKind::CoreAudio => (
            "rec".to_string(),
            vec![
                "-q".to_string(),
                "-t".to_string(),
                "raw".to_string(),
                "-b".to_string(),
                "16".to_string(),
                "-e".to_string(),
                "signed-integer".to_string(),
                "-r".to_string(),
                rate,
                "-c".to_string(),
                channels,
                "-".to_string(),
            ],
        ),
        AudioBackendKind::Virtual => {
            return Err(AudioCaptureError::DeviceUnavailable(
                "virtual audio backend has no native OS capture executable".to_string(),
            ));
        }
    };

    Ok(NativeMicBackendSpec {
        backend,
        program,
        args,
        sample_rate_hz: config.input_sample_rate_hz,
        channels: config.channels,
    })
}

/// Probe `PATH` for the native microphone capture binary associated with
/// `backend` without spawning any process.
#[must_use]
pub fn probe_native_mic_binary(backend: AudioBackendKind) -> Option<PathBuf> {
    let program = match backend {
        AudioBackendKind::PipeWire => "pw-record",
        AudioBackendKind::Alsa => "arecord",
        AudioBackendKind::Wasapi => "ffmpeg",
        AudioBackendKind::CoreAudio => "rec",
        AudioBackendKind::Virtual => return None,
    };
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(target_os = "windows")]
        {
            let exe = dir.join(format!("{program}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

/// Streaming raw signed 16-bit little-endian PCM reader that handles odd-byte
/// chunk boundaries, downmixes/resamples to 16 kHz mono [`PcmFrame`]s, enforces
/// `AudioCaptureConfig::max_samples`, and honors an abort predicate.
pub struct Pcm16StreamCapture<R: Read> {
    reader: R,
    resampler: ResamplingPcmCapture,
    carry_byte: Option<u8>,
    read_buf: Vec<u8>,
}

impl<R: Read> Pcm16StreamCapture<R> {
    #[must_use]
    pub fn new(reader: R, config: AudioCaptureConfig) -> Self {
        let frame_bytes = (config.input_sample_rate_hz as usize)
            .saturating_mul(usize::from(config.channels))
            .saturating_mul(usize::from(config.frame_ms))
            .saturating_mul(2)
            / 1000;
        let chunk_bytes = frame_bytes.clamp(64, MAX_PCM_READ_CHUNK_BYTES);
        Self {
            reader,
            resampler: ResamplingPcmCapture::new(config),
            carry_byte: None,
            read_buf: vec![0u8; chunk_bytes],
        }
    }

    #[must_use]
    pub const fn total_emitted_samples(&self) -> usize {
        self.resampler.total_emitted_samples()
    }

    /// Reset resampler buffers and byte carry state for a fresh utterance.
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.carry_byte = None;
    }

    /// Read from the underlying byte stream until at least `target_frames`
    /// complete 16 kHz [`PcmFrame`]s have been decoded, EOF is reached, or
    /// `is_aborted()` returns `true`.
    pub fn read_frames_until<F>(
        &mut self,
        target_frames: usize,
        mut is_aborted: F,
    ) -> Result<Vec<PcmFrame>, AudioCaptureError>
    where
        F: FnMut() -> bool,
    {
        if is_aborted() {
            return Err(AudioCaptureError::Aborted);
        }
        let mut out = Vec::new();
        while out.len() < target_frames {
            if is_aborted() {
                return Err(AudioCaptureError::Aborted);
            }
            let bytes_read = self.reader.read(&mut self.read_buf).map_err(|err| {
                AudioCaptureError::DeviceUnavailable(format!("pcm stream read error: {err}"))
            })?;
            if bytes_read == 0 {
                break;
            }
            let mut slice = &self.read_buf[..bytes_read];
            let mut samples = Vec::with_capacity(bytes_read.div_ceil(2));

            if let Some(prev) = self.carry_byte.take() {
                samples.push(i16::from_le_bytes([prev, slice[0]]));
                slice = &slice[1..];
            }

            let (pairs, rem) = slice.as_chunks::<2>();
            for &pair in pairs {
                samples.push(i16::from_le_bytes(pair));
            }
            if let Some(&tail) = rem.first() {
                self.carry_byte = Some(tail);
            }

            if !samples.is_empty() {
                let mut frames = self.resampler.push_interleaved_i16(&samples)?;
                out.append(&mut frames);
            }
        }
        Ok(out)
    }
}

/// Drop-guarded native OS microphone subprocess (`pw-record` / `arecord` /
/// `ffmpeg` / `rec`) streaming live PCM16 frames directly into [`Pcm16StreamCapture`].
pub struct NativeMicProcess {
    spec: NativeMicBackendSpec,
    child: Child,
    stream: Pcm16StreamCapture<ChildStdout>,
}

impl NativeMicProcess {
    /// Spawn the native OS capture command directly via `Command::new`
    /// (zero shell interpolation) and attach stdout to [`Pcm16StreamCapture`].
    pub fn spawn(
        backend: AudioBackendKind,
        config: AudioCaptureConfig,
    ) -> Result<Self, AudioCaptureError> {
        let spec = build_native_mic_command(backend, &config)?;
        let mut child = Command::new(&spec.program)
            .args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| {
                AudioCaptureError::DeviceUnavailable(format!(
                    "failed to spawn {}: {err}",
                    spec.program
                ))
            })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            AudioCaptureError::DeviceUnavailable("capture process stdout unavailable".to_string())
        })?;
        Ok(Self {
            spec,
            child,
            stream: Pcm16StreamCapture::new(stdout, config),
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &NativeMicBackendSpec {
        &self.spec
    }

    /// Read up to `target_frames` live PCM frames, terminating early on abort.
    pub fn read_frames_until<F>(
        &mut self,
        target_frames: usize,
        is_aborted: F,
    ) -> Result<Vec<PcmFrame>, AudioCaptureError>
    where
        F: FnMut() -> bool,
    {
        self.stream.read_frames_until(target_frames, is_aborted)
    }
}

impl Drop for NativeMicProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
