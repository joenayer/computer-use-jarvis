//! Native OS microphone capture command builder, PATH binary probe,
//! bounded PCM16 little-endian stream reader, and safe drop-guarded child
//! process capture driver (100% safe Rust, zero `unsafe`).

use crate::capture::{
    AudioBackendKind, AudioCaptureConfig, AudioCaptureError, PcmFrame, ResamplingPcmCapture,
};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Maximum raw read chunk size per iteration (64 KiB) to bound memory usage
/// while streaming live PCM from a microphone pipe.
pub const MAX_PCM_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum bounded time spent waiting for a killed capture child process to
/// exit on drop.
pub const DEFAULT_DROP_WAIT_TIMEOUT: Duration = Duration::from_millis(250);

/// Poll interval while waiting for live microphone chunks so `is_aborted()` is
/// evaluated within ~10 ms even if the audio device stalls.
const LIVE_CHUNK_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Bounded in-flight PCM chunk queue depth between reader thread and consumer.
const LIVE_CHUNK_CHANNEL_CAPACITY: usize = 32;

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

fn is_executable_file(path: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Probe `PATH` for the native microphone capture binary associated with
/// `backend` without spawning any process. Skips empty/relative `PATH`
/// segments and verifies executable permissions on Unix.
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
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(program);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        #[cfg(target_os = "windows")]
        {
            let exe = dir.join(format!("{program}.exe"));
            if is_executable_file(&exe) {
                return Some(exe);
            }
        }
    }
    None
}

fn decode_pcm16_le_chunk(chunk: &[u8], carry_in: Option<u8>) -> (Vec<i16>, Option<u8>) {
    if chunk.is_empty() {
        return (Vec::new(), carry_in);
    }
    let mut slice = chunk;
    let mut samples = Vec::with_capacity(chunk.len().div_ceil(2));
    if let Some(prev) = carry_in {
        samples.push(i16::from_le_bytes([prev, slice[0]]));
        slice = &slice[1..];
    }
    let (pairs, rem) = slice.as_chunks::<2>();
    for &pair in pairs {
        samples.push(i16::from_le_bytes(pair));
    }
    let next_carry = rem.first().copied();
    (samples, next_carry)
}

/// Streaming raw signed 16-bit little-endian PCM reader that handles odd-byte
/// chunk boundaries atomically, downmixes/resamples to 16 kHz mono [`PcmFrame`]s,
/// enforces `AudioCaptureConfig::max_samples`, and honors an abort predicate.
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

    /// Inspect whether a single trailing odd byte is currently buffered.
    #[must_use]
    pub const fn has_carry_byte(&self) -> bool {
        self.carry_byte.is_some()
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
            let (samples, next_carry) =
                decode_pcm16_le_chunk(&self.read_buf[..bytes_read], self.carry_byte);
            if !samples.is_empty() {
                let mut frames = self.resampler.push_interleaved_i16(&samples)?;
                out.append(&mut frames);
            }
            // Commit carry_byte only after resampler succeeds so BufferOverflow
            // leaves carry_byte and resampler state completely untouched.
            self.carry_byte = next_carry;
        }
        Ok(out)
    }
}

/// Drop-guarded native OS microphone subprocess (`pw-record` / `arecord` /
/// `ffmpeg` / `rec`) streaming live PCM16 frames through a bounded background
/// reader channel so `is_aborted()` interrupts within ~10 ms even on stalled
/// audio devices.
pub struct NativeMicProcess {
    spec: NativeMicBackendSpec,
    resolved_binary: PathBuf,
    child: Child,
    rx: Receiver<Result<Vec<u8>, String>>,
    reader_thread: Option<JoinHandle<()>>,
    resampler: ResamplingPcmCapture,
    carry_byte: Option<u8>,
}

impl NativeMicProcess {
    /// Spawn the native OS capture command directly via its verified absolute
    /// path (zero shell interpolation, no relative `PATH` lookup).
    pub fn spawn(
        backend: AudioBackendKind,
        config: AudioCaptureConfig,
    ) -> Result<Self, AudioCaptureError> {
        let spec = build_native_mic_command(backend, &config)?;
        let resolved_binary = probe_native_mic_binary(backend).ok_or_else(|| {
            AudioCaptureError::DeviceUnavailable(format!(
                "capture binary '{}' not found in absolute PATH directories",
                spec.program
            ))
        })?;
        let mut child = Command::new(&resolved_binary)
            .args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| {
                AudioCaptureError::DeviceUnavailable(format!(
                    "failed to spawn {}: {err}",
                    resolved_binary.display()
                ))
            })?;
        let mut stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            AudioCaptureError::DeviceUnavailable("capture process stdout unavailable".to_string())
        })?;

        let frame_bytes = (config.input_sample_rate_hz as usize)
            .saturating_mul(usize::from(config.channels))
            .saturating_mul(usize::from(config.frame_ms))
            .saturating_mul(2)
            / 1000;
        let chunk_bytes = frame_bytes.clamp(64, MAX_PCM_READ_CHUNK_BYTES);
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(LIVE_CHUNK_CHANNEL_CAPACITY);
        let reader_thread = thread::spawn(move || {
            let mut buf = vec![0u8; chunk_bytes];
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send(Ok(buf[..n].to_vec())).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err.to_string()));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            spec,
            resolved_binary,
            child,
            rx,
            reader_thread: Some(reader_thread),
            resampler: ResamplingPcmCapture::new(config),
            carry_byte: None,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &NativeMicBackendSpec {
        &self.spec
    }

    #[must_use]
    pub fn resolved_binary(&self) -> &std::path::Path {
        &self.resolved_binary
    }

    /// Read at least `target_frames` live PCM frames (or fewer on EOF),
    /// polling every 10 ms so `is_aborted()` interrupts stalled devices promptly.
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
            match self.rx.recv_timeout(LIVE_CHUNK_POLL_INTERVAL) {
                Ok(Ok(chunk)) => {
                    let (samples, next_carry) = decode_pcm16_le_chunk(&chunk, self.carry_byte);
                    if !samples.is_empty() {
                        let mut frames = self.resampler.push_interleaved_i16(&samples)?;
                        out.append(&mut frames);
                    }
                    self.carry_byte = next_carry;
                }
                Ok(Err(err)) => {
                    return Err(AudioCaptureError::DeviceUnavailable(format!(
                        "pcm stream read error: {err}"
                    )));
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(out)
    }

    /// Terminate the capture child process and wait up to `timeout` for exit.
    pub fn stop_with_timeout(&mut self, timeout: Duration) {
        let _ = self.child.kill();
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }
}

impl Drop for NativeMicProcess {
    fn drop(&mut self) {
        self.stop_with_timeout(DEFAULT_DROP_WAIT_TIMEOUT);
        // Drop the reader handle without blocking forever if the OS pipe
        // remains held by an uninterruptible process.
        let _ = self.reader_thread.take();
    }
}
