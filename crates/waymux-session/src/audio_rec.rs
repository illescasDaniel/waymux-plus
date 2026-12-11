// SPDX-License-Identifier: Apache-2.0

//! Opus audio track for recordings (`waymux record start --audio`).
//!
//! [`AudioCapture`] reads a PulseAudio/PipeWire source (normally the
//! monitor of the session's null sink, see `audio::NullSink`) through
//! libavdevice's `pulse` input, encodes it with libopus (48 kHz stereo,
//! 20 ms frames) and hands the packets to the MKV muxer as an
//! [`AudioFeed`].
//!
//! Timing: the pulse demuxer stamps every fragment with the wall-clock
//! capture time (latency-corrected, smoothed). Those stamps are mapped to
//! the monotonic clock and the stream is laid out by sample count from the
//! first sample at the video's t=0 (the instant `MkvWriter` gives us in
//! [`AudioFeed::start`]). Gaps (> `RESYNC_US`, e.g. an xrun) are filled
//! with silence and overlaps trimmed, so audio stays on the video clock
//! without drift.
//!
//! The recording threads pick the capture up through a thread-local
//! ([`park_thread_audio`] / [`take_thread_audio`]) so the per-codec thread
//! functions need no new parameter: a thread that wants audio just passes
//! `take_thread_audio()` to `MkvWriter::new_for_codec_with_audio`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ffmpeg_next as ffmpeg;
use tracing::{info, warn};
use waymux_mux_mkv::{AudioFeed, AudioPacket, AudioTrackInfo};

const RATE: u32 = 48_000;
const CHANNELS: usize = 2;
const BYTES_PER_FRAME: usize = 2 * CHANNELS; // s16 interleaved
/// Gaps/overlaps between the sample clock and the capture timestamps
/// larger than this are corrected (silence inserted / samples dropped).
const RESYNC_US: i64 = 45_000;
/// Audio kept while waiting for the video's first frame.
const PRE_ROLL_KEEP_US: i64 = 2_000_000;
pub const DEFAULT_BITRATE: u32 = 192_000;

thread_local! {
    static THREAD_AUDIO: RefCell<Option<AudioCapture>> = const { RefCell::new(None) };
}

/// Park an audio capture for the codec thread function that runs next on
/// this thread, and pass `v` through. `spawn_recording_thread` calls it as
/// the `match` scrutinee inside the new thread, so the codec arms stay
/// untouched.
pub fn park_thread_audio<T>(audio: Option<AudioCapture>, v: T) -> T {
    THREAD_AUDIO.with(|a| *a.borrow_mut() = audio);
    v
}

/// Take this thread's audio capture as a muxer feed (None when the
/// recording was started without `--audio`).
pub fn take_thread_audio() -> Option<Box<dyn AudioFeed>> {
    THREAD_AUDIO
        .with(|a| a.borrow_mut().take())
        .map(|c| Box::new(c) as Box<dyn AudioFeed>)
}

enum Msg {
    Packet(AudioPacket),
    Done,
}

struct Shared {
    /// Monotonic origin for all timestamps in the capture thread.
    base: Instant,
    /// Video t=0, set by `AudioFeed::start`.
    t0: Mutex<Option<Instant>>,
    /// i64::MAX while running; the end of the video (ms) once finishing.
    end_ms: AtomicI64,
    abort: AtomicBool,
}

/// A running audio capture + Opus encoder. Dropping it stops the thread.
pub struct AudioCapture {
    info: AudioTrackInfo,
    shared: Arc<Shared>,
    rx: mpsc::Receiver<Msg>,
    done: bool,
}

impl AudioCapture {
    /// Open `source` (a pulse source name, e.g. `waymux-demo.monitor`) and
    /// the libopus encoder; capture starts immediately. Errors (no such
    /// source, no libopus) are returned synchronously.
    pub fn start(source: &str, bitrate: u32) -> Result<Self, String> {
        let shared = Arc::new(Shared {
            base: Instant::now(),
            t0: Mutex::new(None),
            end_ms: AtomicI64::new(i64::MAX),
            abort: AtomicBool::new(false),
        });
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<AudioTrackInfo, String>>(1);
        let (tx, rx) = mpsc::channel::<Msg>();
        {
            let shared = shared.clone();
            let source = source.to_string();
            std::thread::Builder::new()
                .name("waymux-audio".into())
                .spawn(move || capture_thread(&source, bitrate, &shared, init_tx, tx))
                .map_err(|e| format!("spawn audio thread: {e}"))?;
        }
        let info = init_rx
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| "audio capture did not start within 10 s".to_string())??;
        info!(source, bitrate, "audio capture started");
        Ok(Self {
            info,
            shared,
            rx,
            done: false,
        })
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.shared.abort.store(true, Ordering::Release);
    }
}

impl AudioFeed for AudioCapture {
    fn track(&self) -> AudioTrackInfo {
        self.info.clone()
    }

    fn start(&mut self, t0: Instant) {
        *self.shared.t0.lock().unwrap() = Some(t0);
    }

    fn try_next(&mut self) -> Option<AudioPacket> {
        if self.done {
            return None;
        }
        match self.rx.try_recv() {
            Ok(Msg::Packet(p)) => Some(p),
            Ok(Msg::Done) | Err(mpsc::TryRecvError::Disconnected) => {
                self.done = true;
                None
            }
            Err(mpsc::TryRecvError::Empty) => None,
        }
    }

    fn finish(&mut self, end_ms: i64) -> Vec<AudioPacket> {
        self.shared.end_ms.store(end_ms.max(0), Ordering::Release);
        let mut out = Vec::new();
        // The capture thread needs real time to capture up to `end_ms`
        // (normally only the ~20-60 ms of capture latency).
        let deadline = Instant::now() + Duration::from_millis(2000);
        while !self.done {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                warn!("audio: capture did not reach the end of the video in time");
                break;
            }
            match self.rx.recv_timeout(left) {
                Ok(Msg::Packet(p)) => out.push(p),
                Ok(Msg::Done) | Err(mpsc::RecvTimeoutError::Disconnected) => self.done = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
        self.shared.abort.store(true, Ordering::Release);
        out
    }
}

fn mono_us(base: Instant) -> i64 {
    base.elapsed().as_micros() as i64
}

fn wall_us() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

fn us_to_frames(us: i64) -> usize {
    ((us.max(0) as i128 * RATE as i128 + 500_000) / 1_000_000) as usize
}

fn frames_to_us(frames: usize) -> i64 {
    (frames as i128 * 1_000_000 / RATE as i128) as i64
}

struct Opened {
    input: ffmpeg::format::context::Input,
    encoder: ffmpeg::encoder::Audio,
    frame_size: usize,
    initial_padding: i64,
}

fn open(source: &str, bitrate: u32) -> Result<(Opened, AudioTrackInfo), String> {
    ffmpeg::init().map_err(|e| format!("ffmpeg init: {e}"))?;
    ffmpeg::device::register_all();
    let fmt = ffmpeg::device::input::audio()
        .find(|f| f.name() == "pulse")
        .ok_or("this ffmpeg has no 'pulse' input device (libavdevice built without libpulse)")?;
    let mut opts = ffmpeg::Dictionary::new();
    opts.set("sample_rate", &RATE.to_string());
    opts.set("channels", &CHANNELS.to_string());
    // 20 ms fragments: low capture latency, timestamps every 20 ms.
    opts.set(
        "fragment_size",
        &(RATE as usize / 50 * BYTES_PER_FRAME).to_string(),
    );
    opts.set("name", "waymux");
    opts.set("stream_name", "waymux recording");
    // The session process runs with a cleared environment (no
    // XDG_RUNTIME_DIR), so point libpulse at the user's server explicitly.
    opts.set("server", &crate::audio::pulse_server());
    let input = match ffmpeg::format::open_with(source, &fmt, opts)
        .map_err(|e| format!("open pulse source '{source}': {e}"))?
    {
        ffmpeg::format::context::Context::Input(i) => i,
        _ => return Err("pulse: not an input context".into()),
    };
    {
        let st = input.streams().next().ok_or("pulse source has no stream")?;
        let par = st.parameters();
        // SAFETY: plain field reads of a live AVCodecParameters.
        let (rate, ch) = unsafe {
            let p = par.as_ptr();
            ((*p).sample_rate, (*p).ch_layout.nb_channels)
        };
        if par.id() != ffmpeg::codec::Id::PCM_S16LE || rate != RATE as i32 || ch != CHANNELS as i32
        {
            return Err(format!(
                "pulse source delivers {:?} {rate} Hz {ch} ch, expected s16le 48000 Hz stereo",
                par.id()
            ));
        }
    }

    let codec = ffmpeg::encoder::find_by_name("libopus").ok_or("ffmpeg has no libopus encoder")?;
    let mut enc = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .audio()
        .map_err(|e| format!("opus encoder context: {e}"))?;
    enc.set_rate(RATE as i32);
    enc.set_channel_layout(ffmpeg::ChannelLayout::STEREO);
    enc.set_format(ffmpeg::format::Sample::I16(
        ffmpeg::format::sample::Type::Packed,
    ));
    enc.set_bit_rate(bitrate as usize);
    enc.set_time_base(ffmpeg::Rational::new(1, RATE as i32));
    let mut eopts = ffmpeg::Dictionary::new();
    eopts.set("application", "audio");
    eopts.set("frame_duration", "20");
    let encoder = enc
        .open_as_with(codec, eopts)
        .map_err(|e| format!("open libopus: {e}"))?;
    let frame_size = encoder.frame_size() as usize;
    // SAFETY: field read of the opened AVCodecContext.
    let initial_padding = unsafe { (*encoder.as_ptr()).initial_padding } as i64;
    let codec_private = encoder.extradata().map(<[u8]>::to_vec).unwrap_or_default();
    if frame_size == 0 || codec_private.is_empty() {
        return Err(format!(
            "libopus: unexpected frame_size {frame_size} / extradata {} bytes",
            codec_private.len()
        ));
    }
    let info = AudioTrackInfo {
        codec_id: "A_OPUS".into(),
        codec_private,
        sample_rate: RATE as f64,
        channels: CHANNELS as u64,
        codec_delay_ns: (initial_padding as u64) * 1_000_000_000 / RATE as u64,
        seek_preroll_ns: 80_000_000,
    };
    Ok((
        Opened {
            input,
            encoder,
            frame_size,
            initial_padding,
        },
        info,
    ))
}

fn capture_thread(
    source: &str,
    bitrate: u32,
    shared: &Shared,
    init_tx: mpsc::SyncSender<Result<AudioTrackInfo, String>>,
    tx: mpsc::Sender<Msg>,
) {
    let (mut o, info) = match open(source, bitrate) {
        Ok(v) => v,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    let _ = init_tx.send(Ok(info));
    let base = shared.base;

    // Interleaved s16le bytes not yet encoded, and the monotonic time
    // (µs since `base`) of the first sample in it.
    let mut fifo: VecDeque<u8> = VecDeque::with_capacity(RATE as usize * BYTES_PER_FRAME);
    let mut fifo_head_us: i64 = 0;
    // Monotonic time the next captured sample is expected at.
    let mut next_us: Option<i64> = None;
    // Set once aligned to the video's t=0: samples encoded so far.
    let mut encoded_frames: Option<usize> = None;
    let mut gaps = 0u32;
    let mut gap_us_total = 0i64;
    let mut trims = 0u32;
    let mut max_dev_us = 0i64;
    let mut packets_out = 0u64;
    let mut frame = ffmpeg::frame::Audio::new(
        ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
        o.frame_size,
        ffmpeg::ChannelLayout::STEREO,
    );
    frame.set_rate(RATE);
    let frame_bytes = o.frame_size * BYTES_PER_FRAME;

    loop {
        if shared.abort.load(Ordering::Acquire) {
            return;
        }
        let mut pkt = ffmpeg::Packet::empty();
        match pkt.read(&mut o.input) {
            Ok(()) => {}
            Err(ffmpeg::Error::Eof) => {
                warn!("audio: pulse source ended");
                break;
            }
            Err(ffmpeg::Error::Other { errno }) if errno == libc::EAGAIN => {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            Err(e) => {
                warn!(error = %e, "audio: read failed");
                break;
            }
        }
        let Some(data) = pkt.data() else { continue };
        let n_frames = data.len() / BYTES_PER_FRAME;
        if n_frames == 0 {
            continue;
        }
        // Capture time of this fragment's first sample on our clock.
        let pkt_us = match pkt.pts() {
            Some(wall) => wall - (wall_us() - mono_us(base)),
            None => mono_us(base) - frames_to_us(n_frames),
        };
        let mut skip = 0usize;
        match next_us {
            None => {
                fifo_head_us = pkt_us;
                next_us = Some(pkt_us);
            }
            Some(exp) => {
                let dev = pkt_us - exp;
                max_dev_us = max_dev_us.max(dev.abs());
                if dev > RESYNC_US {
                    // Samples were lost: keep the timeline with silence.
                    let fill = us_to_frames(dev);
                    fifo.extend(std::iter::repeat_n(0u8, fill * BYTES_PER_FRAME));
                    next_us = Some(exp + frames_to_us(fill));
                    gaps += 1;
                    gap_us_total += dev;
                } else if dev < -RESYNC_US {
                    // Overlap (clock jump): drop what we already have.
                    skip = us_to_frames(-dev).min(n_frames);
                    trims += 1;
                }
            }
        }
        let fresh = &data[skip * BYTES_PER_FRAME..n_frames * BYTES_PER_FRAME];
        fifo.extend(fresh.iter().copied());
        next_us = next_us.map(|n| n + frames_to_us(n_frames - skip));

        // Align to the video's t=0 once it is known.
        if encoded_frames.is_none() {
            let t0 = *shared.t0.lock().unwrap();
            match t0 {
                Some(t0) => {
                    let t0_us = t0.saturating_duration_since(base).as_micros() as i64;
                    if fifo_head_us < t0_us {
                        let drop =
                            us_to_frames(t0_us - fifo_head_us).min(fifo.len() / BYTES_PER_FRAME);
                        fifo.drain(..drop * BYTES_PER_FRAME);
                        fifo_head_us += frames_to_us(drop);
                    }
                    if fifo_head_us > t0_us {
                        // Capture started after t=0: lead in with silence.
                        let pad = us_to_frames(fifo_head_us - t0_us).min(RATE as usize);
                        for _ in 0..pad * BYTES_PER_FRAME {
                            fifo.push_front(0);
                        }
                    }
                    fifo_head_us = t0_us;
                    encoded_frames = Some(0);
                    info!(
                        lead_ms = (next_us.unwrap_or(0) - t0_us) / 1000,
                        "audio: aligned to video t=0"
                    );
                }
                None => {
                    // Waiting for the first video frame: keep a bounded tail.
                    let keep = us_to_frames(PRE_ROLL_KEEP_US) * BYTES_PER_FRAME;
                    if fifo.len() > keep {
                        let drop = (fifo.len() - keep) / BYTES_PER_FRAME;
                        fifo.drain(..drop * BYTES_PER_FRAME);
                        fifo_head_us += frames_to_us(drop);
                    }
                    continue;
                }
            }
        }

        let end_ms = shared.end_ms.load(Ordering::Acquire);
        let mut finished = false;
        while fifo.len() >= frame_bytes {
            let done_frames = encoded_frames.unwrap_or(0);
            if end_ms != i64::MAX && frames_to_us(done_frames) / 1000 >= end_ms {
                finished = true;
                break;
            }
            {
                let dst = frame.data_mut(0);
                for (d, s) in dst[..frame_bytes].iter_mut().zip(fifo.drain(..frame_bytes)) {
                    *d = s;
                }
            }
            frame.set_pts(Some(done_frames as i64));
            if let Err(e) = o.encoder.send_frame(&frame) {
                warn!(error = %e, "audio: opus send_frame failed");
            }
            encoded_frames = Some(done_frames + o.frame_size);
            if !drain_encoder(&mut o, &tx, &mut packets_out) {
                return;
            }
        }
        if finished {
            break;
        }
    }

    // Flush the encoder's look-ahead and tell the muxer we're done.
    let _ = o.encoder.send_eof();
    drain_encoder(&mut o, &tx, &mut packets_out);
    let _ = tx.send(Msg::Done);
    info!(
        packets = packets_out,
        seconds = frames_to_us(encoded_frames.unwrap_or(0)) as f64 / 1e6,
        gaps,
        gap_ms_total = gap_us_total / 1000,
        trims,
        max_clock_dev_ms = max_dev_us as f64 / 1000.0,
        "audio capture finished"
    );
}

/// Move every ready Opus packet to the muxer. Returns false when the
/// muxer side is gone.
fn drain_encoder(o: &mut Opened, tx: &mpsc::Sender<Msg>, out: &mut u64) -> bool {
    let mut pkt = ffmpeg::Packet::empty();
    while o.encoder.receive_packet(&mut pkt).is_ok() {
        let (Some(pts), Some(data)) = (pkt.pts(), pkt.data()) else {
            continue;
        };
        // Matroska block time = time of the packet's first input sample =
        // encoder pts + pre-skip (the demuxer subtracts CodecDelay again).
        let start = pts + o.initial_padding;
        let dur = pkt.duration().max(o.frame_size as i64);
        let p = AudioPacket {
            pts_ms: (start * 1000 + RATE as i64 / 2) / RATE as i64,
            duration_ms: (dur * 1000 + RATE as i64 / 2) / RATE as i64,
            data: data.to_vec(),
        };
        if tx.send(Msg::Packet(p)).is_err() {
            return false;
        }
        *out += 1;
    }
    true
}

/// Start the audio capture for `record start --audio`. `source` = "" means
/// the monitor of this session's null sink. Only codecs whose recording
/// thread muxes in-process through `MkvWriter` and calls
/// [`take_thread_audio`] can carry audio; add new ones here when wiring
/// them.
pub fn start_for_codec(
    codec: waymux_protocol::RecordingCodec,
    source: &str,
) -> Result<AudioCapture, String> {
    use waymux_protocol::RecordingCodec as C;
    if !matches!(codec, C::H264Vulkan | C::H264VulkanLossless | C::Av1Vulkan) {
        return Err(format!(
            "--audio is only supported with --codec h264-vulkan, h264-vulkan-lossless or av1-vulkan (got {codec:?})"
        ));
    }
    let source = if source.is_empty() {
        let sink = crate::audio::session_sink().ok_or(
            "--audio needs a session created with `waymux new --audio-sink` \
             (or pass --audio-source <pulse source>)",
        )?;
        format!("{sink}.monitor")
    } else {
        source.to_string()
    };
    let bitrate = std::env::var("WAYMUX_AUDIO_BITRATE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_BITRATE);
    crate::audio::check_source(&source)?;
    AudioCapture::start(&source, bitrate)
}

/// `MkvWriter::new_for_codec` + this thread's audio track (if any). Call it
/// immediately before taking the video's PTS-0 instant.
pub fn mkv_writer<W: std::io::Write + std::io::Seek>(
    inner: W,
    width: u32,
    height: u32,
    codec_private: &[u8],
    codec_id: &str,
) -> std::io::Result<waymux_mux_mkv::MkvWriter<W>> {
    waymux_mux_mkv::MkvWriter::new_for_codec_with_audio(
        inner,
        width,
        height,
        codec_private,
        codec_id,
        take_thread_audio(),
    )
}

/// [`mkv_writer`] for the H.264 recording threads.
pub fn mkv_writer_h264<W: std::io::Write + std::io::Seek>(
    inner: W,
    width: u32,
    height: u32,
    codec_private: &[u8],
) -> std::io::Result<waymux_mux_mkv::MkvWriter<W>> {
    mkv_writer(inner, width, height, codec_private, "V_MPEG4/ISO/AVC")
}
