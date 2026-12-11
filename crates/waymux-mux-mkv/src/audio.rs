// SPDX-License-Identifier: Apache-2.0

//! Optional second (audio) track for [`crate::MkvWriter`].
//!
//! The muxer does not capture or encode audio itself: the caller hands it an
//! [`AudioFeed`] that produces already-encoded packets (e.g. Opus) with
//! timestamps on the same clock as the video track. The writer calls
//! [`AudioFeed::start`] with the instant that video PTS 0 refers to, pulls
//! packets with [`AudioFeed::try_next`] whenever a video frame is written, and
//! interleaves both tracks in timestamp order.

use std::time::Instant;

/// Static description of the audio track, written into the Tracks element.
#[derive(Debug, Clone)]
pub struct AudioTrackInfo {
    /// Matroska codec ID, e.g. `"A_OPUS"`.
    pub codec_id: String,
    /// CodecPrivate bytes (`OpusHead` for Opus).
    pub codec_private: Vec<u8>,
    pub sample_rate: f64,
    pub channels: u64,
    /// Matroska `CodecDelay` in nanoseconds (Opus pre-skip). 0 = omit.
    pub codec_delay_ns: u64,
    /// Matroska `SeekPreRoll` in nanoseconds (80 ms for Opus). 0 = omit.
    pub seek_preroll_ns: u64,
}

/// One encoded audio packet.
#[derive(Debug, Clone)]
pub struct AudioPacket {
    /// Block timestamp in ms relative to the instant given to
    /// [`AudioFeed::start`]. Must be >= 0 and non-decreasing.
    pub pts_ms: i64,
    /// Duration in ms (used for the end-of-audio horizon and Duration).
    pub duration_ms: i64,
    pub data: Vec<u8>,
}

/// Producer of encoded audio packets for [`crate::MkvWriter`].
pub trait AudioFeed: Send {
    /// Track description. Called once, during `MkvWriter` construction.
    fn track(&self) -> AudioTrackInfo;
    /// Called once, at the end of `MkvWriter` construction: `t0` is the
    /// instant video PTS 0 refers to. Audio captured before it is dropped.
    fn start(&mut self, t0: Instant);
    /// Next packet, if one is ready. Must not block.
    fn try_next(&mut self) -> Option<AudioPacket>;
    /// Stop capturing. Returns every remaining packet up to `end_ms`
    /// (may block briefly until audio up to `end_ms` has been captured
    /// and the encoder is flushed).
    fn finish(&mut self, end_ms: i64) -> Vec<AudioPacket>;
}
