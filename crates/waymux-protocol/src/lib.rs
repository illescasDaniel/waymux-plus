// SPDX-License-Identifier: Apache-2.0

//! Wire types and framing for the waymux control protocol.
//!
//! Length-prefixed msgpack frames over a unix socket:
//!
//! ```text
//! [u32 big-endian frame length][msgpack bytes]
//! ```
//!
//! This crate is pure data + framing; it performs no I/O. Callers wrap it
//! with their own transports (tokio for the daemon, a sync socket for tests,
//! a pure-Python implementation for the SDK).

mod codec;
mod messages;

pub use codec::{decode_frame, encode_frame, DecodeError, EncodeError, MAX_FRAME_SIZE};
pub use messages::*;

/// `CreateSessionParams.env` key that asks the daemon for a per-session
/// PipeWire null sink (`waymux new --audio-sink`). The daemon strips it
/// from the session process env, creates the sink through the session and
/// points every spawned app at it (`PULSE_SINK` / `PIPEWIRE_NODE`).
pub const AUDIO_SINK_ENV: &str = "WAYMUX_AUDIO_SINK";

/// Name of the per-session null sink (its monitor source is
/// `<name>.monitor`).
pub fn audio_sink_name(session: &str) -> String {
    format!("waymux-{session}")
}
