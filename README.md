<p align="center">
  <img src="assets/icon.svg" width="96" height="96" alt="waymux-plus icon: a dashed off-screen window with a red recording dot and a plus sign">
</p>

# waymux-plus

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV: Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](Cargo.toml)

**A fork of [waymux](https://gitlab.com/tek.cat/waymux) tuned for one setup: CachyOS (Arch) with an NVIDIA GPU.**

waymux runs headless Wayland sessions that AI agents can drive: spawn an app or a whole nested desktop, inject keys
and clicks, take screenshots and record video, from the `waymux` CLI or its MCP server (`waymux-mcp`). We use it to
let agents drive real desktop apps on a nested KDE Plasma 6 desktop at 300 % scale and record them at 3840x2160,
60 fps, for YouTube videos. This fork collects the fixes and features that setup needed.

> **Scope.** waymux-plus is **tested only on CachyOS with an NVIDIA GPU** (RTX 4070 Laptop, proprietary driver 620,
> KWin 6.8.4, ffmpeg 9.1). Our goal is to make it work there as well as possible. Other distros and GPUs may work,
> but we don't test them. Upstream remains the project home, with full docs at [waymux.dev](https://waymux.dev/).

## How a recording works

<p align="center">
  <img src="assets/recording-pipeline.svg" width="900" alt="Recording pipeline: a nested KWin frame in a dmabuf passes the present barrier, is converted from BGRA to 10-bit P010 by Vulkan compute and encoded by av1_vulkan; in parallel the session's PipeWire null sink monitor is encoded with libopus; both go into one MKV">
</p>

Text version of the diagram:

1. A nested compositor (KWin) draws each frame into a GPU buffer (dmabuf) and commits it to the waymux session.
2. If the commit has no explicit-sync acquire point, the **present barrier** holds the frame until KWin answers a
   ping sent right after `frame.done` + `presented`, which proves its GPU drawing is finished.
3. With `--codec av1-vulkan`, the buffer is imported into Vulkan, converted from BGRA to 10-bit P010 by a compute
   shader and encoded by ffmpeg's `av1_vulkan`. The pixels never leave the GPU.
4. With `--audio`, everything the session's apps play goes to the session's own PipeWire null sink; its monitor is
   encoded as 48 kHz stereo Opus.
5. Both tracks are written to one MKV file.

## What we changed

Everything else is upstream waymux, unchanged.

| Change | Why | Commit |
|---|---|---|
| Build against ffmpeg 9 (`ffmpeg-next` / `ffmpeg-sys-next` 9.1); `-vsync` -> `-fps_mode` | the 8.1 bindings reference codec ids ffmpeg 9 removed; ffmpeg 9 removed `-vsync`, so the CPU/NVENC recorders wrote empty files | [`db0b037`](https://github.com/illescasDaniel/waymux-plus/commit/db0b037) |
| Re-send the toplevel configure after `wp_fractional_scale` | nested KWin applies the host scale only on a later configure; it stayed at 1x | [`db0b037`](https://github.com/illescasDaniel/waymux-plus/commit/db0b037) |
| Match the desktop output by buffer size (logical size x scale) | at scale 3 every desktop frame was rejected | [`db0b037`](https://github.com/illescasDaniel/waymux-plus/commit/db0b037) |
| Whole-desktop recording follows KWin's primary-layer subsurface, primes from subsurfaces and ignores the 1x1 toplevel buffer | KWin 6.8 draws on a subsurface: recordings had 0 frames | [`db0b037`](https://github.com/illescasDaniel/waymux-plus/commit/db0b037) |
| Advertise only DRM modifiers that both EGL and the Vulkan encoder can import (`WAYMUX_ADVERTISE_ALL_EGL_MODIFIERS=1` restores the old list) | KWin picked an NVIDIA modifier the Vulkan encoder can't import: 0 frames | [`db0b037`](https://github.com/illescasDaniel/waymux-plus/commit/db0b037) |
| `WAYMUX_TEE_TRACE=1` | logs every recorded commit (surface, buffer, fence state) for debugging | [`db0b037`](https://github.com/illescasDaniel/waymux-plus/commit/db0b037) |
| **Present barrier** for zero-copy recordings (`WAYMUX_NO_PRESENT_BARRIER=1` turns it off) | half-drawn frames (no panel, no title bars): nested KWin commits right after `glFlush()` without an acquire point, and NVIDIA attaches no implicit dmabuf fences, so the encoder read buffers KWin was still drawing | [`98a20f3`](https://github.com/illescasDaniel/waymux-plus/commit/98a20f3) |
| **Opus audio**: `waymux new --audio-sink`, `waymux record start --audio` / `--audio-source <src>` | recordings had no sound, and session apps must never play on the host speakers | [`3854c21`](https://github.com/illescasDaniel/waymux-plus/commit/3854c21), [`69fc546`](https://github.com/illescasDaniel/waymux-plus/commit/69fc546) |
| **New codec `av1-vulkan`**: zero-copy 10-bit AV1 via Vulkan Video | native AV1 footage straight from the GPU, much smaller than `h264-vulkan` | [`14ef3d7`](https://github.com/illescasDaniel/waymux-plus/commit/14ef3d7) |
| **Lighter live view**: `WAYMUX_VIEWER_DOWNSCALE=k` (integer GPU box-filter downscale inside the viewer's BGRA->NV12 pass), `WAYMUX_VIEWER_VIEW_ONLY=1`, first frame primed at `viewer start` | watch an agent's 4K desktop live in a browser tab without touching the 4K60 recording; an idle nested KWin left the stream black until its next redraw | [`4847427`](https://github.com/illescasDaniel/waymux-plus/commit/4847427) and the commit after it |
| **One reference frame per AV1 P frame** (`WAYMUX_AV1_REFS`, default 1) | damaged stretches in `av1-vulkan` recordings: blocky, doubled text after a scroll or re-layout until the next keyframe. ffmpeg 9.1's `av1_vulkan` gives a P frame two references, names the older one LAST2 for the driver but writes LAST2 = the previous frame into the frame header, so the decoder predicts from the wrong picture | [`28ba0aa`](https://github.com/illescasDaniel/waymux-plus/commit/28ba0aa) |

## Quick start

Build (see [Requirements and limits](#requirements-and-limits)). If `vulkan-headers` is not installed system-wide,
point the compiler at an unpacked copy:

```sh
C_INCLUDE_PATH=/path/to/vulkan-headers/usr/include cargo build --release
export PATH="$PWD/target/release:$PATH"
```

Binaries in `target/release/`: `waymux` (CLI), `waymuxd` (daemon, auto-started by the first `waymux` command),
`waymux-session`, `waymux-mcp` (MCP server) and `waymux-attach`.

Record a session at 3840x2160 (logical 1280x720 at scale 3) with AV1 video and Opus audio:

```sh
# Session with its own audio sink (waymux-hd); apps started with `waymux spawn` play into it.
waymux new hd --size 1280x720 --scale 3 --audio-sink

# Start what you want to record. Our tested setup is a nested Plasma 6 desktop: see
# "Spawn a full Plasma 6 desktop" in docs/upstream-readme.md.

waymux record start hd --codec av1-vulkan --mode whole-desktop --min-fps 60 --audio
# ... drive it: waymux key / click / inject, waymux screenshot-desktop hd -o /tmp/hd.png ...
waymux record stop hd        # MKV in ~/.local/share/waymux/recordings/

waymux rm hd
```

Options added by this fork:

| Option | Meaning |
|---|---|
| `waymux new --audio-sink` | creates the PipeWire null sink `waymux-<name>` (removed when the session exits); spawned apps get `PULSE_SINK` / `PIPEWIRE_NODE` pointing at it. Implies `--share-audio` |
| `waymux record start --audio` | records the session's sink as Opus in the same MKV (48 kHz stereo) |
| `waymux record start --audio-source <src>` | records any PulseAudio/PipeWire source instead (e.g. `some-sink.monitor`); implies `--audio` |
| `--codec av1-vulkan` | zero-copy AV1, 10-bit 4:2:0, constant QP, no B-frames, one reference frame |
| `WAYMUX_AV1_QP` | AV1 quantizer, default 24, capped at 25 |
| `WAYMUX_AV1_BITS` | `10` (P010, default) or `8` (NV12) |
| `WAYMUX_AV1_GOP` | keyframe interval in frames, default 120 |
| `WAYMUX_AV1_REFS` | reference frames per P frame, default 1; `0` = ffmpeg's default (2), which corrupts the stream (A/B tests only) |
| `WAYMUX_AUDIO_BITRATE` | Opus bitrate in bit/s, default 192000 |
| `WAYMUX_NO_PRESENT_BARRIER=1` | turns the present barrier off (for A/B tests) |
| `WAYMUX_ADVERTISE_ALL_EGL_MODIFIERS=1` | advertises every EGL modifier again (upstream behaviour) |
| `WAYMUX_TEE_TRACE=1` | logs each recorded commit |
| `WAYMUX_VIEWER_DOWNSCALE=k` | browser viewer at 1/k of the desktop size (3 = 4K -> 720p), downscaled on the GPU; set on `waymux serve` |
| `WAYMUX_VIEWER_VIEW_ONLY=1` | the browser viewer ignores browser input |

A live view that leaves the recording alone (720p30, what we use with the Claude desktop app's browser pane):

```sh
WAYMUX_VIEWER_CODEC=h264-vulkan WAYMUX_VIEWER_DOWNSCALE=3 WAYMUX_VIEWER_MAX_FPS=30 WAYMUX_VIEWER_VIEW_ONLY=1 waymux serve
waymux --json viewer start <session> --bind 127.0.0.1    # prints the URL
```

The MCP server exposes the new flags too: `waymux_new.audio_sink`, `waymux_record_start.audio` / `audio_source`.

## Requirements and limits

- Rust 1.88+ (the toolchain file pins `stable`). Go 1.26+ only for the WebRTC viewer bridge (upstream).
- Wayland, ffmpeg with its development headers (this fork is built and tested with ffmpeg 9.1), Vulkan headers and
  your GPU's Vulkan driver. `av1-vulkan` needs an ffmpeg with the `av1_vulkan` encoder (ffmpeg 8+) and a GPU with
  Vulkan AV1 encode.
- Audio needs PipeWire with `pipewire-pulse`, and an ffmpeg whose libavdevice has the `pulse` input and libopus.
- `--audio` works with `h264-vulkan`, `h264-vulkan-lossless` and `av1-vulkan` only.
- `WAYMUX_AV1_QP` is capped at 25: on NVIDIA (driver 620, ffmpeg 9.1) a higher QP produces AV1 that can't be
  decoded, also with the plain ffmpeg CLI.
- `av1-vulkan` uses one reference frame: with ffmpeg 9.1's default of two, the frame header and the driver disagree on
  which picture LAST2 is (`vulkan_encode_av1.c`, `init_pic_params`), and the decoded video mixes old and new content.
- The code also lists AMD RDNA3+ and Intel Arc as AV1-encode GPUs, but only NVIDIA is tested here.
- The present barrier relies on how KWin handles `presented` (it finishes the frame's GPU work first), not on a
  protocol guarantee. A client that doesn't answer within 500 ms is recorded without the barrier until it answers
  a ping again.

## Measured results

Measured on Daniel's CachyOS + NVIDIA machine (RTX 4070 Laptop, KWin 6.8.4, nested Plasma 6 at 300 %, 3840x2160)
in December 2026, as reported in the linked commits (messages and, for file size, the README row 14ef3d7 added).
Not reproduced on other hardware.

| What | Result | Source |
|---|---|---|
| Half-drawn frames, 27 s Kate take | 94 and 83 with the barrier off; 0, 0, 0 with it on; unique frames unchanged | [`98a20f3`](https://github.com/illescasDaniel/waymux-plus/commit/98a20f3) |
| Present barrier cost (pong wait) | median 0.5 ms, p95 2.7 ms, max 9 ms | [`98a20f3`](https://github.com/illescasDaniel/waymux-plus/commit/98a20f3) |
| Opus A/V sync, 3-minute flash + beep clip | 93/93 events, offset mean -0.2 ms (sd 5.6 ms), drift 0.3 ms/min, no gaps | [`3854c21`](https://github.com/illescasDaniel/waymux-plus/commit/3854c21) |
| Opus level, looped sample during the Kate demo | -21.4 LUFS, same as the source; audio length = video length | [`3854c21`](https://github.com/illescasDaniel/waymux-plus/commit/3854c21) |
| File size, 4K60 Kate demo | `av1-vulkan` ~12 MB vs `h264-vulkan` ~250 MB | [`14ef3d7`](https://github.com/illescasDaniel/waymux-plus/commit/14ef3d7) |
| 4K60 `av1-vulkan` recording with the live viewer open | 59.9-60.0 fps and 0 half-drawn frames with no viewer, 720p30, 1080p30 and 1080p60; the browser pane plays 720p30 smoothly (29.9 fps painted, 0 dropped), 1080p falls behind there | live-view commits (this README row) |
| Damaged GOPs, 57-85 s scroll + typing test in Kate (`av1_damage_test.sh` in the video repo) | 10, 12, 6, 4, 7 with 2 references (11 at QP 16 + GOP 30); 0 in 11 takes with 1 reference (hits from a page step landing on a keyframe left out, each checked clean by eye); file size unchanged (34 vs 34-39 MB) | [`28ba0aa`](https://github.com/illescasDaniel/waymux-plus/commit/28ba0aa) |

## Tests

```sh
cargo test
```

`cargo test` runs the workspace tests, including the few unit tests this fork added (audio muxing, AV1)
and one adjusted CLI test. The GitHub Actions workflows inherited from upstream currently fail on this
fork (toolchain setup and a `cargo deny` advisory), so there is no CI badge. Our changes were checked by hand with
the recordings above.

## Documentation

- [Upstream README](docs/upstream-readme.md): everything waymux does (sessions, Chromium, nested Plasma 6,
  recording codecs, headless CI, browser viewer, MCP, `--json` output, compositor support).
- [waymux.dev](https://waymux.dev/): upstream docs and guides.
- [ARCHITECTURE.md](ARCHITECTURE.md), [ROADMAP.md](ROADMAP.md), [CHANGELOG.md](CHANGELOG.md) (upstream).
- [docs/headless-ci-testing.md](docs/headless-ci-testing.md), [docs/laptop-local-viewer.md](docs/laptop-local-viewer.md).

## License and credit

waymux-plus is a fork of [waymux](https://gitlab.com/tek.cat/waymux) by WayMux LLC, licensed under the
[Apache License 2.0](LICENSE); see [NOTICE](NOTICE). The web viewer
(`crates/waymux-neko-bridge`) is a vendored fork of [neko](https://github.com/m1k1o/neko) (Apache-2.0).
