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
> KWin 6.8.4, FFmpeg master `e53cfee` built in). Our goal is to make it work there as well as possible. Other distros and GPUs may work,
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
| **Self-contained FFmpeg**: `scripts/build.sh` builds FFmpeg master (pinned in `ffmpeg/pins.sh`), x264 and libopus from source, static, with only the components waymux uses, links them into `waymux-session` and installs the matching `ffmpeg` program as `waymux-ffmpeg` (which the ffmpeg-CLI recorders and the viewer now run) | a CachyOS update removed `libx265.so.217`: our FFmpeg master build stopped starting and sessions fell back to the system FFmpeg 9.1 and its damaged-frames `av1_vulkan`. Now no system update can swap the encoder under us | [`5bb73c3`](https://github.com/illescasDaniel/waymux-plus/commit/5bb73c3) ([details](#self-contained-ffmpeg)) |

## Quick start

Build (see [Requirements and limits](#requirements-and-limits)):

```sh
scripts/build.sh                  # FFmpeg + deps into .deps/ (first run ~5 min), then cargo build --release
export PATH="$PWD/target/release:$PATH"
```

Binaries in `target/release/`: `waymux` (CLI), `waymuxd` (daemon, auto-started by the first `waymux` command),
`waymux-session`, `waymux-ffmpeg`, `waymux-mcp` (MCP server) and `waymux-attach`. A plain `cargo build --release`
still works and links the system FFmpeg instead (development only: its `av1_vulkan` may have the bug above).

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
- Wayland and your GPU's Vulkan driver; `av1-vulkan` needs a GPU with Vulkan AV1 encode.
- `scripts/build.sh` needs git, make, a C compiler, cmake, pkg-config, nasm, glslc (shaderc), libclang (bindgen) and
  the libva, libdrm, libpulse, gbm, wayland and xkbcommon development files. It fetches everything else (FFmpeg,
  x264, libopus, nv-codec-headers, Vulkan-Headers). No system FFmpeg or vulkan-headers package is needed.
- Audio needs PipeWire with `pipewire-pulse`.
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
| Static FFmpeg build (master `e53cfee`, 2026-12-20): same damage test, then `h264-nvenc` and `av1-vulkan --audio` | `av1-vulkan`: 0 damaged GOPs, 60.01 fps (3414 frames in 56.9 s). `h264-nvenc`: ran in `waymux-ffmpeg` (checked through `/proc/<pid>/exe`), 3478 frames in 57.0 s, decodes clean. `--audio`: a 440 Hz tone played in the session came out as an Opus track peaking at -20.9 dBFS. No libav*, x264 or opus mapped from `/usr/lib` by the session (except libsndfile's own libopus, see above) | [`5bb73c3`](https://github.com/illescasDaniel/waymux-plus/commit/5bb73c3) |

## Self-contained FFmpeg

`scripts/build.sh` is the build entry point. It runs `ffmpeg/build-ffmpeg.sh`, then
`cargo build --release --features waymux-session/static-ffmpeg`, installs `waymux-ffmpeg`, and fails if any binary
still links a codec library from the host.

- **Pins** (`ffmpeg/pins.sh`, one line each, full commit SHAs): FFmpeg master
  [`e53cfee`](https://github.com/FFmpeg/FFmpeg/commit/e53cfee1478d71c9b50d9b720cc93211b1fc4c10) (2026-12-20; the
  first master that passed the AV1 damage test with 0 damaged GOPs), x264 `stable` `b35605a`, libopus 1.6.1,
  nv-codec-headers 13.1.15.0, Vulkan-Headers 1.4.363. To bump one, change its line, run `scripts/build.sh`, then the
  damage test (Measured results).
- **Components** (`ffmpeg/components.sh`): FFmpeg is configured with `--disable-everything --disable-autodetect`
  and gets only what waymux uses: the libx264, libx264rgb, ffv1, h264_nvenc, h264_vaapi, av1_vulkan,
  hevc_vulkan, ffv1_vulkan and libopus encoders, the rawvideo input, the matroska and h264 muxers, the pulse
  input, the VA-API filters, and Vulkan, VA-API, libdrm, NVENC/NVDEC. Adding a codec is one line in its list. The
  script stops if configure drops or doesn't know a listed component.
- **Where**: `.deps/ffmpeg/` in the checkout (`WAYMUX_DEPS_DIR` moves it; `cargo clean` leaves it alone). Each
  set of pins and components builds into its own `prefix-<hash>`, so a bump never breaks the previous build.
- **What the binaries still load from the host** (`readelf -d`, direct dependencies): glibc, libgcc_s, libgbm,
  libdrm, libva, libva-drm, libwayland-client/-server, libxkbcommon and libpulse. The Vulkan loader and the NVIDIA
  driver (CUDA/NVENC) are opened at run time. No libav*, x264, x265 or opus. One caveat: `ldd` also lists
  `/usr/lib/libopus.so.0`, because libpulse loads libsndfile, which links it. Our encoder doesn't use it: the
  static libopus is linked into the binaries and not exported, so libsndfile gets its own copy.
- **Reusable**: `ffmpeg/build-ffmpeg.sh --work <dir> [--pins <file>] [--components <file>]` works outside this repo
  (melty pins the same FFmpeg commit).
- **Bindings**: the pinned FFmpeg is newer than `ffmpeg-next` 9.1 knows, so the `static-ffmpeg` feature also turns
  on `ffmpeg-next/non-exhaustive-enums`. Without it, `ffmpeg-next` doesn't compile against the newer headers
  (`AV_CODEC_ID_PCM_PAMF`).
- `WAYMUX_FFMPEG=<path>` overrides which ffmpeg program the session runs (default: `waymux-ffmpeg` next to
  `waymux-session`, else `ffmpeg` on `PATH`).

### Prebuilt tarball

`scripts/package.sh [version]` writes to `dist/`. It produces `waymux-plus-<version>-x86_64-linux.tar.gz` (the seven
binaries with debug info stripped, plus licences, `INSTALL.md` and `SOURCE.md`), `waymux-plus-<version>-source.tar.gz`
(this repo plus the pinned FFmpeg, x264, libopus, nv-codec-headers and Vulkan-Headers sources) and `SHA256SUMS`. The
GitHub Actions workflow `release tarball` (`.github/workflows/release-tarball.yml`, Ubuntu 24.04, so glibc 2.39+)
runs it:

- **Manual run:** uploads the three files as a workflow artifact.
- **Pushing a `v*` tag:** the tag must equal the Cargo version, and the files are attached to a *draft* release whose
  notes are the CHANGELOG section. Publishing the draft stays manual.
- **Always ship both tarballs together.** The binaries are GPLv3 and the source tarball is their source offer.
- **glslc:** Ubuntu's `glslc` (shaderc 2023.8) can't target Vulkan 1.4, and without that FFmpeg leaves out
  `ffv1_vulkan`. The job takes `glslc` alone from the pinned LunarG Vulkan SDK 1.4.370.0 and checks LunarG's sha256.
- **Tested in a local `ubuntu:24.04` container** with the same steps. The binaries it built recorded the damage test
  on the CachyOS machine with 0 damaged GOPs at 60.01 fps. An earlier run, during heavy load from another job, showed
  1 borderline hit (score 0.064) and a stretched timeline.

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

**Binaries built with `scripts/build.sh` are GPLv3-or-later.** They link FFmpeg configured with `--enable-gpl
--enable-version3` (GPLv3+) and x264 (GPLv2+), plus libopus (BSD-3-Clause), nv-codec-headers (MIT) and
Vulkan-Headers (Apache-2.0/MIT). This works with upstream's licence: Apache-2.0 code may be combined into a GPLv3
work (it may not into a GPLv2-only one, which is why the build uses GPL version 3). The waymux-plus source stays
Apache-2.0. Anyone who distributes those binaries, for example as a prebuilt tarball, must also offer the
corresponding source under GPLv3: waymux-plus at that commit, the pinned FFmpeg, x264 and libopus sources, and the
build scripts. `ffmpeg/build-ffmpeg.sh` refuses a configuration that isn't "GPL version 3 or later". A plain
`cargo build` against the system FFmpeg is covered by that FFmpeg's own licence (CachyOS's is also GPL).
