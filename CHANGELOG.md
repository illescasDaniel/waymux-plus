# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - Unreleased

### Added (waymux-plus)

- Prebuilt x86_64 Linux tarball: `scripts/package.sh` and the `release tarball`
  GitHub Actions workflow build the binaries together with a GPL
  corresponding-source tarball. Pushing a `v*` tag attaches both to a draft
  release.

### Changed (waymux-plus)

- Self-contained FFmpeg: `scripts/build.sh` builds FFmpeg master (pinned to
  `e53cfee`, in `ffmpeg/pins.sh`), x264 and libopus from source, static and
  with only the components waymux uses (`ffmpeg/components.sh`), and links them
  into `waymux-session`. A system update can no longer swap the encoder: on
  2026-12-20 a CachyOS update removed `libx265.so.217`, the old FFmpeg-master
  build stopped starting, and sessions silently fell back to FFmpeg 9.1 and its
  damaged-frames `av1_vulkan`. Damage test on the new build: 0 damaged GOPs,
  60 fps.
- The ffmpeg-CLI recorders (`ffv1`, `x264-lossless`, `h264-nvenc`,
  `h264-vaapi`) and the viewer encoder run `waymux-ffmpeg`, the `ffmpeg`
  program from the same pinned build, installed next to `waymux-session`
  (`WAYMUX_FFMPEG` overrides it; without either they use `ffmpeg` from `PATH`).
- Binaries built this way are GPLv3-or-later (FFmpeg `--enable-gpl
  --enable-version3`, x264). The source stays Apache-2.0. See README,
  "License and credit".

## [0.3.0] - 2026-12-14

The first waymux-plus release: upstream waymux plus the fork's CachyOS/NVIDIA
fixes and recording features (details and measurements in the README, "What we
changed").

### Fixed (waymux-plus)

- `av1-vulkan` recordings no longer show damaged stretches (blocky, doubled
  text after a scroll or re-layout until the next keyframe). ffmpeg 9.1's
  `av1_vulkan` gives P frames two references and then names the older one LAST2
  for the driver while the frame header maps LAST2 to the previous frame; waymux
  now uses one reference frame (`WAYMUX_AV1_REFS`, default 1). Scroll + typing
  test: 4-12 damaged GOPs per take before, 0 in 11 takes after.
- Half-drawn frames in zero-copy recordings of nested KWin (present barrier,
  `WAYMUX_NO_PRESENT_BARRIER=1` turns it off).
- Builds against ffmpeg 9; nested KWin at a fractional/integer scale, its
  primary-layer subsurface and DRM modifiers now record (no more 0-frame files).

### Added (waymux-plus)

- `--codec av1-vulkan`: zero-copy 10-bit AV1 via Vulkan Video.
- Opus audio: `waymux new --audio-sink`, `waymux record start --audio` /
  `--audio-source <src>`.
- Lighter live view: `WAYMUX_VIEWER_DOWNSCALE`, `WAYMUX_VIEWER_VIEW_ONLY`, first
  frame primed at `viewer start`.

### Added

- New `--codec x264-lossless` recording codec: RGB-lossless H.264 (libx264rgb,
  `-qp 0 -preset ultrafast`). CPU-encoded like FFV1 but lighter, inherently
  multithreaded, and much smaller files; on a constrained CI runner it roughly
  doubles FFV1's unique-frame throughput and reaches parity with the usual
  Xvfb + ffmpeg x11grab recipe. Requires a libx264-enabled ffmpeg (driven via
  the subprocess; waymux itself does not link it).

### Changed

- FFV1 recording is now multithreaded (`-slices 4 -threads 0`); it was
  single-threaded, the encode ceiling on multi-core runners.
- A dedicated writer thread now owns ffmpeg's stdin so frame capture and
  conversion overlap the pipe write (the encoder is the only throughput limit).
- The x264 path feeds ffmpeg `bgr0` (libx264rgb-native) to skip a per-frame
  `bgra -> bgr0` swscale conversion.

### Fixed

- `record start --codec hevc-vulkan-lossless` now fails fast with a clear error
  when the GPU does not expose Vulkan-video HEVC 4:4:4 (Hi444) encode caps
  (e.g. integrated AMD parts), instead of starting a recording that silently
  writes no file. Use `ffv1-vulkan` for portable GPU-lossless capture.

## [0.2.0]

The first public, open-source release of the waymux CLI, daemon, session
compositor, and MCP server (Apache-2.0).

### Added

- **CLI machine surface (Phase 1).** A stable `--json` envelope on every verb:
  success is `{"ok":true,"verb":"<verb>","data":{...}}`, failure is
  `{"ok":false,"verb":"<verb>","error":{"code":"E_...","message":"..."}}` with a
  non-zero exit, and the streaming verbs (`events`, `logs`) emit
  newline-delimited JSON. Screenshots return the PNG base64 in `data.png_b64`.
- New CLI verbs: `tag` plus `windows --tag` filtering, `record status`
  (symmetric with `viewer status`), and a native `viewer token` mint.
- Batched `inject` (one round trip per op batch) and implemented touch
  injection (`InjectTouch`). `InjectSelector` remains a documented reserved
  slot; resolve the target with `windows` / `wait` and an explicit `window_id`.
- Single-command onboarding: `waymux serve` runs the daemon from the one binary,
  and local verbs auto-spawn a background `waymuxd` when its socket is absent
  (opt out with `WAYMUX_NO_AUTOSPAWN`). The neko-bridge binary is auto-located.
- **MCP server (Phase 2).** `waymux-mcp` exposes every discrete request/response
  CLI verb to AI agents over the Model Context Protocol by executing the CLI
  through an argument vector (no shell string, so no command injection). The
  streaming verbs (`events`, `logs`) and the credential-writing `login` are
  intentionally excluded. Contract tests pin the MCP tool set to the CLI verbs,
  and a regression test locks in the no-shell guarantee.

### Changed

- niri (Smithay) is validated as a nested inner compositor (hardware-rendered;
  on AMD it needs `AMD_DEBUG=nodcc` / `RADV_DEBUG=nodcc`, the same untiled-output
  workaround KWin uses), alongside KWin / Plasma 6 and direct Wayland clients.

### Fixed

- End-to-end triage fixes from validating the recording and live-viewer paths
  with a nested compositor.

[0.4.0]: https://github.com/illescasDaniel/waymux-plus/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/illescasDaniel/waymux-plus/releases/tag/v0.3.0
[0.2.0]: https://gitlab.com/tek.cat/waymux/-/releases/v0.2.0
