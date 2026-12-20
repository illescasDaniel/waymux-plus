# Pinned sources for the private FFmpeg build (sourced by build-ffmpeg.sh).
# Bump a pin: change its commit (and tag, when it has one), run scripts/build.sh, then
# the av1 damage test (README, "Self-contained FFmpeg"). Each line: name, URL, full commit, tag or "-".
# The tag, when given, is fetched and must point at the commit.
PINS=(
  "ffmpeg           https://github.com/FFmpeg/FFmpeg.git            e53cfee1478d71c9b50d9b720cc93211b1fc4c10 -"
  "x264             https://code.videolan.org/videolan/x264.git     b35605ace3ddf7c1a5d67a2eb553f034aef41d55 -"
  "opus             https://github.com/xiph/opus.git                22244de5a79bd1d6d623c32e72bf1954b56235be v1.6.1"
  "nv-codec-headers https://github.com/FFmpeg/nv-codec-headers.git  0a6fba9a2820628b8103464f4c8753ee05838baa n13.1.15.0"
  "vulkan-headers   https://github.com/KhronosGroup/Vulkan-Headers.git 6802bb4733b63ed5efd3adb308a6c885ef180ea1 v1.4.363"
)
