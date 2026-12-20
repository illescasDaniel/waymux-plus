# What the private FFmpeg build contains (sourced by build-ffmpeg.sh). It starts from
# --disable-everything --disable-autodetect, so only what is listed here is built.
# Adding a codec/filter/muxer is one line in the matching list; then re-run scripts/build.sh.
# A different project (e.g. melty) can pass its own copy of this file: build-ffmpeg.sh --components <file>.

FFMPEG_ENCODERS=(
  libx264          # viewer: --codec h264-software / x264
  libx264rgb       # --codec x264-lossless
  ffv1             # --codec ffv1 (ffmpeg CLI)
  h264_nvenc       # --codec h264-nvenc, viewer NVENC
  h264_vaapi       # --codec h264-vaapi, in-process VA-API path, viewer VA-API
  av1_vulkan       # --codec av1-vulkan
  hevc_vulkan      # --codec hevc-vulkan-lossless
  ffv1_vulkan      # --codec ffv1-vulkan
  libopus          # --audio
)
FFMPEG_DECODERS=(
  rawvideo         # ffmpeg CLI reads raw frames from a pipe
)
FFMPEG_DEMUXERS=(
  rawvideo
)
FFMPEG_MUXERS=(
  matroska         # ffmpeg CLI recordings
  h264             # viewer: -f h264 pipe:1
)
FFMPEG_PROTOCOLS=(
  file
  pipe
)
FFMPEG_INDEVS=(
  pulse            # --audio source (libpulse, talks to pipewire-pulse)
)
# (buffer/buffersink/abuffer/abuffersink, the graph endpoints, are always built.)
FFMPEG_FILTERS=(
  format aformat null anull scale aresample   # what the ffmpeg CLI auto-inserts
  hwupload hwmap scale_vaapi              # VA-API paths
)
FFMPEG_BSFS=(
  h264_mp4toannexb # h264 muxer
)
FFMPEG_PARSERS=()
FFMPEG_HWACCELS=()

# Libraries and hardware APIs. libx264 and libopus come from the pinned sources
# (pins.sh); the rest are host interfaces (libva, libdrm, libpulse) or are
# loaded at run time (Vulkan loader, CUDA/NVENC driver).
FFMPEG_FEATURES=(
  --enable-libx264 --enable-libopus --enable-libpulse
  --enable-libdrm --enable-vaapi --enable-vulkan
  --enable-ffnvcodec --enable-nvenc --enable-nvdec
)
FFMPEG_PROGRAMS=(--enable-ffmpeg --disable-ffprobe --disable-ffplay)
