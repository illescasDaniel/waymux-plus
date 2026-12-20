#!/usr/bin/env bash
# Build waymux-plus self-contained: FFmpeg from the pinned sources in ffmpeg/pins.sh (static,
# only the components in ffmpeg/components.sh) linked into waymux-session, then `cargo build`.
# The ffmpeg program from the same build is installed as target/<profile>/waymux-ffmpeg; the
# session runs it for the ffmpeg-CLI recorders and the viewer encoder.
#
#   scripts/build.sh [extra cargo args]     e.g. scripts/build.sh --profile release-prod
#
#   WAYMUX_DEPS_DIR  where FFmpeg and its deps are fetched and built (default <repo>/.deps;
#                    survives `cargo clean`)
#
# Needs: git, make, cc, cmake, pkg-config, nasm, glslc, the libva/libdrm/libpulse/gbm/wayland/
# xkbcommon dev files, a Rust toolchain and libclang (bindgen).
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps=${WAYMUX_DEPS_DIR:-$repo/.deps}

"$repo/ffmpeg/build-ffmpeg.sh" --work "$deps/ffmpeg"
prefix=$(cd "$deps/ffmpeg/prefix" && pwd -P)

profile=release
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case ${args[i]} in
    --profile) profile=${args[i + 1]} ;;
    --profile=*) profile=${args[i]#--profile=} ;;
  esac
done
[ "$profile" = dev ] && outdir=debug || outdir=$profile
[ ${#args[@]} -gt 0 ] && [[ " ${args[*]} " == *" --profile"* ]] || args=(--release "${args[@]}")

cd "$repo"
echo "building waymux-plus $(git log --oneline -1 2>/dev/null || true) with FFmpeg $(sed -n 's/.*FFmpeg.git *\([0-9a-f]\{12\}\).*/\1/p' "$prefix/pins.sh")"
PKG_CONFIG_PATH=$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH} \
  WAYMUX_FFMPEG_PREFIX=$prefix \
  cargo build "${args[@]}" --features waymux-session/static-ffmpeg

out=$repo/target/$outdir
install -m 755 "$prefix/bin/ffmpeg" "$out/waymux-ffmpeg"

# Nothing may load a codec library from the host: only the private static build counts.
bad=0
for f in "$out"/waymux "$out"/waymuxd "$out"/waymux-session "$out"/waymux-attach "$out"/waymux-mcp \
  "$out"/waymux-ffmpeg; do
  [ -f "$f" ] || continue
  if readelf -d "$f" | grep NEEDED | grep -E 'lib(av|sw|postproc|x26|opus|vpx|dav1d|aom|SvtAv1)'; then
    echo "error: $f links a host codec library (above)" >&2
    bad=1
  fi
done
[ $bad = 0 ] || exit 1
echo "ok: $out/waymux-session and $out/waymux-ffmpeg use the static FFmpeg from $prefix"
