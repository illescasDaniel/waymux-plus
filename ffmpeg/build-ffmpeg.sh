#!/usr/bin/env bash
# Build a private, static FFmpeg (plus x264, libopus, nv-codec-headers, Vulkan-Headers) from the
# pinned sources in pins.sh, with only the components in components.sh. Reusable outside waymux-plus:
#
#   build-ffmpeg.sh --work <dir> [--pins <file>] [--components <file>] [--jobs N]
#
# Result: <work>/prefix (a symlink to <work>/prefix-<hash>) with include/, lib/*.a, lib/pkgconfig/
# and bin/ffmpeg. The hash covers pins, components and this script, so changing any of them builds a
# new prefix next to the old one; nothing is deleted. Re-running with nothing changed is a no-op.
#
# Build tools from the host: git, make, a C compiler, cmake, pkg-config, nasm, glslc (shaderc;
# compiles ffv1_vulkan's shaders at build time) and the libva, libdrm and libpulse dev files.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pins=$here/pins.sh
components=$here/components.sh
work=
jobs=$(nproc)
while [ $# -gt 0 ]; do
  case $1 in
    --work) work=$2; shift 2 ;;
    --pins) pins=$2; shift 2 ;;
    --components) components=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    *) echo "build-ffmpeg: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$work" ] || { echo "usage: build-ffmpeg.sh --work <dir> [--pins F] [--components F] [--jobs N]" >&2; exit 2; }
mkdir -p "$work"
work=$(cd "$work" && pwd)

# shellcheck source=pins.sh
source "$pins"
# shellcheck source=components.sh
source "$components"

need() {
  command -v "$1" >/dev/null || { echo "build-ffmpeg: '$1' not found on PATH${2:+ ($2)}" >&2; exit 1; }
}
need git; need make; need cc; need cmake; need pkg-config
need nasm "x86 assembler for x264 and FFmpeg"
need glslc "GLSL compiler from shaderc, needed for ffv1_vulkan"

hash=$(cat "$pins" "$components" "${BASH_SOURCE[0]}" | sha256sum | cut -c1-12)
prefix=$work/prefix-$hash
log=$work/logs-$hash
if [ -f "$prefix/.complete" ]; then
  ln -sfn "prefix-$hash" "$work/prefix"
  echo "build-ffmpeg: up to date ($prefix)"
  exit 0
fi
mkdir -p "$prefix" "$log" "$work/src" "$work/build"

declare -A url commit tag
for line in "${PINS[@]}"; do
  read -r n u c t <<<"$line"
  url[$n]=$u; commit[$n]=$c; tag[$n]=$t
done

# Check out <name> at its pinned commit in $work/src/<name> (shallow; reuses an existing clone).
# Every build below runs out of tree, in $work/build/<name>-<hash>, so the checkouts stay clean.
# A plain directory (no .git) there is used as-is: that is how the release source tarball's third-party/
# sources build offline.
fetch() {
  local n=$1 d=$work/src/$1
  if [ -d "$d" ] && [ ! -e "$d/.git" ]; then
    echo "build-ffmpeg: using $n from $d as-is (not a git checkout; expected at ${commit[$n]:0:12})"
    return
  fi
  [ -d "$d/.git" ] || { git init -q "$d"; git -C "$d" remote add origin "${url[$n]}"; }
  if [ "$(git -C "$d" rev-parse -q --verify HEAD 2>/dev/null)" != "${commit[$n]}" ]; then
    echo "build-ffmpeg: fetching $n ${commit[$n]:0:12}"
    if [ "${tag[$n]}" != - ]; then
      git -C "$d" fetch -q --depth 1 origin "refs/tags/${tag[$n]}:refs/tags/${tag[$n]}"
      local got
      got=$(git -C "$d" rev-parse "${tag[$n]}^{commit}")
      [ "$got" = "${commit[$n]}" ] ||
        { echo "build-ffmpeg: $n tag ${tag[$n]} is $got, pinned ${commit[$n]}" >&2; exit 1; }
    else
      git -C "$d" fetch -q --depth 1 origin "${commit[$n]}"
    fi
    git -C "$d" checkout -q --force "${commit[$n]}"
  fi
}

for n in ffmpeg x264 opus nv-codec-headers vulkan-headers; do fetch "$n"; done

export PKG_CONFIG_PATH=$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}

echo "build-ffmpeg: headers"
mkdir -p "$prefix/include"
cp -r "$work/src/vulkan-headers/include/." "$prefix/include/"
make -C "$work/src/nv-codec-headers" PREFIX="$prefix" install >"$log/nv-codec-headers.log" 2>&1

echo "build-ffmpeg: x264"
(
  mkdir -p "$work/build/x264-$hash" && cd "$work/build/x264-$hash"
  "$work/src/x264/configure" --prefix="$prefix" --enable-static --enable-pic --disable-cli --disable-opencl \
    --disable-lavf --disable-swscale --disable-ffms --disable-gpac --disable-lsmash
  make -j"$jobs"
  make install
) >"$log/x264.log" 2>&1 || { echo "build-ffmpeg: x264 failed, see $log/x264.log" >&2; exit 1; }

echo "build-ffmpeg: opus"
(
  b=$work/build/opus-$hash
  cmake -S "$work/src/opus" -B "$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF
  cmake --build "$b" -j"$jobs"
  cmake --install "$b"
) >"$log/opus.log" 2>&1 || { echo "build-ffmpeg: opus failed, see $log/opus.log" >&2; exit 1; }

echo "build-ffmpeg: ffmpeg ${commit[ffmpeg]:0:12}"
enable() { local kind=$1; shift; for c in "$@"; do printf -- '--enable-%s=%s\n' "$kind" "$c"; done; }
mapfile -t comp < <(
  enable encoder "${FFMPEG_ENCODERS[@]}"
  enable decoder "${FFMPEG_DECODERS[@]}"
  enable demuxer "${FFMPEG_DEMUXERS[@]}"
  enable muxer "${FFMPEG_MUXERS[@]}"
  enable protocol "${FFMPEG_PROTOCOLS[@]}"
  enable indev "${FFMPEG_INDEVS[@]}"
  enable filter "${FFMPEG_FILTERS[@]}"
  enable bsf "${FFMPEG_BSFS[@]}"
  enable parser "${FFMPEG_PARSERS[@]}"
  enable hwaccel "${FFMPEG_HWACCELS[@]}"
)
b=$work/build/ffmpeg-$hash
mkdir -p "$b"
# --exclude-libs: the ffmpeg program keeps its static opus/x264 symbols to itself, so a host library that loads
# the system libopus (libpulse -> libsndfile) binds to that one, not to ours.
(
  cd "$b"
  "$work/src/ffmpeg/configure" --prefix="$prefix" --pkg-config-flags=--static \
    --enable-gpl --enable-version3 --enable-static --disable-shared --enable-pic \
    --disable-autodetect --disable-everything --disable-network --disable-doc --disable-debug \
    --enable-pthreads \
    --extra-cflags="-I$prefix/include" --extra-ldflags="-L$prefix/lib" \
    --extra-ldexeflags="-Wl,--exclude-libs,ALL" \
    "${FFMPEG_PROGRAMS[@]}" "${FFMPEG_FEATURES[@]}" "${comp[@]}"
) >"$log/ffmpeg-configure.log" 2>&1 ||
  { echo "build-ffmpeg: ffmpeg configure failed, see $log/ffmpeg-configure.log and $b/ffbuild/config.log" >&2; exit 1; }
# A misspelt component is only a configure warning: make it an error.
if grep -q "did not match anything" "$log/ffmpeg-configure.log"; then
  grep "did not match anything" "$log/ffmpeg-configure.log" >&2; exit 1
fi
# configure silently drops a component whose dependencies are missing: check that every one we asked for is on.
missing=
for e in "${FFMPEG_ENCODERS[@]}"; do grep -q "^CONFIG_${e^^}_ENCODER=yes" "$b/ffbuild/config.mak" || missing+=" encoder:$e"; done
for f in "${FFMPEG_FILTERS[@]}"; do grep -q "^CONFIG_${f^^}_FILTER=yes" "$b/ffbuild/config.mak" || missing+=" filter:$f"; done
for i in "${FFMPEG_INDEVS[@]}"; do grep -q "^CONFIG_${i^^}_INDEV=yes" "$b/ffbuild/config.mak" || missing+=" indev:$i"; done
[ -z "$missing" ] || { echo "build-ffmpeg: configure left out:$missing (see $log/ffmpeg-configure.log)" >&2; exit 1; }
grep -q "^License: GPL version 3 or later" "$log/ffmpeg-configure.log" ||
  { echo "build-ffmpeg: expected a GPLv3+ configuration" >&2; exit 1; }
(
  make -C "$b" -j"$jobs"
  make -C "$b" install
) >"$log/ffmpeg-build.log" 2>&1 || { echo "build-ffmpeg: ffmpeg build failed, see $log/ffmpeg-build.log" >&2; exit 1; }

cp "$pins" "$prefix/pins.sh"
cp "$components" "$prefix/components.sh"
touch "$prefix/.complete"
ln -sfn "prefix-$hash" "$work/prefix"
echo "build-ffmpeg: done ($prefix)"
