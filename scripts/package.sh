#!/usr/bin/env bash
# Build the prebuilt release tarball and its GPL corresponding-source tarball.
#
#   scripts/package.sh [version]      (default: v<workspace version>, e.g. v0.4.0)
#
# Output in dist/:
#   waymux-plus-<version>-x86_64-linux.tar.gz   binaries (scripts/build.sh, debug info stripped), licences, README
#   waymux-plus-<version>-source.tar.gz         this repo at HEAD + the pinned FFmpeg, x264, libopus,
#                                               nv-codec-headers and Vulkan-Headers sources (GPLv3 section 6)
#   SHA256SUMS
#
# The binaries are GPLv3-or-later (README, "License and credit"): always publish both tarballs together.
# Needs what scripts/build.sh needs, plus go (the WebRTC viewer bridge).
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
version=${1:-v$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)}
deps=${WAYMUX_DEPS_DIR:-$repo/.deps}
dist=$repo/dist
name=waymux-plus-$version

[ -z "$(git status --porcelain --untracked-files=no)" ] ||
  { echo "package: the working tree has uncommitted changes; the source tarball must match the binaries" >&2; exit 1; }

scripts/build.sh
(cd crates/waymux-neko-bridge && CGO_ENABLED=0 go build -trimpath -o ../../target/release/waymux-neko-bridge .)

mkdir -p "$dist"
stage=$dist/stage-$version   # unpacked copies of both tarballs, kept for inspection (dist/ is gitignored)
if [ -e "$stage" ]; then
  command -v trash >/dev/null || { echo "package: $stage exists; move it away first" >&2; exit 1; }
  trash "$stage"
fi
mkdir -p "$stage"

# Binaries
b=$stage/$name-x86_64-linux
mkdir -p "$b/bin"
for f in waymux waymuxd waymux-session waymux-ffmpeg waymux-mcp waymux-attach waymux-neko-bridge; do
  install -m 755 "target/release/$f" "$b/bin/$f"
  strip --strip-debug "$b/bin/$f"
done
prefix=$(cd "$deps/ffmpeg/prefix" && pwd -P)
cp LICENSE NOTICE README.md CHANGELOG.md "$b/"
cp "$deps/ffmpeg/src/ffmpeg/COPYING.GPLv3" "$b/COPYING.GPLv3"
cp "$prefix/pins.sh" "$b/ffmpeg-pins.sh"
cat >"$b/SOURCE.md" <<EOF
# Source code

These binaries are licensed under the GNU General Public License, version 3 or later (COPYING.GPLv3): they
statically link FFmpeg (GPLv3+, configured --enable-gpl --enable-version3) and x264 (GPLv2+). The complete
corresponding source is published next to this file as \`$name-source.tar.gz\`: waymux-plus at commit
$(git rev-parse HEAD), the FFmpeg, x264, libopus, nv-codec-headers and Vulkan-Headers sources at the commits in
ffmpeg-pins.sh, and the build scripts. waymux-plus's own code is Apache-2.0 (LICENSE).

Rebuild from the source tarball (the C sources come from third-party/, nothing is fetched with git):

    mkdir -p waymux-plus/.deps/ffmpeg/src && cp -r third-party/* waymux-plus/.deps/ffmpeg/src/
    cd waymux-plus && scripts/build.sh
EOF
cat >"$b/INSTALL.md" <<'EOF'
# Install

Unpack anywhere and put `bin/` on PATH: `waymux` starts `waymuxd`, which starts the `waymux-session` next to it,
which runs the `waymux-ffmpeg` next to it. Keep the files in `bin/` together.

Host libraries the binaries load: glibc 2.39+, libgbm, libdrm, libva, libva-drm, libwayland-client/-server,
libxkbcommon, libpulse (PipeWire with pipewire-pulse), the Vulkan loader and your GPU driver. FFmpeg, x264 and
libopus are built in. Built on Ubuntu 24.04; tested on CachyOS with an NVIDIA GPU only.
EOF

# Corresponding source
s=$stage/$name-source
mkdir -p "$s"
git archive --format=tar --prefix=waymux-plus/ HEAD | tar -x -C "$s"
for d in "$deps"/ffmpeg/src/*/; do
  n=$(basename "$d")
  git -C "$d" archive --format=tar --prefix="third-party/$n/" HEAD | tar -x -C "$s"
done
cp "$b/SOURCE.md" "$s/SOURCE.md"

tar -C "$stage" --owner=0 --group=0 -czf "$dist/$name-x86_64-linux.tar.gz" "$name-x86_64-linux"
tar -C "$stage" --owner=0 --group=0 -czf "$dist/$name-source.tar.gz" "$name-source"
(cd "$dist" && sha256sum "$name-x86_64-linux.tar.gz" "$name-source.tar.gz" >SHA256SUMS)
ls -l "$dist"/*.tar.gz "$dist/SHA256SUMS"
