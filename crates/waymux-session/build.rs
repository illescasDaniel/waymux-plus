// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rustc-link-lib=gbm");

    // Shim that exposes the ffmpeg AVVulkanDeviceContext / AVVulkanFramesContext
    // / AVVkFrame fields to Rust. See src/ffv1_vk_shim.c for the rationale.
    println!("cargo:rerun-if-changed=src/ffv1_vk_shim.c");
    println!("cargo:rerun-if-env-changed=WAYMUX_FFMPEG_PREFIX");

    let mut build = cc::Build::new();
    build.file("src/ffv1_vk_shim.c");

    if std::env::var_os("CARGO_FEATURE_STATIC_FFMPEG").is_some() {
        // Private static FFmpeg from scripts/build.sh. Its include/ also holds
        // the pinned Vulkan headers, so the shim sees exactly the struct
        // layouts of the libavutil it links against. ffmpeg-sys-next links
        // libavutil (statically, through pkg-config), so no link line here.
        let prefix = PathBuf::from(std::env::var("WAYMUX_FFMPEG_PREFIX").expect(
            "feature static-ffmpeg needs WAYMUX_FFMPEG_PREFIX (the prefix ffmpeg/build-ffmpeg.sh \
             built); build with scripts/build.sh",
        ));
        let include = prefix.join("include");
        assert!(
            include.join("libavutil/hwcontext_vulkan.h").exists()
                && include.join("vulkan/vulkan.h").exists(),
            "{} has no libavutil/hwcontext_vulkan.h or vulkan/vulkan.h",
            include.display()
        );
        build.include(include);
    } else {
        // System FFmpeg: pick up ffmpeg / vulkan include paths via pkg-config
        // when available.
        if let Ok(out) = Command::new("pkg-config")
            .args(["--cflags-only-I", "libavutil", "vulkan"])
            .output()
        {
            if out.status.success() {
                let cflags = String::from_utf8_lossy(&out.stdout);
                for tok in cflags.split_whitespace() {
                    if let Some(path) = tok.strip_prefix("-I") {
                        build.include(path);
                    }
                }
            }
        }
        // Fallback include paths if pkg-config is unavailable.
        build.include("/usr/include");
        println!("cargo:rustc-link-lib=avutil");
    }

    // Silence harmless warnings from ffmpeg headers — these are not our code.
    build.warnings(false).extra_warnings(false);

    build.compile("waymux_ffv1_vk_shim");
}
