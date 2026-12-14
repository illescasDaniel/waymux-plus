// SPDX-License-Identifier: Apache-2.0

//! GPU AV1 recording via ffmpeg's `av1_vulkan` encoder (Vulkan Video AV1 encode; NVIDIA Ada+/RDNA3+).
//!
//! ```text
//!   client dmabuf (BGRA, imported TRANSFER_SRC)     or   CPU BGRA (uploaded, SHM clients)
//!     │ vkCmdCopyImage
//!     ▼
//!   bgra_image (OPTIMAL, SAMPLED)
//!     │ compute shader `vulkan_compute_av1.glsl` (BT.709 limited, 4:2:0)
//!     ▼
//!   y_image (R8 | R16) + uv_image (R8G8 | R16G16, half res)     ← kept: a min-fps duplicate only re-copies these
//!     │ vkCmdCopyImage into the planes of a libav AVVkFrame (NV12 | P010)
//!     ▼
//!   av1_vulkan encoder → AV1 OBUs → MKV (V_AV1, av1C CodecPrivate)
//! ```
//!
//! Pixels never leave the GPU. 10-bit (P010, Main profile) by default: the BGRA source is 8-bit, but
//! converting to YUV in float and keeping 10 bits avoids the extra banding of an 8-bit YUV round trip,
//! and the channel's edit pipeline is 10-bit anyway. `WAYMUX_AV1_BITS=8` selects NV12.
//! Quality: constant quantizer, `WAYMUX_AV1_QP` (AV1 qindex, default 24, capped at 25: see `open`),
//! near-lossless desktop text. Keyframe every 2 s (`WAYMUX_AV1_GOP` frames), no B-frames, one
//! reference frame (`WAYMUX_AV1_REFS`, see `open`: ffmpeg's two-reference P frames are corrupt).
//!
//! The shaders are committed as SPIR-V; regenerate after editing the GLSL:
//!   glslc -fshader-stage=compute -O              vulkan_compute_av1.glsl -o vulkan_compute_av1_8.spv
//!   glslc -fshader-stage=compute -O -DTEN_BIT=1  vulkan_compute_av1.glsl -o vulkan_compute_av1_10.spv

use std::ffi::{c_int, c_void, CStr, CString};
use std::ptr;

use ash::vk;
use ash::vk::Handle;
use ffmpeg_sys_next as ff;

use crate::vulkan_record::VkDeviceCtx;

const AV1_8_SPV: &[u8] = include_bytes!("vulkan_compute_av1_8.spv");
const AV1_10_SPV: &[u8] = include_bytes!("vulkan_compute_av1_10.spv");

/// Default constant quantizer (AV1 qindex for inter frames; ffmpeg uses 0.8x for keyframes).
const QP_DEFAULT: i64 = 24;
/// Highest qp that still decodes on NVIDIA, see `Av1VkEncoder::open`.
const QP_MAX: i64 = 25;

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct WaymuxVkFrameView {
    img: *mut c_void,
    mem: *mut c_void,
    sem: *mut c_void,
    sem_value: u64,
    layout: i32,
    access: u32,
    queue_family: u32,
    flags: u32,
    tiling: i32,
}

unsafe extern "C" {
    fn waymux_avvk_set_device(
        hw_device_ref: *mut ff::AVBufferRef,
        instance: *mut c_void,
        phys_dev: *mut c_void,
        device: *mut c_void,
        get_proc_addr: *mut c_void,
        compute_qf: u32,
        encode_qf: u32,
        dev_exts: *const *const std::os::raw::c_char,
        n_dev_exts: c_int,
    ) -> c_int;
    fn waymux_avvk_set_frames(
        hw_frames_ref: *mut ff::AVBufferRef,
        tiling: u32,
        extra_usage: u32,
    ) -> c_int;
    fn waymux_avvk_frame_view(avvkframe: *const c_void, out: *mut WaymuxVkFrameView, plane: c_int);
    fn waymux_avvk_frame_update(
        avvkframe: *mut c_void,
        plane: c_int,
        sem_value: u64,
        layout: i32,
        access: u32,
        queue_family: u32,
    );
}

/// One encoded AV1 temporal unit (temporal delimiter stripped, as Matroska wants).
pub struct EncodedPacket {
    pub data: Vec<u8>,
    pub pts_us: i64,
    pub is_keyframe: bool,
}

/// BGRA source image for `encode`. Must be `TRANSFER_SRC` capable, on the compute queue family,
/// with `width × height` equal to the encoder's.
pub struct SourceImage {
    pub image: vk::Image,
    pub layout: vk::ImageLayout,
}

struct GpuImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

pub struct Av1VkEncoder {
    device: ash::Device,
    width: u32,
    height: u32,
    hw_device_ref: *mut ff::AVBufferRef,
    hw_frames_ref: *mut ff::AVBufferRef,
    codec_ctx: *mut ff::AVCodecContext,
    av1c: Vec<u8>,
    cmd_pool: vk::CommandPool,
    cmd_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    bgra: GpuImage,
    y: GpuImage,
    uv: GpuImage,
    sampler: vk::Sampler,
    dsl: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    /// y/uv hold a converted frame (a duplicate can be encoded without a source).
    have_frame: bool,
    /// y/uv layout before the next use (UNDEFINED until the first compute).
    yuv_layout: vk::ImageLayout,
}

fn env_num(name: &str, default: i64) -> i64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn averror(code: i32) -> String {
    let mut buf = [0 as std::os::raw::c_char; 256];
    unsafe { ff::av_strerror(code, buf.as_mut_ptr(), buf.len()) };
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn create_image(
    ctx: &VkDeviceCtx,
    w: u32,
    h: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Result<GpuImage, String> {
    let d = &ctx.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    unsafe {
        let image = d
            .create_image(&ci, None)
            .map_err(|e| format!("create_image({format:?}): {e:?}"))?;
        let req = d.get_image_memory_requirements(image);
        let props = ctx
            .instance
            .get_physical_device_memory_properties(ctx.physical_device);
        let idx = (0..props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or("no DEVICE_LOCAL memory type")?;
        let memory = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(idx),
                None,
            )
            .map_err(|e| format!("allocate_memory: {e:?}"))?;
        d.bind_image_memory(image, memory, 0)
            .map_err(|e| format!("bind_image_memory: {e:?}"))?;
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )
            .map_err(|e| format!("create_image_view: {e:?}"))?;
        Ok(GpuImage {
            image,
            memory,
            view,
        })
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

fn layers(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(aspect)
        .layer_count(1)
}

#[allow(clippy::too_many_arguments)]
fn barrier(
    img: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(color_range())
}

/// Matroska `av1C` (AV1CodecConfigurationRecord): 4 fixed bytes + the encoder's sequence header OBU.
fn build_av1c(extradata: &[u8], ten_bit: bool, level_idx: u8) -> Vec<u8> {
    if extradata.first() == Some(&0x81) {
        return extradata.to_vec(); // already an av1C record
    }
    let mut v = vec![
        0x81,             // marker 1, version 1
        level_idx & 0x1f, // seq_profile 0 (Main), seq_level_idx_0
        (u8::from(ten_bit) << 6) // seq_tier 0, high_bitdepth, twelve_bit 0, mono 0
            | 0b0000_1100, // chroma_subsampling_x 1, _y 1, chroma_sample_position 0
        0x00,             // no initial_presentation_delay
    ];
    v.extend_from_slice(extradata);
    v
}

/// Drop a leading temporal-delimiter OBU (type 2); Matroska blocks must not carry it.
fn strip_temporal_delimiter(data: &[u8]) -> &[u8] {
    if data.len() >= 2 && (data[0] >> 3) & 0xf == 2 && data[0] & 0x02 != 0 && data[1] == 0 {
        &data[2..]
    } else {
        data
    }
}

impl Av1VkEncoder {
    pub fn open(ctx: &VkDeviceCtx, width: u32, height: u32) -> Result<Self, String> {
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(format!("av1_vulkan needs even dims, got {width}x{height}"));
        }
        let ten_bit = env_num("WAYMUX_AV1_BITS", 10) != 8;
        // NVIDIA (driver 620, ffmpeg 9.1): above qp 25 (keyframe base_q_idx > 20, ffmpeg writes
        // 0.8 x qp for intra) the AV1 tile data is undecodable ("Failed to decode tile data" in
        // libaom, "Invalid data" in dav1d); reproducible with the ffmpeg CLI and testsrc2, so it is
        // the encoder/driver, not this module. Cap it until that is fixed upstream.
        let qp_req = env_num("WAYMUX_AV1_QP", QP_DEFAULT);
        let qp = qp_req.clamp(0, QP_MAX);
        if qp != qp_req {
            tracing::warn!(
                "WAYMUX_AV1_QP={qp_req} clamped to {qp} (higher qp gives corrupt AV1 on NVIDIA)"
            );
        }
        let gop = env_num("WAYMUX_AV1_GOP", 120).max(1);
        // One reference frame per P frame. ffmpeg 9.1's av1_vulkan (vulkan_encode_av1.c,
        // init_pic_params) gives a P frame two references by default and then tells the two
        // sides different things: the driver gets the older one as LAST2 (referenceNameSlotIndices,
        // first free name), while the frame header it writes maps LAST2..ALTREF to the previous
        // frame (ref_frame_idx) and only GOLDEN to the older one. Whenever the encoder predicts a
        // block from LAST2, the decoder reads it from the wrong picture. On a still screen both
        // pictures are equal and nothing shows; after a scroll or a re-layout they differ, so old
        // and new content mix (blocky, doubled text) until the next keyframe. With `refs = 1` both
        // sides only use LAST = the previous frame. `WAYMUX_AV1_REFS=0` restores ffmpeg's default
        // (A/B only).
        let refs = env_num("WAYMUX_AV1_REFS", 1).max(0);
        let d = ctx.device.clone();

        // ── libav: device, frame pool, encoder ──
        let hw_device_ref =
            unsafe { ff::av_hwdevice_ctx_alloc(ff::AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN) };
        if hw_device_ref.is_null() {
            return Err("av_hwdevice_ctx_alloc(VULKAN) returned null".into());
        }
        let mut enc = Av1VkEncoder {
            device: d.clone(),
            width,
            height,
            hw_device_ref,
            hw_frames_ref: ptr::null_mut(),
            codec_ctx: ptr::null_mut(),
            av1c: Vec::new(),
            cmd_pool: vk::CommandPool::null(),
            cmd_buffer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            bgra: GpuImage {
                image: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
            },
            y: GpuImage {
                image: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
            },
            uv: GpuImage {
                image: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
            },
            sampler: vk::Sampler::null(),
            dsl: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            desc_pool: vk::DescriptorPool::null(),
            desc_set: vk::DescriptorSet::null(),
            have_frame: false,
            yuv_layout: vk::ImageLayout::UNDEFINED,
        };
        // From here on, `enc`'s Drop releases whatever was created.

        let ext_ptrs = ctx.enabled_dev_extensions();
        let r = unsafe {
            waymux_avvk_set_device(
                hw_device_ref,
                ctx.instance.handle().as_raw() as *mut c_void,
                ctx.physical_device.as_raw() as *mut c_void,
                ctx.device.handle().as_raw() as *mut c_void,
                ctx.entry.static_fn().get_instance_proc_addr as *mut c_void,
                ctx.compute_queue_family,
                ctx.video_encode_queue_family,
                ext_ptrs.as_ptr(),
                ext_ptrs.len() as c_int,
            )
        };
        std::mem::forget(ext_ptrs); // libav keeps the pointers
        if r != 0 {
            return Err(format!("waymux_avvk_set_device returned {r}"));
        }
        let r = unsafe { ff::av_hwdevice_ctx_init(hw_device_ref) };
        if r < 0 {
            return Err(format!("av_hwdevice_ctx_init(VULKAN): {}", averror(r)));
        }

        enc.hw_frames_ref = unsafe { ff::av_hwframe_ctx_alloc(hw_device_ref) };
        if enc.hw_frames_ref.is_null() {
            return Err("av_hwframe_ctx_alloc returned null".into());
        }
        unsafe {
            let fc = (*enc.hw_frames_ref).data as *mut ff::AVHWFramesContext;
            (*fc).format = ff::AVPixelFormat::AV_PIX_FMT_VULKAN;
            (*fc).sw_format = if ten_bit {
                ff::AVPixelFormat::AV_PIX_FMT_P010LE
            } else {
                ff::AVPixelFormat::AV_PIX_FMT_NV12
            };
            (*fc).width = width as i32;
            (*fc).height = height as i32;
            (*fc).initial_pool_size = 0; // dynamic pool: the encoder holds frames while they're in flight
        }
        let r = unsafe {
            waymux_avvk_set_frames(
                enc.hw_frames_ref,
                0,
                vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR.as_raw(),
            )
        };
        if r != 0 {
            return Err(format!("waymux_avvk_set_frames returned {r}"));
        }
        let r = unsafe { ff::av_hwframe_ctx_init(enc.hw_frames_ref) };
        if r < 0 {
            return Err(format!("av_hwframe_ctx_init: {}", averror(r)));
        }

        let name = CString::new("av1_vulkan").unwrap();
        let codec = unsafe { ff::avcodec_find_encoder_by_name(name.as_ptr()) };
        if codec.is_null() {
            return Err(
                "av1_vulkan encoder not found in this ffmpeg build (needs ffmpeg 8+)".into(),
            );
        }
        enc.codec_ctx = unsafe { ff::avcodec_alloc_context3(codec) };
        if enc.codec_ctx.is_null() {
            return Err("avcodec_alloc_context3 returned null".into());
        }
        // AV1 level 5.1 (4K60) up to 4096x2304, else 6.1.
        let level_idx: u8 = if (width as u64) * (height as u64) <= 4096 * 2304 {
            13
        } else {
            17
        };
        unsafe {
            let c = enc.codec_ctx;
            (*c).width = width as i32;
            (*c).height = height as i32;
            (*c).pix_fmt = ff::AVPixelFormat::AV_PIX_FMT_VULKAN;
            (*c).sw_pix_fmt = if ten_bit {
                ff::AVPixelFormat::AV_PIX_FMT_P010LE
            } else {
                ff::AVPixelFormat::AV_PIX_FMT_NV12
            };
            (*c).time_base = ff::AVRational {
                num: 1,
                den: 1_000_000,
            };
            (*c).framerate = ff::AVRational { num: 60, den: 1 };
            (*c).hw_device_ctx = ff::av_buffer_ref(hw_device_ref);
            (*c).hw_frames_ctx = ff::av_buffer_ref(enc.hw_frames_ref);
            (*c).flags |= ff::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            (*c).colorspace = ff::AVColorSpace::AVCOL_SPC_BT709;
            (*c).color_primaries = ff::AVColorPrimaries::AVCOL_PRI_BT709;
            (*c).color_trc = ff::AVColorTransferCharacteristic::AVCOL_TRC_BT709;
            (*c).color_range = ff::AVColorRange::AVCOL_RANGE_MPEG;
            (*c).chroma_sample_location = ff::AVChromaLocation::AVCHROMA_LOC_LEFT;
            (*c).gop_size = gop as i32;
            (*c).max_b_frames = 0;
            (*c).refs = refs as i32;
            let qp_s = qp.to_string();
            let level_s = level_idx.to_string();
            for (k, v) in [
                ("rc_mode", "cqp"),
                ("qp", qp_s.as_str()),
                ("tune", "hq"),
                ("usage", "record"),
                ("content", "desktop"),
                ("profile", "main"),
                ("level", level_s.as_str()),
                ("async_depth", "4"),
            ] {
                let (kc, vc) = (CString::new(k).unwrap(), CString::new(v).unwrap());
                let r = ff::av_opt_set((*c).priv_data, kc.as_ptr(), vc.as_ptr(), 0);
                if r < 0 {
                    tracing::warn!("av1_vulkan: av_opt_set({k}={v}): {}", averror(r));
                }
            }
        }
        let r = unsafe { ff::avcodec_open2(enc.codec_ctx, codec, ptr::null_mut()) };
        if r < 0 {
            return Err(format!("avcodec_open2(av1_vulkan): {}", averror(r)));
        }
        let extradata = unsafe {
            let p = (*enc.codec_ctx).extradata;
            let n = (*enc.codec_ctx).extradata_size as usize;
            if p.is_null() || n == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(p, n).to_vec()
            }
        };
        enc.av1c = build_av1c(&extradata, ten_bit, level_idx);

        // ── Our side: BGRA staging, YUV storage, compute pipeline ──
        let (yf, uvf) = if ten_bit {
            (vk::Format::R16_UNORM, vk::Format::R16G16_UNORM)
        } else {
            (vk::Format::R8_UNORM, vk::Format::R8G8_UNORM)
        };
        enc.bgra = create_image(
            ctx,
            width,
            height,
            vk::Format::B8G8R8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let yuv_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
        enc.y = create_image(ctx, width, height, yf, yuv_usage)?;
        enc.uv = create_image(ctx, width / 2, height / 2, uvf, yuv_usage)?;

        unsafe {
            enc.sampler = d
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .map_err(|e| format!("create_sampler: {e:?}"))?;
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            enc.dsl = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("create_descriptor_set_layout: {e:?}"))?;
            let dsls = [enc.dsl];
            enc.pipeline_layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls),
                    None,
                )
                .map_err(|e| format!("create_pipeline_layout: {e:?}"))?;
            let spv = if ten_bit { AV1_10_SPV } else { AV1_8_SPV };
            let code: Vec<u32> = spv
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .map_err(|e| format!("create_shader_module: {e:?}"))?;
            let entry = CString::new("main").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&entry);
            let pipes = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(enc.pipeline_layout)],
                None,
            );
            d.destroy_shader_module(module, None);
            enc.pipeline = pipes.map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?[0];

            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(2),
            ];
            enc.desc_pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(|e| format!("create_descriptor_pool: {e:?}"))?;
            enc.desc_set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(enc.desc_pool)
                        .set_layouts(&dsls),
                )
                .map_err(|e| format!("allocate_descriptor_sets: {e:?}"))?[0];
            let src_info = [vk::DescriptorImageInfo::default()
                .sampler(enc.sampler)
                .image_view(enc.bgra.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let y_info = [vk::DescriptorImageInfo::default()
                .image_view(enc.y.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let uv_info = [vk::DescriptorImageInfo::default()
                .image_view(enc.uv.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            d.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(enc.desc_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&src_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(enc.desc_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&y_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(enc.desc_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&uv_info),
                ],
                &[],
            );

            enc.cmd_pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(ctx.compute_queue_family),
                    None,
                )
                .map_err(|e| format!("create_command_pool: {e:?}"))?;
            enc.cmd_buffer = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(enc.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("allocate_command_buffers: {e:?}"))?[0];
            enc.fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence: {e:?}"))?;
        }

        tracing::info!(
            width,
            height,
            ten_bit,
            qp,
            gop,
            refs,
            av1c_bytes = enc.av1c.len(),
            "av1_vulkan encoder opened"
        );
        Ok(enc)
    }

    /// Encode one frame. `src` = a new BGRA frame; `None` = repeat the last converted frame
    /// (min-fps padding; costs one plane copy + an encode of an unchanged picture).
    /// Blocks until the GPU finished reading `src`, so the caller may destroy it on return.
    pub fn encode(
        &mut self,
        ctx: &VkDeviceCtx,
        src: Option<&SourceImage>,
        pts_us: i64,
    ) -> Result<Vec<EncodedPacket>, String> {
        if src.is_none() && !self.have_frame {
            return Ok(Vec::new());
        }
        let d = &self.device;
        let (w, h) = (self.width, self.height);

        let frame = unsafe { ff::av_frame_alloc() };
        if frame.is_null() {
            return Err("av_frame_alloc returned null".into());
        }
        struct FrameGuard(*mut ff::AVFrame);
        impl Drop for FrameGuard {
            fn drop(&mut self) {
                unsafe { ff::av_frame_free(&mut self.0) };
            }
        }
        let _guard = FrameGuard(frame);
        let r = unsafe { ff::av_hwframe_get_buffer(self.hw_frames_ref, frame, 0) };
        if r < 0 {
            return Err(format!("av_hwframe_get_buffer: {}", averror(r)));
        }
        let avvk = unsafe { (*frame).data[0] as *mut c_void };
        let mut v0 = WaymuxVkFrameView::default();
        let mut v1 = WaymuxVkFrameView::default();
        unsafe {
            waymux_avvk_frame_view(avvk, &mut v0, 0);
            waymux_avvk_frame_view(avvk, &mut v1, 1);
        }
        let dst0 = vk::Image::from_raw(v0.img as u64);
        // NVIDIA: one multi-planar image (plane 1 view is null); otherwise one image per plane.
        let per_plane = !v1.img.is_null() && v1.img != v0.img;
        let dst1 = if per_plane {
            vk::Image::from_raw(v1.img as u64)
        } else {
            dst0
        };
        let mut sems = vec![(vk::Semaphore::from_raw(v0.sem as u64), v0.sem_value)];
        if per_plane && !v1.sem.is_null() && v1.sem != v0.sem {
            sems.push((vk::Semaphore::from_raw(v1.sem as u64), v1.sem_value));
        }

        unsafe {
            let cb = self.cmd_buffer;
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e:?}"))?;
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_command_buffer: {e:?}"))?;

            if let Some(src) = src {
                // 1. source → bgra_image
                let pre = [
                    barrier(
                        src.image,
                        src.layout,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::empty(),
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_READ,
                    ),
                    barrier(
                        self.bgra.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    ),
                ];
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre),
                );
                d.cmd_copy_image(
                    cb,
                    src.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.bgra.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageCopy::default()
                        .src_subresource(layers(vk::ImageAspectFlags::COLOR))
                        .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
                        .extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        })],
                );
                // 2. compute BGRA → YUV storage
                let mid = [
                    barrier(
                        self.bgra.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ,
                    ),
                    barrier(
                        self.y.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                    ),
                    barrier(
                        self.uv.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                    ),
                ];
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&mid),
                );
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                d.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[self.desc_set],
                    &[],
                );
                d.cmd_dispatch(cb, (w / 2).div_ceil(16), (h / 2).div_ceil(16), 1);
                self.yuv_layout = vk::ImageLayout::GENERAL;
            }

            // 3. YUV storage → libav frame planes
            let to_src = |img| {
                barrier(
                    img,
                    self.yuv_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                )
            };
            let mut pre_copy = vec![to_src(self.y.image), to_src(self.uv.image)];
            let mut dst_barrier = |img: vk::Image, view: &WaymuxVkFrameView, aspect| {
                let mut b = barrier(
                    img,
                    vk::ImageLayout::from_raw(view.layout),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::from_raw(view.access as u64),
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                b.subresource_range.aspect_mask = aspect;
                pre_copy.push(b);
            };
            if per_plane {
                dst_barrier(dst0, &v0, vk::ImageAspectFlags::COLOR);
                dst_barrier(dst1, &v1, vk::ImageAspectFlags::COLOR);
            } else {
                dst_barrier(
                    dst0,
                    &v0,
                    vk::ImageAspectFlags::PLANE_0 | vk::ImageAspectFlags::PLANE_1,
                );
            }
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&pre_copy),
            );
            let (a0, a1) = if per_plane {
                (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR)
            } else {
                (vk::ImageAspectFlags::PLANE_0, vk::ImageAspectFlags::PLANE_1)
            };
            d.cmd_copy_image(
                cb,
                self.y.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst0,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageCopy::default()
                    .src_subresource(layers(vk::ImageAspectFlags::COLOR))
                    .dst_subresource(layers(a0))
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })],
            );
            d.cmd_copy_image(
                cb,
                self.uv.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageCopy::default()
                    .src_subresource(layers(vk::ImageAspectFlags::COLOR))
                    .dst_subresource(layers(a1))
                    .extent(vk::Extent3D {
                        width: w / 2,
                        height: h / 2,
                        depth: 1,
                    })],
            );
            self.yuv_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            let mut post = Vec::new();
            let mut to_encoder = |img: vk::Image, aspect| {
                let mut b = barrier(
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ,
                );
                b.subresource_range.aspect_mask = aspect;
                post.push(b);
            };
            if per_plane {
                to_encoder(dst0, vk::ImageAspectFlags::COLOR);
                to_encoder(dst1, vk::ImageAspectFlags::COLOR);
            } else {
                to_encoder(
                    dst0,
                    vk::ImageAspectFlags::PLANE_0 | vk::ImageAspectFlags::PLANE_1,
                );
            }
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&post),
            );
            d.end_command_buffer(cb)
                .map_err(|e| format!("end_command_buffer: {e:?}"))?;

            let waits: Vec<_> = sems
                .iter()
                .map(|&(s, v)| {
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s)
                        .value(v)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                })
                .collect();
            let signals: Vec<_> = sems
                .iter()
                .map(|&(s, v)| {
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s)
                        .value(v + 1)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                })
                .collect();
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signals);
            d.reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {e:?}"))?;
            d.queue_submit2(ctx.compute_queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit2: {e:?}"))?;
            // Short wait (copy + one compute pass): keeps the source image and our command buffer
            // free for reuse without tracking more state.
            d.wait_for_fences(&[self.fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences: {e:?}"))?;

            let layout = vk::ImageLayout::GENERAL.as_raw();
            let access = vk::AccessFlags::MEMORY_READ.as_raw();
            waymux_avvk_frame_update(avvk, 0, v0.sem_value + 1, layout, access, v0.queue_family);
            if per_plane {
                let v1_value = if sems.len() > 1 {
                    v1.sem_value + 1
                } else {
                    v0.sem_value + 1
                };
                waymux_avvk_frame_update(avvk, 1, v1_value, layout, access, v1.queue_family);
            }
            (*frame).pts = pts_us;
        }
        if src.is_some() {
            self.have_frame = true;
        }

        let r = unsafe { ff::avcodec_send_frame(self.codec_ctx, frame) };
        if r < 0 {
            return Err(format!("avcodec_send_frame: {}", averror(r)));
        }
        self.receive()
    }

    fn receive(&mut self) -> Result<Vec<EncodedPacket>, String> {
        let mut out = Vec::new();
        loop {
            let pkt = unsafe { ff::av_packet_alloc() };
            if pkt.is_null() {
                return Err("av_packet_alloc returned null".into());
            }
            let r = unsafe { ff::avcodec_receive_packet(self.codec_ctx, pkt) };
            if r == ff::AVERROR(ff::EAGAIN) || r == ff::AVERROR_EOF {
                unsafe { ff::av_packet_free(&mut (pkt as *mut _)) };
                break;
            }
            if r < 0 {
                unsafe { ff::av_packet_free(&mut (pkt as *mut _)) };
                return Err(format!("avcodec_receive_packet: {}", averror(r)));
            }
            unsafe {
                let data = if (*pkt).data.is_null() || (*pkt).size <= 0 {
                    Vec::new()
                } else {
                    strip_temporal_delimiter(std::slice::from_raw_parts(
                        (*pkt).data,
                        (*pkt).size as usize,
                    ))
                    .to_vec()
                };
                out.push(EncodedPacket {
                    data,
                    pts_us: (*pkt).pts,
                    is_keyframe: (*pkt).flags & ff::AV_PKT_FLAG_KEY != 0,
                });
                ff::av_packet_free(&mut (pkt as *mut _));
            }
        }
        Ok(out)
    }

    pub fn flush(&mut self) -> Result<Vec<EncodedPacket>, String> {
        let r = unsafe { ff::avcodec_send_frame(self.codec_ctx, ptr::null_mut()) };
        if r < 0 && r != ff::AVERROR_EOF {
            return Err(format!("flush avcodec_send_frame(NULL): {}", averror(r)));
        }
        self.receive()
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    /// `av1C` bytes for the Matroska CodecPrivate.
    pub fn av1c(&self) -> &[u8] {
        &self.av1c
    }
}

impl Drop for Av1VkEncoder {
    fn drop(&mut self) {
        unsafe {
            // libav first (it may still reference the device's queues), then our objects.
            if !self.codec_ctx.is_null() {
                ff::avcodec_free_context(&mut self.codec_ctx);
            }
            if !self.hw_frames_ref.is_null() {
                ff::av_buffer_unref(&mut self.hw_frames_ref);
            }
            if !self.hw_device_ref.is_null() {
                ff::av_buffer_unref(&mut self.hw_device_ref);
            }
            let d = &self.device;
            let _ = d.device_wait_idle();
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.cmd_pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.cmd_pool, None);
            }
            if self.desc_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.desc_pool, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.dsl != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.dsl, None);
            }
            if self.sampler != vk::Sampler::null() {
                d.destroy_sampler(self.sampler, None);
            }
            for img in [&self.bgra, &self.y, &self.uv] {
                if img.view != vk::ImageView::null() {
                    d.destroy_image_view(img.view, None);
                }
                if img.image != vk::Image::null() {
                    d.destroy_image(img.image, None);
                }
                if img.memory != vk::DeviceMemory::null() {
                    d.free_memory(img.memory, None);
                }
            }
        }
    }
}

/// Recording thread for `--codec av1-vulkan` (spawned by `recording::spawn_recording_thread`).
/// Same slot protocol as the other in-process GPU recorders: the compositor pushes
/// `RecordingTask::Dmabuf` (zero-copy) or `Pixels` (SHM clients); with `min_fps` an idle tick
/// re-encodes the last frame straight from the GPU (no CPU readback).
pub fn av1_vulkan_recording_thread(
    slot: std::sync::Arc<crate::recording::LatestTaskSlot>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    path: String,
    min_fps: Option<u32>,
) {
    use crate::recording::RecordingTask;
    use crate::vulkan_record::{import_dmabuf_as_transfer_src, upload_bgra_to_transfer_src};
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};
    use tracing::{info, warn};

    const FIRST_FRAME_TIMEOUT: Duration = Duration::from_secs(30);
    const MIN_DIM: u32 = 32;

    // First usable frame decides the size.
    let deadline = Instant::now() + FIRST_FRAME_TIMEOUT;
    let first = loop {
        if stop.load(Ordering::Acquire) {
            return;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            warn!(
                "av1 recording: no frames within {}s; aborting",
                FIRST_FRAME_TIMEOUT.as_secs()
            );
            return;
        }
        let Some(task) = slot.take_blocking(remaining.min(Duration::from_millis(200))) else {
            continue;
        };
        let (w, h) = match &task {
            RecordingTask::Dmabuf { dma, .. } => (dma.width as u32, dma.height as u32),
            RecordingTask::Pixels { width, height, .. } => (*width, *height),
            RecordingTask::Nal { .. } => continue,
        };
        if w >= MIN_DIM && h >= MIN_DIM {
            break (task, w & !1, h & !1);
        }
    };
    let (first_task, w, h) = first;
    info!(path = %path, width = w, height = h, "av1 recording starting");

    let ctx = match crate::vulkan_record::VkDeviceCtx::open() {
        Ok(c) => c,
        Err(e) => {
            warn!(error = %e, "av1 recording: VkDeviceCtx::open failed; aborting");
            return;
        }
    };
    let mut enc = match Av1VkEncoder::open(&ctx, w, h) {
        Ok(e) => e,
        Err(e) => {
            warn!(error = %e, "av1 recording: encoder open failed; aborting");
            return;
        }
    };
    let file = match std::fs::File::create(&path) {
        Ok(f) => std::io::BufWriter::new(f),
        Err(e) => {
            warn!(error = %e, path = %path, "av1 recording: open output failed");
            return;
        }
    };
    let mut mkv = match open_av1_mkv(&enc, file) {
        Ok(m) => m,
        Err(e) => {
            warn!(error = %e, "av1 recording: open MKV failed");
            return;
        }
    };

    let start = Instant::now();
    let mut frames: u64 = 0;
    let mut last_pts_ms: i64 = -1;
    let mut write = |mkv: &mut waymux_mux_mkv::MkvWriter<_>, pkts: Vec<EncodedPacket>| {
        for p in pkts {
            if p.data.is_empty() {
                continue;
            }
            let pts_ms = if p.pts_us >= 0 {
                p.pts_us / 1000
            } else {
                start.elapsed().as_millis() as i64
            };
            // Matroska timestamps are ms: keep them strictly increasing.
            let pts_ms = pts_ms.max(last_pts_ms + 1);
            last_pts_ms = pts_ms;
            if let Err(e) = mkv.write_frame(&p.data, pts_ms, p.is_keyframe) {
                warn!(error = ?e, "av1 recording: write_frame failed");
            } else {
                frames += 1;
            }
        }
    };
    // Encode one task (None = repeat the last frame). Size changes are skipped (fixed encoder size).
    let encode_task = |enc: &mut Av1VkEncoder,
                       task: Option<RecordingTask>|
     -> Result<Vec<EncodedPacket>, String> {
        let pts_us = start.elapsed().as_micros() as i64;
        let imported = match task {
            None => return enc.encode(&ctx, None, pts_us),
            Some(RecordingTask::Dmabuf { dma, _holds }) => {
                if dma.width as u32 & !1 != w || dma.height as u32 & !1 != h {
                    return Err(format!(
                        "frame {}x{} != recorder {w}x{h}; skipped",
                        dma.width, dma.height
                    ));
                }
                let img = import_dmabuf_as_transfer_src(&ctx, &dma)?;
                (img, vk::ImageLayout::UNDEFINED, _holds)
            }
            Some(RecordingTask::Pixels {
                pixels,
                width,
                height,
            }) => {
                if width & !1 != w || height & !1 != h {
                    return Err(format!(
                        "frame {width}x{height} != recorder {w}x{h}; skipped"
                    ));
                }
                let img = upload_bgra_to_transfer_src(&ctx, &pixels, width, height)?;
                (img, vk::ImageLayout::PREINITIALIZED, Vec::new())
            }
            Some(RecordingTask::Nal { .. }) => return Ok(Vec::new()),
        };
        let (img, layout, holds) = imported;
        let r = enc.encode(
            &ctx,
            Some(&SourceImage {
                image: img.image,
                layout,
            }),
            pts_us,
        );
        img.destroy(&ctx); // encode() waited for the GPU copy
        drop(holds); // release the client buffer only after the copy
        r
    };

    match encode_task(&mut enc, Some(first_task)) {
        Ok(p) => write(&mut mkv, p),
        Err(e) => warn!(error = %e, "av1 recording: first frame failed"),
    }
    let interval = min_fps
        .filter(|n| *n > 0)
        .map(|n| Duration::from_micros(1_000_000 / n as u64));
    let mut next_tick = Instant::now();
    let mut errors: u32 = 0;
    while !stop.load(Ordering::Acquire) {
        let task = if let Some(iv) = interval {
            let now = Instant::now();
            if next_tick > now {
                std::thread::sleep(next_tick - now);
            }
            // Fixed cadence; resync after a stall instead of bursting.
            next_tick = (next_tick + iv).max(Instant::now());
            slot.take_blocking(Duration::ZERO)
        } else {
            match slot.take_blocking(Duration::from_millis(200)) {
                Some(t) => Some(t),
                None => continue,
            }
        };
        if stop.load(Ordering::Acquire) {
            break;
        }
        match encode_task(&mut enc, task) {
            Ok(p) => write(&mut mkv, p),
            Err(e) => {
                errors += 1;
                if errors <= 5 || errors.is_multiple_of(300) {
                    warn!(error = %e, errors, "av1 recording: encode failed");
                }
            }
        }
    }
    match enc.flush() {
        Ok(p) => write(&mut mkv, p),
        Err(e) => warn!(error = %e, "av1 recording: flush failed"),
    }
    if let Err(e) = mkv.finish() {
        warn!(error = ?e, "av1 recording: finish failed");
    }
    info!(path = %path, frames, errors, "av1 recording finished");
}
/// MKV writer for an `Av1VkEncoder` stream.
pub fn open_av1_mkv<W: std::io::Write + std::io::Seek>(
    enc: &Av1VkEncoder,
    inner: W,
) -> std::io::Result<waymux_mux_mkv::MkvWriter<W>> {
    // Picks up the session's Opus capture when `--audio` is on (`audio_rec`).
    crate::audio_rec::mkv_writer(inner, enc.width(), enc.height(), enc.av1c(), "V_AV1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn av1c_header_from_sequence_header_obu() {
        let seq = [0x0a, 0x0b, 0, 0, 0, 0x42];
        let c = build_av1c(&seq, true, 13);
        assert_eq!(&c[..4], &[0x81, 13, 0b0100_1100, 0]);
        assert_eq!(&c[4..], &seq);
        let c8 = build_av1c(&seq, false, 13);
        assert_eq!(c8[2], 0b0000_1100);
        // An encoder that already emits av1C is passed through.
        assert_eq!(build_av1c(&[0x81, 1, 2, 3], true, 13), vec![0x81, 1, 2, 3]);
    }

    #[test]
    fn temporal_delimiter_is_stripped() {
        assert_eq!(
            strip_temporal_delimiter(&[0x12, 0x00, 0x0a, 0x01]),
            &[0x0a, 0x01]
        );
        assert_eq!(strip_temporal_delimiter(&[0x0a, 0x01]), &[0x0a, 0x01]);
    }

    #[test]
    fn shaders_are_spirv() {
        for spv in [AV1_8_SPV, AV1_10_SPV] {
            assert_eq!(spv.len() % 4, 0);
            assert_eq!(&spv[..4], &[0x03, 0x02, 0x23, 0x07]);
        }
    }
}
