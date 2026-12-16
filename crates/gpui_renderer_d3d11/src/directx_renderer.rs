use std::{
    ops::Range,
    slice,
    sync::{Arc, OnceLock, atomic::AtomicBool},
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use gpui::{
    AtlasTextureId, DevicePixels, GpuSpecs, MonochromeSprite, PaintSurface, PaintedPath, PathCurve,
    PathPaint, PathTile, PlatformAtlas, PolychromeSprite, PrimitiveBatch, Quad, Scene, Shadow,
    Size, SubpixelSprite, Underline, WindowBackgroundAppearance, quad_depth, quad_depth_scale,
};
use gpui_util::ResultExt;
// [PiCell] Not only for the headless readback: `read_back_texture` (picell_clip_probe) reads back too.
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_STAGING,
};
#[cfg(debug_assertions)]
use windows::Win32::Graphics::Direct3D11::{D3D11_RLDO_DETAIL, ID3D11Debug};
use windows::{
    Win32::{
        Foundation::HWND,
        Graphics::{
            Direct3D::{D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP},
            Direct3D11::{
                D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_RENDER_TARGET,
                D3D11_BIND_SHADER_RESOURCE, D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA,
                D3D11_BLEND_INV_SRC1_COLOR, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
                D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_SRC1_COLOR, D3D11_BLEND_ZERO, D3D11_BUFFER_DESC,
                D3D11_CLEAR_DEPTH, D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_COLOR_WRITE_ENABLE_ALPHA,
                D3D11_COMPARISON_ALWAYS, D3D11_COMPARISON_GREATER, D3D11_CPU_ACCESS_WRITE,
                D3D11_CULL_NONE, D3D11_DEFAULT_STENCIL_READ_MASK, D3D11_DEFAULT_STENCIL_WRITE_MASK,
                D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_STENCILOP_DESC, D3D11_DEPTH_WRITE_MASK,
                D3D11_DEPTH_WRITE_MASK_ALL, D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_FILL_SOLID,
                D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_FLOAT32_MAX, D3D11_MAP_WRITE_DISCARD,
                D3D11_RASTERIZER_DESC, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, D3D11_SAMPLER_DESC,
                D3D11_STENCIL_OP_KEEP, D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_TEXTURE2D_DESC,
                D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_VIEWPORT, ID3D11BlendState,
                ID3D11Buffer, ID3D11DepthStencilState, ID3D11DepthStencilView, ID3D11Device,
                ID3D11DeviceContext, ID3D11DeviceContext1, ID3D11PixelShader,
                ID3D11RenderTargetView, ID3D11SamplerState, ID3D11ShaderResourceView,
                ID3D11Texture2D, ID3D11VertexShader, ID3DUserDefinedAnnotation,
            },
            DirectComposition::{
                DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget,
                IDCompositionVisual,
            },
            Dxgi::{
                Common::{
                    DXGI_ALPHA_MODE_IGNORE, DXGI_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT,
                    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC,
                },
                DXGI_PRESENT, DXGI_SCALING_NONE, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
                DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter1, IDXGIDevice, IDXGIFactory6,
                IDXGISwapChain1,
            },
        },
    },
    core::{HSTRING, Interface},
};

use crate::FontRenderingParams;
use crate::directx_atlas::DirectXAtlas;
use crate::directx_devices::{DirectXDevices, try_to_recover_from_device_lost};
use crate::directx_renderer::shader_resources::{ShaderModule, ShaderStage, shader_bytes};
// [PiCell] HDR output and the blur filters' offscreen targets.
use crate::hdr_display::{self, HdrDisplay};
use windows::Win32::Graphics::{
    Dxgi::{
        Common::{
            DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT_R16G16B16A16_FLOAT,
        },
        CreateDXGIFactory1, DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT, IDXGIFactory1,
        IDXGISwapChain3,
    },
};

pub(crate) const RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
/// Swap chain and scene targets while HDR output is on (see [`HdrOutput`]). The swap chain is then
/// scRGB — linear light, BT.709 primaries, 1.0 = 80 nits — and the scene targets keep the same
/// sRGB-encoded values as the 8-bit pipeline, only with room above 1.0.
const HDR_RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
/// How often the display under the window is re-read while HDR is wanted — the app asks every
/// frame, but monitor moves, the HDR toggle and the SDR brightness slider send no message to the
/// renderer.
const HDR_PROBE_INTERVAL: Duration = Duration::from_secs(1);
/// Set to log statistics of the HDR swap chain (scRGB min/max/mean, share above SDR white) at most
/// every [`HDR_DIAGNOSTICS_INTERVAL`]. HDR can't be checked by eye or screenshot — capture APIs
/// tone-map it — so this is how its output gets verified.
const HDR_DIAGNOSTICS_ENV: &str = "GPUI_HDR_DIAGNOSTICS";
const HDR_DIAGNOSTICS_INTERVAL: Duration = Duration::from_secs(2);
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

/// Number of content-filter (`filter`) nesting levels that get their own isolated group target.
/// Two covers the realistic "a blurred element inside another blurred element" case; deeper nests
/// render inline (unblurred at the inner level) rather than allocating unbounded VRAM. Must match
/// the wgpu backend's `MAX_FILTER_DEPTH` so nested blur renders consistently across platforms.
const MAX_FILTER_DEPTH: usize = 2;

/// Where a renderer's frames go.
#[derive(Clone, Copy)]
enum RenderTargetKind {
    /// A swap chain presented to a window, through DirectComposition unless
    /// `disable_direct_composition` is set.
    Window {
        hwnd: HWND,
        disable_direct_composition: bool,
    },
    /// A texture that is read back or discarded, never presented.
    #[cfg(any(test, feature = "headless-renderer"))]
    Offscreen,
}

impl RenderTargetKind {
    fn uses_direct_composition(&self) -> bool {
        matches!(
            self,
            RenderTargetKind::Window {
                disable_direct_composition: false,
                ..
            }
        )
    }
}

/// Renders GPUI scenes into a window using Direct3D 11.
pub struct D3D11Renderer {
    target: RenderTargetKind,
    pub(crate) atlas: Arc<DirectXAtlas>,
    pub(crate) devices: Option<DirectXRendererDevices>,
    pub(crate) resources: Option<DirectXResources>,
    pub(crate) globals: DirectXGlobalElements,
    pub(crate) pipelines: DirectXRenderPipelines,
    pub(crate) direct_composition: Option<DirectComposition>,
    pub(crate) font_rendering_params: FontRenderingParams,
    pub(crate) invalidate_devices: Arc<AtomicBool>,

    pub(crate) width: u32,
    pub(crate) height: u32,

    /// Whether we want to skip drawing due to device lost events.
    ///
    /// In that case we want to discard the first frame that we draw as we got reset in the middle of a frame
    /// meaning we lost all the allocated gpu textures and scene resources.
    pub(crate) skip_draws: bool,
    pub(crate) fast_frame: crate::fast::frame::FrameState,
    pub(crate) fast_composition: crate::fast::composition::DirectXComposition,
    pub(crate) fast_recovery: crate::fast::device_recovery::RecoveryState,
    pub(crate) fast_partial: crate::fast::partial::Partial,

    // [PiCell]
    hdr: HdrOutput,
    pub(crate) picell_synced_present: crate::picell_synced_present::SyncedPresent,
}

/// HDR (scRGB) output. Off until the app asks for it ([`D3D11Renderer::set_hdr_content`]) *and*
/// the window's display has Windows HDR on; only then are the swap chain and the scene targets
/// FP16, so every other window keeps the 8-bit pipeline and half the memory.
///
/// While on, the scene is drawn into the FP16 `scene_color` exactly as it would be drawn into the
/// 8-bit swap chain — sRGB-encoded, premultiplied — so blending, text gamma and blur stay as tuned;
/// a final pass converts it to scRGB, putting SDR white at the user's SDR brightness.
#[derive(Default)]
struct HdrOutput {
    /// What the app asked for last.
    wanted: bool,
    /// The display's current headroom (multiples of SDR white) that HDR sprites are soft-clipped
    /// into, as the app reported it.
    headroom: f32,
    /// The swap chain and scene targets are FP16 right now.
    active: bool,
    /// Switching to FP16 failed; stay SDR until the app renews its request.
    failed: bool,
    /// The display under the window, re-read every [`HDR_PROBE_INTERVAL`] while HDR is wanted.
    display: Option<HdrDisplay>,
    last_probe: Option<Instant>,
    /// Factory used only for probing, replaced whenever DXGI reports it stale.
    probe_factory: Option<IDXGIFactory1>,
    last_diagnostics: Option<Instant>,
}

/// Direct3D objects
#[derive(Clone)]
pub(crate) struct DirectXRendererDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    pub(crate) device_context1: Option<ID3D11DeviceContext1>,
    pub(crate) dxgi_device: Option<IDXGIDevice>,
    pub(crate) annotation: Option<ID3DUserDefinedAnnotation>,
}

pub(crate) struct DirectXResources {
    // Direct3D rendering objects
    /// `None` for offscreen renderers, which draw into a plain texture.
    pub(crate) swap_chain: Option<IDXGISwapChain1>,
    pub(crate) render_target: Option<ID3D11Texture2D>,
    pub(crate) render_target_view: Option<ID3D11RenderTargetView>,
    pub(crate) depth_stencil_texture: ID3D11Texture2D,
    pub(crate) depth_stencil_view: Option<ID3D11DepthStencilView>,

    // Offscreen targets for blur filters (each is render-target + shader-resource).
    pub(crate) blur: BlurResources,

    // Cached viewport
    pub(crate) viewport: D3D11_VIEWPORT,
}

/// Offscreen render targets used by the blur filters. The scene is rendered into `scene_color`
/// (so filters can sample it), `ping`/`pong` are half-resolution scratch for the separable
/// gaussian, and `groups` isolate content-filter (`filter`) subtrees — one per nesting level
/// (indexed by isolation depth), up to [`MAX_FILTER_DEPTH`], so nested content blurs isolate
/// correctly; deeper nests render inline.
pub(crate) struct BlurResources {
    #[expect(dead_code)]
    scene_color: ID3D11Texture2D,
    pub(crate) scene_color_rtv: Option<ID3D11RenderTargetView>,
    pub(crate) scene_color_srv: Option<ID3D11ShaderResourceView>,
    #[expect(dead_code)]
    ping: ID3D11Texture2D,
    pub(crate) ping_rtv: Option<ID3D11RenderTargetView>,
    pub(crate) ping_srv: Option<ID3D11ShaderResourceView>,
    #[expect(dead_code)]
    pong: ID3D11Texture2D,
    pub(crate) pong_rtv: Option<ID3D11RenderTargetView>,
    pub(crate) pong_srv: Option<ID3D11ShaderResourceView>,
    // Kept alive for the lifetime of their views; indexed by isolation depth.
    #[expect(dead_code)]
    groups: Vec<ID3D11Texture2D>,
    pub(crate) group_rtvs: Vec<Option<ID3D11RenderTargetView>>,
    pub(crate) group_srvs: Vec<Option<ID3D11ShaderResourceView>>,
}

impl BlurResources {
    /// `format` follows the swap chain: FP16 while HDR output is on, so a blurred or isolated
    /// group over an HDR image keeps its highlights.
    fn new(device: &ID3D11Device, width: u32, height: u32, format: DXGI_FORMAT) -> Result<Self> {
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let (scene_color, scene_color_rtv, scene_color_srv) =
            create_color_target(device, width, height, format)?;
        let (ping, ping_rtv, ping_srv) = create_color_target(device, half_w, half_h, format)?;
        let (pong, pong_rtv, pong_srv) = create_color_target(device, half_w, half_h, format)?;
        let mut groups = Vec::with_capacity(MAX_FILTER_DEPTH);
        let mut group_rtvs = Vec::with_capacity(MAX_FILTER_DEPTH);
        let mut group_srvs = Vec::with_capacity(MAX_FILTER_DEPTH);
        for _ in 0..MAX_FILTER_DEPTH {
            let (group, group_rtv, group_srv) = create_color_target(device, width, height, format)?;
            groups.push(group);
            group_rtvs.push(group_rtv);
            group_srvs.push(group_srv);
        }
        Ok(Self {
            scene_color,
            scene_color_rtv,
            scene_color_srv,
            ping,
            ping_rtv,
            ping_srv,
            pong,
            pong_rtv,
            pong_srv,
            groups,
            group_rtvs,
            group_srvs,
        })
    }
}

pub(crate) struct DirectXRenderPipelines {
    pub(crate) shadow_pipeline: PipelineState<Shadow>,
    pub(crate) quad_pipeline: PipelineState<Quad>,
    pub(crate) opaque_quad_pipeline: OpaqueQuadPipeline,
    pub(crate) path_tile_pipeline: PipelineState<PathTile>,
    pub(crate) path_curves: StructuredBuffer<PathCurve>,
    pub(crate) path_paints: StructuredBuffer<PathPaint>,
    pub(crate) underline_pipeline: PipelineState<Underline>,
    pub(crate) mono_sprites: PipelineState<MonochromeSprite>,
    pub(crate) subpixel_sprites: PipelineState<SubpixelSprite>,
    pub(crate) poly_sprites: PipelineState<PolychromeSprite>,
    // Blur (backdrop-filter / filter). These don't use the generic PipelineState since they
    // sample a texture rather than read a structured instance buffer; their parameters live in
    // a dedicated constant buffer at register b3.
    pub(crate) blur_downsample_vertex: ID3D11VertexShader,
    pub(crate) blur_downsample_fragment: ID3D11PixelShader,
    pub(crate) blur_vertex: ID3D11VertexShader,
    pub(crate) blur_fragment: ID3D11PixelShader,
    pub(crate) blur_composite_vertex: ID3D11VertexShader,
    pub(crate) blur_composite_fragment: ID3D11PixelShader,
    pub(crate) blur_params_buffer: ID3D11Buffer,
    pub(crate) blur_blend_replace: ID3D11BlendState,
    pub(crate) blur_blend_composite: ID3D11BlendState,
    // The final scRGB pass while HDR output is on (see `HdrOutput`); same full-screen draw as the
    // scene blit.
    pub(crate) hdr_output_vertex: ID3D11VertexShader,
    pub(crate) hdr_output_fragment: ID3D11PixelShader,
}

pub(crate) struct DirectXGlobalElements {
    pub(crate) global_params_buffer: Option<ID3D11Buffer>,
    pub(crate) batch_params_buffer: Option<ID3D11Buffer>,
    pub(crate) sampler: Option<ID3D11SamplerState>,
    pub(crate) fast_uploaded: crate::fast::globals::UploadedGlobals,
}

struct Annotation<'a>(&'a ID3DUserDefinedAnnotation);

impl<'a> Annotation<'a> {
    fn new(annotation: &'a ID3DUserDefinedAnnotation, label: HSTRING) -> Self {
        unsafe { annotation.BeginEvent(&label) };
        Self(annotation)
    }
}

impl Drop for Annotation<'_> {
    fn drop(&mut self) {
        unsafe { self.0.EndEvent() };
    }
}

pub(crate) struct DirectComposition {
    pub(crate) comp_device: IDCompositionDevice,
    pub(crate) comp_target: IDCompositionTarget,
    pub(crate) comp_visual: IDCompositionVisual,
}

impl DirectXRendererDevices {
    pub(crate) fn new(
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let DirectXDevices {
            adapter,
            dxgi_factory,
            device,
            device_context,
        } = directx_devices;
        let dxgi_device = if disable_direct_composition {
            None
        } else {
            Some(device.cast().context("Creating DXGI device")?)
        };
        let annotation = device_context.cast().ok();
        let device_context1 = device_context.cast().ok();

        Ok(Self {
            adapter: adapter.clone(),
            dxgi_factory: dxgi_factory.clone(),
            device: device.clone(),
            device_context: device_context.clone(),
            device_context1,
            dxgi_device,
            annotation,
        })
    }
}

impl D3D11Renderer {
    pub(crate) fn new(
        hwnd: HWND,
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
        font_rendering_params: FontRenderingParams,
        invalidate_devices: Arc<AtomicBool>,
    ) -> Result<Self> {
        if disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }
        Self::with_target(
            RenderTargetKind::Window {
                hwnd,
                disable_direct_composition,
            },
            directx_devices,
            font_rendering_params,
            invalidate_devices,
        )
    }

    /// Creates a renderer that draws into an offscreen texture instead of a window.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn new_offscreen(
        directx_devices: &DirectXDevices,
        font_rendering_params: FontRenderingParams,
    ) -> Result<Self> {
        Self::with_target(
            RenderTargetKind::Offscreen,
            directx_devices,
            font_rendering_params,
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn with_target(
        target: RenderTargetKind,
        directx_devices: &DirectXDevices,
        font_rendering_params: FontRenderingParams,
        invalidate_devices: Arc<AtomicBool>,
    ) -> Result<Self> {
        let devices =
            DirectXRendererDevices::new(directx_devices, !target.uses_direct_composition())
                .context("Creating DirectX devices")?;
        let atlas = Arc::new(DirectXAtlas::new(&devices.device, &devices.device_context));
        crate::fast::dynamic_textures::init(&devices.device, &devices.device_context);
        crate::fast::frame::set_font_params(font_rendering_params);

        let resources =
            DirectXResources::new(&devices, 1, 1, target).context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectX global elements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectX render pipelines")?;
        let fast_frame = crate::fast::frame::FrameState::for_adapter(&atlas, &devices.adapter);
        let fast_partial = crate::fast::partial::Partial::for_adapter(&devices.adapter);

        let direct_composition = create_direct_composition(&devices, &resources, target)?;

        let mut renderer = Self {
            target,
            atlas,
            devices: Some(devices),
            resources: Some(resources),
            globals,
            pipelines,
            direct_composition,
            font_rendering_params,
            invalidate_devices,
            width: 1,
            height: 1,
            skip_draws: false,
            fast_frame,
            fast_composition: crate::fast::composition::DirectXComposition::default(),
            fast_recovery: crate::fast::device_recovery::RecoveryState::default(),
            fast_partial,
            hdr: HdrOutput::default(),
            picell_synced_present: Default::default(),
        };
        // [PiCell]
        crate::picell_clip_probe::apply(&mut renderer);
        Ok(renderer)
    }

    /// Returns the atlas used to store sprites for this renderer.
    pub fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn device_context(&self) -> &ID3D11DeviceContext {
        &self
            .devices
            .as_ref()
            .expect("offscreen renderers keep their devices")
            .device_context
    }

    /// Submits recorded commands to the GPU without waiting for them.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn flush(&self) {
        if let Some(devices) = &self.devices {
            unsafe { devices.device_context.Flush() };
        }
    }

    /// Fails if the device was removed, which offscreen renderers don't recover from.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn check_device(&self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device.GetDeviceRemovedReason() }
            .context("DirectX device was lost during headless rendering")
    }

    #[cfg(test)]
    pub(crate) fn render_target(&self) -> Option<ID3D11Texture2D> {
        self.resources.as_ref()?.render_target.clone()
    }

    /// `draws_opaque`: [PiCell] the frame is drawn without the depth buffer and the opaque
    /// pre-pass (blur filters and HDR output draw through offscreen targets bound without one),
    /// so its quad pass draws opaque rectangles too, as layer tiles do (`global_pad.x`).
    pub(crate) fn pre_draw(
        &self,
        clear_color: &[f32; 4],
        depth_scale: f32,
        draws_opaque: bool,
    ) -> Result<()> {
        let resources = self.resources.as_ref().expect("resources missing");
        let device_context = &self
            .devices
            .as_ref()
            .expect("devices missing")
            .device_context;
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = self.font_rendering_params;
        crate::fast::globals::write_globals(
            &self.globals,
            device_context,
            &[GlobalParams {
                gamma_ratios,
                viewport_size: [resources.viewport.Width, resources.viewport.Height],
                grayscale_enhanced_contrast,
                subpixel_enhanced_contrast,
                is_bgr: is_bgr as u32,
                depth_scale,
                _pad: [draws_opaque as u32, 0],
                // [PiCell] An SDR target has no headroom: HDR sprites are compressed into SDR.
                hdr_headroom: if self.hdr.active {
                    self.hdr.headroom
                } else {
                    1.0
                },
                hdr_output_scale: self.hdr_output_scale(),
                _hdr_pad: [0; 2],
            }],
        )?;
        unsafe {
            device_context.ClearRenderTargetView(
                resources
                    .render_target_view
                    .as_ref()
                    .context("missing render target view")?,
                clear_color,
            );
            device_context.ClearDepthStencilView(
                resources
                    .depth_stencil_view
                    .as_ref()
                    .context("missing depth stencil view")?,
                D3D11_CLEAR_DEPTH.0,
                0.0,
                0,
            );
            device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
            device_context.RSSetViewports(Some(slice::from_ref(&resources.viewport)));
            device_context
                .VSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
            device_context
                .VSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
            device_context
                .PSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
        }
        Ok(())
    }

    fn discard_depth_buffer(&self) -> Option<()> {
        let context1 = self.devices.as_ref()?.device_context1.as_ref()?;
        let depth_stencil_view = self.resources.as_ref()?.depth_stencil_view.as_ref()?;
        unsafe { context1.DiscardView(depth_stencil_view) };
        Some(())
    }

    #[inline]
    pub(crate) fn present(&mut self) -> Result<()> {
        crate::picell_synced_present::before_present(self);
        let swap_chain = self
            .resources
            .as_ref()
            .context("resources missing")?
            .swap_chain
            .as_ref()
            .context("offscreen renderers have no swap chain to present")?;
        let result = unsafe { swap_chain.Present(0, DXGI_PRESENT(0)) };
        #[allow(
            irrefutable_let_patterns,
            reason = "fast: one variant without headless-renderer"
        )]
        if let RenderTargetKind::Window { hwnd, .. } = self.target {
            crate::fast::on_present(hwnd, self.direct_composition.is_some(), result.0);
        }
        result.ok().context("Presenting swap chain failed")
    }

    pub(crate) fn handle_device_lost(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        try_to_recover_from_device_lost(|| {
            self.handle_device_lost_impl(directx_devices)
                .context("D3D11Renderer handling device lost")
        })
    }

    fn handle_device_lost_impl(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        crate::fast::layers::release_tiles(self);
        crate::fast::composition::release(self);
        let target = self.target;

        unsafe {
            #[cfg(debug_assertions)]
            if let Some(devices) = &self.devices {
                report_live_objects(&devices.device)
                    .context("Failed to report live objects after device lost")
                    .log_err();
            }

            self.resources.take();
            if let Some(devices) = &self.devices {
                devices.device_context.OMSetRenderTargets(None, None);
                devices.device_context.ClearState();
                devices.device_context.Flush();
                #[cfg(debug_assertions)]
                report_live_objects(&devices.device)
                    .context("Failed to report live objects after device lost")
                    .log_err();
            }

            self.direct_composition.take();
            self.devices.take();
        }

        let devices =
            DirectXRendererDevices::new(directx_devices, !target.uses_direct_composition())
                .context("Recreating DirectX devices")?;
        crate::fast::frame::FrameState::adapter_changed(
            &mut self.fast_frame,
            &self.atlas,
            &devices.adapter,
        );
        self.fast_partial = crate::fast::partial::Partial::for_adapter(&devices.adapter);
        let resources = DirectXResources::new(&devices, self.width, self.height, target)
            .context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectXGlobalElements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectXRenderPipelines")?;

        let direct_composition = create_direct_composition(&devices, &resources, target)?;

        self.atlas
            .handle_device_lost(&devices.device, &devices.device_context);

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }
        self.devices = Some(devices);
        self.resources = Some(resources);
        self.globals = globals;
        self.pipelines = pipelines;
        // [PiCell]
        crate::picell_clip_probe::apply(self);
        self.direct_composition = direct_composition;
        crate::fast::composition::recreate(self)?;
        self.skip_draws = true;
        // The new swap chain is 8-bit; forgetting the request makes the app's next one re-probe
        // the display and switch HDR back on.
        self.hdr = HdrOutput {
            headroom: self.hdr.headroom,
            ..HdrOutput::default()
        };
        Ok(())
    }

    /// Renders and presents a scene unless drawing is paused after device recovery.
    pub fn draw(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<()> {
        if self.skip_draws || !crate::fast::device_recovery::can_draw(self) {
            // skip drawing this frame, we just recovered from a device lost event
            // and so likely do not have the textures anymore that are required for drawing
            return Ok(());
        }
        // [PiCell] A frame drawn through the offscreen targets (blur filters, HDR output) is
        // drawn whole: partial redraw copies into the swap chain directly. Its canvas then no
        // longer holds the last frame, so it starts over.
        if self.picell_draws_offscreen(scene) {
            self.fast_partial.reset();
            self.render(scene, clear_color(background_appearance))?;
        } else if !crate::fast::partial::draw(self, scene, background_appearance)? {
            self.render(scene, clear_color(background_appearance))?;
        }
        if self.hdr.active {
            self.log_hdr_diagnostics();
        }
        self.present()
    }

    /// [PiCell] Whether `scene` is drawn through the offscreen targets (`picell_filters`): it holds
    /// a blur filter, or HDR output is on. Those targets are bound without the depth buffer.
    pub(crate) fn picell_draws_offscreen(&self, scene: &Scene) -> bool {
        self.hdr.active || crate::picell_filters::scene_has_filters(scene)
    }

    /// Clear the render target to `clear_color` and encode every
    /// primitive batch of `scene` into it, without presenting. Shared by
    /// [`draw`](Self::draw) (which then presents) and
    /// [`render_to_image`](Self::render_to_image) (which reads the target back
    /// instead), so the two cannot drift.
    pub(crate) fn render(&mut self, scene: &Scene, clear_color: [f32; 4]) -> Result<()> {
        crate::fast::layers::raster::rasterize_tiles(self, scene)?;
        // [PiCell] Offscreen frames have no depth buffer: no opaque pre-pass, and the quad pass
        // draws opaque rectangles too (see `pre_draw`).
        let offscreen = self.picell_draws_offscreen(scene);
        let depth_scale = (!offscreen).then(|| quad_depth_scale(scene.quads.len()));
        self.pre_draw(&clear_color, depth_scale.unwrap_or(0.0), offscreen)?;
        self.upload_scene_buffers(scene)?;

        // [PiCell] Route through the offscreen scene texture when the scene contains blur
        // filters, or always while HDR output is on (its final pass reads the scene from there);
        // otherwise render straight to the swapchain exactly as before.
        let filters =
            crate::picell_filters::FilterTargets::begin(self, scene, self.hdr.active, clear_color)?;
        self.fast_frame.picell_filters = filters;
        let drawn = crate::fast::frame::draw_batches(self, scene);
        let mut filters = self.fast_frame.picell_filters.take();
        if !drawn? {
            self.draw_batches_labeled(scene, &mut filters, depth_scale)?;
        }
        if let Some(filters) = filters {
            filters.finish()?;
        }
        self.discard_depth_buffer();
        Ok(())
    }

    /// Upstream's batch loop, each batch inside a labeled event: what runs while a graphics
    /// debugger such as PIX captures the frame, in place of gpui-fast's
    /// (`fast::frame::draw_batches`).
    fn draw_batches_labeled(
        &mut self,
        scene: &Scene,
        filters: &mut Option<crate::picell_filters::FilterTargets>,
        depth_scale: Option<f32>,
    ) -> Result<()> {
        let annotation = self
            .devices
            .as_ref()
            .and_then(|devices| devices.annotation.clone())
            .filter(|annotation| unsafe { annotation.GetStatus().as_bool() });

        // [PiCell] `None`: drawn without the depth buffer (see `render`).
        if depth_scale.is_some() && !scene.quads.is_empty() {
            let _annotation = annotation.as_ref().map(|annotation| {
                Annotation::new(
                    annotation,
                    HSTRING::from(format!("opaque quads ({})", scene.quads.len())),
                )
            });
            self.draw_opaque_quads(scene.quads.len())?;
        }

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for batch in scene.batches() {
            let _annotation = annotation
                .as_ref()
                .map(|annotation| Annotation::new(annotation, HSTRING::from(batch.label())));

            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            if let Some(depth_scale) = depth_scale {
                if matches!(&batch, PrimitiveBatch::Quads(_)) {
                    self.set_viewport_depth_range(0.0, 1.0)?;
                } else {
                    let depth = quad_depth(quad_cursor, depth_scale);
                    self.set_viewport_depth_range(depth, depth)?;
                }
            }

            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(range.start, range.len()),
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range.start, range.len())
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_paths(tiles_start..path_tile_cursor)
                }
                PrimitiveBatch::Underlines(range) => self.draw_underlines(range.start, range.len()),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    self.draw_monochrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    self.draw_subpixel_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    self.draw_polychrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(&scene.surfaces[range]),
                // Native views are only composited on macOS.
                PrimitiveBatch::NativeViews(_) => Ok(()),
                // [PiCell]
                PrimitiveBatch::BackdropFilters(range) => match filters.as_mut() {
                    Some(filters) => filters.backdrop_filters(&scene.backdrop_filters[range]),
                    None => Ok(()),
                },
                PrimitiveBatch::FilterBoundary(ix) => match filters.as_mut() {
                    Some(filters) => filters.boundary(&scene.filter_boundaries[ix]),
                    None => Ok(()),
                },
            }
            .with_context(|| {
                format!(
                    "scene too large:\
                    {} paths, {} shadows, {} quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
        }
        Ok(())
    }

    /// Render `scene` to an offscreen CPU image **without presenting** so
    /// the window need never be shown or visible (the macOS headless path
    /// goes through MetalRenderer; this is the Windows analogue). Draws into
    /// the existing render target, reads it back, and converts BGRA to RGBA —
    /// or, while HDR output is on, undoes the scRGB pass so the image holds
    /// what the 8-bit pipeline would (HDR highlights clipped to white).
    #[cfg(feature = "test-support")]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<image::RgbaImage> {
        // A pending device-lost recovery (`skip_draws`) leaves the atlas holding
        // tile references from the previous device; drawing before the forced
        // re-render rebuilds them panics in `DirectXAtlasTextures::texture`.
        anyhow::ensure!(
            !self.skip_draws,
            "render_to_image unavailable while recovering from a lost device"
        );
        self.render(scene, clear_color(background_appearance))?;
        self.read_render_target()
    }

    /// Copies the render target into a CPU-readable texture and returns it as RGBA — [PiCell] or,
    /// while HDR output is on, undoes the scRGB pass so the image holds what the 8-bit pipeline
    /// would (HDR highlights clipped to white).
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn read_render_target(&self) -> Result<image::RgbaImage> {
        let readback = self.read_back_render_target()?;
        let (width, height) = (readback.width, readback.height);
        let pixels = if self.hdr.active {
            let scale = self.hdr_output_scale();
            readback
                .rgba_f32()
                .chunks_exact(4)
                .flat_map(|px| scrgb_to_srgb8(px, scale))
                .collect()
        } else {
            // The render target is BGRA; image::RgbaImage expects RGBA.
            let mut pixels = readback.bytes;
            for px in pixels.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
            pixels
        };
        image::RgbaImage::from_raw(width, height, pixels)
            .context("Failed to build RgbaImage from staging readback")
    }

    /// A CPU copy of the swapchain's current back buffer.
    fn read_back_render_target(&self) -> Result<TextureReadback> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let render_target = self
            .resources
            .as_ref()
            .context("resources missing")?
            .render_target
            .as_ref()
            .context("render target missing")?;
        read_back_texture(&devices.device, &devices.device_context, render_target)
    }

    /// The scRGB value SDR white is drawn at while HDR output is on.
    fn hdr_output_scale(&self) -> f32 {
        self.hdr
            .display
            .map_or(1.0, |display| display.sdr_white_scale())
    }

    /// Ask for HDR output (`enabled`) and report the display's current `headroom` (multiples of
    /// SDR white) that HDR sprites are soft-clipped into. Called after every drawn frame, so it
    /// mostly just stores the request; the display is re-read at most every
    /// [`HDR_PROBE_INTERVAL`], and the swap chain is switched only when the outcome changes.
    pub fn set_hdr_content(&mut self, enabled: bool, headroom: f32) {
        self.hdr.headroom = headroom.max(1.0);
        if enabled && !self.hdr.wanted {
            // A fresh request: look at the display now and give a failed switch another chance.
            self.hdr.failed = false;
            self.hdr.last_probe = None;
        }
        self.hdr.wanted = enabled;
        if enabled
            && self
                .hdr
                .last_probe
                .is_none_or(|probed| probed.elapsed() >= HDR_PROBE_INTERVAL)
        {
            self.hdr.display = self.probe_hdr_display();
            self.hdr.last_probe = Some(Instant::now());
        }

        let active = enabled
            && !self.hdr.failed
            && self.hdr.display.is_some_and(|display| display.hdr_enabled);
        if active == self.hdr.active {
            return;
        }
        match self.switch_hdr_output(active) {
            Ok(()) => log::info!(
                "HDR output {}: {:?}, scRGB scale {:.3}",
                if active { "on" } else { "off" },
                self.hdr.display,
                self.hdr_output_scale()
            ),
            Err(err) => {
                log::warn!("Switching HDR output failed, staying SDR: {err:#}");
                self.hdr.failed = true;
            }
        }
    }

    fn probe_hdr_display(&mut self) -> Option<HdrDisplay> {
        let stale = self
            .hdr
            .probe_factory
            .as_ref()
            .is_none_or(|factory| !unsafe { factory.IsCurrent() }.as_bool());
        if stale {
            self.hdr.probe_factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }
                .context("Creating DXGI factory for the HDR display probe")
                .log_err();
        }
        hdr_display::probe(self.hdr.probe_factory.as_ref()?, self.window_hwnd()?)
    }

    /// [PiCell] The window this renderer presents to; `None` for an offscreen one.
    fn window_hwnd(&self) -> Option<HWND> {
        match self.target {
            RenderTargetKind::Window { hwnd, .. } => Some(hwnd),
            #[cfg(any(test, feature = "headless-renderer"))]
            RenderTargetKind::Offscreen => None,
        }
    }

    /// Rebuild the swap chain buffers and scene targets in the format for `hdr`. A failed switch
    /// to HDR still leaves a working 8-bit swap chain behind — it can fail after `ResizeBuffers`
    /// already made the buffers FP16.
    fn switch_hdr_output(&mut self, hdr: bool) -> Result<()> {
        self.hdr.active = hdr;
        let result = self.rebuild_swap_chain_buffers().and_then(|()| {
            if hdr {
                return Ok(());
            }
            // Back to the 8-bit swapchain's default colour space.
            let resources = self.resources.as_ref().context("resources missing")?;
            let swap_chain = resources
                .swap_chain
                .as_ref()
                .context("offscreen renderers have no swap chain")?;
            set_swap_chain_color_space(swap_chain, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709)
        });
        if result.is_err() && hdr {
            self.hdr.active = false;
            self.rebuild_swap_chain_buffers()
                .context("Restoring the SDR swap chain")
                .log_err();
        }
        result
    }

    /// Statistics of the HDR swapchain, logged when [`HDR_DIAGNOSTICS_ENV`] is set.
    fn log_hdr_diagnostics(&mut self) {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var_os(HDR_DIAGNOSTICS_ENV).is_some())
            || self
                .hdr
                .last_diagnostics
                .is_some_and(|logged| logged.elapsed() < HDR_DIAGNOSTICS_INTERVAL)
        {
            return;
        }
        self.hdr.last_diagnostics = Some(Instant::now());
        let Some(readback) = self.read_back_render_target().log_err() else {
            return;
        };
        let scale = self.hdr_output_scale();
        let rgba = readback.rgba_f32();
        let (mut min, mut max, mut sum, mut above_white) = (f32::MAX, f32::MIN, 0.0f64, 0usize);
        for px in rgba.chunks_exact(4) {
            let peak = px[0].max(px[1]).max(px[2]);
            min = min.min(px[0].min(px[1]).min(px[2]));
            max = max.max(peak);
            sum += (px[0] + px[1] + px[2]) as f64 / 3.0;
            // A hair over SDR white, so rounding of UI white doesn't count.
            if peak > scale * 1.01 {
                above_white += 1;
            }
        }
        let pixel_count = (rgba.len() / 4).max(1);
        log::info!(
            "HDR diagnostics {}x{}: scRGB min {min:.4} max {max:.4} mean {:.4}; SDR white {scale:.3} \
             ({:.0} nits), {:.2}% of pixels brighter, headroom {:.2}",
            readback.width,
            readback.height,
            sum / pixel_count as f64,
            scale * hdr_display::SCRGB_WHITE_NITS,
            above_white as f64 * 100.0 / pixel_count as f64,
            self.hdr.headroom,
        );
    }

    fn set_viewport_depth_range(&self, minimum_depth: f32, maximum_depth: f32) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        // Equal endpoints collapse every shader depth to the same value.
        let viewport = D3D11_VIEWPORT {
            MinDepth: minimum_depth,
            MaxDepth: maximum_depth,
            ..resources.viewport
        };
        unsafe {
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&viewport)))
        };
        Ok(())
    }

    fn draw_opaque_quads(&self, quad_count: usize) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.opaque_quad_pipeline.draw(
            &devices.device_context,
            &self.pipelines.quad_pipeline,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            quad_count as u32,
        )
    }

    /// Resizes the render target, requesting device recovery if the resize fails.
    pub fn resize(&mut self, new_size: Size<DevicePixels>) {
        crate::fast::device_recovery::resize(self, new_size);
    }

    pub(crate) fn try_resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        let width = new_size.width.0.max(1) as u32;
        let height = new_size.height.0.max(1) as u32;
        if self.width == width && self.height == height {
            return Ok(());
        }
        self.width = width;
        self.height = height;
        crate::fast::layers::release_tiles(self);
        self.rebuild_swap_chain_buffers()
    }

    /// Recreate the swap chain buffers and every size- or format-dependent target for the current
    /// size and HDR state. `ResizeBuffers` takes the format too, so switching HDR needs no new
    /// swap chain.
    fn rebuild_swap_chain_buffers(&mut self) -> Result<()> {
        let (width, height) = (self.width, self.height);
        let format = if self.hdr.active {
            HDR_RENDER_TARGET_FORMAT
        } else {
            RENDER_TARGET_FORMAT
        };

        // Clear the render target before resizing
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device_context.OMSetRenderTargets(None, None) };
        let resources = self.resources.as_mut().context("resources missing")?;
        resources.render_target.take();
        resources.render_target_view.take();

        // Resizing the swap chain requires a call to the underlying DXGI adapter, which can return the device removed error.
        // The app might have moved to a monitor that's attached to a different graphics device.
        // When a graphics device is removed or reset, the desktop resolution often changes, resulting in a window size change.
        // But here we just return the error, because we are handling device lost scenarios elsewhere.
        if let Some(swap_chain) = &resources.swap_chain {
            unsafe {
                swap_chain
                    .ResizeBuffers(
                        BUFFER_COUNT as u32,
                        width,
                        height,
                        // [PiCell] FP16 while HDR output is on.
                        format,
                        DXGI_SWAP_CHAIN_FLAG(0),
                    )
                    .context("Failed to resize swap chain")?;
            }
            if self.hdr.active {
                // Re-applied after every resize — the buffers are new.
                set_swap_chain_color_space(swap_chain, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)?;
            }
        }

        resources.recreate_resources(devices, width, height, format)?;

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }
        crate::fast::composition::resize(self)?;

        Ok(())
    }

    pub(crate) fn upload_scene_buffers(&mut self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;

        if !scene.shadows.is_empty() {
            self.pipelines.shadow_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.shadows,
            )?;
        }

        if !scene.quads.is_empty() {
            self.pipelines.quad_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.quads,
            )?;
        }

        if !scene.paths.is_empty() {
            let mut paints = Vec::with_capacity(scene.paths.len());
            let mut curves = Vec::new();
            let mut tiles = Vec::new();
            for path in &scene.paths {
                path.append_to(&mut paints, &mut curves, &mut tiles);
            }

            self.pipelines.path_tile_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &tiles,
            )?;
            self.pipelines
                .path_curves
                .write(&devices.device, &devices.device_context, &curves)?;
            self.pipelines
                .path_paints
                .write(&devices.device, &devices.device_context, &paints)?;
            let buffers = [
                self.pipelines.path_curves.view.clone(),
                self.pipelines.path_paints.view.clone(),
            ];
            unsafe {
                devices
                    .device_context
                    .VSSetShaderResources(2, Some(&buffers));
                devices
                    .device_context
                    .PSSetShaderResources(2, Some(&buffers));
            }
        }

        if !scene.underlines.is_empty() {
            self.pipelines.underline_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.underlines,
            )?;
        }

        if !scene.monochrome_sprites.is_empty() {
            self.pipelines.mono_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.monochrome_sprites,
            )?;
        }

        if !scene.subpixel_sprites.is_empty() {
            self.pipelines.subpixel_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.subpixel_sprites,
            )?;
        }

        if !scene.polychrome_sprites.is_empty() {
            self.pipelines.poly_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.polychrome_sprites,
            )?;
        }

        Ok(())
    }

    fn draw_shadows(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.shadow_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_quads(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.quad_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_paths(&mut self, tile_range: Range<usize>) -> Result<()> {
        if tile_range.is_empty() {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.path_tile_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            tile_range.start as u32,
            tile_range.len() as u32,
        )
    }

    fn draw_underlines(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.underline_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_monochrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.mono_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_subpixel_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.subpixel_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_polychrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.poly_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_surfaces(&mut self, surfaces: &[PaintSurface]) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }
        Ok(())
    }

    /// Returns the specifications of the GPU used by this renderer.
    pub fn gpu_specs(&self) -> Result<GpuSpecs> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let desc = unsafe { devices.adapter.GetDesc1() }?;
        let is_software_emulated = crate::fast::occlusion::is_software_adapter(&desc);
        let device_name = String::from_utf16_lossy(&desc.Description)
            .trim_matches(char::from(0))
            .to_string();
        let driver_name = match desc.VendorId {
            0x10DE => "NVIDIA Corporation".to_string(),
            0x1002 => "AMD Corporation".to_string(),
            0x8086 => "Intel Corporation".to_string(),
            id => format!("Unknown Vendor (ID: {:#X})", id),
        };
        let driver_version = unsafe { devices.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|version| {
                format!(
                    "{}.{}.{}.{}",
                    version >> 48,
                    (version >> 32) & 0xFFFF,
                    (version >> 16) & 0xFFFF,
                    version & 0xFFFF
                )
            })
            .context("Failed to get gpu driver info")
            .log_err()
            .unwrap_or("Unknown Driver".to_string());
        Ok(GpuSpecs {
            is_software_emulated,
            device_name,
            driver_name,
            driver_info: driver_version,
        })
    }

    /// Resumes drawing after the scene has been rebuilt with the recovered device.
    pub fn mark_drawable(&mut self) {
        self.skip_draws = false;
    }
}

impl DirectXResources {
    fn new(
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        target: RenderTargetKind,
    ) -> Result<Self> {
        let swap_chain = match target {
            RenderTargetKind::Window {
                hwnd,
                disable_direct_composition: true,
            } => Some(create_swap_chain(
                &devices.dxgi_factory,
                &devices.device,
                hwnd,
                width,
                height,
            )?),
            RenderTargetKind::Window {
                disable_direct_composition: false,
                ..
            } => Some(create_swap_chain_for_composition(
                &devices.dxgi_factory,
                &devices.device,
                width,
                height,
            )?),
            #[cfg(any(test, feature = "headless-renderer"))]
            RenderTargetKind::Offscreen => None,
        };

        let (
            render_target,
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        ) = create_resources(devices, swap_chain.as_ref(), width, height)?;
        set_rasterizer_state(&devices.device, &devices.device_context)?;
        let blur = BlurResources::new(&devices.device, width, height, RENDER_TARGET_FORMAT)?;

        Ok(Self {
            swap_chain,
            render_target: Some(render_target),
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            blur,
            viewport,
        })
    }

    /// `format` is the swap chain's, which the blur/scene targets follow.
    #[inline]
    fn recreate_resources(
        &mut self,
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<()> {
        let (
            render_target,
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        ) = create_resources(devices, self.swap_chain.as_ref(), width, height)?;
        self.render_target = Some(render_target);
        self.render_target_view = render_target_view;
        self.depth_stencil_texture = depth_stencil_texture;
        self.depth_stencil_view = depth_stencil_view;
        self.blur = BlurResources::new(&devices.device, width, height, format)?;
        self.viewport = viewport;
        Ok(())
    }
}

impl DirectXRenderPipelines {
    pub(crate) fn new(device: &ID3D11Device) -> Result<Self> {
        let shadow_pipeline = PipelineState::new(
            device,
            "shadow_pipeline",
            ShaderModule::Shadow,
            4,
            create_blend_state(device)?,
        )?;
        let quad_pipeline = PipelineState::new(
            device,
            "quad_pipeline",
            ShaderModule::Quad,
            64,
            create_blend_state(device)?,
        )?;
        let path_tile_pipeline = PipelineState::new(
            device,
            "path_tile_pipeline",
            ShaderModule::PathTile,
            64,
            create_blend_state(device)?,
        )?;
        let path_curves = StructuredBuffer::new(device, "path_curves", 256)?;
        let path_paints = StructuredBuffer::new(device, "path_paints", 64)?;
        let underline_pipeline = PipelineState::new(
            device,
            "underline_pipeline",
            ShaderModule::Underline,
            4,
            create_blend_state(device)?,
        )?;
        let mono_sprites = PipelineState::new(
            device,
            "monochrome_sprite_pipeline",
            ShaderModule::MonochromeSprite,
            512,
            create_blend_state(device)?,
        )?;
        let subpixel_sprites = PipelineState::new(
            device,
            "subpixel_sprite_pipeline",
            ShaderModule::SubpixelSprite,
            512,
            create_blend_state_for_subpixel_rendering(device)?,
        )?;
        let poly_sprites = PipelineState::new(
            device,
            "polychrome_sprite_pipeline",
            ShaderModule::PolychromeSprite,
            16,
            create_blend_state(device)?,
        )?;
        let opaque_quad_pipeline = OpaqueQuadPipeline::new(device)?;

        let blur_downsample_vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::BlurDownsample, ShaderStage::Vertex)?,
        )?;
        let blur_downsample_fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::BlurDownsample, ShaderStage::Fragment)?,
        )?;
        let blur_vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::Blur, ShaderStage::Vertex)?,
        )?;
        let blur_fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::Blur, ShaderStage::Fragment)?,
        )?;
        let blur_composite_vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::BlurComposite, ShaderStage::Vertex)?,
        )?;
        let blur_composite_fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::BlurComposite, ShaderStage::Fragment)?,
        )?;
        let blur_params_buffer =
            create_constant_buffer_sized(device, crate::picell_filters::BLUR_PARAMS_SIZE)?;
        let blur_blend_replace = create_blend_state_no_blend(device)?;
        // Premultiplied (One / InvSrcAlpha) — the composite outputs a premultiplied blurred sample;
        // straight-alpha blending would darken the faded edges.
        let blur_blend_composite = create_blend_state_premultiplied(device)?;
        let hdr_output_vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::HdrOutput, ShaderStage::Vertex)?,
        )?;
        let hdr_output_fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::HdrOutput, ShaderStage::Fragment)?,
        )?;

        Ok(Self {
            shadow_pipeline,
            quad_pipeline,
            opaque_quad_pipeline,
            path_tile_pipeline,
            path_curves,
            path_paints,
            underline_pipeline,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            blur_downsample_vertex,
            blur_downsample_fragment,
            blur_vertex,
            blur_fragment,
            blur_composite_vertex,
            blur_composite_fragment,
            blur_params_buffer,
            blur_blend_replace,
            blur_blend_composite,
            hdr_output_vertex,
            hdr_output_fragment,
        })
    }
}

impl DirectComposition {
    fn new(dxgi_device: &IDXGIDevice, hwnd: HWND) -> Result<Self> {
        let comp_device = get_comp_device(dxgi_device)?;
        let comp_target = unsafe { comp_device.CreateTargetForHwnd(hwnd, false) }?;
        let comp_visual = unsafe { comp_device.CreateVisual() }?;

        Ok(Self {
            comp_device,
            comp_target,
            comp_visual,
        })
    }

    fn set_swap_chain(&self, swap_chain: &IDXGISwapChain1) -> Result<()> {
        unsafe {
            self.comp_visual.SetContent(swap_chain)?;
            self.comp_target.SetRoot(&self.comp_visual)?;
            self.comp_device.Commit()?;
        }
        Ok(())
    }
}

impl DirectXGlobalElements {
    pub(crate) fn new(device: &ID3D11Device) -> Result<Self> {
        let global_params_buffer = create_constant_buffer::<GlobalParams>(device)?;
        let batch_params_buffer = create_constant_buffer::<BatchParams>(device)?;

        let sampler = unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MipLODBias: 0.0,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D11_COMPARISON_ALWAYS,
                BorderColor: [0.0; 4],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut output = None;
            device.CreateSamplerState(&desc, Some(&mut output))?;
            output
        };

        Ok(Self {
            global_params_buffer,
            batch_params_buffer,
            sampler,
            fast_uploaded: crate::fast::globals::UploadedGlobals::default(),
        })
    }
}

#[derive(Debug, Default)]
#[repr(C)]
pub(crate) struct GlobalParams {
    pub(crate) gamma_ratios: [f32; 4],
    pub(crate) viewport_size: [f32; 2],
    pub(crate) grayscale_enhanced_contrast: f32,
    pub(crate) subpixel_enhanced_contrast: f32,
    pub(crate) is_bgr: u32,
    pub(crate) depth_scale: f32,
    pub(crate) _pad: [u32; 2],
    /// [PiCell] Display headroom (multiples of SDR white) HDR sprites are soft-clipped into; 1.0
    /// on an SDR target.
    pub(crate) hdr_headroom: f32,
    /// [PiCell] scRGB value of SDR white for the HDR output pass.
    pub(crate) hdr_output_scale: f32,
    pub(crate) _hdr_pad: [u32; 2],
}

// [PiCell] 48 upstream + the HDR row.
const _: () = assert!(std::mem::size_of::<GlobalParams>() == 64);

#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct BatchParams {
    start_index: u32,
    _padding: [u32; 3],
}

pub(crate) struct StructuredBuffer<T> {
    pub(crate) label: &'static str,
    pub(crate) buffer: ID3D11Buffer,
    pub(crate) capacity: usize,
    pub(crate) view: Option<ID3D11ShaderResourceView>,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<T> StructuredBuffer<T> {
    fn new(device: &ID3D11Device, label: &'static str, capacity: usize) -> Result<Self> {
        let buffer = create_buffer(device, std::mem::size_of::<T>(), capacity)?;
        let view = create_buffer_view(device, &buffer)?;
        Ok(StructuredBuffer {
            label,
            buffer,
            capacity,
            view,
            _marker: std::marker::PhantomData,
        })
    }

    pub(crate) fn write(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        self.ensure_capacity(device, data.len())?;
        update_buffer(device_context, &self.buffer, data)
    }

    pub(crate) fn ensure_capacity(&mut self, device: &ID3D11Device, len: usize) -> Result<()> {
        if self.capacity < len {
            let element_size = std::mem::size_of::<T>().max(1);
            let required_size = len.checked_mul(element_size);
            anyhow::ensure!(
                required_size.is_some_and(|size| size <= MAX_INSTANCE_BUFFER_SIZE),
                "{} buffer needs {len} elements of {element_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE} bytes",
                self.label
            );
            let new_capacity = len
                .next_power_of_two()
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            log::debug!(
                "Updating {} buffer size from {} to {}",
                self.label,
                self.capacity,
                new_capacity
            );
            let buffer = create_buffer(device, std::mem::size_of::<T>(), new_capacity)?;
            let view = create_buffer_view(device, &buffer)?;
            self.buffer = buffer;
            self.view = view;
            self.capacity = new_capacity;
        }
        Ok(())
    }
}

pub(crate) struct PipelineState<T> {
    pub(crate) vertex: ID3D11VertexShader,
    pub(crate) fragment: ID3D11PixelShader,
    pub(crate) instances: StructuredBuffer<T>,
    pub(crate) blend_state: ID3D11BlendState,
    pub(crate) depth_stencil_state: ID3D11DepthStencilState,
}

impl<T> PipelineState<T> {
    fn new(
        device: &ID3D11Device,
        label: &'static str,
        shader_module: ShaderModule,
        buffer_size: usize,
        blend_state: ID3D11BlendState,
    ) -> Result<Self> {
        let vertex =
            create_vertex_shader(device, shader_bytes(shader_module, ShaderStage::Vertex)?)?;
        let fragment =
            create_fragment_shader(device, shader_bytes(shader_module, ShaderStage::Fragment)?)?;

        Ok(PipelineState {
            vertex,
            fragment,
            instances: StructuredBuffer::new(device, label, buffer_size)?,
            blend_state,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
        })
    }

    pub(crate) fn update_buffer(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        self.instances.write(device, device_context, data)
    }

    pub(crate) fn draw_range(
        &self,
        device_context: &ID3D11DeviceContext,
        batch_params_buffer: &ID3D11Buffer,
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.ensure_range(first_instance, instance_count)?;
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe {
            device_context.DrawInstanced(4, instance_count, 0, 0);
        }
        Ok(())
    }

    pub(crate) fn draw_range_with_texture(
        &self,
        device_context: &ID3D11DeviceContext,
        texture: &[Option<ID3D11ShaderResourceView>],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.ensure_range(first_instance, instance_count)?;
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe {
            device_context.PSSetSamplers(0, Some(sampler));
            device_context.VSSetShaderResources(0, Some(texture));
            device_context.PSSetShaderResources(0, Some(texture));
            device_context.DrawInstanced(4, instance_count, 0, 0);
            let unbound = [None];
            device_context.VSSetShaderResources(0, Some(&unbound));
            device_context.PSSetShaderResources(0, Some(&unbound));
        }
        Ok(())
    }

    pub(crate) fn ensure_range(&self, first_instance: u32, instance_count: u32) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.instances.capacity,
            "DirectX instance range exceeds the {} buffer",
            self.instances.label
        );
        Ok(())
    }
}

/// Draws opaque rectangles ahead of everything else, writing depth so that
/// later passes skip the pixels they cover.
pub(crate) struct OpaqueQuadPipeline {
    pub(crate) vertex: ID3D11VertexShader,
    pub(crate) fragment: ID3D11PixelShader,
    pub(crate) blend_state: ID3D11BlendState,
    pub(crate) depth_stencil_state: ID3D11DepthStencilState,
}

impl OpaqueQuadPipeline {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Vertex)?,
        )?;
        let fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Fragment)?,
        )?;
        Ok(OpaqueQuadPipeline {
            vertex,
            fragment,
            blend_state: create_opaque_blend_state(device)?,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ALL)?,
        })
    }

    /// Draws every quad, last first. The vertex shader drops all but opaque
    /// rectangles.
    pub(crate) fn draw(
        &self,
        device_context: &ID3D11DeviceContext,
        quad_pipeline: &PipelineState<Quad>,
        batch_params_buffer: &ID3D11Buffer,
        quad_count: u32,
    ) -> Result<()> {
        if quad_count == 0 {
            return Ok(());
        }
        quad_pipeline.ensure_range(0, quad_count)?;
        // Drawing front to back lets the depth test skip pixels that a later
        // quad already covers.
        update_batch_start(device_context, batch_params_buffer, quad_count - 1)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&quad_pipeline.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe { device_context.DrawInstanced(4, quad_count, 0, 0) };
        Ok(())
    }
}

impl Drop for D3D11Renderer {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if let Some(devices) = &self.devices {
            report_live_objects(&devices.device).ok();
        }
    }
}

/// Attaches a window's composition swap chain to the window, if it uses DirectComposition.
fn create_direct_composition(
    devices: &DirectXRendererDevices,
    resources: &DirectXResources,
    target: RenderTargetKind,
) -> Result<Option<DirectComposition>> {
    let RenderTargetKind::Window {
        hwnd,
        disable_direct_composition: false,
    } = target
    else {
        return Ok(None);
    };
    let dxgi_device = devices
        .dxgi_device
        .as_ref()
        .context("DirectComposition needs a DXGI device")?;
    let swap_chain = resources
        .swap_chain
        .as_ref()
        .context("DirectComposition needs a swap chain")?;
    let composition =
        DirectComposition::new(dxgi_device, hwnd).context("Creating DirectComposition")?;
    composition
        .set_swap_chain(swap_chain)
        .context("Setting swap chain for DirectComposition")?;
    Ok(Some(composition))
}

/// The color a window's frame starts from before the scene is drawn.
pub(crate) fn clear_color(background_appearance: WindowBackgroundAppearance) -> [f32; 4] {
    match background_appearance {
        WindowBackgroundAppearance::Opaque => [1.0f32; 4],
        _ => [0.0f32; 4],
    }
}

#[inline]
fn get_comp_device(dxgi_device: &IDXGIDevice) -> Result<IDCompositionDevice> {
    Ok(unsafe { DCompositionCreateDevice(dxgi_device)? })
}

pub(crate) fn create_swap_chain_for_composition(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        // Composition SwapChains only support the DXGI_SCALING_STRETCH Scaling.
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
        Flags: 0,
    };
    Ok(unsafe { dxgi_factory.CreateSwapChainForComposition(device, &desc, None)? })
}

fn create_swap_chain(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    hwnd: HWND,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    use windows::Win32::Graphics::Dxgi::DXGI_MWA_NO_ALT_ENTER;

    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        Scaling: DXGI_SCALING_NONE,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        Flags: 0,
    };
    let swap_chain =
        unsafe { dxgi_factory.CreateSwapChainForHwnd(device, hwnd, &desc, None, None) }?;
    unsafe { dxgi_factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) }?;
    Ok(swap_chain)
}

#[inline]
fn create_resources(
    devices: &DirectXRendererDevices,
    swap_chain: Option<&IDXGISwapChain1>,
    width: u32,
    height: u32,
) -> Result<(
    ID3D11Texture2D,
    Option<ID3D11RenderTargetView>,
    ID3D11Texture2D,
    Option<ID3D11DepthStencilView>,
    D3D11_VIEWPORT,
)> {
    let (render_target, render_target_view) =
        create_render_target_and_its_view(swap_chain, &devices.device, width, height)?;
    let (depth_stencil_texture, depth_stencil_view) =
        create_depth_stencil_texture_and_view(&devices.device, width, height)?;
    let viewport = set_viewport(&devices.device_context, width as f32, height as f32);
    Ok((
        render_target,
        render_target_view,
        depth_stencil_texture,
        depth_stencil_view,
        viewport,
    ))
}

#[inline]
pub(crate) fn create_render_target_and_its_view(
    swap_chain: Option<&IDXGISwapChain1>,
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11RenderTargetView>)> {
    let render_target: ID3D11Texture2D = match swap_chain {
        Some(swap_chain) => unsafe { swap_chain.GetBuffer(0) }?,
        None => {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: RENDER_TARGET_FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let mut texture = None;
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
            texture.context("creating offscreen render target")?
        }
    };
    let mut render_target_view = None;
    unsafe { device.CreateRenderTargetView(&render_target, None, Some(&mut render_target_view))? };
    Ok((render_target, render_target_view))
}

#[inline]
fn set_viewport(device_context: &ID3D11DeviceContext, width: f32, height: f32) -> D3D11_VIEWPORT {
    let viewport = [D3D11_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: width,
        Height: height,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }];
    unsafe { device_context.RSSetViewports(Some(&viewport)) };
    viewport[0]
}

#[inline]
pub(crate) fn create_depth_stencil_texture_and_view(
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11DepthStencilView>)> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_D32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };
    let mut view = None;
    unsafe { device.CreateDepthStencilView(&texture, None, Some(&mut view))? };
    Ok((texture, view))
}

/// Create a color texture usable as both a render target and a shader resource, returning both
/// views. Used for the blur offscreen targets.
#[inline]
fn create_color_target(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> Result<(
    ID3D11Texture2D,
    Option<ID3D11RenderTargetView>,
    Option<ID3D11ShaderResourceView>,
)> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width.max(1),
            Height: height.max(1),
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };
    let mut rtv = None;
    unsafe { device.CreateRenderTargetView(&texture, None, Some(&mut rtv))? };
    let mut srv = None;
    unsafe { device.CreateShaderResourceView(&texture, None, Some(&mut srv))? };
    Ok((texture, rtv, srv))
}

#[inline]
fn set_rasterizer_state(device: &ID3D11Device, device_context: &ID3D11DeviceContext) -> Result<()> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        ScissorEnable: false.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: false.into(),
    };
    let rasterizer_state = unsafe {
        let mut state = None;
        device.CreateRasterizerState(&desc, Some(&mut state))?;
        state.unwrap()
    };
    unsafe { device_context.RSSetState(&rasterizer_state) };
    Ok(())
}

// https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_blend_desc
#[inline]
fn create_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_opaque_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_depth_stencil_state(
    device: &ID3D11Device,
    write_mask: D3D11_DEPTH_WRITE_MASK,
) -> Result<ID3D11DepthStencilState> {
    let stencil_op = D3D11_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D11_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D11_STENCIL_OP_KEEP,
        StencilPassOp: D3D11_STENCIL_OP_KEEP,
        StencilFunc: D3D11_COMPARISON_ALWAYS,
    };
    let desc = D3D11_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: write_mask,
        DepthFunc: D3D11_COMPARISON_GREATER,
        StencilEnable: false.into(),
        StencilReadMask: D3D11_DEFAULT_STENCIL_READ_MASK as u8,
        StencilWriteMask: D3D11_DEFAULT_STENCIL_WRITE_MASK as u8,
        FrontFace: stencil_op,
        BackFace: stencil_op,
    };
    unsafe {
        let mut state = None;
        device.CreateDepthStencilState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_blend_state_for_subpixel_rendering(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC1_COLOR;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC1_COLOR;
    // It does not make sense to draw transparent subpixel-rendered text, since it cannot be meaningfully alpha-blended onto anything else.
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask =
        D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8 & !D3D11_COLOR_WRITE_ENABLE_ALPHA.0 as u8;

    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// [PiCell] Premultiplied-alpha `over`: the blur composite writes premultiplied colour (upstream's
/// `create_blend_state` multiplies colour by source alpha).
#[inline]
fn create_blend_state_premultiplied(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// Create a CPU-writable dynamic constant buffer of the given byte size (rounded up to 16).
#[inline]
/// Creates a dynamic constant buffer sized at runtime.
///
/// Distinct from the generic [`create_constant_buffer`], which derives its size from a `T` known
/// at compile time — the blur passes size their cbuffer from a plain byte count.
fn create_constant_buffer_sized(device: &ID3D11Device, byte_size: usize) -> Result<ID3D11Buffer> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_size.next_multiple_of(16) as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        ..Default::default()
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer.unwrap())
}

/// A blend state that overwrites the target (no blending) — used for the blur downsample and
/// gaussian passes.
#[inline]
fn create_blend_state_no_blend(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_vertex_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11VertexShader> {
    unsafe {
        let mut shader = None;
        device.CreateVertexShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
pub(crate) fn create_fragment_shader(
    device: &ID3D11Device,
    bytes: &[u8],
) -> Result<ID3D11PixelShader> {
    unsafe {
        let mut shader = None;
        device.CreatePixelShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_constant_buffer<T>(device: &ID3D11Device) -> Result<Option<ID3D11Buffer>> {
    const { assert!(std::mem::size_of::<T>() != 0 && std::mem::size_of::<T>().is_multiple_of(16)) };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of::<T>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer)
}

#[inline]
fn create_buffer(
    device: &ID3D11Device,
    element_size: usize,
    buffer_size: usize,
) -> Result<ID3D11Buffer> {
    let byte_width = element_size
        .checked_mul(buffer_size)
        .and_then(|size| u32::try_from(size).ok())
        .context("structured buffer size overflows u32")?;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: u32::try_from(element_size)
            .context("structured buffer stride overflows u32")?,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer.unwrap())
}

#[inline]
fn create_buffer_view(
    device: &ID3D11Device,
    buffer: &ID3D11Buffer,
) -> Result<Option<ID3D11ShaderResourceView>> {
    let mut view = None;
    unsafe { device.CreateShaderResourceView(buffer, None, Some(&mut view)) }?;
    Ok(view)
}

#[inline]
pub(crate) fn update_buffer<T>(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    data: &[T],
) -> Result<()> {
    unsafe {
        let mut dest = std::mem::zeroed();
        device_context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut dest))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), dest.pData as _, data.len());
        device_context.Unmap(buffer, 0);
    }
    Ok(())
}

#[inline]
pub(crate) fn update_batch_start(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    first_instance: u32,
) -> Result<()> {
    update_buffer(
        device_context,
        buffer,
        &[BatchParams {
            start_index: first_instance,
            _padding: [0; 3],
        }],
    )
}

#[inline]
fn set_pipeline_state(
    device_context: &ID3D11DeviceContext,
    buffer_view: &[Option<ID3D11ShaderResourceView>],
    topology: D3D_PRIMITIVE_TOPOLOGY,
    vertex_shader: &ID3D11VertexShader,
    fragment_shader: &ID3D11PixelShader,
    blend_state: &ID3D11BlendState,
    depth_stencil_state: &ID3D11DepthStencilState,
) {
    unsafe {
        device_context.VSSetShaderResources(1, Some(buffer_view));
        device_context.PSSetShaderResources(1, Some(buffer_view));
        device_context.IASetPrimitiveTopology(topology);
        device_context.VSSetShader(vertex_shader, None);
        device_context.PSSetShader(fragment_shader, None);
        device_context.OMSetBlendState(blend_state, None, 0xFFFFFFFF);
        device_context.OMSetDepthStencilState(depth_stencil_state, 0);
    }
}

/// Select the colour space DXGI presents the swap chain in. Composition swap chains support this
/// too (checked on Windows 11 with an FP16 one), so the support check is real, not a formality.
fn set_swap_chain_color_space(
    swap_chain: &IDXGISwapChain1,
    color_space: DXGI_COLOR_SPACE_TYPE,
) -> Result<()> {
    let swap_chain: IDXGISwapChain3 = swap_chain.cast()?;
    let support = unsafe { swap_chain.CheckColorSpaceSupport(color_space) }?;
    anyhow::ensure!(
        support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32 != 0,
        "swap chain cannot present in colour space {color_space:?}"
    );
    unsafe { swap_chain.SetColorSpace1(color_space) }?;
    Ok(())
}

/// A CPU copy of a texture's first mip, rows packed tight.
pub(crate) struct TextureReadback {
    pub(crate) width: u32,
    height: u32,
    format: DXGI_FORMAT,
    pub(crate) bytes: Vec<u8>,
}

impl TextureReadback {
    /// Every channel as `f32`, in the texture's channel order (BGRA stays BGRA): 8-bit channels
    /// over 255, half floats as stored.
    fn rgba_f32(&self) -> Vec<f32> {
        if self.format == HDR_RENDER_TARGET_FORMAT {
            self.bytes
                .chunks_exact(2)
                .map(|half| half_to_f32(u16::from_le_bytes([half[0], half[1]])))
                .collect()
        } else {
            self.bytes.iter().map(|&v| v as f32 / 255.0).collect()
        }
    }
}

/// Copy `texture` through a `D3D11_USAGE_STAGING` texture into CPU memory.
pub(crate) fn read_back_texture(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    texture: &ID3D11Texture2D,
) -> Result<TextureReadback> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    let width = desc.Width;
    let height = desc.Height;
    let bytes_per_pixel = if desc.Format == HDR_RENDER_TARGET_FORMAT {
        8
    } else {
        4
    };
    let staging_desc = D3D11_TEXTURE2D_DESC {
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
        MipLevels: 1,
        ArraySize: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..desc
    };
    let mut staging: Option<ID3D11Texture2D> = None;
    unsafe { device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
    let staging = staging.context("creating staging texture")?;
    unsafe { context.CopyResource(&staging, texture) };

    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    unsafe { context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))? };
    let row_bytes = width as usize * bytes_per_pixel;
    let mut bytes = vec![0u8; row_bytes * height as usize];
    // SAFETY: `Map` succeeded, so `pData` points at `RowPitch * height`
    // readable bytes for as long as the mapping is held, and `RowPitch >=
    // row_bytes` (it only ever adds trailing padding). `bytes` is sized
    // `row_bytes * height`, so every copy stays in bounds on both sides,
    // and the regions cannot overlap (`bytes` is a fresh allocation).
    unsafe {
        let src = mapped.pData as *const u8;
        for row in 0..height as usize {
            let s = src.add(row * mapped.RowPitch as usize);
            let d = bytes.as_mut_ptr().add(row * row_bytes);
            std::ptr::copy_nonoverlapping(s, d, row_bytes);
        }
        context.Unmap(&staging, 0);
    }
    Ok(TextureReadback {
        width,
        height,
        format: desc.Format,
        bytes,
    })
}

/// One premultiplied scRGB pixel (RGBA, SDR white at `scale`) back to the premultiplied sRGB
/// bytes the 8-bit pipeline would have drawn — the inverse of `hdr_output_fragment`, with HDR
/// highlights clipped to white.
#[cfg(feature = "test-support")]
fn scrgb_to_srgb8(px: &[f32], scale: f32) -> [u8; 4] {
    let alpha = px[3].clamp(0.0, 1.0);
    let encode = |linear_premultiplied: f32| {
        if alpha <= 0.0 {
            return 0;
        }
        let linear = (linear_premultiplied / (scale * alpha)).clamp(0.0, 1.0);
        let encoded = if linear <= 0.0031308 {
            linear * 12.92
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (encoded * alpha * 255.0).round() as u8
    };
    [
        encode(px[0]),
        encode(px[1]),
        encode(px[2]),
        (alpha * 255.0).round() as u8,
    ]
}

/// IEEE 754 binary16 → f32 (no `half` dependency; readback only).
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let f = match exp {
        0 => (frac as f32) * 2f32.powi(-24),
        0x1f => {
            if frac == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + frac as f32 / 1024.0) * 2f32.powi(exp as i32 - 15),
    };
    if sign == 1 { -f } else { f }
}

#[cfg(debug_assertions)]
fn report_live_objects(device: &ID3D11Device) -> Result<()> {
    let debug_device: ID3D11Debug = device.cast()?;
    unsafe {
        debug_device.ReportLiveDeviceObjects(D3D11_RLDO_DETAIL)?;
    }
    Ok(())
}

pub(crate) const BUFFER_COUNT: usize = 3;

pub(crate) mod shader_resources {
    use anyhow::Result;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderModule {
        Quad,
        OpaqueQuad,
        Shadow,
        Underline,
        PathTile,
        MonochromeSprite,
        SubpixelSprite,
        PolychromeSprite,
        /// [PiCell] Fragment only — `picell_clip_probe` swaps it into the polychrome pipeline.
        PolychromeSpriteUnclipped,
        BlurDownsample,
        Blur,
        BlurComposite,
        HdrOutput,
    }

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderStage {
        Vertex,
        Fragment,
    }

    macro_rules! compiled_shader {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cso"))
        };
    }

    pub(crate) fn shader_bytes(module: ShaderModule, stage: ShaderStage) -> Result<&'static [u8]> {
        let bytes: &'static [u8] = match (module, stage) {
            (ShaderModule::Quad, ShaderStage::Vertex) => compiled_shader!("quad_vs"),
            (ShaderModule::Quad, ShaderStage::Fragment) => compiled_shader!("quad_ps"),
            (ShaderModule::OpaqueQuad, ShaderStage::Vertex) => compiled_shader!("opaque_quad_vs"),
            (ShaderModule::OpaqueQuad, ShaderStage::Fragment) => compiled_shader!("opaque_quad_ps"),
            (ShaderModule::Shadow, ShaderStage::Vertex) => compiled_shader!("shadow_vs"),
            (ShaderModule::Shadow, ShaderStage::Fragment) => compiled_shader!("shadow_ps"),
            (ShaderModule::Underline, ShaderStage::Vertex) => compiled_shader!("underline_vs"),
            (ShaderModule::Underline, ShaderStage::Fragment) => compiled_shader!("underline_ps"),
            (ShaderModule::PathTile, ShaderStage::Vertex) => compiled_shader!("path_tile_vs"),
            (ShaderModule::PathTile, ShaderStage::Fragment) => compiled_shader!("path_tile_ps"),
            (ShaderModule::MonochromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("monochrome_sprite_vs")
            }
            (ShaderModule::MonochromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("monochrome_sprite_ps")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Vertex) => {
                compiled_shader!("subpixel_sprite_vs")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Fragment) => {
                compiled_shader!("subpixel_sprite_ps")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("polychrome_sprite_vs")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("polychrome_sprite_ps")
            }
            // [PiCell] Our shaders (build.rs `PICELL_SHADER_MODULES`/`PICELL_FRAGMENT_ONLY_MODULES`).
            (ShaderModule::PolychromeSpriteUnclipped, ShaderStage::Vertex) => {
                anyhow::bail!("polychrome_sprite_unclipped is a fragment-only shader module")
            }
            (ShaderModule::PolychromeSpriteUnclipped, ShaderStage::Fragment) => {
                compiled_shader!("polychrome_sprite_unclipped_ps")
            }
            (ShaderModule::BlurDownsample, ShaderStage::Vertex) => {
                compiled_shader!("blur_downsample_vs")
            }
            (ShaderModule::BlurDownsample, ShaderStage::Fragment) => {
                compiled_shader!("blur_downsample_ps")
            }
            (ShaderModule::Blur, ShaderStage::Vertex) => compiled_shader!("blur_vs"),
            (ShaderModule::Blur, ShaderStage::Fragment) => compiled_shader!("blur_ps"),
            (ShaderModule::BlurComposite, ShaderStage::Vertex) => {
                compiled_shader!("blur_composite_vs")
            }
            (ShaderModule::BlurComposite, ShaderStage::Fragment) => {
                compiled_shader!("blur_composite_ps")
            }
            (ShaderModule::HdrOutput, ShaderStage::Vertex) => compiled_shader!("hdr_output_vs"),
            (ShaderModule::HdrOutput, ShaderStage::Fragment) => compiled_shader!("hdr_output_ps"),
        };
        // The build script emits empty placeholders when it cannot run fxc.exe.
        anyhow::ensure!(
            !bytes.is_empty(),
            "gpui_renderer_d3d11 was built without compiled shaders; see build.rs"
        );
        Ok(bytes)
    }
}
