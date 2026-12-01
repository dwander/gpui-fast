//! [PiCell] Blur filters (CSS `backdrop-filter` / `filter`, `Styled::appear_scale`) drawn from
//! gpui-fast's frame loop (`MetalRenderer::encode_fast_batches`, `fast/frame.rs`). A frame holding
//! a filter always goes through that loop (`fast_frame`), rounded clip groups or not, so this is
//! the only place the filter passes run; upstream's loop (`draw_primitives_to_texture`) skips
//! them.
//!
//! The blur passes stay in `metal_renderer.rs`, beside the pipelines they draw with. This is the
//! frame's state: the offscreen scene a frame with a filter is drawn into, so a filter can sample
//! what is already painted under it; one isolation target per content-filter nesting level; and
//! the stack of what each open group draws over. Mirrors `gpui_windows/src/picell_filters.rs`.
//!
//! The passes need a command buffer free of open encoders, so each call takes the loop's open
//! encoder, ends it, and hands back a new one on the current target; the loop binds its state on
//! it again (`rebind_after_filter`).
//!
//! Depth: every scene pipeline declares a depth attachment (`build_pipeline_state`), so the scene
//! encoders opened here carry one. A filter frame draws as upstream draws a rounded clip group's
//! content — at one fixed depth ([`FILTER_FRAME_DEPTH`]), with no opaque pre-pass and no depth
//! writes — so every primitive passes the depth test whatever pass it lands in, and the quad pass
//! draws opaque rectangles too (`depth_scale` 0).

use std::mem;

use anyhow::Result;
use gpui::{BackdropFilter, DevicePixels, FilterBoundary, Point, Scene, Size};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLRenderCommandEncoder, MTLTexture,
};

use crate::metal_renderer::{MetalRenderer, max_blur_radius, picell_encoder};

type Texture = ProtocolObject<dyn MTLTexture>;
type Encoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;

/// The depth a frame drawn through the filter targets draws everything at: above the depth
/// buffer's clear value (0, compared with `Greater`), never written.
pub(crate) const FILTER_FRAME_DEPTH: f64 = 1.0;

const TRANSPARENT: MTLClearColor = MTLClearColor {
    red: 0.,
    green: 0.,
    blue: 0.,
    alpha: 0.,
};

/// Whether `scene` holds a filter anywhere, its rounded clip groups included: gpui-fast moves a
/// rounded clip's content into a scene of its own (`fast::rounded_clip_scene::compile`), so the
/// top-level lists miss the filters drawn inside one.
pub(crate) fn scene_has_filters(scene: &Scene) -> bool {
    !scene.backdrop_filters.is_empty()
        || !scene.filter_boundaries.is_empty()
        || scene
            .layers
            .frames
            .iter()
            .filter(|frame| frame.tile_size == 0)
            .filter_map(|frame| frame.content.scene())
            .any(scene_has_filters)
}

/// The render targets a frame with filters is drawn through.
pub(crate) struct FilterTargets {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    depth: Retained<Texture>,
    scene_color: Retained<Texture>,
    ping: Retained<Texture>,
    pong: Retained<Texture>,
    groups: Vec<Retained<Texture>>,
    /// The scene, or the innermost open group.
    current: Retained<Texture>,
    /// For every open group: the boundary that opened it, the target it composites back into,
    /// and whether it is isolated (beyond the group pool, deeper groups draw inline).
    stack: Vec<(FilterBoundary, Retained<Texture>, bool)>,
}

impl FilterTargets {
    /// The targets for `scene` drawn for `texture` (the drawable) into `command_buffer`, when it
    /// holds a filter; `None` otherwise, and the frame draws straight to the drawable.
    pub(crate) fn begin(
        renderer: &mut MetalRenderer,
        scene: &Scene,
        texture: &Texture,
        command_buffer: &Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    ) -> Result<Option<Self>> {
        if !scene_has_filters(scene) {
            return Ok(None);
        }
        renderer.blur_textures_matching(texture)?;
        let depth = renderer.depth_texture_matching(texture)?;
        let (Some(scene_color), Some(ping), Some(pong)) = (
            renderer.scene_color_texture.clone(),
            renderer.blur_ping_texture.clone(),
            renderer.blur_pong_texture.clone(),
        ) else {
            return Ok(None);
        };
        Ok(Some(Self {
            command_buffer: command_buffer.clone(),
            depth,
            current: scene_color.clone(),
            scene_color,
            ping,
            pong,
            groups: renderer.group_textures.clone(),
            stack: Vec::new(),
        }))
    }

    /// The frame's first encoder: on the offscreen scene, cleared to `clear`.
    pub(crate) fn first_encoder(
        &self,
        viewport_size: Size<DevicePixels>,
        clear: MTLClearColor,
    ) -> Result<Encoder> {
        picell_encoder(
            &self.command_buffer,
            &self.current,
            Some(&self.depth),
            viewport_size,
            Some(clear),
        )
    }

    /// Blurs what is drawn under each of `filters` and composites it back, clipped to its
    /// rounded rect.
    pub(crate) fn backdrop_filters(
        &self,
        renderer: &MetalRenderer,
        encoder: Encoder,
        filters: &[BackdropFilter],
        viewport_size: Size<DevicePixels>,
    ) -> Result<Encoder> {
        encoder.endEncoding();
        for filter in filters {
            renderer.metal_blur_and_composite(
                &self.command_buffer,
                &self.current,
                &self.current,
                &self.ping,
                &self.pong,
                viewport_size,
                filter.bounds,
                filter.content_mask.bounds,
                filter.corner_radii,
                max_blur_radius(&filter.filters),
                filter.opacity,
                1.0,
                Point::default(),
                true,
            )?;
        }
        self.encoder_on_current(viewport_size, None)
    }

    /// Opens or closes a content-filter group. Each isolated nesting level draws into its own
    /// group target (indexed by isolation depth); beyond the pool size deeper filters render
    /// inline without isolation rather than corrupting an outer group.
    pub(crate) fn boundary(
        &mut self,
        renderer: &MetalRenderer,
        encoder: Encoder,
        boundary: &FilterBoundary,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Encoder> {
        if boundary.is_start {
            let depth = self.stack.iter().filter(|entry| entry.2).count();
            let Some(group) = self.groups.get(depth).cloned() else {
                self.stack
                    .push((boundary.clone(), self.current.clone(), false));
                return Ok(encoder);
            };
            encoder.endEncoding();
            let parent = mem::replace(&mut self.current, group);
            self.stack.push((boundary.clone(), parent, true));
            return self.encoder_on_current(viewport_size, Some(TRANSPARENT));
        }
        // Composites with the opening boundary's geometry, as upstream's loop always has.
        let Some((boundary, parent, true)) = self.stack.pop() else {
            return Ok(encoder);
        };
        encoder.endEncoding();
        let group = mem::replace(&mut self.current, parent);
        renderer.metal_blur_and_composite(
            &self.command_buffer,
            &group,
            &self.current,
            &self.ping,
            &self.pong,
            viewport_size,
            boundary.bounds,
            boundary.content_mask.bounds,
            boundary.corner_radii,
            max_blur_radius(&boundary.filters),
            boundary.opacity,
            boundary.scale,
            boundary.scale_anchor,
            false,
        )?;
        self.encoder_on_current(viewport_size, None)
    }

    fn encoder_on_current(
        &self,
        viewport_size: Size<DevicePixels>,
        clear: Option<MTLClearColor>,
    ) -> Result<Encoder> {
        picell_encoder(
            &self.command_buffer,
            &self.current,
            Some(&self.depth),
            viewport_size,
            clear,
        )
    }

    /// Presents the offscreen scene by copying it into `texture` (the drawable). The loop's
    /// encoder must be ended first.
    pub(crate) fn finish(
        &self,
        renderer: &MetalRenderer,
        texture: &Texture,
        viewport_size: Size<DevicePixels>,
    ) -> Result<()> {
        renderer.copy_scene_texture(&self.command_buffer, texture, &self.scene_color, viewport_size)
    }
}
