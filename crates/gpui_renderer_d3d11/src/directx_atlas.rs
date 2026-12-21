use etagere::AtlasAllocator;
use parking_lot::Mutex;
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_BOX,
        D3D11_RESOURCE_MISC_GENERATE_MIPS, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Device,
        ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D,
    },
    Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
    },
};

use gpui::{
    AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureList, AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, Size,
};

const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

const MAX_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(16384),
    height: DevicePixels(16384),
};

const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;

fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

/// 이미지 타일을 공유 아틀라스에 패킹하지 않고 **전용 밉맵 텍스처**로 만드는 최소 변 길이(px).
/// 이 크기 이상의 이미지(뷰어 fit/원본 등)는 밉 체인을 생성해, 화면에서 축소해 그릴 때 GPU
/// 트라이리니어 샘플러가 알맞은 밉 레벨을 골라 모아레 없이 실시간으로 그린다. 썸네일
/// (picell CACHE_SIZE=512)·글리프·아이콘은 이 아래라 기존대로 공유 아틀라스에 패킹된다
/// (전용 텍스처 폭증·드로우콜 배치 저하 방지). 아틀라스 기본 텍스처 크기(1024)와 맞물려,
/// 이보다 작은 타일은 항상 패킹 가능하다.
const MIPMAP_MIN_DIMENSION: i32 = 1024;

pub(crate) struct DirectXAtlas {
    pub(crate) state: Mutex<AtlasState<DirectXAtlasTextures>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

pub(crate) struct DirectXAtlasTextures {
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    monochrome_textures: AtlasTextureList<DirectXAtlasTexture>,
    pub(crate) polychrome_textures: AtlasTextureList<DirectXAtlasTexture>,
    subpixel_textures: AtlasTextureList<DirectXAtlasTexture>,
    /// HDR 이미지용 RGBA16F 텍스처 (`AtlasTextureKind::PolychromeHdr`). 8비트 아틀라스와 섞이지 않게
    /// 따로 둔다. Windows 렌더타깃은 아직 8비트라 값이 1.0 에서 잘려 SDR 로 보인다 — 업로드·표시는 된다.
    polychrome_hdr_textures: AtlasTextureList<DirectXAtlasTexture>,
    pub(crate) fast_opaque_tiles: crate::fast::opaque_tiles::OpaqueTiles,
    pub(crate) fast_partial_uploads: crate::fast::partial::Uploads,
    pub(crate) fast_pool: crate::fast::atlas_pool::AtlasPool,
}

pub(crate) struct DirectXAtlasTexture {
    pub(crate) id: AtlasTextureId,
    dedicated: bool,
    is_image: bool,
    pub(crate) byte_size: usize,
    pub(crate) bytes_per_pixel: u32,
    pub(crate) allocator: AtlasAllocator,
    pub(crate) texture: ID3D11Texture2D,
    pub(crate) view: [Option<ID3D11ShaderResourceView>; 1],
    live_atlas_keys: u32,
    /// 전용 밉맵 텍스처인지 — true 면 업로드 후 `GenerateMips` 를 호출하고, 다른 타일을 이 텍스처에
    /// 패킹하지 않는다(밉맵은 아틀라스 타일 경계에서 이웃 픽셀과 번지므로 이미지 1장을 전용으로 담는다).
    /// 페이지 풀에 넣지 않는다(`atlas_pool::acquire_texture`).
    mipmapped: bool,
}

impl DirectXAtlas {
    pub(crate) fn new(device: &ID3D11Device, device_context: &ID3D11DeviceContext) -> Self {
        let state = AtlasState::new(DirectXAtlasTextures {
            device: device.clone(),
            device_context: device_context.clone(),
            monochrome_textures: Default::default(),
            polychrome_textures: Default::default(),
            subpixel_textures: Default::default(),
            polychrome_hdr_textures: Default::default(),
            fast_opaque_tiles: Default::default(),
            fast_partial_uploads: Default::default(),
            fast_pool: Default::default(),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        DirectXAtlas {
            state: Mutex::new(state),
            glyphs_invalidated,
        }
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub(crate) fn get_texture_view(
        &self,
        id: AtlasTextureId,
    ) -> Option<[Option<ID3D11ShaderResourceView>; 1]> {
        // Dynamic textures never live in the atlas: their ids only name a
        // texture the core's dynamic texture backend allocated.
        if let Some(view) = crate::fast::dynamic_textures::view(id) {
            return Some(view);
        }
        let lock = self.state.lock();
        let texture = lock.backend.texture(id)?;
        Some(texture.view.clone())
    }

    pub(crate) fn handle_device_lost(
        &self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
    ) {
        crate::fast::dynamic_textures::handle_device_lost(device, device_context);
        self.state.lock().clear(|textures| {
            textures.device = device.clone();
            textures.device_context = device_context.clone();
            textures.monochrome_textures = AtlasTextureList::default();
            textures.polychrome_textures = AtlasTextureList::default();
            textures.subpixel_textures = AtlasTextureList::default();
            // [PiCell] HDR 페이지도 옛 장치 것이다 — 남겨 두면 다음 HDR 이미지를 옛 장치 텍스처에 올린다.
            textures.polychrome_hdr_textures = AtlasTextureList::default();
            crate::fast::opaque_tiles::OpaqueTiles::clear(&mut textures.fast_opaque_tiles);
            crate::fast::partial::Uploads::clear(&mut textures.fast_partial_uploads);
            crate::fast::atlas_pool::AtlasPool::clear(&mut textures.fast_pool);
        });
    }
}

impl PlatformAtlas for DirectXAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> anyhow::Result<
            Option<(Size<DevicePixels>, std::borrow::Cow<'a, [u8]>)>,
        >,
    ) -> anyhow::Result<Option<AtlasTile>> {
        self.state.lock().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.state.lock().remove(key);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        self.state.lock().remove_where(predicate);
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.lock().texture_bytes(texture_id)
    }

    fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }
}

impl AtlasBackend for DirectXAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> anyhow::Result<AtlasTile> {
        crate::fast::atlas_pool::validate_upload(kind, size, bytes)?;
        // 큰 이미지는 전용 밉맵 텍스처로 — 화면에서 축소해 그릴 때 GPU 트라이리니어가 밉 레벨을
        // 골라 모아레 없이 실시간 렌더한다. 썸네일/글리프 등 작은 타일은 기존대로 패킹된다.
        // (`is_image` = `AtlasKey::Image` — 상류가 v0.1.22 에서 넘기기 시작했다. HDR 이미지는
        // PolychromeHdr 라 밉맵 대상이 아니다.)
        let mipmapped = is_image
            && matches!(kind, AtlasTextureKind::Polychrome)
            && size.width.0.max(size.height.0) >= MIPMAP_MIN_DIMENSION
            && polychrome_mips_supported(&self.device);
        let tile = self
            .allocate(size, kind, is_image, mipmapped)
            .ok_or_else(|| anyhow::anyhow!("failed to allocate"))?;
        let texture = self
            .texture(tile.texture_id)
            .ok_or_else(|| anyhow::anyhow!("allocated tile refers to a missing texture"))?;
        crate::fast::atlas_pool::upload(self, texture, tile.bounds, bytes);
        // 밉 0(원본) 업로드 후 나머지 밉 레벨을 GPU 로 채운다(전용 텍스처당 1회, 프레임당 아님).
        // 스테이징 업로드도 밉 0 에 복사하고, 같은 즉시 컨텍스트라 순서가 지켜진다.
        if texture.mipmapped {
            texture.generate_mips(&self.device_context);
        }
        crate::fast::opaque_tiles::OpaqueTiles::record(
            &mut self.fast_opaque_tiles,
            kind,
            &tile,
            bytes,
        );
        crate::fast::partial::Uploads::record(&mut self.fast_partial_uploads, &tile);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        crate::fast::opaque_tiles::OpaqueTiles::forget(&mut self.fast_opaque_tiles, &tile);
        let id = tile.texture_id;

        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::PolychromeHdr => &mut self.polychrome_hdr_textures,
        };

        let Some(texture_slot) = textures.textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                textures.free_list.push(texture.id.index as usize);
                // [PiCell] 밉 체인은 풀에 넣지 않는다 — `atlas_pool::acquire_texture` 참고.
                if !texture.mipmapped {
                    crate::fast::atlas_pool::AtlasPool::recycle(&mut self.fast_pool, texture);
                }
            } else {
                *texture_slot = Some(texture);
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.texture(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

impl DirectXAtlasTextures {
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
        mipmapped: bool,
    ) -> Option<AtlasTile> {
        if size.width.0 <= 0
            || size.height.0 <= 0
            || size.width > MAX_ATLAS_SIZE.width
            || size.height > MAX_ATLAS_SIZE.height
        {
            return None;
        }
        // [PiCell] 밉맵 이미지는 전용 텍스처가 필요하다(패킹하면 밉이 이웃 타일과 번짐). 밉맵 하한(1024)이
        // 상류의 전용 기준(512 초과)보다 커서 늘 전용이지만, 기준이 바뀌어도 깨지지 않게 명시한다.
        let dedicated = mipmapped || is_dedicated_size(size);
        if !dedicated {
            let textures = match texture_kind {
                AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
                AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
                AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
                AtlasTextureKind::PolychromeHdr => &mut self.polychrome_hdr_textures,
            };

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image, mipmapped)?;
        texture.allocate(size)
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
        mipmapped: bool,
    ) -> Option<&mut DirectXAtlasTexture> {
        let size = if dedicated {
            min_size.min(&MAX_ATLAS_SIZE)
        } else {
            DEFAULT_ATLAS_SIZE
        };
        let pixel_format;
        let bind_flag;
        let bytes_per_pixel;
        match kind {
            AtlasTextureKind::Monochrome => {
                pixel_format = DXGI_FORMAT_R8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 1;
            }
            AtlasTextureKind::Polychrome => {
                pixel_format = DXGI_FORMAT_B8G8R8A8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 4;
            }
            AtlasTextureKind::Subpixel => {
                pixel_format = DXGI_FORMAT_R8G8B8A8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 4;
            }
            AtlasTextureKind::PolychromeHdr => {
                pixel_format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 8;
            }
        }
        // 밉맵이면 전체 밉 체인(MipLevels=0) + 렌더타깃 바인드 + GENERATE_MIPS 플래그로 만들고
        // (`GenerateMips` 요구사항), 업로드 후 GPU 로 하위 밉을 채운다. 아니면 단일 밉(기존).
        let (mip_levels, bind_flags, misc_flags) = if mipmapped {
            (
                0u32,
                (bind_flag.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
                D3D11_RESOURCE_MISC_GENERATE_MIPS.0 as u32,
            )
        } else {
            (1u32, bind_flag.0 as u32, 0u32)
        };
        let texture_desc = D3D11_TEXTURE2D_DESC {
            Width: size.width.0 as u32,
            Height: size.height.0 as u32,
            MipLevels: mip_levels,
            ArraySize: 1,
            Format: pixel_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind_flags,
            CPUAccessFlags: 0,
            MiscFlags: misc_flags,
        };
        let (size, texture, view) =
            crate::fast::atlas_pool::acquire_texture(self, kind, size, &texture_desc)?;

        let texture_list = match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::PolychromeHdr => &mut self.polychrome_hdr_textures,
        };
        let index = texture_list.free_list.pop();
        let byte_size = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel as usize);
        let atlas_texture = DirectXAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            dedicated,
            is_image,
            byte_size,
            bytes_per_pixel,
            allocator: AtlasAllocator::new(device_size_to_etagere(size)),
            texture,
            view,
            live_atlas_keys: 0,
            mipmapped,
        };
        if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
            texture_list.textures.get_mut(ix).unwrap().as_mut()
        } else {
            texture_list.textures.push(Some(atlas_texture));
            texture_list.textures.last_mut().unwrap().as_mut()
        }
    }

    pub(crate) fn texture(&self, id: AtlasTextureId) -> Option<&DirectXAtlasTexture> {
        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
            AtlasTextureKind::PolychromeHdr => &self.polychrome_hdr_textures,
        };
        textures.textures.get(id.index as usize)?.as_ref()
    }
}

impl DirectXAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.live_atlas_keys >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
            padding: 0,
        };
        self.live_atlas_keys += 1;
        Some(tile)
    }

    pub(crate) fn upload(
        &self,
        device_context: &ID3D11DeviceContext,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
    ) {
        // `UpdateSubresource` reads `row_pitch * height` bytes from `bytes` based on the
        // `D3D11_BOX` below. If the caller hands us a slice shorter than that, the driver would
        // over-read past the end of the source buffer (potentially by multiple megabytes), so bail
        // out instead. This is a first-insert path rather than a per-frame one, so the check is
        // effectively free.
        if let Err(expected) =
            crate::fast::atlas_pool::check_length(bounds.size, self.bytes_per_pixel, bytes)
        {
            log::error!(
                "DirectXAtlasTexture::upload: source slice is {} bytes but the {}x{} region \
                 requires {} bytes; skipping upload to avoid a driver over-read",
                bytes.len(),
                bounds.size.width.0,
                bounds.size.height.0,
                expected,
            );
            return;
        }
        unsafe {
            device_context.UpdateSubresource(
                &self.texture,
                0,
                Some(&D3D11_BOX {
                    left: bounds.left().0 as u32,
                    top: bounds.top().0 as u32,
                    front: 0,
                    right: bounds.right().0 as u32,
                    bottom: bounds.bottom().0 as u32,
                    back: 1,
                }),
                bytes.as_ptr() as _,
                bounds.size.width.to_bytes(self.bytes_per_pixel as u8),
                0,
            );
        }
    }

    /// 밉 0(원본) 업로드 후 나머지 밉 레벨을 GPU 로 채운다 — 전용 밉맵 텍스처(`mipmapped`)에서만
    /// 호출한다. 텍스처 생성 시 `RENDER_TARGET` 바인드 + `GENERATE_MIPS` 플래그가 있어야 동작한다.
    fn generate_mips(&self, device_context: &ID3D11DeviceContext) {
        if let Some(view) = &self.view[0] {
            unsafe {
                device_context.GenerateMips(view);
            }
        }
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&mut self) -> bool {
        self.live_atlas_keys == 0
    }
}

/// [PiCell] 장치가 컬러 아틀라스 형식(BGRA8)의 밉을 만들 수 있는지 — `GenerateMips` 는 그 형식의
/// `MIP_AUTOGEN` 지원이 있어야 하고, 기능 수준 10.x 장치에선 선택 사항이다. 못 만들면 밉 체인 텍스처
/// 생성이 실패해 사진이 아예 안 그려지므로, 그때는 밉 없는 보통 텍스처로 그린다(축소 모아레만 남는다).
/// 큰 사진을 처음 올릴 때만 묻는다.
fn polychrome_mips_supported(device: &ID3D11Device) -> bool {
    use windows::Win32::Graphics::Direct3D11::D3D11_FORMAT_SUPPORT_MIP_AUTOGEN;
    // SAFETY: a query on a live device.
    unsafe { device.CheckFormatSupport(DXGI_FORMAT_B8G8R8A8_UNORM) }
        .is_ok_and(|support| support & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN.0 as u32 != 0)
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    etagere::Size::new(size.width.into(), size.height.into())
}

fn etagere_point_to_device(value: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels::from(value.x),
        y: DevicePixels::from(value.y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{ImageId, RenderImageParams};
    use std::borrow::Cow;
    use windows::Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::D3D_DRIVER_TYPE_WARP,
            Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice},
        },
    };

    fn create_atlas() -> DirectXAtlas {
        let mut device: Option<ID3D11Device> = None;
        let mut device_context: Option<ID3D11DeviceContext> = None;
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut device_context),
            )
        }
        .expect("failed to create a WARP Direct3D 11 device");
        DirectXAtlas::new(
            &device.expect("D3D11CreateDevice returned no device"),
            &device_context.expect("D3D11CreateDevice returned no device context"),
        )
    }

    fn make_image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(image_id),
            frame_index: 0,
            hdr: false,
        })
    }

    fn insert_tile(atlas: &DirectXAtlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some")
    }

    #[test]
    fn test_oversized_tiles_use_dedicated_exact_size_textures() {
        let atlas = create_atlas();

        let wide = Size {
            width: DevicePixels(1400),
            height: DevicePixels(300),
        };
        let small = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        let wide_key = make_image_key(1);
        let small_key = make_image_key(2);

        let wide_tile = insert_tile(&atlas, wide_key.clone(), wide);
        let small_tile = insert_tile(&atlas, small_key, small);

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        atlas.remove(&wide_key);
        assert!(atlas.get_texture_view(wide_tile.texture_id).is_none());
        assert!(atlas.get_texture_view(small_tile.texture_id).is_some());
    }

    /// [PiCell] A large image's mip chain never goes to the page pool, and an image that needs
    /// one never takes a pooled page: a packed page reusing it would sample stale mips, and a
    /// page made without the chain cannot generate one.
    #[test]
    fn test_mip_chains_skip_the_page_pool() {
        let atlas = create_atlas();
        let mipmapped = |tile: &AtlasTile| {
            let lock = atlas.state.lock();
            lock.backend
                .texture(tile.texture_id)
                .expect("tile texture")
                .mipmapped
        };
        let pooled_pages = || atlas.state.lock().backend.fast_pool.retained_bytes().0;
        let photo = Size {
            width: DevicePixels(1600),
            height: DevicePixels(1200),
        };
        let glyph_sized = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        assert!(mipmapped(&insert_tile(&atlas, make_image_key(1), photo)));
        atlas.remove(&make_image_key(1));
        assert_eq!(pooled_pages(), 0);

        // A packed page goes to the pool, and the next photo does not take it.
        assert!(!mipmapped(&insert_tile(
            &atlas,
            make_image_key(2),
            glyph_sized
        )));
        atlas.remove(&make_image_key(2));
        let pooled = pooled_pages();
        assert!(pooled > 0);
        assert!(mipmapped(&insert_tile(&atlas, make_image_key(3), photo)));
        assert_eq!(pooled_pages(), pooled);
    }

    /// [PiCell] A lost device takes the HDR pages with it, as it does the 8-bit ones: an HDR
    /// image inserted afterwards gets a texture made on the new device, not a page of the old one.
    #[test]
    fn test_device_lost_drops_hdr_pages() {
        let atlas = create_atlas();
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let insert_hdr = |image_id| {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
                hdr: true,
            });
            atlas
                .get_or_insert_with(key, &mut || {
                    // RGBA16F
                    let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 8;
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };
        let before = insert_hdr(1);
        assert!(matches!(
            before.texture_id.kind,
            AtlasTextureKind::PolychromeHdr
        ));

        // Another atlas's device stands in for the one the driver hands back after a reset.
        let (device, device_context) = {
            let other = create_atlas();
            let lock = other.state.lock();
            (
                lock.backend.device.clone(),
                lock.backend.device_context.clone(),
            )
        };
        atlas.handle_device_lost(&device, &device_context);
        assert!(atlas.get_texture_view(before.texture_id).is_none());

        let after = insert_hdr(1);
        let lock = atlas.state.lock();
        let texture = &lock
            .backend
            .texture(after.texture_id)
            .expect("tile texture")
            .texture;
        assert_eq!(
            unsafe { texture.GetDevice() }.expect("texture device"),
            device
        );
    }
}
