//! [PiCell] The renderer's half of `PlatformWindow::set_bounds_with_frame` (gpui_windows'
//! `picell_synced_bounds` has the window's half and the reasoning): the frame the window moves
//! with is presented once the GPU has finished it and a composition has just passed.

use gpui_util::ResultExt as _;
use windows::{
    Win32::{
        Foundation::CloseHandle,
        Graphics::{Dwm::DwmFlush, Dxgi::IDXGIDevice2},
        System::Threading::{CreateEventW, WaitForSingleObject},
    },
    core::{Interface as _, PCWSTR},
};

use crate::D3D11Renderer;

/// How long the moving frame waits for the GPU at most, in milliseconds.
const GPU_WAIT_LIMIT_MS: u32 = 50;

/// Whether the renderer's next present is the frame the window moves with.
#[derive(Default)]
pub(crate) struct SyncedPresent(pub(crate) bool);

impl D3D11Renderer {
    /// Whether the window is presented through DirectComposition: only then does DWM keep showing
    /// the last frame while the window waits to move.
    pub fn picell_is_composited(&self) -> bool {
        self.direct_composition.is_some()
    }

    /// Marks (or unmarks) the next present as the frame the window moves with.
    pub fn picell_set_synced_present(&mut self, synced: bool) {
        self.picell_synced_present = SyncedPresent(synced);
    }
}

/// Forwarded to by `D3D11Renderer::present`.
pub(crate) fn before_present(renderer: &mut D3D11Renderer) {
    if !std::mem::take(&mut renderer.picell_synced_present.0) {
        return;
    }
    wait_for_gpu(renderer);
    unsafe { DwmFlush() }.log_err();
}

/// Waits until the GPU has finished the work submitted so far: DWM composes a frame only once
/// it is finished.
fn wait_for_gpu(renderer: &D3D11Renderer) {
    let Some(device) = renderer
        .devices
        .as_ref()
        .and_then(|devices| devices.device.cast::<IDXGIDevice2>().log_err())
    else {
        return;
    };
    let Some(event) = unsafe { CreateEventW(None, false, false, PCWSTR::null()) }.log_err() else {
        return;
    };
    if unsafe { device.EnqueueSetEvent(event) }.log_err().is_some() {
        unsafe { WaitForSingleObject(event, GPU_WAIT_LIMIT_MS) };
    }
    unsafe { CloseHandle(event) }.log_err();
}
