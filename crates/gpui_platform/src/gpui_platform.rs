//! Convenience crate that re-exports GPUI's platform traits and the
//! `current_platform` constructor so consumers don't need `#[cfg]` gating.

pub use gpui::Platform;

#[cfg(target_family = "wasm")]
pub use gpui_platform_web::WebBackendPreference;

use std::rc::Rc;

/// Returns a background executor for the current platform.
pub fn background_executor() -> gpui::BackgroundExecutor {
    current_platform(true)
        .foreground_executor()
        .background_executor()
}

pub fn application() -> gpui::Application {
    gpui::Application::with_platform(current_platform(false))
}

pub fn headless() -> gpui::Application {
    gpui::Application::with_platform(current_platform(true))
}

/// Returns a Linux app that may switch among `allowed_modes`.
///
/// It starts windowed in the process's own environment, or headless if that names no allowed
/// display server. Set another initial mode with [`gpui::Application::with_windowing`], and
/// switch later with [`gpui::App::request_windowing`].
#[cfg(all(
    any(target_os = "linux", target_os = "freebsd"),
    not(target_env = "ohos")
))]
pub fn linux(allowed_modes: gpui::WindowingModes) -> gpui::Application {
    gpui::Application::with_platform(gpui_platform_linux::linux_platform(allowed_modes))
}

#[cfg(target_family = "wasm")]
pub fn application_with_web_backend(backend_preference: WebBackendPreference) -> gpui::Application {
    let platform = Rc::new(gpui_platform_web::WebPlatform::new_with_backend(
        true,
        backend_preference,
    ));
    gpui::Application::with_platform(platform)
}

/// Unlike `application`, this function returns a single-threaded web application.
#[cfg(target_family = "wasm")]
pub fn single_threaded_web() -> gpui::Application {
    let platform = Rc::new(gpui_platform_web::WebPlatform::new(false));
    gpui::Application::with_platform(platform)
}

/// Initializes panic hooks and logging for the web platform.
/// Call this before running the application in a wasm_bindgen entrypoint.
#[cfg(target_family = "wasm")]
pub fn web_init() {
    console_error_panic_hook::set_once();
    gpui_platform_web::init_logging();
}

/// Sets what a modifier-free drop means to this app — `true` = move, `false` = copy (the default).
///
/// On Windows this only affects the badge drawn on the drag cursor while an OS drag hovers one of
/// our windows, so that the feedback matches what the app will actually do with the drop; the app
/// still decides the operation itself. On macOS it also picks what an outbound drag offers the
/// destination, because there the destination performs the operation it chooses from that offer.
/// No-op on platforms with no drop effect to drive.
#[cfg(target_os = "windows")]
pub fn set_drag_move_is_default(is_move: bool) {
    gpui_platform_windows::set_drag_move_is_default(is_move);
}

#[cfg(target_os = "macos")]
pub fn set_drag_move_is_default(is_move: bool) {
    gpui_platform_macos::set_drag_move_is_default(is_move);
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub fn set_drag_move_is_default(_is_move: bool) {}

/// Turns keypad navigation mode on or off (macOS only).
///
/// macOS has no NumLock, so a numeric keypad always reports digits and an app that wants the
/// keypad to work as a navigation cluster has to emulate it. While this is on, each keypad key
/// arrives as the keystroke [`set_keypad_nav_keys`] gave it. Off (the default) nothing changes.
///
/// The keypad's `clear` (the NumLock position on a PC-layout keypad) and `*` always arrive as
/// `kp_clear` and `kp_multiply` so the app has a key to toggle the mode with. No-op elsewhere,
/// where NumLock already does this in hardware.
#[cfg(target_os = "macos")]
pub fn set_keypad_nav_mode(on: bool) {
    gpui_platform_macos::set_keypad_nav_mode(on);
}

#[cfg(not(target_os = "macos"))]
pub fn set_keypad_nav_mode(_on: bool) {}

/// Replaces the layout used by keypad navigation mode (macOS only): keypad key name (`kp_0`…`kp_9`,
/// `kp_decimal`, `kp_enter`, `kp_plus`, `kp_minus`, `kp_divide`) to the keystroke it stands for.
/// A key left out arrives under its own name, or as its usual character for `+`, `-` and `/`.
#[cfg(target_os = "macos")]
pub fn set_keypad_nav_keys(keys: impl IntoIterator<Item = (String, gpui::Keystroke)>) {
    gpui_platform_macos::set_keypad_nav_keys(keys);
}

#[cfg(not(target_os = "macos"))]
pub fn set_keypad_nav_keys(_keys: impl IntoIterator<Item = (String, gpui::Keystroke)>) {}

/// Whether keypad navigation mode is on. Always false where it does not apply.
#[cfg(target_os = "macos")]
pub fn keypad_nav_mode() -> bool {
    gpui_platform_macos::keypad_nav_mode()
}

#[cfg(not(target_os = "macos"))]
pub fn keypad_nav_mode() -> bool {
    false
}

/// Returns the default [`Platform`] for the current OS.
pub fn current_platform(headless: bool) -> Rc<dyn Platform> {
    cfg_select! {
        target_os = "ios" => gpui_platform_ios::current_platform(headless),
        target_os = "macos" => Rc::new(gpui_platform_macos::MacPlatform::new(headless)),
        target_os = "windows" => Rc::new(
            gpui_platform_windows::WindowsPlatform::new(headless)
                .expect("failed to initialize Windows platform"),
        ),
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(target_env = "ohos")
        ) => gpui_platform_linux::current_platform(headless),
        target_family = "wasm" => {
            let _ = headless;
            Rc::new(gpui_platform_web::WebPlatform::new_with_backend(
                true,
                gpui_platform_web::WebBackendPreference::Auto,
            ))
        },
    }
}

/// Returns the current platform's [`current_text_system`] for benchmark contexts, built once
/// per thread and shared by every context on it.
#[cfg(feature = "bench-support")]
pub fn bench_text_system() -> std::sync::Arc<dyn gpui::PlatformTextSystem> {
    thread_local! {
        static TEXT_SYSTEM: std::sync::Arc<dyn gpui::PlatformTextSystem> = current_text_system();
    }
    TEXT_SYSTEM.with(|text_system| text_system.clone())
}

/// Returns a new instance of the current platform's real text system, built without a
/// [`Platform`].
///
/// Headless platforms may shape no text, and the macOS platform can only be created on the main
/// thread, so tests and benchmarks that exercise text shaping use this instead of
/// `current_platform(true).text_system()`.
#[cfg(feature = "text-system")]
pub fn current_text_system() -> std::sync::Arc<dyn gpui::PlatformTextSystem> {
    cfg_select! {
        target_os = "linux" => {
            std::sync::Arc::new(gpui_renderer_wgpu::CosmicTextSystem::new("IBM Plex Sans"))
        }
        target_os = "windows" => {
            gpui_platform_windows::text_system().expect("failed to create DirectWriteTextSystem")
        }
        target_os = "macos" => std::sync::Arc::new(gpui_platform_macos::AppleTextSystem::new()),
        _ => current_platform(true).text_system(),
    }
}

/// Returns a new [`HeadlessRenderer`] for the current platform, if available.
#[cfg(feature = "headless-renderer")]
pub fn current_headless_renderer() -> anyhow::Result<Option<Box<dyn gpui::PlatformHeadlessRenderer>>>
{
    cfg_select! {
        target_os = "macos" => Ok(Some(Box::new(
            gpui_platform_macos::metal_renderer::MetalHeadlessRenderer::new()?,
        ))),
        target_os = "linux" => Ok(Some(Box::new(gpui_renderer_wgpu::WgpuHeadlessRenderer::new()?))),
        target_os = "windows" => Ok(Some(Box::new(
            gpui_platform_windows::D3D11HeadlessRenderer::new()?,
        ))),
        _ => Ok(None),
    }
}
