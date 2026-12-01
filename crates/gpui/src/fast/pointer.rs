//! Whether the pointer is in the window, for hit testing.
//!
//! `MouseExited` carries the exit position, which lies on the window edge and
//! so is still inside hitboxes flush with that edge (such as maximized title
//! bar buttons on X11). Hit testing ignores the last position from the exit
//! until the next pointer event, so those hitboxes stop showing as hovered.

use crate::{DispatchPhase, FileDropEvent, Frame, HitTest, MouseExitEvent, PlatformInput, Window};

/// Records whether `event` moves the pointer out of the window or back in.
pub(crate) fn note_input(window: &mut Window, event: &PlatformInput) {
    match event {
        PlatformInput::MouseExited(_) => window.fast_pointer_outside = true,
        PlatformInput::KeyDown(_)
        | PlatformInput::KeyUp(_)
        | PlatformInput::ModifiersChanged(_)
        | PlatformInput::MousePressure(_)
        | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended) => {}
        _ => window.fast_pointer_outside = false,
    }
}

/// Hit tests `frame` at the pointer, or nothing while the pointer is outside.
pub(crate) fn hit_test(window: &Window, frame: &Frame) -> HitTest {
    if window.fast_pointer_outside {
        HitTest::default()
    } else {
        frame.hit_test(window.mouse_position)
    }
}

/// Records the hover state an element paints with, so the next mouse move compares against
/// what is on screen. An element can become hovered without a mouse move (an occluding overlay
/// closes under a still pointer); if the move that leaves it compared against a stale `false`,
/// nothing would be redrawn and the hover style would stay (gpui-kit#4072).
///
/// The pointer can also leave the window straight from a hovered element, with no mouse move
/// outside it first (macOS only sends `MouseExited`). Upstream only updates hover styles on
/// mouse moves, so `hover` and `group_hover` stayed on; clear them on the exit too
/// (gpui-kit#3552).
///
/// [PiCell] `style`: the hover style the state is for.
pub(crate) fn note_painted_hover(
    state: &Option<std::rc::Rc<std::cell::RefCell<crate::ElementHoverState>>>,
    group: bool,
    style: Option<&crate::StyleRefinement>,
    hitbox: &crate::HitboxId,
    window: &mut Window,
) {
    let Some(state) = state else {
        return;
    };
    let hovered = !window.last_input_was_touch() && hitbox.is_hovered(window);
    let previous = {
        let mut state = state.borrow_mut();
        let slot = if group {
            &mut state.group
        } else {
            &mut state.element
        };
        std::mem::replace(slot, hovered)
    };

    let state = state.clone();
    let current_view = window.current_view();
    let subtrees = crate::fast::retained::enclosing_retained_subtrees(window);
    // [PiCell] Layout and prepaint styled the element with `previous`, the hover it was last painted
    // with: paint is the first to hit test this frame's hitboxes. When it is no longer hovered
    // without a mouse move — layout moved it out from under a still pointer, a key press hid hover —
    // a hover style they apply (text color, size, opacity) would stay on until the next one, so its
    // view is built again once this frame is drawn, as the move would have it (see
    // [`correct_painted_hovers`]). Becoming hovered that way waits for a move, as upstream has it,
    // and cannot flip back and forth: built unhovered, it is not corrected again.
    if previous && !hovered && style.is_some_and(hover_styles_layout) {
        window
            .retained_state
            .hover_corrections
            .push((current_view, subtrees.clone()));
    }
    window.on_mouse_event(move |_: &MouseExitEvent, phase, window, cx| {
        if phase != DispatchPhase::Capture {
            return;
        }
        let was_hovered = {
            let mut state = state.borrow_mut();
            let hovered = if group {
                &mut state.group
            } else {
                &mut state.element
            };
            std::mem::replace(hovered, false)
        };
        if was_hovered {
            crate::fast::retained::invalidate_retained_subtrees(window, &subtrees);
            cx.notify(current_view);
        }
    });
}

/// [PiCell] Builds again, for the next frame, the views whose elements the frame just drawn painted
/// no longer hovered though it laid them out hovered (see [`note_painted_hover`]), as the mouse move
/// listener would. Runs once the frame is in place.
pub(crate) fn correct_painted_hovers(window: &mut Window, cx: &mut crate::App) {
    for (view, subtrees) in std::mem::take(&mut window.retained_state.hover_corrections) {
        crate::fast::retained::invalidate_retained_subtrees(window, &subtrees);
        cx.notify(view);
    }
}

/// [PiCell] Whether layout or prepaint applies anything of `style`, a hover style: everything but
/// what paint draws with this frame's hit test (background, border color and style, shadow,
/// cursor). A hover style of only those is right as painted, with nothing to build again.
pub(crate) fn hover_styles_layout(style: &crate::StyleRefinement) -> bool {
    let mut laid_out = style.clone();
    laid_out.background = Default::default();
    laid_out.border_color = Default::default();
    laid_out.border_style = Default::default();
    laid_out.border_dashed_length = Default::default();
    laid_out.border_dashed_gap = Default::default();
    laid_out.box_shadow = Default::default();
    laid_out.mouse_cursor = Default::default();
    laid_out != crate::StyleRefinement::default()
}
