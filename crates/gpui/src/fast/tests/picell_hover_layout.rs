//! [PiCell] A hover style that layout applies (text color, size) follows the
//! hover paint finds, when layout moves an element out from under a still
//! pointer — as the oracle found: a cached cell's text kept its hover color
//! while its hover background cleared.

use std::sync::Arc;

use super::oracle::GlyphBoxTextSystem;
use crate::{
    AppContext as _, Context, Entity, Hsla, InteractiveElement as _, IntoElement, NoopTextSystem,
    ParentElement as _, Pixels, Render, StyleRefinement, Styled as _, TestAppContext, Window,
    WindowHandle, div, hsla, point, px,
};

const NORMAL: Hsla = hsla(0.0, 0.8, 0.5, 1.0);
const HOVERED: Hsla = hsla(0.6, 0.8, 0.5, 1.0);

struct Label;

impl Render for Label {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("label")
            .size_full()
            .text_color(NORMAL)
            .hover(|style| style.text_color(HOVERED))
            .child("ab")
    }
}

struct Root {
    left: Pixels,
    label: Entity<Label>,
}

impl Render for Root {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().relative().child(
            div().absolute().top_0().left(self.left).child(
                self.label
                    .clone()
                    .cached(StyleRefinement::default().w(px(100.)).h(px(40.))),
            ),
        )
    }
}

/// The colors the frame last drawn painted its glyphs with.
fn glyph_colors(cx: &mut TestAppContext, window: WindowHandle<Root>) -> Vec<String> {
    cx.update_window(window.into(), |_, window, _| {
        window
            .describe_rendered_frame()
            .into_iter()
            .filter(|line| line.starts_with("monochrome sprite"))
            .map(|line| line.rsplit_once("Hsla").map(|(_, color)| color.to_string()).unwrap())
            .collect()
    })
    .unwrap()
}

fn draw(cx: &mut TestAppContext, window: WindowHandle<Root>, from_scratch: bool) {
    cx.update_window(window.into(), |_, window, cx| {
        if from_scratch {
            window.forget_retained_state();
        }
        window.draw(cx).clear(cx);
    })
    .unwrap();
}

fn color(color: Hsla) -> String {
    format!("{color:?}").trim_start_matches("Hsla").to_string()
}

/// Hovers the label, then moves it out from under the still pointer and
/// draws as the oracle does: once on the update's own flush, once more.
fn hover_then_move_away(from_scratch: bool) -> Vec<String> {
    let mut cx = TestAppContext::with_text_system(Arc::new(GlyphBoxTextSystem(NoopTextSystem)));
    let label = cx.new(|_| Label);
    let window = cx.add_window(|_, _| Root {
        left: px(0.),
        label,
    });
    for position in [point(px(500.), px(500.)), point(px(10.), px(10.))] {
        cx.update_window(window.into(), |_, window, cx| {
            window.hovered.set(true);
            window.simulate_mouse_move(position, cx);
        })
        .unwrap();
        draw(&mut cx, window, false);
    }
    let hovered = glyph_colors(&mut cx, window);
    assert!(!hovered.is_empty(), "the label paints no glyphs");
    assert!(
        hovered.iter().all(|c| *c == color(HOVERED)),
        "the label is hovered: {hovered:?}"
    );

    window
        .update(&mut cx, |root, _, cx| {
            root.left = px(300.);
            cx.notify();
        })
        .unwrap();
    draw(&mut cx, window, from_scratch);
    glyph_colors(&mut cx, window)
}

/// Narrows when hovered, out from under a pointer resting on its right half.
struct Shrinking;

impl Render for Shrinking {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().child(
            div()
                .id("shrinking")
                .w(px(100.))
                .h(px(40.))
                .hover(|style| style.w(px(20.)))
                .child("ab"),
        )
    }
}

/// A hover style that moves its element out from under the pointer flips the
/// hover paint finds on every frame; it is corrected once, not every frame.
#[test]
fn hover_that_moves_the_element_away_settles() {
    let mut cx = TestAppContext::with_text_system(Arc::new(GlyphBoxTextSystem(NoopTextSystem)));
    let window = cx.add_window(|_, _| Shrinking);
    let draw_until_settled = |cx: &mut TestAppContext| {
        (1..=8)
            .find(|_| {
                cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                    .unwrap();
                !cx.update_window(window.into(), |_, window, _| window.invalidator.is_dirty())
                    .unwrap()
            })
            .expect("the window keeps asking to be drawn")
    };
    cx.update_window(window.into(), |_, window, cx| {
        window.hovered.set(true);
        window.simulate_mouse_move(point(px(500.), px(500.)), cx);
    })
    .unwrap();
    draw_until_settled(&mut cx);
    cx.update_window(window.into(), |_, window, cx| {
        window.simulate_mouse_move(point(px(50.), px(10.)), cx)
    })
    .unwrap();
    let frames = draw_until_settled(&mut cx);
    assert!(frames <= 3, "drew {frames} frames before settling");
}

#[test]
fn hover_text_color_clears_when_layout_moves_the_element_away() {
    let from_scratch = hover_then_move_away(true);
    assert!(
        from_scratch.iter().all(|c| *c == color(NORMAL)),
        "drawn from scratch: {from_scratch:?}"
    );
    let incremental = hover_then_move_away(false);
    assert_eq!(incremental, from_scratch, "drawn incrementally");
}
