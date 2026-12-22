//! [PiCell] 타이틀바를 앱이 그리는 창의 위쪽 크기 조절 띠 — 시스템 테두리 두께로 정한다.
//!
//! 상류 784cbae(#350)는 이 띠를 테마의 크기 조절 템플릿(`HitTestThemeBackground` +
//! `WP_CAPTIONSIZINGTEMPLATE`)에 묻고, 호출이 성공하기만 하면 그 답을 믿는다. Windows 11 에서는 위 9px 이
//! `HTTOP` 이라(실측) 문제가 없었지만, Windows 10(4K·150%)에서는 창 위쪽 가장자리를 잡아 끌면 크기 조절이
//! 아니라 창 이동이 됐다 — 아래로만 내려가고(창 위가 이미 화면 맨 위), 좌우로도 움직였다(사용자 제보, 0.7.12).
//! 테마가 위쪽 띠를 돌려주지 않은 것으로 본다(Windows 10 에서 재 보지는 못했다).
//!
//! 그래서 0.7.11 까지처럼 테두리 두께만큼을 위쪽 띠로 둔다 — 창 왼쪽 프레임(`SM_CXSIZEFRAME` +
//! `SM_CXPADDEDBORDER`, `WindowBorderOffset::sides`)과 같은 두께, 모서리는 좌우 프레임과 만나는 곳.
//! 좌우 가장자리는 비클라이언트 프레임이라 `DefWindowProcW` 가 답한다. 상류의 테마 판정
//! (`hit_test_caption_resize`)은 병합 충돌을 줄이려 지우지 않고 둔다.

use gpui_util::ResultExt as _;
use windows::Win32::{
    Foundation::{HWND, LPARAM, RECT},
    UI::WindowsAndMessaging::{GetWindowRect, HTTOP, HTTOPLEFT, HTTOPRIGHT},
};

use crate::{HiLoWord as _, WindowsWindowInner};

/// 커서(`lparam`, 화면 좌표)가 위쪽 크기 조절 띠에 있으면 그 hit-test 값, 아니면 `None`.
pub(crate) fn hit_test(window: &WindowsWindowInner, hwnd: HWND, lparam: LPARAM) -> Option<u32> {
    let mut rect = RECT::default();
    unsafe { GetWindowRect(hwnd, &mut rect) }.log_err()?;
    let (frame, _, _, _) = window.state.border_offset.sides();
    band_hit(
        i32::from(lparam.signed_loword()) - rect.left,
        i32::from(lparam.signed_hiword()) - rect.top,
        rect.right - rect.left,
        frame,
    )
}

/// 창 사각형 기준 좌표 `(x, y)` 의 판정 — 위에서 `frame` 안이면 위쪽 띠, 그중 좌우 `frame` 안은 모서리.
fn band_hit(x: i32, y: i32, width: i32, frame: i32) -> Option<u32> {
    if !(0..frame).contains(&y) {
        return None;
    }
    Some(if x < frame {
        HTTOPLEFT
    } else if x >= width - frame {
        HTTOPRIGHT
    } else {
        HTTOP
    })
}

#[cfg(test)]
mod tests {
    use super::band_hit;
    use windows::Win32::UI::WindowsAndMessaging::{HTTOP, HTTOPLEFT, HTTOPRIGHT};

    /// 배율 1.0(테두리 8px)과 1.5(11px) — 위 띠만 크기 조절, 그 아래는 앱의 판정(끌기·버튼)으로 넘긴다.
    #[test]
    fn top_band_is_the_frame_thickness() {
        for frame in [8, 11] {
            let width = 1200;
            assert_eq!(band_hit(600, 0, width, frame), Some(HTTOP));
            assert_eq!(band_hit(600, frame - 1, width, frame), Some(HTTOP));
            assert_eq!(band_hit(600, frame, width, frame), None);
            assert_eq!(band_hit(600, 30, width, frame), None);
            assert_eq!(band_hit(0, 0, width, frame), Some(HTTOPLEFT));
            assert_eq!(band_hit(frame - 1, 2, width, frame), Some(HTTOPLEFT));
            assert_eq!(band_hit(frame, 2, width, frame), Some(HTTOP));
            assert_eq!(band_hit(width - frame, 2, width, frame), Some(HTTOPRIGHT));
            assert_eq!(band_hit(width - frame - 1, 2, width, frame), Some(HTTOP));
            // 창 밖(위)은 띠가 아니다.
            assert_eq!(band_hit(600, -1, width, frame), None);
        }
    }
}
