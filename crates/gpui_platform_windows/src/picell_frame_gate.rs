//! [PiCell] 보이는 창이 프레임을 못 받고 멈추지 않게 — vsync 워커의 프레임 판정 두 곳.
//!
//! 상류 #358·#268(gpui-fast 6b5c9c0)부터 워커는 "표시할 수 없는" 창(숨김·최소화·DWM cloak)의 프레임 요청을
//! 미뤄 두고(`FrameRequest::discard`), 보이게 됐다는 알림(`report_visibility`)·입력·창 크기 변경이 와야
//! 다시 깨운다. 그 전(0.7.11)에는 요청이 있으면 상태와 상관없이 다시 그렸다. GPUI 창은 "그릴 것 있음" 이
//! 된 순간에만 워커를 깨우므로, 미뤄진 뒤엔 앱이 아무리 notify 해도 새로 깨우지 않는다.
//!
//! 창은 이제 숨긴 채 만들어 첫 프레임을 올린 뒤 `ShowWindow` 한다(`show_initially`, 상류 #350). 그 사이
//! 워커가 숨은 창의 요청을 미뤄 두고, 보이게 됐다는 알림을 읽는 순간 창이 아직 "표시 불가" 면(가려진
//! 채로 보고됐다면) 깨울 길이 없다. Windows 10(4K·150%)에서 0.7.12 가 도크 패널 없는 첫 프레임 그대로
//! 멈춰 있다가 뷰어를 누르자(입력) 정상으로 그려졌다(사용자 제보). 그 창이 무엇으로 "표시 불가" 였는지는
//! 그 PC 에서 재 보지 못했다 — 처음 뜰 때의 DWM cloak 을 의심한다.
//!
//! 한 가지 길은 따로 찾았다: 최대화로 끈 창을 바로가기로 다시 열면 첫 `ShowWindow` 가 "기본 창" 으로 바뀌어 상태가
//! 바뀌고, 그 실행엔 `WM_SHOWWINDOW`(보이는 순간 그리기·보임 보고)가 오지 않았다(Windows 11 실측 — 그래도 여기선
//! 프레임이 이어졌다). [`crate::picell_startup_show`] 가 그 길을 없앴다. 그 Windows 10 실행이 그 경우였는지는 확인하지
//! 못했으니, 확인 전엔 이 패치를 걷지 않는다.
//!
//! - [`after_initial_show`]: 처음 보이게 한 직후 프레임을 한 번 청한다 — 그새 미뤄진 요청이 있어도 깨어난다.
//! - [`receives_frames`]: 보이고 최소화가 아니면 cloak 이어도 프레임을 준다(cloak 된 창은 0.7.11 처럼). 보임·숨김
//!   보고(`is_window_presentable`)는 그대로 cloak 을 본다. 숨김·최소화 창의 절약(#358 의 목적)은 그대로다 —
//!   다른 가상 데스크톱에 있는 창이 요청받을 때 그리는 비용만 0.7.11 로 돌아간다.

use windows::Win32::{
    Foundation::HWND,
    UI::WindowsAndMessaging::{IsIconic, IsWindowVisible},
};

use crate::WindowsWindowInner;

/// vsync 워커가 이 창에 프레임을 줄지 — `presentable` 은 같은 스윕에서 잰 `is_window_presentable` 값.
pub(crate) fn receives_frames(hwnd: HWND, presentable: bool) -> bool {
    presentable || unsafe { IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool() }
}

/// `show_initially` 가 `ShowWindow` 한 직후 — 다음 vsync 에 한 번 다시 그린다.
pub(crate) fn after_initial_show(window: &WindowsWindowInner) {
    window.state.fast_frame_request.request();
}
