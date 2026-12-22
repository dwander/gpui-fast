//! [PiCell] 실행한 쪽이 넘긴 표시 방식(STARTUPINFO)이 첫 창의 처음 상태를 덮지 않게.
//!
//! Windows 는 프로세스가 **처음** 부르는 `ShowWindow` 의 값을, 실행한 쪽이 STARTUPINFO 에 넣은 표시 방식
//! (`STARTF_USESHOWWINDOW` + `wShowWindow`)으로 바꿔 부른다(`ShowWindow` 문서 비고 — "`WS_VISIBLE` 없이 만들고 나중에
//! `SW_SHOW`" 가 그 경우로 적혀 있다). 바로가기·시작 메뉴·작업 표시줄·탐색기는 "기본 창"(`SW_SHOWNORMAL`)을 넣고,
//! cargo 처럼 표시 방식을 안 넣는 실행기도 있다.
//!
//! 상류 #350 부터 창을 숨긴 채 처음 상태(최대화면 `WS_MAXIMIZE`)로 만들고 `show_initially` 의 `ShowWindow` 한 번으로
//! 보인다. 그 첫 호출이 `SW_SHOWNORMAL` 로 바뀌어 최대화로 끈 창이 다음 실행에 일반 창으로 풀렸다 — 설치본(바로가기로
//! 실행)에서만, `cargo run` 은 멀쩡했다(사용자 제보, 같은 exe·설정으로 STARTUPINFO 만 바꿔 실측). 그 실행은 상태가
//! 바뀌어 `WM_SHOWWINDOW` 도 오지 않아, 보이는 순간의 그리기와 보임 보고까지 빠졌다(Windows 11 실측). 그 전에는 보인 뒤
//! 두 번째 호출로 `SW_MAXIMIZE` 를 불러 바꿔치기를 비켜 갔다.
//!
//! 바꿔치기는 첫 호출 한 번뿐이라, 아직 숨은 창에 `SW_HIDE` 를 먼저 불러 그 한 번을 써 버린다 — 창에는 아무 일도
//! 없고(메시지도 없다, 실측), 이어지는 `ShowWindow` 는 표시 방식 없이 띄운 것과 메시지 순서까지 같다. 실행한 쪽이
//! 최소화·최대화를 골랐으면(바로가기 "실행: 최소화/최대화") 그 뜻은 따르도록 건드리지 않는다. 그 밖(기본 창·숨김 —
//! `SW_HIDE` 를 넣는 실행기도 있다)이면 창은 만든 상태 그대로 뜬다.

use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::{
    Foundation::HWND,
    System::Threading::{GetStartupInfoW, STARTF_USESHOWWINDOW, STARTUPINFOW},
    UI::WindowsAndMessaging::{
        SHOW_WINDOW_CMD, SW_FORCEMINIMIZE, SW_HIDE, SW_MINIMIZE, SW_SHOWMAXIMIZED,
        SW_SHOWMINIMIZED, SW_SHOWMINNOACTIVE, ShowWindow,
    },
};

/// 실행한 쪽이 이렇게 띄우라고 했으면 그 뜻을 따른다 — Windows 가 첫 `ShowWindow` 를 이 값으로 바꾼다.
const HONORED: [SHOW_WINDOW_CMD; 5] = [
    SW_SHOWMINIMIZED,
    SW_MINIMIZE,
    SW_SHOWMINNOACTIVE,
    SW_FORCEMINIMIZE,
    SW_SHOWMAXIMIZED,
];

/// 바꿔치기는 프로세스에 한 번뿐이라 처음 보이는 창에서만 본다.
static FIRST_SHOW_SEEN: AtomicBool = AtomicBool::new(false);

/// `show_initially` 가 창을 처음 보이기 직전 — `hwnd` 는 아직 숨어 있다.
pub(crate) fn before_initial_show(hwnd: HWND) {
    if FIRST_SHOW_SEEN.swap(true, Ordering::Relaxed) {
        return;
    }
    let mut info = STARTUPINFOW {
        cb: size_of::<STARTUPINFOW>() as u32,
        ..Default::default()
    };
    unsafe { GetStartupInfoW(&mut info) };
    if !info.dwFlags.contains(STARTF_USESHOWWINDOW)
        || HONORED.iter().any(|cmd| cmd.0 == i32::from(info.wShowWindow))
    {
        return;
    }
    unsafe {
        let _ = ShowWindow(hwnd, SW_HIDE);
    }
}
