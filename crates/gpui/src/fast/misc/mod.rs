//! Small fixes to upstream behavior, each too small for a topic of its own.
//! One file per scenario.

pub(crate) mod idle_frame_power;
#[cfg(feature = "profiler")]
pub(crate) mod nested_task_timing;
pub(crate) mod reentrant_window;
pub(crate) mod system_power;
// [PiCell] Its one caller draws a test's frames, which builds with test support only: declared
// unconditionally, its function warns as unused in every other build.
#[cfg(any(test, feature = "test-support"))]
pub(crate) mod test_draw;
pub(crate) mod touch_fling;
