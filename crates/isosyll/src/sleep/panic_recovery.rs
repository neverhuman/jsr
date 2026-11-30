//! A narrow unwind boundary for replaceable speech detectors, never for ASR workers.

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static RECOVERABLE_DETECTOR: Cell<bool> = const { Cell::new(false) };
}

/// The terminal panic hook consults only this thread's currently guarded detector call.
pub(crate) fn is_recoverable() -> bool {
    RECOVERABLE_DETECTOR.try_with(Cell::get).unwrap_or(false)
}

struct DetectorScope {
    previous: bool,
}

impl DetectorScope {
    fn enter() -> Self {
        let previous = RECOVERABLE_DETECTOR.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for DetectorScope {
    fn drop(&mut self) {
        let _ = RECOVERABLE_DETECTOR.try_with(|flag| flag.set(self.previous));
    }
}

/// The scope covers only the detector evaluation, at most once per frame/hop.
/// A failed detector is permanently disabled by Route before it can be called again.
pub(super) fn recover<T>(evaluate: impl FnOnce() -> T) -> Result<T, ()> {
    let scope = DetectorScope::enter();
    let result = catch_unwind(AssertUnwindSafe(evaluate));
    drop(scope);
    // Never include a panic payload in diagnostics: it may contain user content.
    result.map_err(|_| ())
}

#[cfg(test)]
pub(crate) fn panicking_route_for_test() -> super::Route {
    struct Panicking;
    impl super::detectors::Classifier for Panicking {
        fn predict(&mut self, _: &[i16; super::detectors::EARSHOT_FRAME]) -> f32 {
            panic!("expected recoverable classifier panic witness");
        }
    }
    let mut route = super::Route::new(true);
    route.detectors = super::detectors::Detectors::new(Box::new(Panicking));
    route
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_scope_resets_on_success_failure_and_nested_recovery() {
        assert!(!is_recoverable());
        assert_eq!(
            recover(|| {
                assert!(is_recoverable());
                assert!(recover(|| panic!("inner detector failure")).is_err());
                assert!(
                    is_recoverable(),
                    "inner unwind must preserve the outer scope"
                );
                17
            }),
            Ok(17)
        );
        assert!(!is_recoverable());
        assert!(recover(|| panic!("outer detector failure")).is_err());
        assert!(!is_recoverable());
    }

    #[test]
    fn detector_scope_never_suppresses_another_threads_panic_hook() {
        assert!(!is_recoverable());
        recover(|| {
            assert!(is_recoverable());
            std::thread::spawn(|| {
                assert!(!is_recoverable(), "detector scope must be thread-local");
                assert_eq!(recover(is_recoverable), Ok(true));
                assert!(!is_recoverable());
            })
            .join()
            .expect("independent detector thread");
            assert!(is_recoverable());
        })
        .expect("outer detector call");
        assert!(!is_recoverable());
    }
}
