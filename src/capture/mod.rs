pub mod dile_vt;
pub mod vtcapture;

use std::time::{Duration, Instant};
use tracing::{error, info, warn};

pub struct CapturedFrame<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub is_bgra: bool,
}

#[derive(Debug, thiserror::Error)]
#[error("{backend} {operation} returned code {code}")]
pub struct NativeCaptureError {
    pub backend: &'static str,
    pub operation: &'static str,
    pub code: i32,
}

impl NativeCaptureError {
    pub fn is_busy(&self) -> bool {
        // libvtcapture uses 11 for an unavailable scaler; retain its original code.
        matches!(self.code, 11 | -11 | 16 | -16)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error("frame unavailable: {0}")]
    Unavailable(#[source] NativeCaptureError),
    #[error("{backend} requires restart: {reason}")]
    RestartRequired {
        backend: &'static str,
        reason: &'static str,
    },
    #[error("invalid capture frame: {0}")]
    InvalidFrame(#[from] anyhow::Error),
}

#[derive(Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    Retry,
    Restart(Duration),
    Pause,
}

#[derive(Default)]
pub struct CaptureRecovery {
    unavailable_since: Option<Instant>,
    restarts: u32,
    healthy_since: Option<Instant>,
}

impl CaptureRecovery {
    pub fn frame_received(&mut self, now: Instant) {
        self.unavailable_since = None;
        let since = *self.healthy_since.get_or_insert(now);
        if now.saturating_duration_since(since) >= Duration::from_secs(2) {
            self.restarts = 0;
        }
    }

    pub fn failed(
        &mut self,
        error: &CaptureError,
        now: Instant,
        signal_transition: bool,
    ) -> RecoveryAction {
        self.healthy_since = None;
        match error {
            CaptureError::InvalidFrame(_) => return RecoveryAction::Pause,
            CaptureError::Unavailable(_) => {
                // Native buffer setup is asynchronous, especially during HDMI
                // handshakes on webOS 26. Four polls (67 ms at 60 Hz) can tear
                // down a working stream before its first buffer arrives. Keep
                // polling this lease for a bounded interval; use a frame as
                // soon as it arrives rather than sleeping for a fixed delay.
                let since = *self.unavailable_since.get_or_insert(now);
                if signal_transition
                    || now.saturating_duration_since(since) < Duration::from_secs(2)
                {
                    return RecoveryAction::Retry;
                }
            }
            CaptureError::RestartRequired { .. } => {}
        }
        self.unavailable_since = None;
        if self.restarts >= 3 {
            return RecoveryAction::Pause;
        }
        let delay = Duration::from_millis(750 << self.restarts);
        self.restarts += 1;
        RecoveryAction::Restart(delay)
    }
}

pub trait ScreenCapture {
    fn acquire_frame(&mut self) -> std::result::Result<CapturedFrame<'_>, CaptureError>;
    #[allow(dead_code)]
    fn resolution(&self) -> (u32, u32);
    fn is_real_hardware(&self) -> bool {
        false
    }
    fn supports_nv12_stream(&self) -> bool {
        false
    }
    fn set_nv12_stream(&mut self, _stream: &std::sync::Arc<crate::frame_stream::Nv12Stream>) {}
}

pub use dile_vt::{detect_source_fps, DileVtCapture, MockCapture};
pub use vtcapture::VtCapture;

/// Drop the native owner before allowing another capture client to acquire the scaler.
pub fn release_capture(capture: &mut Box<dyn ScreenCapture>) {
    let (width, height) = capture.resolution();
    drop(std::mem::replace(
        capture,
        Box::new(MockCapture::new(width, height)),
    ));
}

/// Creates a screen capture instance, prioritizing libvtcapture (webOS 6.x / C1 OLED),
/// falling back to dile_vt, and finally to MockCapture.
pub fn create_capture(width: u32, height: u32) -> Box<dyn ScreenCapture> {
    // 1. Try modern webOS libvtcapture (/usr/lib/libvtcapture.so.1)
    match VtCapture::try_new(width, height) {
        Ok(capture) => {
            info!("Initialized VtCapture driver (/usr/lib/libvtcapture.so.1) successfully.");
            return Box::new(capture);
        }
        Err(e) => {
            if e.downcast_ref::<NativeCaptureError>()
                .is_some_and(NativeCaptureError::is_busy)
            {
                error!(
                    "[-] Capture device is BUSY: /dev/video* hardware scaler is in use by another process (e.g. lg-hue-sync.service). Stop it before starting a manual capture session: systemctl stop lg-hue-sync"
                );
            } else {
                warn!(
                    "VtCapture not available on this platform ({}). Trying DileVtCapture...",
                    e
                );
            }
        }
    }

    // 2. Try legacy libdile_vt (/usr/lib/libdile_vt.so.0)
    match DileVtCapture::try_new(width, height, 0) {
        Ok(capture) => {
            info!("Initialized DileVtCapture driver (/usr/lib/libdile_vt.so.0) successfully.");
            return Box::new(capture);
        }
        Err(e) => {
            if e.downcast_ref::<NativeCaptureError>()
                .is_some_and(NativeCaptureError::is_busy)
            {
                error!(
                    "[-] DileVtCapture device is BUSY: /dev/video* is in use by another process."
                );
            } else {
                warn!(
                    "DileVtCapture not available on this platform ({}). Falling back to MockCapture.",
                    e
                );
            }
        }
    }

    // 3. Fallback to synthetic MockCapture (host macOS, tests, CI)
    Box::new(MockCapture::new(width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_drops_native_owner_once_and_preserves_resolution() {
        struct OwnedCapture(std::rc::Rc<std::cell::Cell<u32>>);
        impl ScreenCapture for OwnedCapture {
            fn acquire_frame(&mut self) -> Result<CapturedFrame<'_>, CaptureError> {
                unreachable!()
            }
            fn resolution(&self) -> (u32, u32) {
                (16, 9)
            }
            fn is_real_hardware(&self) -> bool {
                true
            }
        }
        impl Drop for OwnedCapture {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let drops = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut capture: Box<dyn ScreenCapture> = Box::new(OwnedCapture(drops.clone()));
        release_capture(&mut capture);
        assert_eq!(drops.get(), 1);
        assert!(!capture.is_real_hardware());
        assert_eq!(capture.resolution(), (16, 9));
        release_capture(&mut capture);
        assert_eq!(drops.get(), 1);
    }

    fn unavailable(code: i32) -> CaptureError {
        CaptureError::Unavailable(NativeCaptureError {
            backend: "libvtcapture",
            operation: "get_buffer",
            code,
        })
    }

    #[test]
    fn transient_outages_and_repeated_transitions_have_bounded_recovery() {
        let mut recovery = CaptureRecovery::default();
        let mut now = Instant::now();
        for expected_delay in [750, 1500, 3000] {
            assert_eq!(
                recovery.failed(&unavailable(13), now, false),
                RecoveryAction::Retry
            );
            now += Duration::from_millis(1999);
            assert_eq!(
                recovery.failed(&unavailable(13), now, false),
                RecoveryAction::Retry
            );
            now += Duration::from_millis(1);
            assert_eq!(
                recovery.failed(&unavailable(13), now, false),
                RecoveryAction::Restart(Duration::from_millis(expected_delay))
            );
            // One valid frame must not erase the budget for a flapping source.
            recovery.frame_received(now);
        }
        let transition = CaptureError::RestartRequired {
            backend: "DILE_VT",
            reason: "format changed",
        };
        assert_eq!(
            recovery.failed(&transition, now, false),
            RecoveryAction::Pause
        );
        recovery.frame_received(now);
        recovery.frame_received(now + Duration::from_secs(2));
        assert_eq!(
            recovery.failed(&transition, now + Duration::from_secs(2), false),
            RecoveryAction::Restart(Duration::from_millis(750))
        );
    }

    #[test]
    fn signal_hold_defers_recreation_without_resetting_the_outage_clock() {
        let start = Instant::now();
        let mut recovery = CaptureRecovery::default();
        for elapsed in [0, 2, 4] {
            assert_eq!(
                recovery.failed(&unavailable(13), start + Duration::from_secs(elapsed), true),
                RecoveryAction::Retry
            );
        }
        let expired = start + Duration::from_secs(5);
        assert_eq!(
            recovery.failed(&unavailable(13), expired, false),
            RecoveryAction::Restart(Duration::from_millis(750))
        );

        let invalid = CaptureError::from(anyhow::anyhow!("invalid plane"));
        assert_eq!(
            recovery.failed(&invalid, expired, true),
            RecoveryAction::Pause
        );
    }

    #[test]
    fn buffer_readiness_uses_elapsed_time_instead_of_poll_count() {
        for fps in [20, 30, 60] {
            let mut recovery = CaptureRecovery::default();
            let now = Instant::now();
            // Every poll through the first second must keep the native lease.
            for frame in 0..fps {
                assert_eq!(
                    recovery.failed(
                        &unavailable(13),
                        now + Duration::from_secs_f64(frame as f64 / fps as f64),
                        false,
                    ),
                    RecoveryAction::Retry
                );
            }
            recovery.frame_received(now + Duration::from_secs(1));
            // A successful frame resets the outage clock immediately.
            assert_eq!(
                recovery.failed(&unavailable(13), now + Duration::from_secs(3), false),
                RecoveryAction::Retry
            );
        }
    }

    #[test]
    fn successful_frame_clears_a_short_outage_and_invalid_frames_pause_immediately() {
        let mut recovery = CaptureRecovery::default();
        let now = Instant::now();
        assert_eq!(
            recovery.failed(&unavailable(-5), now, false),
            RecoveryAction::Retry
        );
        recovery.frame_received(now);
        assert_eq!(
            recovery.failed(&unavailable(-5), now, false),
            RecoveryAction::Retry
        );
        let source = anyhow::Error::new(std::io::Error::from_raw_os_error(22))
            .context("NV12 dimensions invalid");
        let invalid = CaptureError::from(source);
        assert_eq!(recovery.failed(&invalid, now, false), RecoveryAction::Pause);
        assert!(std::error::Error::source(&invalid).is_some());
        if let CaptureError::InvalidFrame(source) = invalid {
            assert_eq!(
                source
                    .downcast_ref::<std::io::Error>()
                    .unwrap()
                    .raw_os_error(),
                Some(22)
            );
        }
        let wrapped = anyhow::Error::new(NativeCaptureError {
            backend: "libvtcapture",
            operation: "vtCapture_init",
            code: 11,
        })
        .context("capture initialization");
        assert!(wrapped
            .downcast_ref::<NativeCaptureError>()
            .unwrap()
            .is_busy());
        if let CaptureError::Unavailable(native) = unavailable(-5) {
            assert_eq!(native.code, -5);
            assert!(!native.is_busy());
        }
    }

    #[test]
    fn test_create_capture_fallback_to_mock() {
        let mut capture = create_capture(160, 90);
        let frame = capture.acquire_frame().expect("Acquire mock frame failed");
        assert_eq!(frame.width, 160);
        assert_eq!(frame.height, 90);
        assert_eq!(frame.data.len(), 160 * 90 * 4);
    }
}
