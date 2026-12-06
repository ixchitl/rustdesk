use crate::{perf, quartz, Frame, Pixfmt};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Condvar, Mutex, TryLockError,
};
use std::{io, mem, time::Duration, time::Instant};

type FrameSlot = Arc<(Mutex<Option<quartz::Frame>>, Condvar)>;

// Set when a ScreenCaptureKit surface turns out not to be bi-planar, so the
// capturer is recreated with BGRA instead of failing repeatedly.
static NV12_BROKEN: AtomicBool = AtomicBool::new(false);
// Set when the GPU downscale keeps failing, so the capturer is recreated with stream scaling
// instead of sending no frames at all.
static HQ_SCALE_BROKEN: AtomicBool = AtomicBool::new(false);
const HQ_SCALE_MAX_FAILURES: u32 = 120;

fn store_frame(slot: &FrameSlot, frame: quartz::Frame) {
    let (lock, cvar) = &**slot;
    *lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(frame);
    cvar.notify_one();
}

pub fn uses_screen_capture_kit() -> bool {
    uses_sck(perf::tuning().sck)
}

fn uses_sck(prefer_sck: bool) -> bool {
    (prefer_sck
        || hbb_common::config::Config::get_bool_option(
            base::config::keys::OPTION_ALLOW_SCREEN_FRAME,
        ))
        && quartz::SckCapturer::is_available()
}

enum Backend {
    ScreenCaptureKit(quartz::SckCapturer),
    DisplayStream(quartz::Capturer),
}

impl Backend {
    fn width(&self) -> usize {
        match self {
            Self::ScreenCaptureKit(capturer) => capturer.width(),
            Self::DisplayStream(capturer) => capturer.width(),
        }
    }

    fn height(&self) -> usize {
        match self {
            Self::ScreenCaptureKit(capturer) => capturer.height(),
            Self::DisplayStream(capturer) => capturer.height(),
        }
    }
}

pub struct Capturer {
    inner: Backend,
    frame: FrameSlot,
    nv12: bool,
    /// Set by the capture callback once the GPU downscale has failed too often.
    scale_failed: Arc<AtomicBool>,
    width: usize,
    height: usize,
    saved_raw_data: Vec<u8>, // for faster compare and copy
    excluded_window_ids_generation: u64,
    compare: bool,
    zero_copy: bool,
}

impl Capturer {
    pub fn new(display: Display) -> io::Result<Capturer> {
        let frame: FrameSlot = Arc::new((Mutex::new(None), Condvar::new()));
        let tuning = perf::tuning();
        let want_nv12 = tuning.nv12 && !NV12_BROKEN.load(Ordering::Relaxed);
        let pixel_format = if want_nv12 {
            quartz::PixelFormat::YCbCr420Video
        } else {
            quartz::PixelFormat::Argb8888
        };

        let (excluded_window_ids, excluded_window_ids_generation) = quartz::excluded_window_ids();
        let mut scaler = None;
        let mut scaled = false;
        let scale_failed = Arc::new(AtomicBool::new(false));
        let inner = if uses_sck(tuning.sck) {
            let f = frame.clone();
            match quartz::SckCapturer::new(
                display.0,
                display.width(),
                display.height(),
                pixel_format,
                false,
                &excluded_window_ids,
                move |inner| store_frame(&f, inner),
            ) {
                Ok(capturer) => Backend::ScreenCaptureKit(capturer),
                // A legacy fallback would request the same missing permission on each retry.
                Err(err) if err.kind() == io::ErrorKind::PermissionDenied => return Err(err),
                Err(err) => {
                    hbb_common::throttled_log!(
                        std::time::Duration::from_secs(5),
                        warn,
                        "Failed to start ScreenCaptureKit, falling back to CGDisplayStream: {err}"
                    );
                    let f = frame.clone();
                    Backend::DisplayStream(
                        quartz::Capturer::new(
                            display.0,
                            display.width(),
                            display.height(),
                            pixel_format,
                            Default::default(),
                            move |inner| store_frame(&f, inner),
                        )
                        .map_err(|_| io::Error::from(io::ErrorKind::Other))?,
                    )
                }
            }
        } else {
            let (out_w, out_h) = (display.width(), display.height());
            let (backing_w, backing_h) = display.0.backing_size();
            if want_nv12
                && tuning.hq_scale
                && !HQ_SCALE_BROKEN.load(Ordering::Relaxed)
                && backing_h > out_h
            {
                let kind = if tuning.hq_scale_vt {
                    quartz::HqScaleImpl::VideoToolbox
                } else {
                    quartz::HqScaleImpl::Lanczos
                };
                scaler = quartz::HqScaler::new(out_w, out_h, kind);
                if scaler.is_some() {
                    hbb_common::log::info!(
                        "hq_scale: capture {backing_w}x{backing_h}, {} to {out_w}x{out_h}, max {} fps",
                        kind.name(),
                        tuning.hq_fps
                    );
                } else {
                    hbb_common::log::warn!(
                        "hq_scale: {} scaler unavailable, using stream scaling",
                        kind.name()
                    );
                }
            }
            let (capture_w, capture_h) = if scaler.is_some() {
                (backing_w, backing_h)
            } else {
                (out_w, out_h)
            };
            let f = frame.clone();
            let mut config = quartz::Config::default();
            let handler: Box<dyn Fn(quartz::Frame)> = match scaler.take() {
                // Downscale on the stream's dispatch queue as soon as a frame arrives, so it
                // overlaps with the encoder working on the previous frame.
                Some(gpu) => {
                    if tuning.hq_fps > 0 {
                        config.throttle = 1.0 / tuning.hq_fps as f64;
                    }
                    scaled = true;
                    let failed = scale_failed.clone();
                    let failures = std::cell::Cell::new(0u32);
                    let gpu = std::cell::RefCell::new(gpu);
                    Box::new(move |raw: quartz::Frame| {
                        if failed.load(Ordering::Relaxed) {
                            return;
                        }
                        let start = Instant::now();
                        match gpu.borrow_mut().scale(raw.surface()) {
                            Ok(surface) => {
                                failures.set(0);
                                let scaled_frame = unsafe { quartz::Frame::new(surface) };
                                drop(raw);
                                perf::record(perf::Stage::Scale, start.elapsed());
                                store_frame(&f, scaled_frame);
                            }
                            Err(reason) => {
                                failures.set(failures.get() + 1);
                                if failures.get() >= HQ_SCALE_MAX_FAILURES {
                                    HQ_SCALE_BROKEN.store(true, Ordering::Relaxed);
                                    failed.store(true, Ordering::Relaxed);
                                    hbb_common::log::warn!(
                                        "hq_scale: {reason}, {} times in a row; recreate capturer with stream scaling",
                                        failures.get()
                                    );
                                    let (_, cvar) = &*f;
                                    cvar.notify_one();
                                } else {
                                    hbb_common::throttled_log!(
                                        std::time::Duration::from_secs(5),
                                        warn,
                                        "hq_scale: {reason}"
                                    );
                                }
                            }
                        }
                    })
                }
                None => Box::new(move |raw: quartz::Frame| store_frame(&f, raw)),
            };
            Backend::DisplayStream(
                quartz::Capturer::new(
                    display.0,
                    capture_w,
                    capture_h,
                    pixel_format,
                    config,
                    move |inner| handler(inner),
                )
                .map_err(|_| io::Error::from(io::ErrorKind::Other))?,
            )
        };

        perf::set_backend(match &inner {
            Backend::ScreenCaptureKit(_) => "sck",
            Backend::DisplayStream(_) => "legacy",
        });
        let nv12 = want_nv12;
        perf::set_pixfmt(if nv12 { "nv12" } else { "bgra" });
        let (width, height) = if scaled {
            (display.width(), display.height())
        } else {
            (inner.width(), inner.height())
        };
        Ok(Capturer {
            inner,
            frame,
            nv12,
            scale_failed,
            width,
            height,
            saved_raw_data: Vec::new(),
            excluded_window_ids_generation,
            compare: tuning.compare,
            zero_copy: tuning.zero_copy,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }
}

impl crate::TraitCapturer for Capturer {
    fn frame<'a>(&'a mut self, _timeout_ms: std::time::Duration) -> io::Result<Frame<'a>> {
        if self.scale_failed.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Other, "hq_scale failed"));
        }
        if let Backend::ScreenCaptureKit(capturer) = &self.inner {
            if let Some(error) = capturer.stream_error() {
                return Err(io::Error::new(io::ErrorKind::Other, error));
            }
            let (window_ids, generation) = quartz::excluded_window_ids();
            if generation != self.excluded_window_ids_generation {
                if let Err(err) = capturer.update_excluded_window_ids(&window_ids) {
                    hbb_common::throttled_log!(
                        std::time::Duration::from_secs(5),
                        warn,
                        "Failed to exclude screen frame windows from capture: {err}"
                    );
                }
                self.excluded_window_ids_generation = generation;
            }
        }
        match self.frame.0.try_lock() {
            Ok(mut handle) => {
                let mut frame = None;
                mem::swap(&mut frame, &mut handle);

                match frame {
                    Some(mut frame) => {
                        frame.lock();
                        if self.compare {
                            let start = Instant::now();
                            let equal =
                                crate::would_block_if_equal(&mut self.saved_raw_data, frame.inner());
                            perf::record(perf::Stage::Compare, start.elapsed());
                            equal?;
                        }
                        let start = Instant::now();
                        if self.nv12 {
                            if !frame.surface_to_nv12(self.height()) {
                                NV12_BROKEN.store(true, Ordering::Relaxed);
                                hbb_common::log::warn!(
                                    "Captured frame is not NV12, recreate capturer with BGRA"
                                );
                                return Err(io::Error::new(
                                    io::ErrorKind::Other,
                                    "unexpected captured pixel format",
                                ));
                            }
                        } else {
                            frame.surface_to_bgra(self.height(), self.zero_copy);
                        }
                        perf::record(perf::Stage::Copy, start.elapsed());
                        Ok(Frame::PixelBuffer(PixelBuffer {
                            source: PixelSource::Screen(frame),
                            width: self.width(),
                            height: self.height(),
                        }))
                    }

                    None => Err(io::ErrorKind::WouldBlock.into()),
                }
            }

            Err(TryLockError::WouldBlock) => Err(io::ErrorKind::WouldBlock.into()),

            Err(TryLockError::Poisoned(..)) => Err(io::ErrorKind::Other.into()),
        }
    }

    fn wait_frame(&mut self, timeout: Duration) {
        let (lock, cvar) = &*self.frame;
        let guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = cvar.wait_timeout_while(guard, timeout, |frame| frame.is_none());
    }
}

pub fn set_excluded_window_ids(window_ids: Vec<u32>) {
    quartz::set_excluded_window_ids(window_ids);
}

enum PixelSource<'a> {
    Screen(quartz::Frame),
    Bytes {
        data: &'a [u8],
        pixfmt: Pixfmt,
        stride: usize,
    },
}

pub struct PixelBuffer<'a> {
    source: PixelSource<'a>,
    width: usize,
    height: usize,
}

impl<'a> PixelBuffer<'a> {
    /// Wraps tightly packed data (e.g. RGBA from a camera).
    pub fn new(data: &'a [u8], pixfmt: Pixfmt, width: usize, height: usize) -> Self {
        let stride = width * pixfmt.bytes_per_pixel();
        PixelBuffer {
            source: PixelSource::Bytes {
                data,
                pixfmt,
                stride,
            },
            width,
            height,
        }
    }
}

impl<'a> PixelBuffer<'a> {
    /// The interleaved UV plane and its stride when the buffer is NV12.
    pub fn uv_plane(&self) -> Option<(&[u8], usize)> {
        match &self.source {
            PixelSource::Screen(frame) => frame.uv_plane(),
            PixelSource::Bytes { .. } => None,
        }
    }
}

impl<'a> crate::TraitPixelBuffer for PixelBuffer<'a> {
    fn data(&self) -> &[u8] {
        match &self.source {
            PixelSource::Screen(frame) => &**frame,
            PixelSource::Bytes { data, .. } => data,
        }
    }

    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn stride(&self) -> Vec<usize> {
        match &self.source {
            PixelSource::Screen(frame) => match frame.uv_plane() {
                Some((_, uv_stride)) => vec![frame.stride(), uv_stride],
                None => vec![frame.stride()],
            },
            PixelSource::Bytes { stride, .. } => vec![*stride],
        }
    }

    fn pixfmt(&self) -> Pixfmt {
        match &self.source {
            PixelSource::Screen(frame) if frame.is_nv12() => Pixfmt::NV12,
            PixelSource::Screen(_) => Pixfmt::BGRA,
            PixelSource::Bytes { pixfmt, .. } => *pixfmt,
        }
    }
}

pub struct Display(quartz::Display);

impl Display {
    pub fn primary() -> io::Result<Display> {
        Ok(Display(quartz::Display::primary()))
    }

    pub fn all() -> io::Result<Vec<Display>> {
        Ok(quartz::Display::online()
            .map_err(|_| io::Error::from(io::ErrorKind::Other))?
            .into_iter()
            .map(Display)
            .collect())
    }

    pub fn width(&self) -> usize {
        self.0.width()
    }

    pub fn height(&self) -> usize {
        self.0.height()
    }

    pub fn scale(&self) -> f64 {
        self.0.scale()
    }

    pub fn name(&self) -> String {
        self.0.id().to_string()
    }

    pub fn is_online(&self) -> bool {
        self.0.is_online()
    }

    pub fn origin(&self) -> (i32, i32) {
        let o = self.0.bounds().origin;
        (o.x as _, o.y as _)
    }

    pub fn is_primary(&self) -> bool {
        self.0.is_primary()
    }
}

#[cfg(test)]
mod tests {
    use super::uses_sck;
    use base::config::keys::OPTION_ALLOW_SCREEN_FRAME;
    use hbb_common::config::OVERWRITE_SETTINGS;

    #[test]
    fn screen_capture_kit_follows_tuning_or_screen_frame_opt_in() {
        let previous = OVERWRITE_SETTINGS
            .write()
            .unwrap()
            .remove(OPTION_ALLOW_SCREEN_FRAME);
        let actual = ["", "N", "Y"].map(|value| {
            OVERWRITE_SETTINGS
                .write()
                .unwrap()
                .insert(OPTION_ALLOW_SCREEN_FRAME.into(), value.into());
            (uses_sck(false), uses_sck(true))
        });
        let mut options = OVERWRITE_SETTINGS.write().unwrap();
        if let Some(value) = previous {
            options.insert(OPTION_ALLOW_SCREEN_FRAME.into(), value);
        } else {
            options.remove(OPTION_ALLOW_SCREEN_FRAME);
        }
        drop(options);
        let available = crate::quartz::SckCapturer::is_available();
        assert_eq!(
            actual,
            [
                (false, available),
                (false, available),
                (available, available)
            ]
        );
    }
}
