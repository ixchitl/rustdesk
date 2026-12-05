use crate::{perf, quartz, Frame, Pixfmt};
use std::sync::{Arc, Mutex, TryLockError};
use std::{io, mem, time::Instant};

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
    frame: Arc<Mutex<Option<quartz::Frame>>>,
    saved_raw_data: Vec<u8>, // for faster compare and copy
    excluded_window_ids_generation: u64,
    compare: bool,
    zero_copy: bool,
}

impl Capturer {
    pub fn new(display: Display) -> io::Result<Capturer> {
        let frame = Arc::new(Mutex::new(None));
        let tuning = perf::tuning();

        let (excluded_window_ids, excluded_window_ids_generation) = quartz::excluded_window_ids();
        let inner = if uses_sck(tuning.sck) {
            let f = frame.clone();
            match quartz::SckCapturer::new(
                display.0,
                display.width(),
                display.height(),
                quartz::PixelFormat::Argb8888,
                false,
                &excluded_window_ids,
                move |inner| {
                    *f.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(inner);
                },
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
                            quartz::PixelFormat::Argb8888,
                            Default::default(),
                            move |inner| {
                                if let Ok(mut f) = f.lock() {
                                    *f = Some(inner);
                                }
                            },
                        )
                        .map_err(|_| io::Error::from(io::ErrorKind::Other))?,
                    )
                }
            }
        } else {
            let f = frame.clone();
            Backend::DisplayStream(
                quartz::Capturer::new(
                    display.0,
                    display.width(),
                    display.height(),
                    quartz::PixelFormat::Argb8888,
                    Default::default(),
                    move |inner| {
                        if let Ok(mut f) = f.lock() {
                            *f = Some(inner);
                        }
                    },
                )
                .map_err(|_| io::Error::from(io::ErrorKind::Other))?,
            )
        };

        perf::set_backend(match &inner {
            Backend::ScreenCaptureKit(_) => "sck",
            Backend::DisplayStream(_) => "legacy",
        });
        Ok(Capturer {
            inner,
            frame,
            saved_raw_data: Vec::new(),
            excluded_window_ids_generation,
            compare: tuning.compare,
            zero_copy: tuning.zero_copy,
        })
    }

    pub fn width(&self) -> usize {
        self.inner.width()
    }

    pub fn height(&self) -> usize {
        self.inner.height()
    }
}

impl crate::TraitCapturer for Capturer {
    fn frame<'a>(&'a mut self, _timeout_ms: std::time::Duration) -> io::Result<Frame<'a>> {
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
        match self.frame.try_lock() {
            Ok(mut handle) => {
                let mut frame = None;
                mem::swap(&mut frame, &mut handle);

                match frame {
                    Some(mut frame) => {
                        if self.compare {
                            let start = Instant::now();
                            let equal =
                                crate::would_block_if_equal(&mut self.saved_raw_data, frame.inner());
                            perf::record(perf::Stage::Compare, start.elapsed());
                            equal?;
                        }
                        let start = Instant::now();
                        frame.surface_to_bgra(self.height(), self.zero_copy);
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
            PixelSource::Screen(frame) => vec![frame.stride()],
            PixelSource::Bytes { stride, .. } => vec![*stride],
        }
    }

    fn pixfmt(&self) -> Pixfmt {
        match &self.source {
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
