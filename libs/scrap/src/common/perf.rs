use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant, SystemTime},
};

pub const TUNING_FILE: &str = "RustDesk_perf.toml";

#[derive(Debug, Clone, Copy)]
pub enum Stage {
    Compare = 0,
    Copy = 1,
    /// Input received by the connection until it starts running on the main queue.
    InputQueue = 2,
    /// Time spent injecting one input event (CGEventPost on macOS).
    InputPost = 3,
    /// Injected input until the next newly captured frame.
    InputToCapture = 4,
    /// Injected input until that frame has been encoded and handed to the connections.
    InputToSend = 5,
    /// GPU downscale of a captured frame (macOS hq_scale).
    Scale = 6,
}

const STAGE_COUNT: usize = 7;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static COUNTS: [AtomicU64; STAGE_COUNT] = [ZERO; STAGE_COUNT];
static SUM_US: [AtomicU64; STAGE_COUNT] = [ZERO; STAGE_COUNT];
static MAX_US: [AtomicU64; STAGE_COUNT] = [ZERO; STAGE_COUNT];
static BACKEND: Mutex<&'static str> = Mutex::new("default");
static PIXFMT: Mutex<&'static str> = Mutex::new("bgra");
static COALESCED: AtomicU64 = AtomicU64::new(0);
/// Microseconds since `EPOCH` of the latest injected input not yet seen on screen, 0 if none.
static PENDING_INPUT_US: AtomicU64 = AtomicU64::new(0);
/// Same input, kept until the frame captured after it has been sent.
static CAPTURED_INPUT_US: AtomicU64 = AtomicU64::new(0);

lazy_static::lazy_static! {
    static ref EPOCH: Instant = Instant::now();
}

fn now_us() -> u64 {
    EPOCH.elapsed().as_micros() as u64 + 1
}

pub fn set_pixfmt(name: &'static str) {
    *PIXFMT.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = name;
}

pub fn pixfmt() -> &'static str {
    *PIXFMT.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn add_coalesced(n: u64) {
    COALESCED.fetch_add(n, Ordering::Relaxed);
}

pub fn take_coalesced() -> u64 {
    COALESCED.swap(0, Ordering::Relaxed)
}

/// Called after an input event has been injected. Only the first input since the
/// last captured frame is kept, which measures the worst case of that frame.
pub fn mark_input() {
    let _ = PENDING_INPUT_US.compare_exchange(0, now_us(), Ordering::AcqRel, Ordering::Relaxed);
}

/// Called when a new frame has been captured.
pub fn on_new_frame_captured() {
    let at = PENDING_INPUT_US.swap(0, Ordering::AcqRel);
    if at > 0 {
        let now = now_us();
        record(Stage::InputToCapture, Duration::from_micros(now.saturating_sub(at)));
        CAPTURED_INPUT_US.store(at, Ordering::Release);
    }
}

/// Called when the frame captured after an input has been sent.
pub fn on_new_frame_sent() {
    let at = CAPTURED_INPUT_US.swap(0, Ordering::AcqRel);
    if at > 0 {
        record(Stage::InputToSend, Duration::from_micros(now_us().saturating_sub(at)));
    }
}

pub fn set_backend(name: &'static str) {
    *BACKEND.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = name;
}

pub fn backend() -> &'static str {
    *BACKEND.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StageStat {
    pub count: u64,
    pub avg_ms: f64,
    pub max_ms: f64,
}

pub fn record(stage: Stage, elapsed: Duration) {
    let index = stage as usize;
    let micros = elapsed.as_micros() as u64;
    COUNTS[index].fetch_add(1, Ordering::Relaxed);
    SUM_US[index].fetch_add(micros, Ordering::Relaxed);
    MAX_US[index].fetch_max(micros, Ordering::Relaxed);
}

pub fn take(stage: Stage) -> StageStat {
    let index = stage as usize;
    let count = COUNTS[index].swap(0, Ordering::Relaxed);
    let sum = SUM_US[index].swap(0, Ordering::Relaxed);
    let max = MAX_US[index].swap(0, Ordering::Relaxed);
    StageStat {
        count,
        avg_ms: if count > 0 {
            sum as f64 / count as f64 / 1000.
        } else {
            0.
        },
        max_ms: max as f64 / 1000.,
    }
}

/// How long the VideoToolbox encoder waits for the packet of the frame just submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VtWait {
    /// Fully pipelined: the packet is collected on a later encode call.
    Off,
    /// Always wait. Serializes encoding and caps 4K HEVC at about 47 fps.
    /// hwcodec stops waiting when packets are not emitted per frame.
    On,
    /// Wait only for frames that follow an idle gap (typing, small edits), so a lone
    /// change is sent as soon as it is encoded, while busy screens stay pipelined.
    Auto,
}

impl VtWait {
    fn env_value(self) -> &'static str {
        match self {
            VtWait::Off => "0",
            VtWait::On => "1",
            VtWait::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tuning {
    pub sck: bool,
    pub retina: bool,
    pub compare: bool,
    pub zero_copy: bool,
    pub nv12: bool,
    pub event_wait: bool,
    pub smart_repeat: bool,
    pub coalesce_mouse: bool,
    pub key_spacing: bool,
    pub lan_fps: bool,
    /// Wait for the VideoToolbox packet of the current frame (hwcodec `HWCODEC_VT_WAIT`).
    pub vt_wait: VtWait,
    /// VideoToolbox low-latency rate control (hwcodec `HWCODEC_VT_LOW_LATENCY`).
    pub vt_low_latency: bool,
    /// Upper bound of the captured height in pixels when retina is on, 0 = backing size.
    pub max_height: u32,
    /// With max_height below the backing size: capture at backing size and downscale on the
    /// GPU with Lanczos (sharper text) instead of letting CGDisplayStream scale.
    pub hq_scale: bool,
    /// hq_scale engine: VTPixelTransferSession (`vt`, default) or MPS Lanczos (`mps`).
    pub hq_scale_vt: bool,
    /// Cap on the hq_scale capture stream in frames per second, 0 = display refresh rate.
    pub hq_fps: u32,
    pub perf_log: bool,
    pub perf_interval_ms: u64,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            sck: false,
            retina: true,
            compare: false,
            zero_copy: true,
            nv12: true,
            event_wait: true,
            smart_repeat: false,
            coalesce_mouse: true,
            key_spacing: true,
            lan_fps: true,
            vt_wait: VtWait::Auto,
            vt_low_latency: true,
            max_height: 0,
            hq_scale: true,
            hq_scale_vt: true,
            hq_fps: 0,
            perf_log: true,
            perf_interval_ms: 2000,
        }
    }
}

impl Tuning {
    fn parse(content: &str) -> Self {
        let mut tuning = Tuning::default();
        for line in content.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim();
            let value = value.trim().trim_matches('"').trim_matches('\'').to_lowercase();
            let flag = matches!(value.as_str(), "on" | "true" | "yes" | "1" | "y");
            match key {
                "capture" => tuning.sck = value != "legacy",
                "retina" => tuning.retina = flag,
                "compare" => tuning.compare = flag,
                "zero_copy" => tuning.zero_copy = flag,
                "nv12" => tuning.nv12 = flag,
                "event_wait" => tuning.event_wait = flag,
                "smart_repeat" => tuning.smart_repeat = flag,
                "coalesce_mouse" => tuning.coalesce_mouse = flag,
                "key_spacing" => tuning.key_spacing = flag,
                "lan_fps" => tuning.lan_fps = flag,
                "vt_wait" => {
                    tuning.vt_wait = if value == "auto" {
                        VtWait::Auto
                    } else if flag {
                        VtWait::On
                    } else {
                        VtWait::Off
                    }
                }
                "perf_log" => tuning.perf_log = flag,
                "vt_low_latency" => tuning.vt_low_latency = flag,
                "hq_scale" => tuning.hq_scale = flag,
                "hq_scale_impl" => tuning.hq_scale_vt = value != "mps",
                "hq_fps" => {
                    if let Ok(fps) = value.parse::<u32>() {
                        tuning.hq_fps = fps;
                    }
                }
                "max_height" => {
                    if let Ok(height) = value.parse::<u32>() {
                        tuning.max_height = height;
                    }
                }
                "perf_interval_ms" => {
                    if let Ok(ms) = value.parse::<u64>() {
                        tuning.perf_interval_ms = ms.clamp(200, 60_000);
                    }
                }
                _ => {}
            }
        }
        tuning
    }

    pub fn capture_name(&self) -> &'static str {
        if self.sck {
            "sck"
        } else {
            "legacy"
        }
    }
}

struct TuningCache {
    checked_at: Option<Instant>,
    modified: Option<SystemTime>,
    tuning: Tuning,
}

lazy_static::lazy_static! {
    static ref TUNING: Mutex<TuningCache> = Mutex::new(TuningCache {
        checked_at: None,
        modified: None,
        tuning: Tuning::default(),
    });
}

pub fn tuning_path() -> PathBuf {
    hbb_common::config::Config::path(TUNING_FILE)
}

pub fn tuning() -> Tuning {
    let mut cache = TUNING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if cache
        .checked_at
        .map(|at| at.elapsed() < Duration::from_millis(500))
        .unwrap_or(false)
    {
        return cache.tuning.clone();
    }
    cache.checked_at = Some(Instant::now());
    let path = tuning_path();
    let modified = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    if modified != cache.modified {
        cache.modified = modified;
        cache.tuning = match std::fs::read_to_string(&path) {
            Ok(content) => Tuning::parse(&content),
            Err(_) => Tuning::default(),
        };
        hbb_common::log::info!("[perf-tuning] {:?} from {:?}", cache.tuning, path);
        std::env::set_var("HWCODEC_VT_WAIT", cache.tuning.vt_wait.env_value());
        std::env::set_var(
            "HWCODEC_VT_LOW_LATENCY",
            if cache.tuning.vt_low_latency { "1" } else { "0" },
        );
    }
    cache.tuning.clone()
}

#[cfg(test)]
mod tests {
    use super::{Tuning, VtWait};

    #[test]
    fn parse_tuning() {
        let tuning = Tuning::parse(
            "capture = legacy\nretina=off # comment\ncompare = \"on\"\nzero_copy=no\nnv12=off\nevent_wait=0\nperf_interval_ms = 1000\n",
        );
        assert!(!tuning.sck);
        assert!(!tuning.retina);
        assert!(tuning.compare);
        assert!(!tuning.zero_copy);
        assert!(!tuning.nv12);
        assert!(!tuning.event_wait);
        assert!(!tuning.smart_repeat);
        assert!(Tuning::parse("capture = sck").sck);
        assert!(Tuning::parse("smart_repeat = on").smart_repeat);
        assert_eq!(tuning.perf_interval_ms, 1000);
        assert_eq!(tuning.vt_wait, VtWait::Auto);
        assert_eq!(Tuning::parse("vt_wait = on").vt_wait, VtWait::On);
        assert_eq!(Tuning::parse("vt_wait=off").vt_wait, VtWait::Off);
        assert_eq!(Tuning::parse("vt_wait=auto").vt_wait, VtWait::Auto);
        assert!(tuning.vt_low_latency);
        assert!(!Tuning::parse("vt_low_latency = off").vt_low_latency);
        assert_eq!(tuning.max_height, 0);
        assert_eq!(Tuning::parse("max_height = 1440").max_height, 1440);
        assert_eq!(Tuning::parse("max_height = abc").max_height, 0);
        assert!(tuning.hq_scale);
        assert!(!Tuning::parse("hq_scale = off").hq_scale);
        assert!(tuning.hq_scale_vt);
        assert!(!Tuning::parse("hq_scale_impl = mps").hq_scale_vt);
        assert!(Tuning::parse("hq_scale_impl = vt").hq_scale_vt);
        assert_eq!(tuning.hq_fps, 0);
        assert_eq!(Tuning::parse("hq_fps = 120").hq_fps, 120);
        assert_eq!(Tuning::parse(""), Tuning::default());
    }
}
