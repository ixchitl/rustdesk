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
}

const STAGE_COUNT: usize = 2;

static COUNTS: [AtomicU64; STAGE_COUNT] = [AtomicU64::new(0), AtomicU64::new(0)];
static SUM_US: [AtomicU64; STAGE_COUNT] = [AtomicU64::new(0), AtomicU64::new(0)];
static MAX_US: [AtomicU64; STAGE_COUNT] = [AtomicU64::new(0), AtomicU64::new(0)];
static BACKEND: Mutex<&'static str> = Mutex::new("default");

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tuning {
    pub sck: bool,
    pub retina: bool,
    pub compare: bool,
    pub zero_copy: bool,
    pub perf_log: bool,
    pub perf_interval_ms: u64,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            sck: true,
            retina: true,
            compare: false,
            zero_copy: true,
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
                "perf_log" => tuning.perf_log = flag,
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
    }
    cache.tuning.clone()
}

#[cfg(test)]
mod tests {
    use super::Tuning;

    #[test]
    fn parse_tuning() {
        let tuning = Tuning::parse(
            "capture = legacy\nretina=off # comment\ncompare = \"on\"\nzero_copy=no\nperf_interval_ms = 1000\n",
        );
        assert!(!tuning.sck);
        assert!(!tuning.retina);
        assert!(tuning.compare);
        assert!(!tuning.zero_copy);
        assert_eq!(tuning.perf_interval_ms, 1000);
        assert_eq!(Tuning::parse(""), Tuning::default());
    }
}
