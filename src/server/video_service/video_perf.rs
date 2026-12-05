use super::VIDEO_QOS;
use hbb_common::{log, serde_json::json};
use std::{
    cell::Cell,
    time::{Duration, Instant},
};

thread_local! {
    static ENCODED_BYTES: Cell<u64> = Cell::new(0);
}

pub(super) fn add_encoded_bytes(bytes: u64) {
    ENCODED_BYTES.with(|cell| cell.set(cell.get() + bytes));
}

fn take_encoded_bytes() -> u64 {
    ENCODED_BYTES.with(|cell| cell.replace(0))
}

#[derive(Default)]
struct Samples(Vec<f64>);

impl Samples {
    fn push(&mut self, elapsed: Duration) {
        self.0.push(elapsed.as_secs_f64() * 1000.);
    }

    fn take(&mut self) -> hbb_common::serde_json::Value {
        let mut values = std::mem::take(&mut self.0);
        if values.is_empty() {
            return json!({"n": 0});
        }
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = values.len();
        let avg = values.iter().sum::<f64>() / n as f64;
        let p95 = values[((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1)];
        json!({
            "n": n,
            "avg": round2(avg),
            "p95": round2(p95),
            "max": round2(values[n - 1]),
        })
    }
}

fn round2(value: f64) -> f64 {
    (value * 100.).round() / 100.
}

fn stage_json(stat: scrap::perf::StageStat) -> hbb_common::serde_json::Value {
    json!({
        "n": stat.count,
        "avg": round2(stat.avg_ms),
        "max": round2(stat.max_ms),
    })
}

pub(super) struct VideoPerf {
    tuning: scrap::perf::Tuning,
    enabled: bool,
    interval: Duration,
    window_start: Instant,
    name: String,
    width: usize,
    height: usize,
    codec: String,
    hardware: bool,
    capture: Samples,
    convert: Samples,
    encode: Samples,
    wait: Samples,
    work: Samples,
    iteration: Samples,
    frames_captured: u64,
    frames_sent: u64,
    would_block: u64,
    repeats: u64,
}

impl VideoPerf {
    pub(super) fn new(
        name: String,
        width: usize,
        height: usize,
        codec: String,
        hardware: bool,
    ) -> Self {
        let tuning = scrap::perf::tuning();
        if tuning.perf_log {
            log::info!(
                "[perf-start] {}",
                json!({
                    "name": name,
                    "w": width,
                    "h": height,
                    "codec": codec,
                    "hw": hardware,
                    "backend": scrap::perf::backend(),
                    "tuning": format!("{:?}", tuning),
                    "tuning_file": scrap::perf::tuning_path().to_string_lossy(),
                })
            );
        }
        scrap::perf::take(scrap::perf::Stage::Compare);
        scrap::perf::take(scrap::perf::Stage::Copy);
        scrap::perf::take(scrap::perf::Stage::Scale);
        scrap::perf::take(scrap::perf::Stage::InputQueue);
        scrap::perf::take(scrap::perf::Stage::InputPost);
        scrap::perf::take(scrap::perf::Stage::InputToCapture);
        scrap::perf::take(scrap::perf::Stage::InputToSend);
        scrap::perf::take_coalesced();
        take_encoded_bytes();
        VideoPerf {
            tuning: tuning.clone(),
            enabled: tuning.perf_log,
            interval: Duration::from_millis(tuning.perf_interval_ms),
            window_start: Instant::now(),
            name,
            width,
            height,
            codec,
            hardware,
            capture: Default::default(),
            convert: Default::default(),
            encode: Default::default(),
            wait: Default::default(),
            work: Default::default(),
            iteration: Default::default(),
            frames_captured: 0,
            frames_sent: 0,
            would_block: 0,
            repeats: 0,
        }
    }

    // Capture options apply when the capturer is created; retina applies on the next connection.
    pub(super) fn tuning_changed(&self) -> bool {
        let current = scrap::perf::tuning();
        current.sck != self.tuning.sck
            || current.compare != self.tuning.compare
            || current.zero_copy != self.tuning.zero_copy
            || current.perf_log != self.tuning.perf_log
            || current.perf_interval_ms != self.tuning.perf_interval_ms
    }

    pub(super) fn on_capture(&mut self, elapsed: Duration, got_frame: bool) {
        if !self.enabled {
            return;
        }
        self.capture.push(elapsed);
        if got_frame {
            self.frames_captured += 1;
        } else {
            self.would_block += 1;
        }
    }

    pub(super) fn on_convert(&mut self, elapsed: Duration) {
        if self.enabled {
            self.convert.push(elapsed);
        }
    }

    pub(super) fn on_encode(&mut self, elapsed: Duration, sent: bool, repeat: bool) {
        if !self.enabled {
            return;
        }
        self.encode.push(elapsed);
        if sent {
            self.frames_sent += 1;
        }
        if repeat {
            self.repeats += 1;
        }
    }

    pub(super) fn on_wait(&mut self, elapsed: Duration) {
        if self.enabled {
            self.wait.push(elapsed);
        }
    }

    pub(super) fn on_iteration(&mut self, work: Duration, total: Duration, spf: Duration) {
        if !self.enabled {
            return;
        }
        self.work.push(work);
        self.iteration.push(total);
        let window = self.window_start.elapsed();
        if window < self.interval {
            return;
        }
        let secs = window.as_secs_f64().max(0.001);
        let bytes = take_encoded_bytes();
        let qos = VIDEO_QOS.lock().unwrap().perf_snapshot();
        log::info!(
            "[perf] {}",
            json!({
                "name": self.name,
                "w": self.width,
                "h": self.height,
                "codec": self.codec,
                "hw": self.hardware,
                "backend": scrap::perf::backend(),
                "pixfmt": scrap::perf::pixfmt(),
                "target_fps": round2(1. / spf.as_secs_f64().max(0.0001)),
                "fps_captured": round2(self.frames_captured as f64 / secs),
                "fps_sent": round2(self.frames_sent as f64 / secs),
                "would_block_ps": round2(self.would_block as f64 / secs),
                "repeat_ps": round2(self.repeats as f64 / secs),
                "kbps": round2(bytes as f64 * 8. / 1000. / secs),
                "ms": {
                    "capture": self.capture.take(),
                    "convert": self.convert.take(),
                    "encode": self.encode.take(),
                    "wait": self.wait.take(),
                    "work": self.work.take(),
                    "loop": self.iteration.take(),
                    "compare": stage_json(scrap::perf::take(scrap::perf::Stage::Compare)),
                    "copy": stage_json(scrap::perf::take(scrap::perf::Stage::Copy)),
                    "scale": stage_json(scrap::perf::take(scrap::perf::Stage::Scale)),
                },
                "input": {
                    "queue": stage_json(scrap::perf::take(scrap::perf::Stage::InputQueue)),
                    "post": stage_json(scrap::perf::take(scrap::perf::Stage::InputPost)),
                    "to_capture": stage_json(scrap::perf::take(scrap::perf::Stage::InputToCapture)),
                    "to_send": stage_json(scrap::perf::take(scrap::perf::Stage::InputToSend)),
                    "coalesced": scrap::perf::take_coalesced(),
                },
                "qos": qos,
            })
        );
        self.window_start = Instant::now();
        self.frames_captured = 0;
        self.frames_sent = 0;
        self.would_block = 0;
        self.repeats = 0;
    }
}
