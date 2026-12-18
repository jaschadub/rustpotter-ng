//! Runs rustpotter 3.0.2 (from crates.io) and rustpotter-ng on the same
//! audio with the same settings, and reports whether they find the same
//! wake words with the same scores, and how much time each one spends.
//!
//! Usage: rustpotter-compare <dir> [threshold]
//!
//! <dir>/wake/*.wav are the takes the wake word is built from (the first
//! three, sorted by name). Every other .wav under <dir> (positives/,
//! negatives/, any folder) is played through both detectors, one file at a
//! time. Audio must be 16 kHz mono 16-bit or float WAV.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const TAKES: usize = 3;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next().map(PathBuf::from) else {
        eprintln!("usage: rustpotter-compare <dir> [threshold]");
        std::process::exit(2);
    };
    let threshold: f32 = args
        .next()
        .map(|t| t.parse().expect("threshold"))
        .unwrap_or(0.5);

    let mut takes = wavs(&dir.join("wake"));
    takes.sort();
    takes.truncate(TAKES);
    assert!(
        !takes.is_empty(),
        "no takes in {}",
        dir.join("wake").display()
    );
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read dir").flatten() {
        let path = entry.path();
        if path.is_dir() && path.file_name().is_some_and(|n| n != "wake") {
            files.extend(wavs(&path));
        }
    }
    files.sort();

    let buffers: HashMap<String, Vec<u8>> = takes
        .iter()
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(p).unwrap(),
            )
        })
        .collect();

    let mut up = Upstream::new(&buffers, threshold);
    let mut ng = Ng::new(&buffers, threshold);

    let mut seconds = 0.0;
    let (mut up_hits, mut ng_hits) = (Vec::new(), Vec::new());
    let (mut up_time, mut ng_time) = (Duration::ZERO, Duration::ZERO);
    for file in &files {
        let audio = read(file);
        seconds += audio.len() as f64 / 16_000.0;
        let name = file
            .strip_prefix(&dir)
            .unwrap_or(file)
            .display()
            .to_string();
        let start = Instant::now();
        for hit in up.run(&audio) {
            up_hits.push((name.clone(), hit.0, hit.1));
        }
        up_time += start.elapsed();
        let start = Instant::now();
        for hit in ng.run(&audio) {
            ng_hits.push((name.clone(), hit.0, hit.1));
        }
        ng_time += start.elapsed();
    }

    let same = up_hits.len() == ng_hits.len()
        && up_hits
            .iter()
            .zip(&ng_hits)
            .all(|(a, b)| a.0 == b.0 && a.1 == b.1 && (a.2 - b.2).abs() < 1e-4);
    let largest = up_hits
        .iter()
        .zip(&ng_hits)
        .map(|(a, b)| (a.2 - b.2).abs())
        .fold(0.0f32, f32::max);

    println!(
        "Audio: {} files, {:.1} minutes. Takes: {}. Threshold: {threshold}.",
        files.len(),
        seconds / 60.0,
        takes.len()
    );
    println!();
    println!("| | rustpotter 3.0.2 | rustpotter-ng |");
    println!("|---|---|---|");
    println!("| Detections | {} | {} |", up_hits.len(), ng_hits.len());
    println!(
        "| Time per second of audio | {:.2} ms | {:.2} ms |",
        up_time.as_secs_f64() * 1000.0 / seconds,
        ng_time.as_secs_f64() * 1000.0 / seconds
    );
    println!(
        "| Share of one CPU core | {:.2}% | {:.2}% |",
        up_time.as_secs_f64() * 100.0 / seconds,
        ng_time.as_secs_f64() * 100.0 / seconds
    );
    println!();
    if same {
        println!("Same detections at the same frames; largest score difference {largest:.1e}.");
    } else {
        println!("DIFFERENT detections:");
        println!("  3.0.2: {up_hits:?}");
        println!("  ng:    {ng_hits:?}");
        std::process::exit(1);
    }
}

fn wavs(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|d| {
            d.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "wav"))
                .collect()
        })
        .unwrap_or_default()
}

fn read(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("wav");
    let spec = reader.spec();
    assert_eq!(
        (spec.sample_rate, spec.channels),
        (16_000, 1),
        "{} must be 16 kHz mono",
        path.display()
    );
    match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / scale)
                .collect()
        }
    }
}

/// The same settings AlwaysBot used with rustpotter 3.0.2.
macro_rules! detector {
    ($name:ident, $krate:ident, $build:ident $(, $features:expr)?) => {
        struct $name(::$krate::Rustpotter);
        impl $name {
            fn new(buffers: &HashMap<String, Vec<u8>>, threshold: f32) -> Self {
                use ::$krate::WakewordRefBuildFromBuffers;
                let mut config = ::$krate::RustpotterConfig::default();
                config.fmt.sample_rate = 16_000;
                config.fmt.channels = 1;
                config.fmt.sample_format = ::$krate::SampleFormat::F32;
                config.detector.threshold = threshold;
                config.detector.avg_threshold = threshold / 2.0;
                let mut detector = ::$krate::Rustpotter::new(&config).unwrap();
                let word = ::$krate::WakewordRef::$build(
                    "word".into(),
                    None,
                    None,
                    buffers.clone(),
                    16,
                    $($features)?
                )
                .unwrap();
                detector.add_wakeword_ref("word", word).unwrap();
                Self(detector)
            }
            /// (frame index, score) of every detection in the file.
            fn run(&mut self, audio: &[f32]) -> Vec<(usize, f32)> {
                self.0.reset();
                let frame = self.0.get_samples_per_frame();
                let mut hits = Vec::new();
                for (i, chunk) in audio.chunks_exact(frame).enumerate() {
                    if let Some(hit) = self.0.process_samples(chunk.to_vec()) {
                        hits.push((i, hit.score));
                    }
                }
                hits
            }
        }
    };
}
detector!(Upstream, upstream, new_from_sample_buffers);
// The classic feature set, which is what rustpotter 3.0.2 computes.
detector!(
    Ng,
    ng,
    new_from_sample_buffers_with_features,
    ::ng::FEATURES_CLASSIC
);
