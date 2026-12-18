//! Measures how many wake words rustpotter-ng finds at a fixed number of
//! false wakes, for each feature set, across a range of thresholds.
//!
//! Usage: accuracy <dir> [takes]
//!
//! <dir>/wake/*.wav are the takes (the first `takes`, default 5, sorted by
//! name). <dir>/positives/*.wav each hold the wake word once; every other
//! folder holds audio without it. Audio must be 16 kHz mono WAV. The
//! layout is what compare/synthetic_set.py writes.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use ng::{
    FEATURES_CLASSIC, FEATURES_CURRENT, Rustpotter, RustpotterConfig, SampleFormat, WakewordRef,
    WakewordRefBuildFromBuffers,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next().map(PathBuf::from) else {
        eprintln!("usage: accuracy <dir> [takes]");
        std::process::exit(2);
    };
    let take_count: usize = args.next().map(|t| t.parse().expect("takes")).unwrap_or(5);
    let mut takes = wavs(&dir.join("wake"));
    takes.truncate(take_count);
    assert!(
        !takes.is_empty(),
        "no takes in {}",
        dir.join("wake").display()
    );
    let buffers: HashMap<String, Vec<u8>> = takes
        .iter()
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(p).unwrap(),
            )
        })
        .collect();
    let positives: Vec<Vec<f32>> = wavs(&dir.join("positives"))
        .iter()
        .map(|p| read(p))
        .collect();
    let mut negatives = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read dir").flatten() {
        let path = entry.path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() && name != "wake" && name != "positives" {
            negatives.extend(wavs(&path).iter().map(|p| read(p)));
        }
    }
    let hours = negatives.iter().map(|a| a.len()).sum::<usize>() as f64 / 16_000.0 / 3600.0;
    let (positives, negatives) = (Arc::new(positives), Arc::new(negatives));
    println!(
        "Takes: {}. Wake words: {}. Audio without the wake word: {:.0} minutes.",
        takes.len(),
        positives.len(),
        hours * 60.0
    );
    println!();
    println!("Wake words found with at most N false wakes (threshold used in brackets):");
    println!();
    println!("| Feature set | 0 false wakes | 1 | 3 | Time per second of audio |");
    println!("|---|---|---|---|---|");
    for (label, features) in [
        ("classic (3.x)", FEATURES_CLASSIC),
        ("current", FEATURES_CURRENT),
    ] {
        let reference = WakewordRef::new_from_sample_buffers_with_features(
            "word".into(),
            None,
            None,
            buffers.clone(),
            16,
            features,
        )
        .unwrap();
        let thresholds: Vec<f32> = (35..=70).map(|t| t as f32 / 100.0).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut rows: Vec<(f32, usize, usize, f64)> = Vec::new();
        for chunk in thresholds.chunks(threads) {
            let handles: Vec<_> = chunk
                .iter()
                .map(|&threshold| {
                    let (reference, positives, negatives) =
                        (reference.clone(), positives.clone(), negatives.clone());
                    std::thread::spawn(move || {
                        let mut detector = detector(reference, threshold);
                        let start = Instant::now();
                        let found = positives
                            .iter()
                            .filter(|a| detections(&mut detector, a) > 0)
                            .count();
                        let false_wakes: usize =
                            negatives.iter().map(|a| detections(&mut detector, a)).sum();
                        let seconds: usize =
                            positives.iter().chain(negatives.iter()).map(Vec::len).sum();
                        let ms =
                            start.elapsed().as_secs_f64() * 1000.0 / (seconds as f64 / 16_000.0);
                        (threshold, found, false_wakes, ms)
                    })
                })
                .collect();
            rows.extend(handles.into_iter().map(|h| h.join().unwrap()));
        }
        let best = |limit: usize| {
            rows.iter()
                .filter(|r| r.2 <= limit)
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.total_cmp(&a.0)))
                .map_or("none".to_string(), |r| format!("{} ({:.2})", r.1, r.0))
        };
        // Time at the threshold that is best with no false wakes.
        let time = rows
            .iter()
            .filter(|r| r.2 == 0)
            .max_by(|a, b| a.1.cmp(&b.1).then(b.0.total_cmp(&a.0)))
            .map_or(f64::NAN, |r| r.3);
        println!(
            "| {label} | {} | {} | {} | {time:.2} ms |",
            best(0),
            best(1),
            best(3)
        );
    }
    println!();
    println!(
        "Times come from runs in parallel threads, so compare them with each other, not with the compare tool."
    );
}

fn detector(reference: WakewordRef, threshold: f32) -> Rustpotter {
    let mut config = RustpotterConfig::default();
    config.fmt.sample_rate = 16_000;
    config.fmt.channels = 1;
    config.fmt.sample_format = SampleFormat::F32;
    config.detector.threshold = threshold;
    config.detector.avg_threshold = threshold / 2.0;
    let mut detector = Rustpotter::new(&config).unwrap();
    detector.add_wakeword_ref("word", reference).unwrap();
    detector
}

fn detections(detector: &mut Rustpotter, audio: &[f32]) -> usize {
    detector.reset();
    let frame = detector.get_samples_per_frame();
    audio
        .chunks_exact(frame)
        .filter(|chunk| detector.process_samples(chunk.to_vec()).is_some())
        .count()
}

fn wavs(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|d| {
            d.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "wav"))
                .collect()
        })
        .unwrap_or_default();
    found.sort();
    found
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
