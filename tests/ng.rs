//! Tests for what rustpotter-ng adds: the voice gate and calibration.
use rustpotter_ng::{
    FEATURES_CLASSIC, FEATURES_CURRENT, Rustpotter, RustpotterConfig, SampleFormat, WakewordLoad,
    WakewordRef, WakewordRefBuildFromFiles, WakewordSave, best_score, build_reference, calibrate,
};

fn resource(name: &str) -> String {
    format!("{}/tests/resources/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// A recording as mono 16 kHz floats.
fn load(name: &str) -> Vec<f32> {
    let reader = hound::WavReader::open(resource(name)).unwrap();
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.into_samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => reader
            .into_samples::<i32>()
            .map(|s| s.unwrap() as f32 / (1 << (spec.bits_per_sample - 1)) as f32)
            .collect(),
    };
    let mono: Vec<f32> = samples
        .chunks(spec.channels as usize)
        .map(|c| c[0])
        .collect();
    match spec.sample_rate {
        16000 => mono,
        // The real recordings are 48 kHz: average each three samples.
        48000 => mono
            .chunks_exact(3)
            .map(|c| c.iter().sum::<f32>() / 3.0)
            .collect(),
        rate => panic!("{name}: {rate} Hz"),
    }
}

fn detector() -> Rustpotter {
    let mut config = RustpotterConfig::default();
    config.fmt.sample_rate = 16000;
    config.fmt.channels = 1;
    config.fmt.sample_format = SampleFormat::F32;
    let mut detector = Rustpotter::new(&config).unwrap();
    detector
        .add_wakeword_from_file("w", &resource("oye_casa_g.rpw"))
        .unwrap();
    detector
}

/// Two takes of the word with quiet around them.
fn two_words() -> Vec<f32> {
    let quiet = vec![0.0f32; 16000 * 2];
    let mut audio = quiet.clone();
    audio.extend(load("oye_casa_g_1.wav"));
    audio.extend(&quiet);
    audio.extend(load("oye_casa_g_2.wav"));
    audio.extend(&quiet);
    audio
}

fn count(detector: &mut Rustpotter, audio: &[f32], gate: impl Fn(usize) -> Option<bool>) -> usize {
    let frame = detector.get_samples_per_frame();
    audio
        .chunks_exact(frame)
        .enumerate()
        .filter(|(i, chunk)| {
            detector.set_voice_gate(gate(i * frame));
            detector.process_samples(chunk.to_vec()).is_some()
        })
        .count()
}

#[test]
fn an_open_gate_finds_what_no_gate_finds() {
    let audio = two_words();
    let ungated = count(&mut detector(), &audio, |_| None);
    let open = count(&mut detector(), &audio, |_| Some(true));
    assert_eq!(ungated, 2);
    assert_eq!(open, ungated);
}

#[test]
fn a_closed_gate_compares_nothing() {
    assert_eq!(count(&mut detector(), &two_words(), |_| Some(false)), 0);
}

#[test]
fn a_gate_open_only_around_the_words_still_finds_them() {
    let audio = two_words();
    let word = load("oye_casa_g_1.wav").len();
    let second_start = 32000 + word + 32000;
    let near = |at: usize, start: usize, len: usize| at + 4800 >= start && at < start + len + 16000;
    let found = count(&mut detector(), &audio, |at| {
        Some(near(at, 32000, word) || near(at, second_start, load("oye_casa_g_2.wav").len()))
    });
    assert_eq!(found, 2);
}

#[test]
fn calibration_on_real_recordings_separates_the_word_from_other_speech() {
    let takes: Vec<Vec<f32>> = (1..=6)
        .map(|i| load(&format!("oye_casa_real_{i}.wav")))
        .collect();
    let found = calibrate(&takes, &[], 16).unwrap();
    assert_eq!(found.held_out.len(), 6);
    assert!(
        found.threshold >= 0.35 && found.threshold <= 0.8,
        "{found:?}"
    );
    assert!(
        found.held_out[found.held_out.len() / 2] > found.threshold,
        "{found:?}"
    );
}

#[test]
fn a_reference_built_from_buffers_matches_its_own_takes() {
    let takes: Vec<Vec<f32>> = (1..=5)
        .map(|i| load(&format!("oye_casa_g_{i}.wav")))
        .collect();
    let reference = build_reference("w", &takes, 16).unwrap();
    let from_files = WakewordRef::new_from_sample_files(
        "w".into(),
        None,
        None,
        (1..=5)
            .map(|i| resource(&format!("oye_casa_g_{i}.wav")))
            .collect(),
        16,
    )
    .unwrap();
    let mine = best_score(&reference, &takes[0]).unwrap();
    let theirs = best_score(&from_files, &takes[0]).unwrap();
    assert!(mine > 0.5 && theirs > 0.5, "{mine} {theirs}");
}

#[test]
fn a_detection_says_how_much_audio_came_after_the_word() {
    let mut detector = detector();
    let word = load("oye_casa_g_1.wav");
    let mut audio = vec![0.0f32; 32000];
    audio.extend(&word);
    let word_end = audio.len();
    audio.extend(vec![0.0f32; 32000]);
    let frame = detector.get_samples_per_frame();
    assert!(detector.wakeword_samples() > 8000);
    for (i, chunk) in audio.chunks_exact(frame).enumerate() {
        if let Some(found) = detector.process_samples(chunk.to_vec()) {
            let now = (i + 1) * frame;
            let end = now - found.samples_after;
            // The reported end of the word is within a quarter second of
            // where the recording ends (it has a little quiet at its end).
            assert!(
                end + 4000 >= word_end && end <= word_end + 4000,
                "{end} vs {word_end}"
            );
            return;
        }
    }
    panic!("not detected");
}

#[test]
fn reference_files_from_before_feature_sets_read_as_classic_and_still_detect() {
    let old = WakewordRef::load_from_file(&resource("oye_casa_g.rpw")).unwrap();
    assert_eq!(old.features, FEATURES_CLASSIC);
    assert!(!old.has_current_features());
    let mut detector = detector();
    assert_eq!(count(&mut detector, &two_words(), |_| None), 2);
}

#[test]
fn new_references_use_the_current_features_and_keep_them_when_saved() {
    let takes: Vec<Vec<f32>> = (1..=5)
        .map(|i| load(&format!("oye_casa_g_{i}.wav")))
        .collect();
    let reference = build_reference("w", &takes, 16).unwrap();
    assert_eq!(reference.features, FEATURES_CURRENT);
    let bytes = reference.save_to_buffer().unwrap();
    let again = WakewordRef::load_from_buffer(&bytes).unwrap();
    assert!(again.has_current_features());
    assert!(best_score(&again, &takes[1]).unwrap() > 0.5);
}

#[test]
fn feature_sets_are_not_mixed_in_one_detector() {
    let takes: Vec<Vec<f32>> = (1..=5)
        .map(|i| load(&format!("oye_casa_g_{i}.wav")))
        .collect();
    let mut detector = detector();
    let current = build_reference("w2", &takes, 16).unwrap();
    assert!(detector.add_wakeword_ref("w2", current).is_err());
    let mut newer = build_reference("w3", &takes, 16).unwrap();
    newer.features = FEATURES_CURRENT + 1;
    assert!(
        Rustpotter::new(&RustpotterConfig::default())
            .unwrap()
            .add_wakeword_ref("w3", newer)
            .is_err()
    );
}

#[test]
fn the_current_features_separate_the_real_takes_from_a_near_miss() {
    // Leave one take out, build from the rest, and compare the held-out
    // take with "ok casa", a near miss, under both feature sets.
    let takes: Vec<Vec<f32>> = (1..=6)
        .map(|i| load(&format!("oye_casa_real_{i}.wav")))
        .collect();
    let near_miss = load("ok_casa.wav");
    let worst_margin = |features: u8| {
        (0..takes.len())
            .map(|out| {
                let rest: Vec<Vec<f32>> = takes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != out)
                    .map(|(_, t)| t.clone())
                    .collect();
                let mut reference = build_reference("w", &rest, 16).unwrap();
                if features == FEATURES_CLASSIC {
                    reference = classic(&rest);
                }
                best_score(&reference, &takes[out]).unwrap()
                    - best_score(&reference, &near_miss).unwrap()
            })
            .fold(f32::MAX, f32::min)
    };
    let (classic_margin, current_margin) = (
        worst_margin(FEATURES_CLASSIC),
        worst_margin(FEATURES_CURRENT),
    );
    assert!(
        current_margin > classic_margin,
        "classic {classic_margin}, current {current_margin}"
    );
}

/// A reference built with rustpotter 3.x's features.
fn classic(takes: &[Vec<f32>]) -> WakewordRef {
    use rustpotter_ng::WakewordRefBuildFromBuffers;
    let samples = takes
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
            for s in t {
                writer.write_sample(*s).unwrap();
            }
            writer.finalize().unwrap();
            (format!("{i}.wav"), bytes.into_inner())
        })
        .collect();
    WakewordRef::new_from_sample_buffers_with_features(
        "w".into(),
        None,
        None,
        samples,
        16,
        FEATURES_CLASSIC,
    )
    .unwrap()
}
