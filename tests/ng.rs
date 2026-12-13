//! Tests for what rustpotter-ng adds: the voice gate and calibration.
use rustpotter_ng::{
    Rustpotter, RustpotterConfig, SampleFormat, WakewordRef, WakewordRefBuildFromFiles, best_score,
    build_reference, calibrate,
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
