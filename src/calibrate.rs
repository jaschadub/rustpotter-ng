//! rustpotter-ng: picks a detection threshold for a wake word reference
//! from the recordings it is built from.
//!
//! Each recording is scored by a reference built from the others (as if it
//! were a new time the user says the word), and sound that is not the word
//! is scored by the reference built from all of them: the recordings played
//! backwards (same voice, same microphone, different word) and any room
//! sound the caller recorded. The threshold goes between the two.

use std::collections::HashMap;

use crate::{Rustpotter, RustpotterConfig, SampleFormat, WakewordRef, WakewordRefBuildFromBuffers};

/// Fewest recordings calibration works with: one held out, at least two
/// left to build the reference from.
pub const MIN_CALIBRATION_SAMPLES: usize = 3;

/// The threshold never goes outside these bounds.
pub const MIN_THRESHOLD: f32 = 0.35;
pub const MAX_THRESHOLD: f32 = 0.8;

/// What calibration found.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    /// The suggested detection threshold.
    pub threshold: f32,
    /// Each recording's score against a reference built from the others,
    /// lowest first.
    pub held_out: Vec<f32>,
    /// The highest score of sound that is not the wake word.
    pub other_sound: f32,
    /// Whether the wake word stood clearly apart from the other sound. When
    /// it did not, the recordings were noisy, very short or unlike each
    /// other, and recording again usually helps.
    pub separated: bool,
}

/// Scores how well `audio` (mono, 16 kHz, -1 to 1) matches `wakeword`: the
/// best score anywhere in it.
pub fn best_score(wakeword: &WakewordRef, audio: &[f32]) -> Result<f32, String> {
    let mut config = RustpotterConfig::default();
    config.fmt.sample_rate = 16000;
    config.fmt.channels = 1;
    config.fmt.sample_format = SampleFormat::F32;
    let mut detector = Rustpotter::new(&config)?;
    detector.add_wakeword_ref("w", wakeword.clone())?;
    // Quiet around the sound, so a word at the very edge is still scored.
    let pad = vec![0.0f32; 8000];
    let padded: Vec<f32> = pad.iter().chain(audio).chain(&pad).copied().collect();
    Ok(detector.score_samples(&padded))
}

/// Builds a reference from recordings (mono, 16 kHz).
pub fn build_reference(
    name: &str,
    recordings: &[Vec<f32>],
    mfcc_size: u16,
) -> Result<WakewordRef, String> {
    let samples: HashMap<String, Vec<u8>> = recordings
        .iter()
        .enumerate()
        .map(|(i, recording)| (format!("{i}.wav"), wav_bytes(recording)))
        .collect();
    WakewordRef::new_from_sample_buffers(name.to_string(), None, None, samples, mfcc_size)
}

/// Picks a threshold for a reference built from `recordings`. `room` is
/// optional sound recorded while the user was not saying the word.
pub fn calibrate(
    recordings: &[Vec<f32>],
    room: &[Vec<f32>],
    mfcc_size: u16,
) -> Result<Calibration, String> {
    if recordings.len() < MIN_CALIBRATION_SAMPLES {
        return Err(format!(
            "calibration needs at least {MIN_CALIBRATION_SAMPLES} recordings, got {}",
            recordings.len()
        ));
    }
    let mut held_out = Vec::with_capacity(recordings.len());
    for i in 0..recordings.len() {
        let others: Vec<Vec<f32>> = recordings
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, r)| r.clone())
            .collect();
        let reference = build_reference("held-out", &others, mfcc_size)?;
        held_out.push(best_score(&reference, &recordings[i])?);
    }
    held_out.sort_by(f32::total_cmp);

    let full = build_reference("all", recordings, mfcc_size)?;
    let mut other_sound = 0.0f32;
    for recording in recordings {
        let backwards: Vec<f32> = recording.iter().rev().copied().collect();
        other_sound = other_sound.max(best_score(&full, &backwards)?);
    }
    for sound in room {
        other_sound = other_sound.max(best_score(&full, sound)?);
    }

    Ok(pick(held_out, other_sound))
}

/// The threshold between the wake word's scores and the other sound's.
fn pick(held_out: Vec<f32>, other_sound: f32) -> Calibration {
    // A low but typical held-out score (the lowest of three, the second
    // lowest of five, the third of eight), so one odd take does not drag
    // the threshold down.
    let low = held_out[held_out.len() / 4];
    let separated = other_sound + 0.05 < low;
    let threshold = if separated {
        (other_sound + low) / 2.0
    } else {
        // Overlap: lean toward hearing the user, the second check (if the
        // caller has one) catches the rest.
        (other_sound + low) / 2.0 - 0.02
    };
    Calibration {
        threshold: threshold.clamp(MIN_THRESHOLD, MAX_THRESHOLD),
        held_out,
        other_sound,
        separated,
    }
}

/// A 16-bit mono 16 kHz WAV file in memory.
fn wav_bytes(samples: &[f32]) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("in-memory wav");
        for sample in samples {
            let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer.write_sample(value).expect("in-memory wav");
        }
        writer.finalize().expect("in-memory wav");
    }
    cursor.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threshold_goes_between_the_word_and_other_sound() {
        let found = pick(vec![0.55, 0.6, 0.62, 0.7, 0.72], 0.4);
        assert!(found.separated);
        assert!(found.threshold > 0.4 && found.threshold < 0.6, "{found:?}");
    }

    #[test]
    fn overlap_is_reported_and_the_threshold_stays_in_bounds() {
        let found = pick(vec![0.3, 0.32, 0.35], 0.9);
        assert!(!found.separated);
        assert!(found.threshold <= MAX_THRESHOLD && found.threshold >= MIN_THRESHOLD);
    }

    #[test]
    fn needs_three_recordings() {
        assert!(calibrate(&[vec![0.0; 16000], vec![0.0; 16000]], &[], 16).is_err());
    }
}
