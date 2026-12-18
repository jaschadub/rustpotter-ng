use std::collections::HashMap;

use crate::{
    RustpotterDetection, ScoreMode, WakewordRef, mfcc::MfccComparator, wakewords::WakewordDetector,
};

pub(crate) struct WakewordComparator {
    name: String,
    samples_features: HashMap<String, Vec<Vec<f32>>>,
    threshold: Option<f32>,
    avg_threshold: Option<f32>,
    rms_level: f32,
    features: u8,
    // state
    score_mode: ScoreMode,
    mfcc_comparator: MfccComparator,
    // rustpotter-ng: flat copies for the matcher
    dim: usize,
    flat_avg: Option<Flat>,
    flat_samples: Vec<(String, Flat)>,
}

/// rustpotter-ng: features stored as one flat row-major buffer with each
/// row's squared length, ready for the matcher.
pub(crate) struct Flat {
    values: Vec<f32>,
    squares: Vec<f32>,
}
impl Flat {
    fn new() -> Self {
        Flat {
            values: Vec::new(),
            squares: Vec::new(),
        }
    }
    fn from_rows(rows: &[Vec<f32>]) -> Self {
        let mut flat = Flat::new();
        for row in rows {
            flat.values.extend_from_slice(row);
        }
        flat.squares = rows.iter().map(|r| squared(r)).collect();
        flat
    }
    fn len(&self) -> usize {
        self.squares.len()
    }
    /// The first `len` rows of `window`, mean-subtracted as
    /// `MfccNormalizer::normalize` does (same order of operations).
    fn normalized(window: &[Vec<f32>], len: usize, dim: usize) -> Self {
        let rows = &window[..window.len().min(len)];
        let count = rows.len();
        let mut sum = vec![0f32; dim];
        let mut values = Vec::with_capacity(count * dim);
        for row in rows {
            for (j, s) in sum.iter_mut().enumerate() {
                *s += row[j];
            }
            values.extend_from_slice(&row[..dim]);
        }
        for chunk in values.chunks_exact_mut(dim) {
            for (j, s) in sum.iter().enumerate() {
                chunk[j] -= s / count as f32;
            }
        }
        let squares = values.chunks_exact(dim).map(squared).collect();
        Flat { values, squares }
    }
}
fn squared(row: &[f32]) -> f32 {
    let mut total = 0.;
    for v in row {
        total += v * v;
    }
    total
}

impl WakewordComparator {
    /// Score of `window` against `template`, or `None` when it is sure to
    /// be at or under `floor` (the work stops early then).
    fn score_flat(
        &self,
        window: &Flat,
        template: &Flat,
        floor: f32,
        rows: &mut [Vec<f32>; 2],
    ) -> Option<f32> {
        let give_up = self
            .mfcc_comparator
            .give_up_cost(floor, template.len() + window.len());
        let cost = crate::mfcc::banded_cosine_cost(
            &template.values,
            &template.squares,
            &window.values,
            &window.squares,
            self.dim,
            self.mfcc_comparator.band_size(),
            give_up,
            rows,
        );
        if cost.is_infinite() && give_up.is_finite() {
            None
        } else {
            Some(
                self.mfcc_comparator
                    .score_cost(cost, template.len() + window.len()),
            )
        }
    }

    fn get_percentile(&self, sorted_values: &[f32], percentile: f32) -> f32 {
        let n = sorted_values.len();
        let index = percentile / 100.0 * (n - 1) as f32;
        let index_floor = index.floor();
        if index_floor == index {
            sorted_values[index as usize]
        } else {
            let i = index_floor as usize;
            let d = index - index_floor;
            sorted_values[i] * (1.0 - d) + sorted_values[i + 1] * d
        }
    }
    pub fn new(
        wakeword: &WakewordRef,
        mfcc_comparator: MfccComparator,
        score_mode: ScoreMode,
    ) -> Self {
        WakewordComparator {
            name: wakeword.name.clone(),
            samples_features: wakeword.samples_features.clone(),
            threshold: wakeword.threshold,
            avg_threshold: wakeword.avg_threshold,
            rms_level: wakeword.rms_level,
            features: wakeword.features,
            score_mode,
            mfcc_comparator,
            dim: wakeword
                .samples_features
                .values()
                .next()
                .map_or(0, |s| s.first().map_or(0, Vec::len)),
            flat_avg: wakeword.avg_features.as_deref().map(Flat::from_rows),
            flat_samples: {
                let mut v: Vec<(String, Flat)> = wakeword
                    .samples_features
                    .iter()
                    .map(|(k, f)| (k.clone(), Flat::from_rows(f)))
                    .collect();
                v.sort_by(|a, b| a.0.cmp(&b.0));
                v
            },
        }
    }
}

impl WakewordDetector for WakewordComparator {
    fn get_mfcc_frame_size(&self) -> usize {
        self.samples_features
            .values()
            .map(Vec::len)
            .max()
            .unwrap_or(usize::MIN)
    }

    fn run_detection(
        &self,
        mfcc_frame: &[Vec<f32>],
        avg_threshold: f32,
        threshold: f32,
    ) -> Option<RustpotterDetection> {
        let avg_threshold = self.avg_threshold.unwrap_or(avg_threshold);
        let mut rows = [Vec::new(), Vec::new()];
        let mut windows: Vec<(usize, Flat)> = Vec::new();
        let dim = self.dim;
        let window_for = |len: usize, windows: &mut Vec<(usize, Flat)>| -> usize {
            if let Some(i) = windows.iter().position(|(l, _)| *l == len) {
                i
            } else {
                windows.push((len, Flat::normalized(mfcc_frame, len, dim)));
                windows.len() - 1
            }
        };
        let mut avg_score = 0.;
        if let Some(avg) = self.flat_avg.as_ref().filter(|_| avg_threshold != 0.) {
            // discard detections against the wakeword averaged features
            let i = window_for(avg.len(), &mut windows);
            match self.score_flat(&windows[i].1, avg, avg_threshold, &mut rows) {
                Some(score) if score >= avg_threshold => avg_score = score,
                _ => return None,
            }
        }
        let threshold = self.threshold.unwrap_or(threshold);
        // With ScoreMode::Max only a recording that beats the threshold
        // matters, so the others may stop early; their exact scores are
        // worked out again below if one of them does beat it.
        let floor = match self.score_mode {
            ScoreMode::Max => threshold,
            _ => f32::NAN,
        };
        let mut scores: HashMap<String, f32> = HashMap::new();
        let mut gave_up = Vec::new();
        for (name, template) in &self.flat_samples {
            let i = window_for(template.len(), &mut windows);
            match self.score_flat(&windows[i].1, template, floor, &mut rows) {
                Some(score) => {
                    scores.insert(name.clone(), score);
                }
                None => gave_up.push((name, template)),
            }
        }
        if !gave_up.is_empty() {
            if !scores.values().any(|s| *s > threshold) {
                return None;
            }
            for (name, template) in gave_up {
                let i = window_for(template.len(), &mut windows);
                let score = self
                    .score_flat(&windows[i].1, template, f32::NAN, &mut rows)
                    .unwrap_or(0.);
                scores.insert(name.clone(), score);
            }
        }
        let mut sorted_scores = scores.values().copied().collect::<Vec<f32>>();
        let score = match self.score_mode {
            ScoreMode::Average => sorted_scores.iter().sum::<f32>() / sorted_scores.len() as f32,
            ScoreMode::Max => {
                sorted_scores.sort_by(|a, b| b.total_cmp(a));
                sorted_scores[0]
            }
            ScoreMode::Median | ScoreMode::P50 => {
                sorted_scores.sort_by(|a, b| a.total_cmp(b));
                self.get_percentile(&sorted_scores, 50.)
            }
            ScoreMode::P25 => {
                sorted_scores.sort_by(|a, b| a.total_cmp(b));
                self.get_percentile(&sorted_scores, 25.)
            }
            ScoreMode::P75 => {
                sorted_scores.sort_by(|a, b| a.total_cmp(b));
                self.get_percentile(&sorted_scores, 75.)
            }
            ScoreMode::P80 => {
                sorted_scores.sort_by(|a, b| a.total_cmp(b));
                self.get_percentile(&sorted_scores, 80.)
            }
            ScoreMode::P90 => {
                sorted_scores.sort_by(|a, b| a.total_cmp(b));
                self.get_percentile(&sorted_scores, 90.)
            }
            ScoreMode::P95 => {
                sorted_scores.sort_by(|a, b| a.total_cmp(b));
                self.get_percentile(&sorted_scores, 95.)
            }
        };
        if score > threshold {
            Some(RustpotterDetection {
                name: self.name.clone(),
                avg_score,
                score,
                scores,
                counter: usize::MIN, // added by the detector
                samples_after: 0,    // added by the detector
                gain: f32::NAN,      // added by the detector
            })
        } else {
            None
        }
    }

    fn get_rms_level(&self) -> f32 {
        self.rms_level
    }

    fn get_mfcc_size(&self) -> u16 {
        self.samples_features.values().next().unwrap()[0].len() as u16
    }

    fn get_features(&self) -> u8 {
        self.features
    }

    fn update_config(&mut self, score_ref: f32, band_size: u16, score_mode: ScoreMode) {
        self.score_mode = score_mode;
        self.mfcc_comparator = MfccComparator::new(score_ref, band_size);
    }
}
