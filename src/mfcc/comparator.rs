#[cfg(test)]
use super::Dtw;
use std::cmp;

pub struct MfccComparator {
    score_ref: f32,
    band_size: u16,
}
impl MfccComparator {
    pub fn new(score_ref: f32, band_size: u16) -> Self {
        MfccComparator {
            score_ref,
            band_size,
        }
    }
    pub fn calculate_distance(ax: &[f32], bx: &[f32]) -> f32 {
        1. - cosine_similarity(ax, bx)
    }
    #[cfg(test)]
    pub fn compare(&self, a: &[&[f32]], b: &[&[f32]]) -> f32 {
        let mut dtw = Dtw::new(MfccComparator::calculate_distance);
        let cost = dtw.compute_optimal_path_with_window(a, b, self.band_size);
        let normalized_cost = cost / (a.len() + b.len()) as f32;
        self.compute_probability(normalized_cost)
    }
    pub fn band_size(&self) -> u16 {
        self.band_size
    }
    /// rustpotter-ng: the score of a DTW cost over sequences of `total`
    /// rows (both together), as `compare` computes it.
    pub fn score_cost(&self, cost: f32, total: usize) -> f32 {
        self.compute_probability(cost / total as f32)
    }
    /// rustpotter-ng: a cost above which the score is surely at or under
    /// `floor` (with a small margin for rounding); infinity when `floor` is
    /// not in (0, 1).
    pub fn give_up_cost(&self, floor: f32, total: usize) -> f32 {
        if !(floor > 0. && floor < 1.) {
            return f32::INFINITY;
        }
        let normalized = self.score_ref * (1. + (1. / floor - 1.).ln());
        normalized * total as f32 * 1.001 + 1e-3
    }
    fn compute_probability(&self, cost: f32) -> f32 {
        1. / (1. + ((cost - self.score_ref) / self.score_ref).exp())
    }
}
pub fn cosine_similarity(vector_a: &[f32], vector_b: &[f32]) -> f32 {
    let dimensionality = cmp::min(vector_a.len(), vector_b.len());
    let mut dot_ab = 0.;
    let mut dot_a = 0.;
    let mut dot_b = 0.;
    let mut dimension = 0;
    while dimension < dimensionality {
        let component_a = vector_a[dimension];
        let component_b = vector_b[dimension];
        dot_ab += component_a * component_b;
        dot_a += component_a * component_a;
        dot_b += component_b * component_b;
        dimension += 1;
    }
    let magnitude = f32::sqrt(dot_a * dot_b);
    if magnitude == 0. {
        0.
    } else {
        dot_ab / magnitude
    }
}
