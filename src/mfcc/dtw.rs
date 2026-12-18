use std::cmp;

pub struct Dtw<T: Copy> {
    state_m: usize,
    state_n: usize,
    distance_fn: fn(T, T) -> f32,
    state_similarity: Option<f32>,
    distance_cost_matrix: Option<Vec<Vec<f32>>>,
}
impl<T: Copy> Dtw<T> {
    pub fn compute_optimal_path(&mut self, first_sequence: &[T], second_sequence: &[T]) -> f32 {
        self.state_m = first_sequence.len();
        self.state_n = second_sequence.len();
        let mut distance_cost_matrix: Vec<Vec<f32>> = infinity_matrix(self.state_m, self.state_n);
        distance_cost_matrix[0][0] = (self.distance_fn)(first_sequence[0], second_sequence[0]);
        for (row_index, first_sequence_item) in
            first_sequence.iter().enumerate().take(self.state_m).skip(1)
        {
            let cost = (self.distance_fn)(*first_sequence_item, second_sequence[0]);
            distance_cost_matrix[row_index][0] = cost + distance_cost_matrix[row_index - 1][0];
        }
        for (column_index, second_sequence_item) in second_sequence
            .iter()
            .enumerate()
            .take(self.state_n)
            .skip(1)
        {
            let cost = (self.distance_fn)(first_sequence[0], *second_sequence_item);
            distance_cost_matrix[0][column_index] =
                cost + distance_cost_matrix[0][column_index - 1];
        }
        for (row_index, first_sequence_item) in
            first_sequence.iter().enumerate().take(self.state_m).skip(1)
        {
            for (column_index, second_sequence_item) in second_sequence
                .iter()
                .enumerate()
                .take(self.state_n)
                .skip(1)
            {
                let cost = (self.distance_fn)(*first_sequence_item, *second_sequence_item);
                let insertion = distance_cost_matrix[row_index - 1][column_index];
                let deletion = distance_cost_matrix[row_index][column_index - 1];
                let matches = distance_cost_matrix[row_index - 1][column_index - 1];
                let min_value = [insertion, deletion, matches]
                    .iter()
                    .fold(f32::INFINITY, |a, &b| a.min(b));
                distance_cost_matrix[row_index][column_index] = cost + min_value;
            }
        }
        let similarity = distance_cost_matrix[self.state_m - 1][self.state_n - 1];
        self.distance_cost_matrix = Option::Some(distance_cost_matrix);
        self.state_similarity = Option::Some(similarity);
        similarity
    }
    /// The banded DTW cost used to score live audio against a recording.
    ///
    /// rustpotter-ng: keeps only two rows of the cost matrix instead of
    /// allocating the whole matrix and then copying it into a second one,
    /// which was most of the detector's work. Returns exactly the value the
    /// original returned (the cost at row `m - 1`, column `n`, which is an
    /// upstream quirk kept so scores and thresholds do not change).
    #[cfg(test)]
    pub fn compute_optimal_path_with_window(
        &mut self,
        first_sequence: &[T],
        second_sequence: &[T],
        w: u16,
    ) -> f32 {
        self.state_m = first_sequence.len();
        self.state_n = second_sequence.len();
        self.distance_cost_matrix = None;
        let similarity = banded_cost(first_sequence, second_sequence, w, self.distance_fn);
        self.state_similarity = Some(similarity);
        similarity
    }
    pub fn retrieve_optimal_path(&self) -> Option<Vec<[usize; 2]>> {
        self.distance_cost_matrix.as_ref()?;
        let distance_cost_matrix = self.distance_cost_matrix.as_ref().unwrap();
        let mut row_index = self.state_m - 1;
        let mut column_index = self.state_n - 1;
        let mut path = vec![[0usize; 2]; cmp::min(row_index, column_index)];
        while (row_index > 0) || (column_index > 0) {
            if row_index > 0 && column_index > 0 {
                let insertion = distance_cost_matrix[row_index - 1][column_index];
                let deletion = distance_cost_matrix[row_index][column_index - 1];
                let matches = distance_cost_matrix[row_index - 1][column_index - 1];
                let min_value = [insertion, deletion, matches]
                    .iter()
                    .fold(f32::INFINITY, |a, &b| a.min(b));
                if min_value == matches {
                    row_index -= 1;
                    column_index -= 1;
                } else if min_value == insertion {
                    row_index -= 1;
                } else if min_value == deletion {
                    column_index -= 1;
                }
            } else if row_index > 0 && column_index == 0 {
                row_index -= 1;
            } else if row_index == 0 && column_index > 0 {
                column_index -= 1;
            }
            let part = [row_index, column_index];
            path.push(part);
        }
        path.reverse();
        Some(path)
    }
    pub fn new(distance_fn: fn(T, T) -> f32) -> Dtw<T> {
        Dtw {
            state_m: 0,
            state_n: 0,
            distance_fn,
            state_similarity: Option::None,
            distance_cost_matrix: Option::None,
        }
    }
}
/// See [`Dtw::compute_optimal_path_with_window`].
#[cfg(test)]
fn banded_cost<T: Copy>(a: &[T], b: &[T], w: u16, distance: fn(T, T) -> f32) -> f32 {
    let (m, n) = (a.len(), b.len());
    if m == 0 || n == 0 {
        return f32::INFINITY;
    }
    let window = cmp::max(w as usize, abs_diff(m, n));
    let mut previous = vec![f32::INFINITY; n + 1];
    let mut current = vec![f32::INFINITY; n + 1];
    previous[0] = 0.;
    // Row 0 of the full matrix: only [0][0] is 0. When m is 1 the answer
    // is that row's last cell.
    let mut answer = if m == 1 { previous[n] } else { f32::INFINITY };
    for row in 1..=m {
        current.fill(f32::INFINITY);
        let start = if row > window {
            cmp::max(1, row - window)
        } else {
            1
        };
        let end = cmp::min(n + 1, row + window);
        for column in start..end {
            let cost = distance(a[row - 1], b[column - 1]);
            let best = previous[column]
                .min(current[column - 1])
                .min(previous[column - 1]);
            current[column] = cost + best;
        }
        if row == m - 1 {
            answer = current[n];
        }
        std::mem::swap(&mut previous, &mut current);
    }
    answer
}

fn infinity_matrix(rows: usize, cols: usize) -> Vec<Vec<f32>> {
    vec![vec![f32::INFINITY; cols]; rows]
}
fn abs_diff(a: usize, b: usize) -> usize {
    if a > b { a - b } else { b - a }
}

/// rustpotter-ng: the banded DTW cost used to score live audio against a
/// recording, with the cosine distance on flat feature rows (`dim` values
/// each) and each row's squared length worked out once instead of in every
/// cell. Keeps two rows of the cost matrix and returns the cost at row
/// `m - 1`, column `n` (an upstream quirk kept so scores and thresholds do
/// not change); the same value as before, bit for bit.
///
/// When every cell of a row already costs more than `give_up`, the answer
/// can only be larger (costs never go down along a path), so it stops and
/// returns infinity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn banded_cosine_cost(
    a: &[f32],
    a_sq: &[f32],
    b: &[f32],
    b_sq: &[f32],
    dim: usize,
    w: u16,
    give_up: f32,
    rows: &mut [Vec<f32>; 2],
) -> f32 {
    let (m, n) = (a_sq.len(), b_sq.len());
    if m == 0 || n == 0 {
        return f32::INFINITY;
    }
    let window = cmp::max(w as usize, abs_diff(m, n));
    let [previous, current] = rows;
    previous.clear();
    previous.resize(n + 1, f32::INFINITY);
    current.clear();
    current.resize(n + 1, f32::INFINITY);
    previous[0] = 0.;
    let mut answer = if m == 1 { previous[n] } else { f32::INFINITY };
    for row in 1..=m {
        current.fill(f32::INFINITY);
        let start = if row > window {
            cmp::max(1, row - window)
        } else {
            1
        };
        let end = cmp::min(n + 1, row + window);
        let ra = &a[(row - 1) * dim..row * dim];
        let sa = a_sq[row - 1];
        let mut row_min = f32::INFINITY;
        for column in start..end {
            let rb = &b[(column - 1) * dim..column * dim];
            let mut dot = 0.;
            for d in 0..dim {
                dot += ra[d] * rb[d];
            }
            let magnitude = f32::sqrt(sa * b_sq[column - 1]);
            let cost = 1. - if magnitude == 0. { 0. } else { dot / magnitude };
            let best = previous[column]
                .min(current[column - 1])
                .min(previous[column - 1]);
            let value = cost + best;
            current[column] = value;
            row_min = row_min.min(value);
        }
        if row == m - 1 {
            answer = current[n];
        }
        if row < m && row_min > give_up {
            return f32::INFINITY;
        }
        std::mem::swap(previous, current);
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mfcc::MfccComparator;

    /// The flat cosine matcher must give the old matcher's cost bit for
    /// bit, so scores and saved thresholds do not move.
    #[test]
    fn flat_cosine_cost_matches_the_old_matcher() {
        let mut seed = 7u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let dim = 16;
        for (m, n, w) in [
            (80, 80, 5),
            (70, 90, 5),
            (1, 3, 5),
            (40, 40, 0),
            (55, 50, 9),
        ] {
            let a: Vec<Vec<f32>> = (0..m).map(|_| (0..dim).map(|_| next()).collect()).collect();
            let mut b: Vec<Vec<f32>> = (0..n).map(|_| (0..dim).map(|_| next()).collect()).collect();
            b[0] = vec![0.; dim]; // a silent frame
            let a_refs: Vec<&[f32]> = a.iter().map(|r| &r[..]).collect();
            let b_refs: Vec<&[f32]> = b.iter().map(|r| &r[..]).collect();
            let old = banded_cost(&a_refs, &b_refs, w, MfccComparator::calculate_distance);
            let square = |r: &Vec<f32>| r.iter().fold(0., |t, v| t + v * v);
            let new = banded_cosine_cost(
                &a.concat(),
                &a.iter().map(square).collect::<Vec<_>>(),
                &b.concat(),
                &b.iter().map(square).collect::<Vec<_>>(),
                dim,
                w,
                f32::INFINITY,
                &mut [Vec::new(), Vec::new()],
            );
            assert_eq!(old.to_bits(), new.to_bits(), "m {m} n {n} w {w}");
        }
    }
}
