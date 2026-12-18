use std::f32::consts::PI;

use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

pub struct MfccExtractor {
    num_coefficients: usize,
    pre_emphasis_coefficient: f32,
    samples_per_frame: usize,
    samples_per_shift: usize,
    magnitude_spectrum_size: usize,
    sample_rate: usize,
    // state
    filter_bank: Vec<Vec<f32>>,
    /// rustpotter-ng: where each mel filter is non-zero, so the filter bank
    /// only multiplies those bins (same sums, the skipped terms are zero).
    filter_spans: Vec<(usize, usize)>,
    /// rustpotter-ng: cosine table for the DCT, built once.
    dct_table: Vec<f32>,
    hamming_window: Vec<f32>,
    samples: Vec<f32>,
    /// rustpotter-ng: the FFT is planned once instead of on every frame.
    fft: Arc<dyn Fft<f32>>,
    fft_buffer: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    /// rustpotter-ng: which feature set to compute (see
    /// [`crate::FEATURES_CURRENT`]).
    features: u8,
    /// rustpotter-ng: the last sample of the previous chunk, for
    /// pre-emphasis (feature set 1 on).
    last_sample: f32,
}

/// rustpotter-ng feature set 1: mel filters in the filter bank, whatever
/// the number of coefficients kept.
const MEL_FILTERS: usize = 40;
/// rustpotter-ng feature set 1: cepstral lifter length.
const LIFTER: f32 = 22.;

impl MfccExtractor {
    pub fn new(
        sample_rate: usize,
        samples_per_frame: usize,
        samples_per_shift: usize,
        num_coefficients: u16,
        pre_emphasis_coefficient: f32,
    ) -> MfccExtractor {
        let magnitude_spectrum_size = samples_per_frame / 2;
        let fft = FftPlanner::new().plan_fft_forward(samples_per_frame);
        let fft_scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        let mut extractor = MfccExtractor {
            samples: vec![],
            samples_per_shift,
            samples_per_frame,
            pre_emphasis_coefficient,
            num_coefficients: num_coefficients as usize,
            magnitude_spectrum_size,
            filter_bank: Vec::new(),
            filter_spans: Vec::new(),
            dct_table: Vec::new(),
            hamming_window: Self::new_hamming_window(samples_per_frame),
            sample_rate,
            fft,
            fft_buffer: vec![Complex32::default(); samples_per_frame],
            fft_scratch,
            features: crate::FEATURES_CLASSIC,
            last_sample: 0.,
        };
        extractor.update_tables();
        extractor
    }
    /// rustpotter-ng: computes feature set `features` from now on. Set 0 is
    /// rustpotter 3.x's (one mel filter per coefficient, pre-emphasis
    /// restarting every 10 ms); set 1 uses 40 mel filters, a cepstral
    /// lifter and continuous pre-emphasis.
    pub fn set_features(&mut self, features: u8) {
        self.features = features;
        self.update_tables();
        self.reset();
    }
    fn update_tables(&mut self) {
        let filters = if self.features >= 1 {
            MEL_FILTERS
        } else {
            self.num_coefficients
        };
        self.filter_bank = Self::new_mel_filter_bank(
            self.sample_rate,
            self.magnitude_spectrum_size,
            filters,
            0,
            self.sample_rate / 2,
        );
        self.filter_spans = self
            .filter_bank
            .iter()
            .map(|f| {
                let start = f.iter().position(|w| *w != 0.).unwrap_or(0);
                let end = f.iter().rposition(|w| *w != 0.).map_or(start, |e| e + 1);
                (start, end)
            })
            .collect();
        // One row per coefficient kept, one column per filter. With set 1
        // the lifter weight is folded into the row.
        let n = filters;
        let pi_over_n = PI / n as f32;
        let lifter = if self.features >= 1 { LIFTER } else { 0. };
        self.dct_table = (0..self.num_coefficients)
            .flat_map(|k| {
                let weight = if lifter > 0. {
                    1. + lifter / 2. * (PI * k as f32 / lifter).sin()
                } else {
                    1.
                };
                (0..n).map(move |i| {
                    let c = (pi_over_n * (i as f32 + 0.5) * k as f32).cos();
                    if lifter > 0. { weight * c } else { c }
                })
            })
            .collect();
    }
    pub fn set_out_size(&mut self, out_size: u16) {
        self.num_coefficients = (out_size + 1) as usize; // first coefficient is dropped
        self.update_tables();
        self.reset();
    }
    pub fn compute(&mut self, audio_samples: &[f32]) -> Vec<Vec<f32>> {
        audio_samples
            .chunks_exact(self.samples_per_shift)
            .filter_map(|audio_part| self.process_audio_part(audio_part))
            .collect()
    }
    pub fn reset(&mut self) {
        self.last_sample = 0.;
        self.samples.clear();
    }
    fn process_audio_part(&mut self, audio_buffer: &[f32]) -> Option<Vec<f32>> {
        let mut new_samples = self.pre_emphasis(audio_buffer);
        if self.samples.len() >= self.samples_per_frame {
            self.samples.drain(0..new_samples.len());
            self.samples.append(&mut new_samples);
            Some(self.extract_mfccs())
        } else {
            self.samples.append(&mut new_samples);
            None
        }
    }
    fn extract_mfccs(&mut self) -> Vec<f32> {
        let magnitude_spectrum = self.calculate_magnitude_spectrum();
        let mut mfcc_frame =
            self.calculate_mel_frequency_cepstral_coefficients(&magnitude_spectrum);
        mfcc_frame.drain(0..1);
        mfcc_frame
    }
    fn pre_emphasis(&mut self, audio_buffer: &[f32]) -> Vec<f32> {
        // Set 0 restarted the filter on every 10 ms chunk, which put a
        // spike on each chunk's first sample; set 1 carries it over.
        let mut tmp_sample = if self.features >= 1 {
            self.last_sample
        } else {
            0.
        };
        let out = audio_buffer
            .iter()
            .map(|current| {
                let previous = tmp_sample;
                tmp_sample = *current;
                tmp_sample - self.pre_emphasis_coefficient * previous
            })
            .collect();
        self.last_sample = tmp_sample;
        out
    }

    //==================================================================
    // Feature extraction utils
    fn calculate_magnitude_spectrum(&mut self) -> Vec<f32> {
        let audio_frame = &self.samples[0..self.samples_per_frame];
        for (i, slot) in self.fft_buffer.iter_mut().enumerate() {
            *slot = Complex32 {
                re: audio_frame[i] * self.hamming_window[i],
                im: 0.,
            };
        }
        self.fft
            .process_with_scratch(&mut self.fft_buffer, &mut self.fft_scratch);
        let buffer = &self.fft_buffer;
        (0..self.magnitude_spectrum_size)
            .map(|i| ((buffer[i].re * buffer[i].re) + (buffer[i].im * buffer[i].im)).sqrt())
            .collect()
    }
    fn new_hamming_window(samples_per_frame: usize) -> Vec<f32> {
        let ns_minus_1 = samples_per_frame - 1;
        (0..samples_per_frame)
            .map(|s| 0.54 - (0.46 * (2. * PI * (s as f32 / ns_minus_1 as f32)).cos()))
            .collect()
    }
    fn calculate_mel_frequency_cepstral_coefficients(
        &self,
        magnitude_spectrum: &[f32],
    ) -> Vec<f32> {
        let mfccs: Vec<f32> = self
            .calculate_mel_frequency_cepstrum(magnitude_spectrum)
            .iter()
            .map(|ms| (ms + f32::MIN_POSITIVE).ln())
            .collect();
        self.discrete_cosine_transform(mfccs)
    }
    fn frequency_to_mel(frequency: usize) -> f32 {
        1127. * (1. + (frequency as f32 / 700.0)).ln()
    }
    fn calculate_mel_frequency_cepstrum(&self, magnitude_spectrum: &[f32]) -> Vec<f32> {
        (0..self.filter_bank.len())
            .map(|i| {
                let (start, end) = self.filter_spans[i];
                magnitude_spectrum[start..end]
                    .iter()
                    .zip(&self.filter_bank[i][start..end])
                    .map(|(ms, w)| ms * ms * w)
                    .sum()
            })
            .collect()
    }
    fn discrete_cosine_transform(&self, input_signal: Vec<f32>) -> Vec<f32> {
        let n = input_signal.len();
        (0..self.num_coefficients)
            .map(|k| {
                2. * input_signal
                    .iter()
                    .zip(&self.dct_table[k * n..(k + 1) * n])
                    .map(|(dct_sample, c)| dct_sample * c)
                    .sum::<f32>()
            })
            .collect()
    }
    fn new_mel_filter_bank(
        sample_rate: usize,
        magnitude_spectrum_size: usize,
        num_coefficients: usize,
        min_frequency: usize,
        max_frequency: usize,
    ) -> Vec<Vec<f32>> {
        let max_mel = Self::frequency_to_mel(max_frequency).floor();
        let min_mel = Self::frequency_to_mel(min_frequency).floor();
        let mut filter_bank = vec![vec![0.; magnitude_spectrum_size]; num_coefficients];
        let centre_indices: Vec<usize> = (0..num_coefficients + 2)
            .map(|i| {
                let f = i as f32 * (max_mel - min_mel) / (num_coefficients + 1) as f32 + min_mel;
                let mut tmp = (1_f32 + 1000.0 / 700.0).ln() / 1000.0;
                tmp = ((f * tmp).exp() - 1.) / (sample_rate as f32 / 2.);
                (0.5 + 700. * magnitude_spectrum_size as f32 * tmp).floor() as usize
            })
            .collect();
        for i in 0..num_coefficients {
            let filter_begin_index = centre_indices[i];
            let filter_center_index = centre_indices[i + 1];
            let filter_end_index = centre_indices[i + 2];
            let triangle_range_up = filter_center_index - filter_begin_index;
            let triangle_range_down = filter_end_index - filter_center_index;
            // upward slope
            for k in filter_begin_index..filter_center_index {
                filter_bank[i][k] = (k - filter_begin_index) as f32 / triangle_range_up as f32;
            }
            // downwards slope
            for k in filter_center_index..filter_end_index {
                filter_bank[i][k] = (filter_end_index - k) as f32 / triangle_range_down as f32;
            }
        }
        filter_bank
    }
}
