use std::{cmp::Ordering, collections::HashMap, fs::File, io::BufReader, path::Path};

use crate::{
    WakewordRef,
    mfcc::{MfccAverager, MfccWavFileExtractor},
};

pub trait WakewordRefBuildFromBuffers {
    /// Builds a reference from WAV recordings, with the current feature set.
    fn new_from_sample_buffers(
        name: String,
        threshold: Option<f32>,
        avg_threshold: Option<f32>,
        samples: HashMap<String, Vec<u8>>,
        mfcc_size: u16,
    ) -> Result<WakewordRef, String> {
        Self::new_from_sample_buffers_with_features(
            name,
            threshold,
            avg_threshold,
            samples,
            mfcc_size,
            crate::FEATURES_CURRENT,
        )
    }
    /// rustpotter-ng: [`Self::new_from_sample_buffers`] with a chosen
    /// feature set, such as [`crate::FEATURES_CLASSIC`] to match
    /// rustpotter 3.x.
    fn new_from_sample_buffers_with_features(
        name: String,
        threshold: Option<f32>,
        avg_threshold: Option<f32>,
        samples: HashMap<String, Vec<u8>>,
        mfcc_size: u16,
        features: u8,
    ) -> Result<WakewordRef, String> {
        let mut samples_features: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        let mut rms_level = 0.;
        for (key, buffer) in samples {
            let mut sample_rms_level = 0.;
            samples_features.insert(
                key,
                MfccWavFileExtractor::compute_mfccs(
                    BufReader::new(buffer.as_slice()),
                    &mut sample_rms_level,
                    mfcc_size,
                    features,
                )?,
            );
            if sample_rms_level > rms_level {
                rms_level = sample_rms_level;
            }
        }
        WakewordRef::new(
            name,
            threshold,
            avg_threshold,
            compute_avg_samples_features(&samples_features),
            rms_level,
            samples_features,
            features,
        )
    }
}
pub trait WakewordRefBuildFromFiles {
    /// Builds a reference from WAV files, with the current feature set.
    fn new_from_sample_files(
        name: String,
        threshold: Option<f32>,
        avg_threshold: Option<f32>,
        samples: Vec<String>,
        mfcc_size: u16,
    ) -> Result<WakewordRef, String> {
        Self::new_from_sample_files_with_features(
            name,
            threshold,
            avg_threshold,
            samples,
            mfcc_size,
            crate::FEATURES_CURRENT,
        )
    }
    /// rustpotter-ng: [`Self::new_from_sample_files`] with a chosen feature
    /// set.
    fn new_from_sample_files_with_features(
        name: String,
        threshold: Option<f32>,
        avg_threshold: Option<f32>,
        samples: Vec<String>,
        mfcc_size: u16,
        features: u8,
    ) -> Result<WakewordRef, String> {
        let mut samples_features: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        let mut rms_levels: Vec<f32> = Vec::new();
        for sample_path in samples {
            let path = Path::new(&sample_path);
            if !path.exists() || !path.is_file() {
                return Err("File not found: ".to_owned() + &sample_path);
            }
            let file = match File::open(&sample_path) {
                Ok(it) => it,
                Err(err) => {
                    return Err("Unable to open file ".to_owned()
                        + &sample_path
                        + ": "
                        + &err.to_string());
                }
            };
            let mut sample_rms_level = 0.;
            samples_features.insert(
                String::from(path.file_name().unwrap().to_str().unwrap()),
                MfccWavFileExtractor::compute_mfccs(
                    BufReader::new(file),
                    &mut sample_rms_level,
                    mfcc_size,
                    features,
                )?,
            );
            rms_levels.push(sample_rms_level);
        }
        rms_levels.sort_by(|a, b| a.total_cmp(b));
        let rms_level = rms_levels[rms_levels.len() / 2];
        WakewordRef::new(
            name,
            threshold,
            avg_threshold,
            compute_avg_samples_features(&samples_features),
            rms_level,
            samples_features,
            features,
        )
    }
}

fn compute_avg_samples_features(
    templates: &HashMap<String, Vec<Vec<f32>>>,
) -> Option<Vec<Vec<f32>>> {
    if templates.len() <= 1 {
        return None;
    }
    let mut template_values: Vec<_> = templates.iter().collect();
    template_values.sort_by(|a, b| {
        let equality = b.1.len().cmp(&a.1.len());
        if equality == Ordering::Equal {
            a.0.cmp(b.0)
        } else {
            equality
        }
    });
    let template_vec = template_values
        .iter()
        .map(|(_, sample)| sample.to_vec())
        .collect::<Vec<Vec<Vec<f32>>>>();
    MfccAverager::average(template_vec)
}
