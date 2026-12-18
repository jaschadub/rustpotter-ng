use super::{WakewordDetector, WakewordFile, comp::WakewordComparator};
use crate::{
    ScoreMode, WakewordRefBuildFromBuffers, WakewordRefBuildFromFiles,
    mfcc::MfccComparator,
    wakewords::{WakewordLoad, WakewordSave},
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Wakeword representation.
#[derive(Clone, Serialize, Deserialize)]
pub struct WakewordRef {
    pub name: String,
    pub avg_features: Option<Vec<Vec<f32>>>,
    pub samples_features: HashMap<String, Vec<Vec<f32>>>,
    pub threshold: Option<f32>,
    pub avg_threshold: Option<f32>,
    pub rms_level: f32,
    pub mfcc_size: u16,
    /// rustpotter-ng: the feature set the recordings were turned into (see
    /// [`crate::FEATURES_CURRENT`]). Files from before rustpotter-ng 3.2
    /// have none and read as [`crate::FEATURES_CLASSIC`].
    #[serde(default)]
    pub features: u8,
}
impl WakewordLoad for WakewordRef {}
impl WakewordSave for WakewordRef {}
impl WakewordRefBuildFromBuffers for WakewordRef {}
impl WakewordRefBuildFromFiles for WakewordRef {}
impl WakewordFile for WakewordRef {
    fn get_detector(
        &self,
        score_ref: f32,
        band_size: u16,
        score_mode: ScoreMode,
    ) -> Box<dyn WakewordDetector> {
        Box::new(WakewordComparator::new(
            self,
            MfccComparator::new(score_ref, band_size),
            score_mode,
        ))
    }

    fn get_mfcc_size(&self) -> u16 {
        self.mfcc_size
    }

    fn get_features(&self) -> u8 {
        self.features
    }
}
impl WakewordRef {
    pub(crate) fn new(
        name: String,
        threshold: Option<f32>,
        avg_threshold: Option<f32>,
        avg_features: Option<Vec<Vec<f32>>>,
        rms_level: f32,
        samples_features: HashMap<String, Vec<Vec<f32>>>,
        features: u8,
    ) -> Result<WakewordRef, String> {
        if samples_features.is_empty() {
            return Err("Can not create an empty wakeword".to_string());
        }
        let mfcc_size = samples_features.values().next().unwrap()[0].len() as u16;
        Ok(WakewordRef {
            name,
            threshold,
            avg_threshold,
            avg_features,
            samples_features,
            rms_level,
            mfcc_size,
            features,
        })
    }
    /// rustpotter-ng: whether this reference uses the feature set this
    /// version of the crate builds. An older one still works, but a
    /// reference rebuilt from the same recordings matches better.
    pub fn has_current_features(&self) -> bool {
        self.features == crate::FEATURES_CURRENT
    }
}
