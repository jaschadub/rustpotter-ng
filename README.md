# rustpotter-ng

## A wake word spotter in Rust, built from your own recordings.

<div align="center">
    <img src="./logo.png?raw=true" width="400px"</img>
</div>

rustpotter-ng is a maintained continuation of [rustpotter](https://github.com/GiviMAD/rustpotter) by Miguel Álvarez Díez, whose last release was 3.0.2 in 2023. It keeps rustpotter's reference wake words (MFCC features compared with dynamic time warping) and reads its files, and adds what a desktop assistant needs around them. It is used by [AlwaysBot](https://github.com/jaschadub/AlwaysBot).

The crate is `rustpotter-ng` and the library is `rustpotter_ng`.

## What changed from rustpotter 3.0.2

- **Reference wake words only.** The neural network models and the candle dependency are gone. That drops the old candle, zip and memmap2 versions with their security advisories, and makes builds much faster.
- **Better features for new wake words.** References built by rustpotter-ng 3.2 use 40 mel filters (rustpotter used one per coefficient, 17 by default), a cepstral lifter, and pre-emphasis that no longer restarts every 10 ms. On the synthetic test set this finds 41 of 42 wake words with no false wakes, against 33 of 42 before, at no extra CPU. Each reference file records its feature set (`WakewordRef::features`): files from rustpotter or older rustpotter-ng read as `FEATURES_CLASSIC` and work as before, and `has_current_features()` tells you when rebuilding one from its recordings would help. One detector runs one feature set at a time.
- **Lighter matcher, same answers.** The FFT is planned once, the time warping keeps two rows instead of a full matrix, each feature row's length is worked out once instead of in every cell, and a recording that can no longer beat the threshold stops early. With the classic features it finds the same detections at the same frames with the same scores as rustpotter 3.0.2, using about 78% less CPU (see [COMPARISON.md](COMPARISON.md)).
- **Voice gate.** `Rustpotter::set_voice_gate(Some(open))` lets the caller's own voice detector decide when audio is compared at all. In a quiet room nothing is compared. Keep the gate open for a moment after speech ends, so the end of the wake word is still seen.
- **Threshold from the recordings.** `calibrate(recordings, room, mfcc_size)` builds the wake word from all but one recording and scores the one left out, for each recording, then compares those scores with the recordings played backwards and any room sound. It returns a threshold between the two, and says whether they were clearly apart. `best_score` and `build_reference` are there for your own checks.
- **Where the wake word ended.** Every detection carries `samples_after`: how much audio arrived after the end of the wake word before the detection was reported (the detector waits a moment to be sure). Keep that audio and the first words of the request are not lost. `Rustpotter::wakeword_samples()` gives the length of the longest recording, which is a good size for cutting the wake word out for a second check with speech recognition.
- Rust edition 2024. Tests no longer write over their own fixtures.

## Compared with rustpotter 3.0.2

**The engine alone.** Same settings, same wake word, same 32.7 minutes of audio:

| | rustpotter 3.0.2 | rustpotter-ng |
|---|---|---|
| Detections | 45 | 45 |
| Time per second of audio | 13.40 ms | 2.99 ms |
| Share of one CPU core | 1.34% | 0.30% |

Same detections at the same frames, with identical scores (rustpotter-ng with the classic feature set, so both compute the same thing).

**Accuracy of the new features.** Same takes and audio, threshold swept from 0.35 to 0.70:

| Feature set | Wake words found, no false wakes | With at most 3 false wakes |
|---|---|---|
| classic (rustpotter 3.x) | 33 of 42 | 37 of 42 |
| current (rustpotter-ng 3.2) | 41 of 42 | 42 of 42 |

**In [AlwaysBot](https://github.com/jaschadub/AlwaysBot).** The wake word as AlwaysBot used rustpotter 3.0.2, against AlwaysBot with the voice gate, a calibrated threshold, a speech recognition check on each wake and the audio after the wake word kept (check with Whisper `small.en-q5_1`):

| | rustpotter (as before) | rustpotter-ng |
|---|---|---|
| Woke when called | 34 of 42 (81%) | 40 of 42 (95%) |
| False wakes per hour | 8.0 | 0.0 |
| First word of the request kept | 0 of 21 | 17 of 21 |
| Detector CPU, quiet room (% of one core) | 0.98 | 0.19 |
| Detector CPU, people talking (% of one core) | 0.85 | 0.69 |

All of this audio is synthetic (Piper voices with room and TV-style noise), measured on a 4 vCPU Linux machine, so it shows direction, not what you will get with your own voice and microphone. [COMPARISON.md](COMPARISON.md) has the method, the results with the smaller `base.en` model, the audio, and how to rerun both comparisons.

## Overview

The aim of this project is to detect specific wake words in a live audio stream.

rustpotter-ng measures the similarity of the [mel frequency cepstral coefficients (MFCCs)](https://en.wikipedia.org/wiki/Mel-frequency_cepstrum) of the live audio with the MFCCs of the recordings used to build the wake word reference, using [dynamic time warping](https://en.wikipedia.org/wiki/Dynamic_time_warping). Creating a wake word reference takes 3 to 8 recordings; five is a good number when you also calibrate. Computation grows with the number of recordings.

## Audio Format Support

Rustpotter works internally in PCM 32bit float mono audio at 16000Hz.

It handles pcm audio at any sample rate, only uses the first channel data and support following sample encodings:

- PCM signed int samples of 8, 16 or 32 bits.
- PCM float samples of 32 bits.

For creating the wakeword files you can use wav records matching the supported format, the audio format is read from the wav header.

On detection time the library consumes raw data, the available audio format options need to be configured correctly.

## Detection Mechanism Overview

Rustpotter process the audio data and keeps a window of mfccs vectors (can be seen as a matrix of mfccs) that grows until the length needed by the loaded wakewords.

The input length requested by Rustpotter varies depending on the audio format, it's equivalent to 30ms of audio. Internally, it generates a vector of mfccs for each 10ms of audio, meaning the audio window is updated 3 times each time you call the process method.

From the moment the window has enough size, Rustpotter starts scoring the window on each update in order to find a successful detection (score is over the defined `threshold`).

A detection is considered a `partial detection` (not emitted) until n more updates are processed (half of the length of the feature window). If in the meantime a detection with a higher score is found, it replaces the current partial detection, and this countdown is reset.

### The Score

The score is a numeric value in range 0 - 1 that represents the accuracy of the detection.

When using a wakeword reference the score represents the aggregated similarity against the mfccs of each of the records used on creations.
Calculated in base to the score mode option.

#### Score Mode

When using a wakeword reference rustpotter needs to unify the scores against the mfccs of each of the records used on creations.

You can configure how this is done using the `score_mode` option. The following modes are available:

* Avg: Use the averaged value (mean).
* Max: Use the maximum value.
* Median: Use the median. Equivalent to P50.
* P25, P50, P75, P80, P90, P95: Use the indicated percentile value. Linear interpolation between the values is used on non-exact matches.

### The Averaged Score

Another numeric value in range 0 - 1 calculated on detection.

When using a wakeword reference the average threshold represents the similarity of the current audio mfccs against a single mfccs matrix generated by averaging the mfccs of the records used on creations. The averaged threshold can be used to reduce cpu usage as it aborts the detection when the averaged score is not enough.

Remember you can set the `avg_threshold` config to zero to disable using this score.

### Partial detections

To discard false detections, you can require a certain number of partial detections to occur.
This is configured through the `min_scores` config option.

### Detection

A successful Rustpotter detection provides you with some relevant information about the detection process so you know how to configure the detector to achieve a good configuration (minimize the number of misses/false detections).

It looks like this:

```rust
RustpotterDetection {
    /// Detected wakeword name.
    name: "hey home",
    /// Detection score against the averaged features matrix. (zero if disabled)
    avg_score: 0.41601, 
    /// Detection score. (calculated from the scores using the selected score mode).
    score: 0.6618781, 
    /// Detection score against the mfccs of each record used on creation.
    scores: {
        "hey_home_g_5.wav": 0.63050425, 
        "hey_home_g_3.wav": 0.6301979, 
        "hey_home_g_4.wav": 0.61404395, 
        "hey_home_g_1.wav": 0.6618781, 
        "hey_home_g_2.wav": 0.62885964
    },
    /// Number of partial detections.
    counter: 40,
    /// Gain applied by the gain-normalizer or 1.
    gain: 1.,
    /// Samples (16 kHz) heard after the end of the wake word. (rustpotter-ng)
    samples_after: 8160,
}
```

Rustpotter exposes a reference to the current partial detection that allows read access to it for debugging purposes.

## Audio Filters

Rustpotter includes two audio filter implementations: a `gain-normalizer filter` and a `bass-pass filter`.

These filters are disabled by default, and their main purpose is to improve the detector's performance in the presence of noise.

## Changelog overview

A minimal overview of the changes introduced on each major version.

rustpotter-ng 3.2:

- New references use a better feature set (40 mel filters, lifter, continuous pre-emphasis); old files still load and work as before. About 3x faster matching with identical results. An accuracy tool in `compare/`.

rustpotter-ng 3.1:

- Continue as rustpotter-ng. Remove wake word models. Add the voice gate, calibration and `samples_after`. Faster matching with identical results.

v3:

- Introduce wakeword models and refactor previous functionality as wakeword references.
- Allow configurable mfccs number by wakeword (does not support adding wakewords of different sizes).

v2:

- Rebuild the library, incompatible with v1.
- Add audio filters.

v1:

- Initial version.

## Basic Usage

```rust
use rustpotter_ng::{Rustpotter, RustpotterConfig};
// assuming the audio input format match the rustpotter defaults
let mut rustpotter_config = RustpotterConfig::default();
// Configure format/filters/detection options
...
// Instantiate rustpotter
let mut rustpotter = Rustpotter::new(&rustpotter_config).unwrap();
// load a wakeword
rustpotter.add_wakeword_from_file("hey_home", "./tests/resources/oye_casa_g.rpw").unwrap();
// You need a buffer of size `rustpotter.get_samples_per_frame()` when using samples.
// You need a buffer of size `rustpotter.get_bytes_per_frame()` when using bytes.
let mut samples_buffer: Vec<i16> = vec![0; rustpotter.get_samples_per_frame()];
// while true { Iterate forever
    // fill the buffer with the required samples
    ...
    let detection = rustpotter.process_samples(samples_buffer.clone());
    if let Some(detection) = detection {
        println!("{:?}", detection);
    }
// }
```

## References

This project started as a port of the project [node-personal-wakeword](https://github.com/mathquis/node-personal-wakeword) and it's based on public available articles, and uses a ton of amazing crates.

## Credits

rustpotter was written by Miguel Álvarez Díez ([GiviMAD](https://github.com/GiviMAD)), and nearly all of this code is his. rustpotter-ng is maintained by Jascha Wanger. Both are under the Apache 2.0 license (see [LICENSE](LICENSE)). The bindings listed in the rustpotter project (CLI, Java, browser worklet) are built against rustpotter, not this crate.

## Contributing

Suggestions and fixes are welcome, as issues or pull requests on this repository.

