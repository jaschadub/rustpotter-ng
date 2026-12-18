# rustpotter 3.0.2 vs rustpotter-ng

Sections 1 and 2 measured 2026-12-13 (section 1 rerun 2026-12-18), section 3 on 2026-12-18, on a 4 vCPU cloud Linux machine. All audio is synthetic (see "The audio" below), so these numbers show direction, not what you will get with your own voice and microphone.

There are two comparisons:

1. **The engine alone.** rustpotter 3.0.2 from crates.io and rustpotter-ng, same settings, same wake word, same audio. This shows rustpotter-ng finds exactly what 3.0.2 finds, faster.
2. **In AlwaysBot.** The wake word as AlwaysBot used rustpotter before, against AlwaysBot with everything rustpotter-ng makes possible (voice gate, calibrated threshold, a speech recognition check on each wake, and keeping the words said right after the wake word).

## 1. The engine alone

| | rustpotter 3.0.2 | rustpotter-ng |
|---|---|---|
| Detections | 45 | 45 |
| Time per second of audio | 13.40 ms | 2.99 ms |
| Share of one CPU core | 1.34% | 0.30% |

Same detections at the same frames, with scores identical to the last digit. 32.7 minutes of audio (51 files), wake word built from 3 takes, threshold 0.5, the rest default (score mode Max, no filters, no rustpotter VAD). rustpotter-ng builds the wake word with the classic feature set here, so both engines compute the same thing. The gain is planning the FFT once, the lighter time warping, working out each feature row's length once, and stopping early on recordings that can no longer beat the threshold; the voice gate is not used here, because it needs a voice detector from the caller. (Rerun 2026-12-18 with rustpotter-ng 3.2 on a freshly made set; 3.1.0 measured 8.50 ms on the first set.)

Run it yourself:

```sh
cargo run --release --manifest-path compare/Cargo.toml --bin rustpotter-compare -- path/to/set [threshold]
```

`path/to/set/wake/` holds the takes (the first three by name are used); every `.wav` in its other folders is played through both detectors. Files must be 16 kHz mono. The tool exits with an error if the two engines ever disagree.

## 2. In AlwaysBot

| | rustpotter (as before) | rustpotter-ng, base.en check | rustpotter-ng, small.en check |
|---|---|---|---|
| Takes taught | 3 | 5 | 5 |
| Threshold | 0.50 (fixed) | 0.53 (calibrated) | 0.53 (calibrated) |
| Woke when called | 34 of 42 (81%) | 31 of 42 (74%) | 40 of 42 (95%) |
| False wakes per hour | 8.0 | 0.0 | 0.0 |
| Detector wakes per hour, before the check | 8.0 | 8.0 | 8.0 |
| First word of the request kept | 0 of 21 (0%) | 13 of 21 (62%) | 17 of 21 (81%) |
| Detector CPU, quiet room (% of one core) | 0.98 | 0.14 | 0.19 |
| Detector CPU, people talking (% of one core) | 0.85 | 0.58 | 0.69 |
| Audio compared with the wake word | 100% | 65% | 65% |
| Speech recognition check | none | 0.31 s each | 1.04 s each |

What the columns mean:

- **As before:** 3 untrimmed takes, threshold 0.5, every audio frame compared, no check, and the first 0.35 s after the chime is thrown away, as AlwaysBot did with rustpotter 3.0.2.
- **rustpotter-ng:** 5 takes with silence trimmed off, threshold picked by `calibrate`, audio compared only while AlwaysBot's voice detector hears speech, each wake checked by Whisper (the bot's name must be in what it hears), and the audio after the wake word (`samples_after`) used as the start of the request.
- Both rustpotter-ng columns run the same detector; only the Whisper model used for the check and for the requests differs. CPU counts the wake word detector and, for rustpotter-ng, the voice detector that gates it; not Whisper.
- "Woke when called" counts a wake within the recording. "First word kept" counts requests whose first word ended up in the recognized text.

What it shows: the check removes every false wake in this set (the detector's 4 false wakes in the half hour were TV-style lines, which Whisper heard as things like "Hey, know what?"). With the small `base.en` model, Whisper mishears the synthetic "hey Nova" as "hangover" often enough to cost wakes; `small.en-q5_1` fixes that at about a second per check, which still fits inside the 2.5 s AlwaysBot waits before waking anyway. The voice gate cuts detector CPU in a quiet room by about 85%.

## 3. The current feature set (rustpotter-ng 3.2)

New references use 40 mel filters instead of one per coefficient, a cepstral lifter (length 22), and pre-emphasis that carries over between 10 ms chunks instead of restarting. Measured 2026-12-18 on the same synthetic set, 5 takes, 30 minutes of audio without the wake word (people talking, TV, quiet room), threshold swept from 0.35 to 0.70 in steps of 0.01:

| Feature set | Wake words found, no false wakes | At most 1 | At most 3 |
|---|---|---|---|
| classic (rustpotter 3.x) | 33 of 42 (threshold 0.54) | 33 of 42 | 37 of 42 |
| current | 41 of 42 (threshold 0.47) | 41 of 42 | 42 of 42 |

Each change on its own, at no false wakes: pre-emphasis fix 39 of 42; 40 filters and lifter 35 of 42; a wider time-warp band (20 frames) 35 of 42 but a worse margin on real speech, so it is not used. CPU is unchanged (2.6 against 2.7 ms per second of audio while comparing).

On real speech (the six `oye_casa_real` takes in `tests/resources`, each one left out in turn and scored against a reference built from the other five, compared with the near miss `ok_casa.wav`, the alexa clips and `real_sample.wav`), the gap between the wake word and the best other sound went from 0.093 on average and 0.060 at worst to 0.108 and 0.094. A test (`the_current_features_separate_the_real_takes_from_a_near_miss`) checks the worst case stays better.

Run it yourself:

```sh
cargo run --release --manifest-path compare/Cargo.toml --bin accuracy -- path/to/set [takes]
```

`path/to/set/positives/` holds one wake word per file; every other folder except `wake/` holds audio without it.

## The audio

Generated by `compare/synthetic_set.py` with [Piper](https://github.com/OHF-Voice/piper1-gpl) text to speech:

- **The user:** one LibriTTS-R speaker, with a webcam-mic style filter. 5 takes of "hey Nova" to teach, 42 recordings with it (half followed by a request such as "What is two plus two?") at three room noise levels.
- **Without the wake phrase, 30 minutes:** other voices talking, including near misses ("Hey, Nora", "November", "The nova was visible for weeks"), at four noise levels; quieter TV-style talk; and quiet room noise.

None of this is a real person in a real room. Still to be measured on a real microphone: misses with a real voice (the calibrated threshold may need to be lower or higher), false wakes from real TV, music and calls, how often Whisper mishears a real "hey <name>", and first words kept when the request follows the wake word without a pause.

To measure that with your own voice in AlwaysBot:

```sh
alwaysbot wake record     # guided: takes, wake phrase with and without requests, 10 minutes of room sound
alwaysbot wake bench --report wake-bench.md
```

Both default to the `wake-bench` folder in AlwaysBot's folder. The folder works with the engine comparison above too.
