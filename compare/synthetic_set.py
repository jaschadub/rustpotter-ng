"""Builds a synthetic wake word test set with Piper voices.

Usage: python3 synthetic_set.py OUT
Needs: pip install piper-tts numpy scipy, and the Piper voices
en_US-libritts_r-medium, en_US-lessac-medium and en_GB-alan-medium
(.onnx + .onnx.json) in MODELS below.

Layout written under OUT:
  wake/       5 takes of the wake phrase by the "user" voice (teaching)
  positives/  the user saying the wake phrase, alone or with a request,
              in room noise at several levels
  negatives/  long streams with no wake phrase: quiet room, other people
              talking (incl. words that sound like it), noise
"""
import io, json, random, sys, wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly, lfilter, butter
from piper import PiperVoice, SynthesisConfig

OUT = Path(sys.argv[1])
MODELS = Path("/tmp/models")
rng = random.Random(7)
nrng = np.random.default_rng(7)
SR = 16000

libri = PiperVoice.load(str(MODELS / "en_US-libritts_r-medium.onnx"))
others = [PiperVoice.load(str(MODELS / f"{n}.onnx")) for n in ["en_US-lessac-medium", "en_GB-alan-medium"]]

USER = 123  # the libritts speaker who plays the user

def say(voice, text, speaker=None, length=1.0, noise=0.667, noise_w=0.8):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=SynthesisConfig(
            speaker_id=speaker, length_scale=length, noise_scale=noise, noise_w_scale=noise_w))
    buf.seek(0)
    with wave.open(buf, "rb") as r:
        rate = r.getframerate()
        a = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    g = np.gcd(rate, SR)
    return resample_poly(a, SR // g, rate // g).astype(np.float32)

def webcam(a):
    """Rough webcam microphone: band-limited and quieter."""
    b, aa = butter(2, [120 / (SR / 2), 6500 / (SR / 2)], btype="band")
    return (lfilter(b, aa, a) * 0.35).astype(np.float32)

def room_noise(n, level):
    white = nrng.standard_normal(n).astype(np.float32)
    brown = np.cumsum(white); brown -= np.convolve(brown, np.ones(4000) / 4000, mode="same")
    brown /= (np.abs(brown).max() + 1e-9)
    t = np.arange(n) / SR
    hum = 0.3 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 240 * t)
    fan = lfilter(*butter(2, 600 / (SR / 2)), white) * 0.5
    mix = brown * 0.6 + hum + fan
    return (mix / (np.sqrt(np.mean(mix ** 2)) + 1e-9) * level).astype(np.float32)

def write(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(a, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((a * 32767).astype(np.int16).tobytes())

def pad(a, before, after):
    return np.concatenate([np.zeros(int(before * SR), np.float32), a, np.zeros(int(after * SR), np.float32)])

PHRASE = "Hey Nova"
# Teaching takes, quiet room, a little natural variation.
for i in range(5):
    take = say(libri, PHRASE + ".", USER, length=rng.uniform(0.9, 1.15), noise=rng.uniform(0.5, 0.8))
    take = webcam(take)
    write(OUT / "wake" / f"take{i+1}.wav", pad(take, 0.15, 0.15) + room_noise(len(take) + int(0.3 * SR), 0.0015))

requests = ["What is two plus two?", "what time is it", "Turn on the lights.", "What's the weather like tomorrow?",
            "remind me to call mom at six", "play some music", "How far is the moon?", "set a timer for ten minutes",
            "who wrote Hamlet", "what's on my calendar today"]
manifest = {"phrase": "hey nova", "name": "Nova", "positives": []}
k = 0
for level in [0.002, 0.006, 0.015]:  # quiet, normal, noisy room
    for j in range(14):
        req = requests[j % len(requests)] if j % 2 == 0 else ""
        text = f"{PHRASE}, {req}" if req else PHRASE + "."
        a = webcam(say(libri, text, USER, length=rng.uniform(0.85, 1.2), noise=rng.uniform(0.4, 0.9),
                       noise_w=rng.uniform(0.5, 1.0)))
        a = pad(a, rng.uniform(0.5, 1.5), 1.5)
        a = a * rng.uniform(0.6, 1.6) + room_noise(len(a), level)
        name = f"pos{k:03d}.wav"; k += 1
        write(OUT / "positives" / name, a)
        manifest["positives"].append({"file": name, "request": req})

# Other people talking: many speakers, everyday sentences and near misses.
sentences = [
    "The weather has been strange this week, warm one day and freezing the next.",
    "I think we should leave a little earlier tomorrow to beat the traffic.",
    "Did you see the game last night? It went into overtime.",
    "Hey, no way, that can't be right.", "Hey, Nora, can you pass the salt?", "November is my favorite month.",
    "She moved to Nova Scotia last year.", "Noah and his brother are coming over.", "It's over there, by the window.",
    "Hey now, take it easy.", "A supernova is the explosion of a star.", "Hey, know what? I'll call you back.",
    "Hello everyone and welcome back to the show.", "In other news, the city council approved the new budget.",
    "Add two cups of flour and stir until smooth.", "The train to Boston leaves at a quarter past nine.",
    "Honestly, I have no idea what he was talking about.", "Hey you, over here!", "Okay, let's get started.",
    "Can you believe how expensive groceries have gotten?", "The novel was much better than the movie.",
    "Hey, how are you doing today?", "We need to buy milk, eggs and bread.", "Innovation drives the economy forward.",
    "Hey Siri, what's the time?", "Alexa, play jazz.", "Hey Google, turn off the lights.",
    "Nobody knows what happened next.", "The nova was visible for weeks.", "Hey, nothing to worry about.",
    "My grandmother grew up on a farm in Iowa.", "The meeting has been moved to Thursday afternoon.",
    "Stay tuned, we'll be right back after these messages.", "He scored in the final minute of the match.",
    "Turn left at the next light and then go straight.", "Please remember to bring your umbrella.",
]
def talk_stream(seconds, level, tv=False):
    parts = []; total = 0
    while total < seconds * SR:
        voice, spk = (libri, rng.randrange(904)) if rng.random() < 0.8 else (rng.choice(others), None)
        if spk == USER:
            spk = USER + 1
        a = say(voice, rng.choice(sentences), spk, length=rng.uniform(0.85, 1.15))
        a = a * rng.uniform(0.15, 0.5) if tv else webcam(a) * rng.uniform(0.6, 1.4)
        gap = np.zeros(int(rng.uniform(0.2, 1.5) * SR), np.float32)
        parts += [a, gap]; total += len(a) + len(gap)
    a = np.concatenate(parts)[: seconds * SR]
    return a + room_noise(len(a), level)

for i in range(4):
    write(OUT / "negatives" / f"talk{i}.wav", talk_stream(150, [0.002, 0.006, 0.015, 0.006][i]))
for i in range(2):
    write(OUT / "negatives" / f"tv{i}.wav", talk_stream(150, 0.004, tv=True))
for i, level in enumerate([0.0015, 0.006, 0.02]):
    write(OUT / "negatives" / f"quiet{i}.wav", room_noise(300 * SR, level))
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
print("done")
