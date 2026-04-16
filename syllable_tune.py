import numpy as np
import soundfile as sf
import os
import random
import pyphen
dic = pyphen.Pyphen(lang='en')

sr = 32000
DURATION = 60

# ── Instruments ───────────────────────────────────────────────────────────────

def piano(freq, dur, vol=0.3):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.4 * np.sin(4*np.pi*freq*t)
          + 0.15 * np.sin(6*np.pi*freq*t))
    env = np.exp(-t * 4.0)
    return wave * env * vol

def pluck(freq, dur, vol=0.3):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.5 * np.sin(4*np.pi*freq*t)
          + 0.2 * np.sin(6*np.pi*freq*t))
    env = np.exp(-t * 5.0)
    return wave * env * vol

def marimba(freq, dur, vol=0.3):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.3 * np.sin(4*np.pi*freq*t)
          + 0.05 * np.sin(8*np.pi*freq*t))
    env = np.exp(-t * 7.0)
    return wave * env * vol

def strings_slow(freq, dur, vol=0.25):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.3 * np.sin(4*np.pi*freq*t)
          + 0.1 * np.sin(6*np.pi*freq*t))
    attack  = min(int(0.25 * sr), n)
    release = min(int(0.15 * sr), n)
    env = np.ones(n)
    env[:attack]   = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    return wave * env * vol

def cello(freq, dur, vol=0.28):
    freq = freq * 0.5
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.5 * np.sin(4*np.pi*freq*t)
          + 0.2 * np.sin(6*np.pi*freq*t))
    attack  = min(int(0.3 * sr), n)
    release = min(int(0.2 * sr), n)
    env = np.ones(n)
    env[:attack]   = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    return wave * env * vol

def organ(freq, dur, vol=0.25):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.5 * np.sin(4*np.pi*freq*t)
          + 0.25 * np.sin(6*np.pi*freq*t)
          + 0.1  * np.sin(8*np.pi*freq*t))
    env = np.ones(n)
    fade = min(int(0.01 * sr), n)
    env[:fade]  = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return wave * env * vol

def bell(freq, dur, vol=0.3):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.6 * np.sin(2*np.pi*freq*2.756*t)
          + 0.2 * np.sin(2*np.pi*freq*5.404*t))
    env = np.exp(-t * 5.5)
    return wave * env * vol

def synth_lead(freq, dur, vol=0.32):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.7 * np.sin(4*np.pi*freq*t)
          + 0.3 * np.sin(8*np.pi*freq*t))
    env = np.exp(-t * 6.0)
    attack = min(int(0.005 * sr), n)
    env[:attack] = np.linspace(0, 1, attack)
    return wave * env * vol

def distorted(freq, dur, vol=0.28):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = np.tanh(np.sin(2*np.pi*freq*t) * 5) * 0.8
    wave += 0.2 * np.tanh(np.sin(2*np.pi*freq*2*t) * 3)
    env = np.ones(n)
    release = min(int(0.02 * sr), n)
    env[-release:] = np.linspace(1, 0, release)
    return wave * env * vol

def eerie_pad(freq, dur, vol=0.2):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + np.sin(2*np.pi*freq*1.008*t) * 0.8
          + 0.2 * np.sin(2*np.pi*freq*0.5*t))
    attack  = min(int(0.4 * sr), n)
    release = min(int(0.4 * sr), n)
    env = np.ones(n)
    env[:attack]   = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    return wave * env * vol

def sine_pure(freq, dur, vol=0.22):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = np.sin(2*np.pi*freq*t)
    attack  = min(int(0.3 * sr), n)
    release = min(int(0.3 * sr), n)
    env = np.ones(n)
    env[:attack]   = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    return wave * env * vol

def flute(freq, dur, vol=0.25):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = np.random.randn(n) * 0.04
    wave = np.sin(2*np.pi*freq*t) + 0.15*np.sin(4*np.pi*freq*t) + noise
    attack  = min(int(0.15 * sr), n)
    release = min(int(0.1  * sr), n)
    env = np.ones(n)
    env[:attack]   = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    return wave * env * vol

def clean_bass(freq, dur, vol=0.4):
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = (np.sin(2*np.pi*freq*t)
          + 0.3 * np.sin(4*np.pi*freq*t))
    env = np.exp(-t * 3.0)
    attack = min(int(0.01 * sr), n)
    env[:attack] = np.linspace(0, 1, attack)
    return wave * env * vol

def sub_bass(freq, dur, vol=0.5):
    freq = freq * 0.5
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False)
    wave = np.sin(2*np.pi*freq*t)
    env = np.exp(-t * 1.5)
    attack = min(int(0.02 * sr), n)
    env[:attack] = np.linspace(0, 1, attack)
    return wave * env * vol

def get_syllables(text):
    words = text.split()
    syllables = []
    for word in words:
        parts = dic.inserted(word).split("-")
        syllables.append(parts)  # keep word grouping
    return syllables

# ── Percussion ────────────────────────────────────────────────────────────────

def kick_normal(vol=0.7):
    dur = 0.15
    n = int(dur * sr)
    t = np.linspace(0, dur, n)
    freq_env = np.exp(-t * 30) * 150 + 40
    wave = np.sin(2*np.pi * np.cumsum(freq_env) / sr)
    return wave * np.exp(-t * 20) * vol

def kick_hard(vol=0.9):
    dur = 0.12
    n = int(dur * sr)
    t = np.linspace(0, dur, n)
    freq_env = np.exp(-t * 40) * 200 + 50
    wave = np.sin(2*np.pi * np.cumsum(freq_env) / sr)
    return wave * np.exp(-t * 30) * vol

def kick_deep(vol=0.85):
    dur = 0.25
    n = int(dur * sr)
    t = np.linspace(0, dur, n)
    freq_env = np.exp(-t * 15) * 80 + 30
    wave = np.sin(2*np.pi * np.cumsum(freq_env) / sr)
    return wave * np.exp(-t * 8) * vol

def snare_normal(vol=0.4):
    dur = 0.1
    n   = int(dur * sr)
    t   = np.linspace(0, dur, n)
    wave = np.random.randn(n) * 0.7 + np.sin(2*np.pi*180*t) * 0.3
    return wave * np.exp(-t * 35) * vol

def snare_hard(vol=0.55):
    dur = 0.08
    n   = int(dur * sr)
    t   = np.linspace(0, dur, n)
    wave = np.random.randn(n) * 0.8 + np.sin(2*np.pi*220*t) * 0.4
    return wave * np.exp(-t * 50) * vol

def snare_soft(vol=0.2):
    dur = 0.15
    n   = int(dur * sr)
    wave = np.random.randn(n) * 0.4
    return wave * np.exp(-np.linspace(0,1,n) * 20) * vol

def hihat_tight(vol=0.12):
    n = int(0.025 * sr)
    noise = np.random.randn(n)
    return noise * np.exp(-np.linspace(0,1,n) * 70) * vol

def hihat_open(vol=0.1):
    n = int(0.2 * sr)
    noise = np.random.randn(n)
    return noise * np.exp(-np.linspace(0,1,n) * 10) * vol

def hihat_loud(vol=0.25):
    n = int(0.025 * sr)
    noise = np.random.randn(n)
    return noise * np.exp(-np.linspace(0,1,n) * 70) * vol

def clap(vol=0.5):
    n = int(0.07 * sr)
    noise = np.random.randn(n)
    return noise * np.exp(-np.linspace(0,1,n) * 35) * vol

def tambourine(vol=0.15):
    n = int(0.06 * sr)
    t = np.linspace(0, 0.06, n)
    wave = np.sin(2*np.pi*3000*t) * np.random.randn(n) * 0.5
    return wave * np.exp(-np.linspace(0,1,n) * 40) * vol

def rim(vol=0.3):
    n = int(0.05 * sr)
    t = np.linspace(0, 0.05, n)
    wave = np.sin(2*np.pi*900*t)
    return wave * np.exp(-t * 90) * vol

# ── Scales ────────────────────────────────────────────────────────────────────

def build_scale(root_hz, intervals):
    return [root_hz * (2 ** (i/12)) for i in intervals]

SCALES = {
    "happy":     build_scale(523.25, [0,2,4,7,9,12,14,16,19,21]),
    "sad":       build_scale(110.00, [0,2,3,5,7,8,10,12,14,15]),
    "angry":     build_scale(146.83, [0,1,3,5,7,8,10,12,13,15]),
    "romantic":  build_scale(277.18, [0,2,4,5,7,9,11,12,14,16]),
    "energetic": build_scale(659.25, [0,2,4,5,7,9,11,12,14,16,17,19]),  # E6 highest
    "dark":      build_scale(61.74,  [0,2,3,5,6,8,9,11,12,14]),
    "calm":      build_scale(392.00, [0,2,4,6,7,9,11,12,14,16]),
}

BASS_ROOTS = {
    "happy":     [261.63, 196.00, 174.61, 220.00],
    "sad":       [55.00,  43.65,  65.41,  49.00],
    "angry":     [73.42,  55.00,  61.74,  65.41],
    "romantic":  [138.59, 103.83, 110.00, 123.47],
    "energetic": [82.41,  73.42,  87.31,  77.78],
    "dark":      [30.87,  36.71,  41.20,  38.89],
    "calm":      [196.00, 130.81, 164.81, 110.00],
}

CHORDS = {
    "happy":     [[0,4,7],  [9,12,16],  [5,9,12],  [7,11,14]],
    "sad":       [[0,3,7],  [5,8,12],   [8,11,15], [7,10,14]],
    "angry":     [[0,3,7],  [1,4,8],    [5,8,12],  [3,6,10]],
    "romantic":  [[0,4,7],  [9,13,16],  [5,9,12],  [4,7,11]],
    "energetic": [[0,4,7],  [7,11,14],  [9,13,16], [5,9,12]],
    "dark":      [[0,3,6],  [8,11,14],  [5,8,11],  [2,5,8]],
    "calm":      [[0,4,7],  [6,9,13],   [7,11,14], [5,9,12]],
}

DRUMS = {
    "happy": {
        "kick":  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        "snare": [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        "hh":    [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
        "hh_o":  [0,0,0,0, 0,0,0,1, 0,0,0,0, 0,0,0,1],
        "extra": [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    },
    "sad": {
        "kick":  [1,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "snare": [0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,0],
        "hh":    [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "hh_o":  [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "extra": [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
    },
    "angry": {
        "kick":  [1,0,1,0, 1,1,0,1, 1,0,1,0, 1,1,1,0],
        "snare": [0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1],
        "hh":    [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
        "hh_o":  [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "extra": [0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1],
    },
    "romantic": {
        "kick":  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
        "snare": [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        "hh":    [0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
        "hh_o":  [0,0,0,0, 0,0,0,1, 0,0,0,0, 0,0,0,1],
        "extra": [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
    },
    "energetic": {
        "kick":  [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,1],
        "snare": [0,0,0,0, 1,0,0,1, 0,0,0,0, 1,0,1,0],
        "hh":    [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
        "hh_o":  [0,0,0,0, 0,0,0,1, 0,0,0,0, 0,0,0,1],
        "extra": [0,0,0,0, 1,0,0,1, 0,0,0,0, 1,0,1,0],
    },
    "dark": {
        "kick":  [1,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "snare": [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        "hh":    [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "hh_o":  [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1],
        "extra": [0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,0,0],
    },
    "calm": {
        "kick":  [1,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "snare": [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "hh":    [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        "hh_o":  [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
        "extra": [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
    },
}

MOOD_TEMPO = {
    "happy":     124,
    "sad":        52,
    "angry":     175,
    "romantic":   66,
    "energetic": 190,
    "dark":       56,
    "calm":       48,
}

MOOD_INSTRUMENTS = {
    "happy":     (marimba,      piano,        bell),
    "sad":       (cello,        strings_slow, sine_pure),
    "angry":     (distorted,    distorted,    organ),
    "romantic":  (flute,        strings_slow, piano),
    "energetic": (synth_lead,   pluck,        bell),
    "dark":      (eerie_pad,    organ,        sine_pure),
    "calm":      (sine_pure,    flute,        strings_slow),
}

CONTOUR = {
    "happy":     "stepwise_up",
    "sad":       "stepwise_down",
    "angry":     "leaps",
    "romantic":  "arch",
    "energetic": "zigzag",
    "dark":      "chromatic_down",
    "calm":      "floating",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def detect_mood(lyrics):
    lyr = lyrics.lower()
    keywords = {
        "happy":     ["happy","joy","smile","laugh","bright","sun","cheer","fun","glad","light"],
        "sad":       ["sad","cry","tear","pain","hurt","lost","alone","grief","sorrow","miss","broken"],
        "angry":     ["angry","rage","hate","fire","burn","fight","fury","mad","scream","destroy"],
        "romantic":  ["love","heart","kiss","tender","rose","forever","darling","sweet","hold","embrace"],
        "energetic": ["run","dance","move","power","strong","alive","wild","rise","energy","go"],
        "dark":      ["dark","shadow","death","fear","cold","empty","hollow","void","silence","bleed"],
        "calm":      ["calm","peace","still","gentle","soft","quiet","dream","float","breathe","serene"],
    }
    scores = {m: sum(1 for k in kws if k in lyr) for m, kws in keywords.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "calm"


def next_note(idx, scale_len, contour, step):
    if contour == "stepwise_up":
        idx += random.choice([1, 1, 2])
        if idx >= scale_len: idx = scale_len - 1
    elif contour == "stepwise_down":
        idx -= random.choice([1, 1, 2])
        if idx < 0: idx = 0
    elif contour == "leaps":
        idx += random.choice([-5,-4,-3,3,4,5])
        idx = max(0, min(scale_len-1, idx))
    elif contour == "arch":
        mid = scale_len // 2
        idx += 1 if idx < mid else -1
        idx = max(0, min(scale_len-1, idx))
    elif contour == "zigzag":
        idx += 3 if step % 2 == 0 else -2
        idx = max(0, min(scale_len-1, idx))
    elif contour == "chromatic_down":
        idx -= 1
        if idx < 0: idx = scale_len - 1
    elif contour == "floating":
        idx += random.choice([-1, 0, 0, 0, 1])
        idx = max(0, min(scale_len-1, idx))
    return idx


def place(track, buf, pos):
    if pos >= len(track) or len(buf) == 0:
        return
    end = min(pos + len(buf), len(track))
    track[pos:end] += buf[:end - pos]


# ── Main ──────────────────────────────────────────────────────────────────────

def generate_tune_from_lyrics(lyrics):
    try:
        from audiocraft.models import MusicGen
        import torchaudio
        model = MusicGen.get_pretrained('facebook/musicgen-small')
        model.set_generation_params(duration=60, use_sampling=True, top_k=250)
        wav = model.generate([lyrics[:60] + " instrumental"])
        os.makedirs("static", exist_ok=True)
        torchaudio.save("static/song.wav", wav[0].cpu(), 32000)
        return "song.wav"
    except Exception as e:
        print(f"[MusicGen fallback] {e}")

    # ── Mood setup ─────────────────────────────────────────────
    mood     = detect_mood(lyrics)
    tempo    = MOOD_TEMPO[mood]
    scale    = SCALES[mood]
    bass_rt  = BASS_ROOTS[mood]
    chords   = CHORDS[mood]
    drum_pat = DRUMS[mood]
    contour  = CONTOUR[mood]
    mel_inst, chord_inst, fill_inst = MOOD_INSTRUMENTS[mood]

    print(f"[Audio] Mood={mood} | Tempo={tempo}bpm")

    total  = int(sr * DURATION)
    step_n = int(sr * 60 / tempo / 4)
    beat_n = step_n * 4
    bar_n  = beat_n * 4

    melody_t = np.zeros(total)
    chord_t  = np.zeros(total)
    bass_t   = np.zeros(total)
    drum_t   = np.zeros(total)

    # ── DRUMS (unchanged) ─────────────────────────────────────
    kick_buf = kick_normal()
    snare_buf = snare_normal()
    hh_buf = hihat_tight()
    hho_buf = hihat_open()
    extra_buf = np.zeros(10)

    for s in range(total // step_n):
        p   = s % 16
        pos = s * step_n
        if drum_pat["kick"][p]:  place(drum_t, kick_buf,  pos)
        if drum_pat["snare"][p]: place(drum_t, snare_buf, pos)
        if drum_pat["hh"][p]:    place(drum_t, hh_buf,    pos)
        if drum_pat["hh_o"][p]:  place(drum_t, hho_buf,   pos)
        if drum_pat["extra"][p]: place(drum_t, extra_buf, pos)

    # ── ✅ NEW: SYLLABLE-BASED MELODY ──────────────────────────
    words_syllables = get_syllables(lyrics)
    print("\n--- SYLLABLE BREAKDOWN ---")
    total_syllables = sum(len(w) for w in words_syllables)
    print("Words + syllables:", words_syllables)
    print("Total syllables:", total_syllables)
    mel_pos   = 0
    scale_idx = len(scale) // 3
    step      = 0

    base_duration = step_n * 2

    for word in words_syllables:
        for syl in word:
            if mel_pos >= total:
                break

            scale_idx = next_note(scale_idx, len(scale), contour, step)
            freq = scale[scale_idx]

            # duration based on syllable size
            if len(syl) <= 2:
                dur_n = base_duration
            elif len(syl) <= 4:
                dur_n = base_duration * 2
            else:
                dur_n = base_duration * 3

            dur_s = dur_n / sr
            buf = mel_inst(freq, dur_s, vol=0.42)

            place(melody_t, buf, mel_pos)

            mel_pos += dur_n
            step += 1

        # small pause after each word
        mel_pos += step_n

    # ── CHORDS (same as your code) ────────────────────────────
    chord_rhythm = bar_n
    root_hz   = scale[0]
    chord_pos = 0
    ci        = 0

    while chord_pos < total:
        ivs   = chords[ci % len(chords)]
        freqs = [root_hz * (2 ** (iv/12)) for iv in ivs]
        dur_s = chord_rhythm / sr * 0.92
        buf   = np.zeros(chord_rhythm)

        for f in freqs:
            b = chord_inst(f, dur_s, vol=0.15)
            buf[:len(b)] += b

        place(chord_t, buf, chord_pos)
        chord_pos += chord_rhythm
        ci += 1

    # ── BASS (same) ───────────────────────────────────────────
    bass_rhythm = beat_n
    bass_pos = 0
    bi = 0

    while bass_pos < total:
        root = bass_rt[bi % len(bass_rt)]
        dur_s = bass_rhythm / sr * 0.82
        buf = clean_bass(root, dur_s, vol=0.4)

        place(bass_t, buf, bass_pos)

        bass_pos += bass_rhythm
        bi += 1

    # ── MIX ───────────────────────────────────────────────────
    mix = melody_t + chord_t + bass_t + drum_t

    peak = np.max(np.abs(mix))
    if peak > 0:
        mix = mix / peak * 0.88

    fade = int(sr * 2)
    mix[:fade]  *= np.linspace(0, 1, fade)
    mix[-fade:] *= np.linspace(1, 0, fade)

    os.makedirs("static", exist_ok=True)
    sf.write("static/song.wav", mix.astype(np.float32), sr)

    return "song.wav"