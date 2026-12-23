"""Gesture-to-chord mapping (C major).

Usage (plays every chord):
    python chords.py
"""
import threading
import time

import numpy as np

# gesture -> (chord name, MIDI notes; 60 = middle C). no_gesture is silent.
CHORDS = {
    "one":    ("C",      [60, 64, 67]),
    "two_up": ("Dm",     [62, 65, 69]),
    "three":  ("Em",     [64, 67, 71]),
    "four":   ("F",      [65, 69, 72]),
    "palm":   ("G",      [67, 71, 74]),
    "fist":   ("Am",     [69, 72, 76]),
    "peace":  ("Bdim",   [71, 74, 77]),
    "like":   ("high C", [72, 76, 79]),
}
SAMPLE_RATE = 48000      # used without an audio device
FADE_SECONDS = 0.015     # fade-out of the previous chord


def synth_chord(notes, seconds=2.5, sr=SAMPLE_RATE):
    t = np.arange(int(seconds * sr)) / sr
    out = np.zeros_like(t)
    for note in notes + [notes[0] - 12]:
        f = 440.0 * 2 ** ((note - 69) / 12)
        for k, amp in enumerate([1.0, 0.5, 0.25, 0.12], start=1):
            if f * k < sr / 2:
                out += amp * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (1.5 + k))
    out *= np.minimum(t / 0.008, 1.0) * np.clip((seconds - t) / 0.05, 0.0, 1.0)
    return (0.3 * out / np.abs(out).max()).astype(np.float32)


class Mixer:
    """Audio callback that mixes active chords, start() fades out the others."""

    def __init__(self, sr):
        self.fade = max(1, int(FADE_SECONDS * sr))
        self.voices = []  # [wave, position, fade samples left or None]
        self.lock = threading.Lock()

    def start(self, wave):
        with self.lock:
            for v in self.voices:
                if v[2] is None:
                    v[2] = self.fade
            self.voices.append([wave, 0, None])

    def callback(self, outdata, frames, time_info, status):
        out = np.zeros(frames, np.float32)
        with self.lock:
            keep = []
            for v in self.voices:
                wave, pos, fade = v
                chunk = wave[pos:pos + frames]
                if fade is not None:
                    chunk = chunk[:fade] * (np.arange(fade, fade - min(len(chunk), fade), -1) / self.fade)
                    v[2] = fade - len(chunk)
                out[:len(chunk)] += chunk
                v[1] = pos + len(chunk)
                if v[1] < len(wave) and (v[2] is None or v[2] > 0):
                    keep.append(v)
            self.voices = keep
        outdata[:] = out[:, None]


def open_stream(sd):
    """Open WASAPI if available, otherwise the default output. Returns (stream, mixer, description)."""
    choices = [(api["default_output_device"], "WASAPI") for api in sd.query_hostapis()
               if api["name"] == "Windows WASAPI" and api["default_output_device"] >= 0]
    choices.append((None, "default output"))
    errors = []
    for device, label in choices:
        try:
            info = sd.query_devices(device, kind="output")
            sr = int(info["default_samplerate"])
            mixer = Mixer(sr)
            stream = sd.OutputStream(device=device, samplerate=sr, channels=min(2, info["max_output_channels"]),
                                     dtype="float32", latency="low", callback=mixer.callback)
            stream.start()
            return stream, mixer, f"{info['name']} via {label}, {sr} Hz, {stream.latency * 1000:.0f} ms output delay"
        except Exception as e:
            errors.append(f"{label}: {e}")
    raise RuntimeError("; ".join(errors))


class ChordPlayer:

    def __init__(self, hold=0.3, min_conf=0.6, sound=True):
        self.hold, self.min_conf = hold, min_conf
        self.stream = self.mixer = None
        sr = SAMPLE_RATE
        if sound:
            try:
                import sounddevice as sd
                self.stream, self.mixer, desc = open_stream(sd)
                sr = self.stream.samplerate
                print(f"Sound: {desc}")
            except Exception as e:
                print(f"No sound ({e}).")
        self.waves = {g: synth_chord(notes, sr=int(sr)) for g, (_, notes) in CHORDS.items()}
        self.candidate, self.since = None, 0.0
        self.playing = None  # gesture last played; None after a rest

    def update(self, gesture, conf, now=None):
        """Call once per frame (gesture None = no hand). Returns the chord name if one starts."""
        now = time.monotonic() if now is None else now
        if gesture in CHORDS and conf < self.min_conf:
            self.candidate = None
            return None
        state = gesture if gesture in CHORDS else "rest"
        if state != self.candidate:
            self.candidate, self.since = state, now
        if now - self.since < self.hold or state == self.playing:
            return None
        if state == "rest":
            self.playing = None
            return None
        self.playing = state
        self.play(state)
        return CHORDS[state][0]

    def play(self, gesture):
        if self.mixer is not None:
            self.mixer.start(self.waves[gesture])

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = self.mixer = None


if __name__ == "__main__":
    player = ChordPlayer()
    for gesture, (name, _) in CHORDS.items():
        print(f"{gesture:<8} {name}")
        player.play(gesture)
        time.sleep(1.5)
    time.sleep(1.5)
    player.close()
