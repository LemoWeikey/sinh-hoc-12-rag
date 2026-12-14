"""Tạo nhạc nền Giáng sinh cho app: điệp khúc "Jingle Bells" (James Lord Pierpont, 1857, phạm vi công cộng).

Giai điệu, tiếng chuông, bass và lục lạc đều tổng hợp bằng numpy, không dùng file âm thanh nào tải về.
Chạy: python assets/make_jingle_bells.py  ->  assets/jingle_bells.mp3 (cần ffmpeg)
"""
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 22050
BEAT = 60 / 150
OUT = Path(__file__).with_name("jingle_bells.mp3")

HZ = {"C3": 130.81, "D3": 146.83, "F3": 174.61, "G2": 98.00, "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00}
JINGLE = [("E4", 1), ("E4", 1), ("E4", 2), ("E4", 1), ("E4", 1), ("E4", 2), ("E4", 1), ("G4", 1), ("C4", 1.5), ("D4", 0.5), ("E4", 4)]
RIDE = [("F4", 1), ("F4", 1), ("F4", 1.5), ("F4", 0.5), ("F4", 1), ("E4", 1), ("E4", 1), ("E4", 0.5), ("E4", 0.5)]
MELODY = JINGLE + RIDE + [("E4", 1), ("D4", 1), ("D4", 1), ("E4", 1), ("D4", 2), ("G4", 2)] + JINGLE + RIDE + [
    ("G4", 1), ("G4", 1), ("F4", 1), ("D4", 1), ("C4", 4)]
BASS_ROOTS = ["C3", "C3", "C3", "C3", "F3", "C3", "D3", "G2", "C3", "C3", "C3", "C3", "F3", "C3", "G2", "C3"]


def bell(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    partials = [(1.0, 1.0), (2.0, 0.45), (3.0, 0.22), (4.2, 0.12), (5.4, 0.06)]
    tone = sum(amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t * (2.5 + 1.5 * mult)) for mult, amp in partials)
    return tone * np.minimum(1.0, t / 0.004)


def bass(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)) * np.exp(-t * 3.0) * np.minimum(1.0, t / 0.01)


def sleigh(rng: np.random.Generator, seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    noise = np.diff(rng.standard_normal(len(t) + 1))
    return noise * np.exp(-t * 35.0)


def add_wrapped(track: np.ndarray, sound: np.ndarray, start: int) -> None:
    # Tail that rings past the end wraps to the start, so the loop has no click.
    idx = (start + np.arange(len(sound))) % len(track)
    np.add.at(track, idx, sound)


def render() -> np.ndarray:
    total_beats = sum(beats for _, beats in MELODY)
    track = np.zeros(int(SR * BEAT * total_beats))
    rng = np.random.default_rng(1857)
    beat = 0.0
    for note, beats in MELODY:
        add_wrapped(track, 0.5 * bell(HZ[note], 1.6), int(SR * BEAT * beat))
        beat += beats
    for bar, root in enumerate(BASS_ROOTS):
        for step, ratio in ((0, 1.0), (2, 1.5)):
            add_wrapped(track, 0.22 * bass(HZ[root] * ratio, BEAT * 1.8), int(SR * BEAT * (bar * 4 + step)))
    for eighth in range(int(total_beats * 2)):
        accent = 1.0 if eighth % 2 else 0.6
        add_wrapped(track, 0.05 * accent * sleigh(rng, 0.12), int(SR * BEAT * eighth / 2))
    return track / np.max(np.abs(track)) * 0.6


def main() -> None:
    pcm = (render() * 32767).astype(np.int16)
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "jingle.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SR)
            wav.writeframes(pcm.tobytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "96k", str(OUT)], check=True)
    print(f"{OUT} ({OUT.stat().st_size // 1024} KB, {len(pcm) / SR:.1f} giây)")


if __name__ == "__main__":
    main()
