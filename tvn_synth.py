#!/usr/bin/env python3
"""TVN (tiny-voca-neural) Egyptian code-switching TTS wrapper.

This script is intended to bypasse PyTorch entirely and instead use the repo's ONNX model using onnxruntime.

Total deps: numpy + onnxruntime (~60 MB) instead of torch (~2 GB).

The sentence-splitting helpers (_sentences, _finished, _shorter) are
adapted from tiny_voca/infer.py to avoid its module-level torch import.

Usage:
    python tvn_synth.py --text "hello" --voice female --output out.wav
    python tvn_synth.py --text-file input.txt --voice male --speed 1.0 --output out.wav
"""
import argparse
import importlib.util
import os
import re
import sys
import wave

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(HERE, "code")
ONNX_PATH = os.path.join(HERE, "tiny-voca-neural-egyptian-fp32.onnx")
ESPEAK_ROOT = os.path.join(HERE, "espeak-arz", "build")
DIZIONE_DATA = os.path.join(HERE, "phonemizer")

os.environ["ARZ_ESPEAK_ROOT"] = ESPEAK_ROOT
os.environ["DIZIONE_DATA"] = DIZIONE_DATA
sys.path.insert(0, CODE_DIR)

# Load text.py directly (bypasses tiny_voca/__init__.py which imports torch)
_spec = importlib.util.spec_from_file_location(
    "_tvn_text", os.path.join(CODE_DIR, "tiny_voca", "text.py")
)
_tvn_text = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tvn_text)
phonemize = _tvn_text.phonemize
NothingToPronounce = _tvn_text.NothingToPronounce

VOICE_MAP = {"male": 0, "female": 1, "arzcs_male": 0, "arzcs_female": 1}
SAMPLE_RATE = 24000
PEAK = 0.99
MAX_TOKENS = 500  # 512 - 12, matching speak_text's limit

# --- Sentence splitting (from tiny_voca.infer, copied to avoid torch) ---
_SPACE = re.compile(r"[\s\uFEFF]+")
_SENT_END = re.compile(r"""(?:(?<=[.!?؟…])|(?<=[.!?؟…]["')\]»]))\s+(?=\S)""")
_NOT_END = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE | re.ASCII,
)
_NOT_END_AR = re.compile(r"(?:^|[\s(])(?:[\u0621-\u064A]\.)+$")
_CLAUSE_END = re.compile(r"(?<=[,;:—،؛])\s+")
_TEXT_END = re.compile(r"[\s\uFEFF]+$")
_CLOSING = "\"'”’)]»"


def _sentences(text):
    parts, cur = [], ""
    for piece in _SENT_END.split(_SPACE.sub(" ", text).strip()):
        cur = f"{cur} {piece}" if cur else piece
        if not _NOT_END.search(cur) and not _NOT_END_AR.search(cur):
            parts.append(cur)
            cur = ""
    if cur:
        parts.append(cur)
    return [p for p in parts if any(c.isalnum() for c in p)]


def _finished(text):
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(c.isalnum() for c in last):
        marked = last.rstrip(_CLOSING)[-1:] in ".!?…,;:"
    else:
        marked = any(c in ".!?…" for c in last) or last in (",", ";", ":")
    return text if marked else body + "."


def _shorter(text):
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def _limit_peak(wave, peak=PEAK):
    loudest = float(np.abs(wave).max()) if len(wave) else 0.0
    return wave * (peak / loudest) if loudest > peak else wave


def _write_wav(path, audio, sr=SAMPLE_RATE):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description="TVN Egyptian code-switching TTS")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="Text to synthesize")
    src.add_argument("--text-file", help="Read text from file (UTF-8)")
    ap.add_argument("--voice", default="female", choices=sorted(VOICE_MAP))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--output", required=True, help="Output WAV path")
    args = ap.parse_args()

    text = args.text if args.text else open(args.text_file, encoding="utf-8").read()
    if not text.strip():
        raise SystemExit("no text provided")

    voice_id = VOICE_MAP[args.voice]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(ONNX_PATH, opts, providers=["CPUExecutionProvider"])

    waves = []

    def read(piece):
        try:
            phones = phonemize(piece)
        except NothingToPronounce:
            return
        if len(phones) <= MAX_TOKENS:
            audio, _ = session.run(None, {
                "tokens": np.array([phones.ids], dtype=np.int64),
                "stress": np.array([phones.stress], dtype=np.int64),
                "voice": np.array([voice_id], dtype=np.int64),
                "speed": np.array([args.speed], dtype=np.float32),
            })
            waves.append(audio[0])
            return
        for part in _shorter(piece) or []:
            read(part)

    for sent in _sentences(_finished(text)):
        read(sent)

    if not waves:
        raise SystemExit("nothing to pronounce")

    gap = np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
    parts = []
    for i, w in enumerate(waves):
        if i:
            parts.append(gap)
        parts.append(w)
    out = _limit_peak(np.concatenate(parts))
    _write_wav(args.output, out)
    print(f"Wrote {len(out) / SAMPLE_RATE:.2f}s → {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
