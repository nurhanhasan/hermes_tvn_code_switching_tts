# hermes_tvn_code_switching_tts

Egyptian Arabic/English code-switching TTS on CPU via ONNX — no PyTorch, no GPU.

Wraps [tiny-voca-neural-egyptian-code-switching](https://huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching) as a lightweight TTS engine that speaks the way Egyptians actually talk:


https://github.com/user-attachments/assets/5c1bf4a7-466b-4bad-a52f-2b85f9a0dd01


## Why

The upstream repo's README shows a PyTorch path (~2 GB deps). This wrapper uses the repo's ONNX export instead — total footprint is **numpy + onnxruntime ≈ 60 MB**, runs at ~244× real-time on a single CPU thread.

## What's in this repo

| File | Purpose |
|------|---------|
| `tvn_synth.py` | The wrapper — text → phoneme tokens → ONNX → WAV |
| `setup.sh` | One-shot setup: downloads model, builds espeak-ng, creates venv |
| `config.example.yaml` | Hermes Agent TTS provider block (copy into your `~/.hermes/config.yaml`) |

## Setup

```bash
./setup.sh
```

This will:
1. Download the ONNX model, front-end code, and phonemizer data from HuggingFace
2. Build the espeak-ng Arabic fork (needs `cmake` + `gcc`)
3. Create a dedicated venv with `numpy` + `onnxruntime`

Total download: ~80 MB. Build time: ~30s.

## Usage

```bash
# Direct
.venv/bin/python tvn_synth.py --text "الـ meeting بتاع الـ team" --voice female --output out.wav

# From file
.venv/bin/python tvn_synth.py --text-file input.txt --voice male --speed 1.0 --output out.wav
```

Options:
- `--voice`: `female` (default) or `male`
- `--speed`: float, default 1.0 (higher = faster)
- `--output`: output WAV path (24 kHz, 16-bit mono)

## Hermes Agent integration

Add to `~/.hermes/config.yaml`:

```yaml
tts:
  provider: tvn
  providers:
    tvn:
      type: command
      command: "/path/to/this/repo/.venv/bin/python /path/to/this/repo/tvn_synth.py --text-file {input_path} --voice {voice} --output {output_path}"
      voice: female
      output_format: wav
      timeout: 120
```

Replace `/path/to/this/repo` with the actual path. Restart the gateway after editing.

## How it works

```
text
  │
  ▼  front-end (espeak-ng fork + dizione) — pure Python + C binary
phoneme tokens [int64]
  │
  ▼  ONNX model (onnxruntime, CPU)
audio waveform [float32, 24 kHz]
  │
  ▼  peak-limit + 150ms inter-sentence gap
WAV output
```

The sentence-splitting helpers are adapted from `tiny_voca/infer.py` to avoid its module-level torch import.

## Requirements

- Python 3.10+
- `cmake`, `gcc` (for espeak-ng build)
- `uv` or `pip` (for venv)
- ~200 MB disk (model + build artifacts + venv)

## License

MIT — see [LICENSE](LICENSE).

The upstream model is Apache 2.0 by [oddadmix](https://huggingface.co/oddadmix).
