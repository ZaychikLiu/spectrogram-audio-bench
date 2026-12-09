# Spectrogram Audio Bench

Controlled benchmark comparing **zero-shot spectrogram image editing** (`gemini-nano-banana-3`) against **pure Python DSP** (`noisereduce` / TSNR+HRNR+MMSE-LSA / LPC / syrinx synthesis), anchored by a **zero-edit 8-bit STFT PNG round-trip control**.

Companion interactive writeup (with playable blind A/B/C listening arena and pixel-level STFT wipe slider):
- English: https://zaychikliu.github.io/blog/2026/spectrogram-image-edit-vs-dsp-audio-bench/
- Chinese: https://zaychikliu.github.io/blog/2026/spectrogram-image-edit-vs-dsp-audio-bench/?lang=zh

## Measured Summary

| Task | Arm | Key Acoustic Metrics | ASR Check (`faster-whisper base`) |
| :--- | :--- | :--- | :--- |
| T1 Denoise (8 dB noise) | Control (Clean RT) | SI-SNR `-22.03 dB`, LSD `24.67 dB`, floor `-39.95 dBFS` | Word recall `0.952` |
| T1 Denoise (8 dB noise) | Route 1 (Image-Edit) | SI-SNR `-25.18 dB`, LSD `27.56 dB`, floor `-60.49 dBFS` | Word recall `0.857` (`>4 kHz` smoothed) |
| T1 Denoise (8 dB noise) | Route 2 (Pure DSP) | SI-SNR `+17.11 dB` (`+9.11 dB`), LSD `33.43 dB`, floor `-43.25 dBFS` | Word recall `0.952` |
| T2 Birdsong (Mandarin) | Route 1 (Image-Edit) | 0–3 kHz LSD `6.95 dB`, 2.5–8 kHz ratio `0.0942` | 1 homophone slip |
| T2 Birdsong (Mandarin) | Route 2 (Pure DSP) | 0–3 kHz LSD `1.75 dB`, 2.5–8 kHz ratio `0.0230` | 100% exact Mandarin |
| T3a Delete Word | Route 1 (Image-Edit) | Duration delta `0.00 s`, click spike `101.39` | Surrounding recall `0.90` |
| T3a Delete Word | Route 2 (Pure DSP) | Duration delta `-0.377 s`, click spike `98.24` | Surrounding recall `1.000` |
| T3b 0.35s Gap Inpaint | Route 1 (Image-Edit) | Gap/flank RMS `1.161`, LSD `20.19 dB` | `"inside me"` (`0.889`) |
| T3b 0.35s Gap Inpaint | Route 2 (Pure DSP) | Gap/flank RMS `0.544`, LSD `1.72 dB` | `"behind me"` (`0.889`) |

Measured JSON artifacts from the isolated runs are stored in `results/`:
- `results/dataset_manifest.json`
- `results/metrics.json`
- `results/route1_run_log.json`
- `results/route2_run_log.json`

## Quick Reproduction

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python \
  numpy scipy librosa soundfile matplotlib pillow noisereduce faster-whisper
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/prepare_dataset.py
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/evaluate.py
```

`scripts/spec_codec.py` provides the deterministic borderless linear-STFT PNG codec (`N_FFT=1024`, `HOP_LENGTH=256`, `SR=22050`, `[-80, 0] dB`, 64-iter Griffin-Lim) with automatic bicubic resizing back to `(n_frames, n_bins)` on decode.

## Licensing & Attribution

- **Benchmark code (`scripts/*.py`)**: MIT License (see `LICENSE`).
- **Original documentation & benchmark figures**: CC BY 4.0.
- **Third-party audio inputs & prior demos**: See `NOTICE.md`.

## Citation

```bibtex
@misc{liu2026spectrogramaudio,
  title  = {Spectrogram Audio Bench: Controlled Benchmark of Spectrogram Image Editing vs. Pure Python DSP},
  author = {Feiyang Liu},
  year   = {2026},
  month  = {dec},
  url    = {https://zaychikliu.github.io/blog/2026/spectrogram-image-edit-vs-dsp-audio-bench/},
  note   = {Code: https://github.com/ZaychikLiu/spectrogram-audio-bench}
}
```
