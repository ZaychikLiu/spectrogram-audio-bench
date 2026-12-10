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
- `results/v2_metrics.json`

## v0.2 Supplementary Experiments

Four controlled follow-up experiments (`scripts/v2/`, metrics in `results/v2_metrics.json`) isolate codec bottlenecks, zero-shot physical reasoning on an unseen synthetic sequence, a dedicated neural baseline, and multi-seed repeatability:

1. **Exp 1 — Phase Reconstruction & Neural Vocoder (`scripts/v2/exp1_codec_ablation.py`)**:
   - **T1 Denoise**: Reusing noisy STFT phase via visual soft-masking (`SoftMask+OrigPhase`) lifts Route 1 SI-SNR by **+32.66 dB** (`-25.18 dB` → `+7.48 dB`, floor `-64.51 dBFS`, recall `0.857`). Meanwhile, `Mel8bit+Vocos` (`charactr/vocos-mel-24khz`) has an `8.69 dB` LSD / `1.000` recall clean round-trip ceiling, yet drops to `0.333` recall under live 16:9 Mel image editing due to extreme ribbon aspect-ratio stretching (`685×100`) and Vocos OOD sensitivity to binary contrast edits.
   - **T3b 0.35s Gap Inpaint**: Splicing 64-iter GL only inside the `[1.835, 2.185]s` gap (`Hybrid-Phase Splice`) boosts untouched-region SI-SNR by **+48.78 dB** (`-14.70 dB` → `+34.08 dB`) and cuts full-band LSD from `20.19 dB` to `2.25 dB` (`Mel-L1 = 1.20 dB`).
2. **Exp 2 — Unseen 8s Synthetic Sequence × 2×2 Axis/Anti-Glow + Exterior Ruler (`scripts/v2/exp2_unseen_melody.py`)**:
   - Tested on a novel 44.1 kHz sequence (`D5, B4, G#5, E5, C#5, A5`, simultaneous `F-major` triad, `500→1500 Hz` chirp; GT self-test `2.1c`):
   - **Anti-Glow + No-Vertical-Streak constraints** cut in-band inter-harmonic haze **127×** (`15.27 → 0.12 u8` at 8 kHz), cut onset error **3×** (`9.7–11.6 ms → 3.1–3.2 ms`), raise triad detection (`0/3 → 3/3` in 8k Anti-Glow; `2–3/3` in 4k Anti-Glow), and lock chirp slope to `997–999 Hz/s` ($R^2 = 1.000$).
   - Even with anti-glow or an exterior tick ruler (`Cond E`), the image model keeps a consistent `~22–46 cent` flat pitch offset on unseen frequencies.
3. **Exp 3 — Dedicated Neural Baseline (`scripts/v2/exp3_neural_baseline.py`)**:
   - `demucs/htdemucs` (`vocals` stem, Apple MPS, `2.65 s` inference) achieves the best T1 spectral match (`LSD = 21.80 dB`, `Mel-L1 = 5.40 dB`, `SI-SNR = +9.93 dB`, floor `-52.58 dBFS`), while Whisper dry-speech recall (`0.762`) trails speech-tailored Route 2 `noisereduce` (`0.952`, `SI-SNR = +17.11 dB`).
4. **Exp 4 — Multi-Seed Repeatability (`N=3` seeds, `scripts/v2/exp4_variance.py`)**:
   - `T1 SoftMask+OrigPhase`: `SI-SNR = +7.08 ± 1.21 dB`, `LSD = 30.38 ± 0.31 dB`, `word_recall = 0.857 ± 0.000`.
   - `Exp 2 Cond D (4k Anti-Glow)`: `median |cents| = 32.93 ± 1.23 c`, `onset = 3.13 ± 0.06 ms`, `triad = 2.33 ± 0.58 / 3`, `inband_haze = 0.117 ± 0.001 u8`.
5. **Exp 5 — Pure-LLM Gemini 4 Hydrogen (`scripts/v2/exp5_pure_llm_gemini.py`, verified model IDs `gemini-4-hydrogen-tiered-xhigh` / `high`, unmodified outputs in `scripts/v2/exp5_gemini_outputs/`)**:
   - **Exp 5A (`Text → SVG → PNG → 64-iter GL`)**: Both `Hydrogen-xhigh SVG` (`32.27 c`, `3.2 ms`, `3/3` triad, `0.00 u8` haze) and `Hydrogen-high SVG` (`32.49 c`, `3.5 ms`, `3/3` triad, `0.00 u8` haze) achieve `3/3` simultaneous triad recovery; matching Nano Banana 3's `32.2 c` confirms that the residual `~32 cent` offset at `0–4 kHz` stems from discrete FFT-bin/3-px quantization rather than model sloppiness.
   - **Exp 5B (`Text → 1-Shot Synth Code`)**: Hydrogen-xhigh's unmodified Python script synthesizes exact `44.1 kHz` waveforms in `0.067 s` (`2.10 c` pitch error, `6/6` within 15 cents, `3/3` triad, $R^2 = 1.000$).
   - **Exp 5C (`1-Shot Speech DSP`)**: `T1 Blind (OM-LSA)` hits `SI-SNR = +17.79 dB` (`recall = 0.857`, `0.53 s`); `T1 Vision` spots the `~8.0–8.3 kHz` cutoff in `t1_in.png` and achieves `LSD = 22.25 dB` (`recall = 0.905`, `floor = -49.07 dBFS`); `T3b Vision` (Burg LPC + LSF + LP-PSOLA) hits `Untouched SI-SNR = +34.08 dB` and the lowest `LSD Full = 1.617 dB` across all routes.
6. **Exp 6 — Complete Gemini 4 Neon Coverage (`scripts/v2/exp6_gemini4_neon.py` & `scripts/v2/exp6_neon_complete.py`, verified `gemini-4-neon-high`, unmodified outputs in `scripts/v2/exp6_neon_outputs/`)**:
   - **Exp 6A/6B (Unseen Melody)**: `Neon SVG → GL64` scores `32.49 c` (`3.5 ms` onset, `3/3` triad, `0.00 u8` haze); `Neon 1-Shot Code` hits `2.10 c` (`0.066 s`, `6/6` within 15 cents, `3/3` triad, $R^2 = 1.000$).
   - **T1 Denoise (`Blind` / `Vision N=3` / `Native WAV`)**: `Blind` (`+8.81 dB`, `LSD 33.76 dB`, `recall 0.905`); `Vision N=3` (`SI-SNR = +7.78 ± 0.05 dB`, `LSD = 22.43 ± 2.40 dB`, `recall = 0.905 ± 0.000`, Seed 3 reaches `LSD 20.22 dB`); `Native WAV` directly transcribes **100% exact ground-truth words** from the noisy clip while its unguided DSP filter yields `+7.54 dB` / `LSD 36.23 dB` / `recall 0.905`.
   - **T2 Birdsong (`Vision` / `Native Chinese WAV`)**: `Vision` keeps `0–3 kHz` speech nearly untouched (`LSD = 0.153 dB`, birdsong HF `0.0179`, Whisper `0.421` due to Traditional/homophone slips under louder high chirps); `Native WAV` transcribes exact Mandarin by ear and mixes gentle cadence-aware chirps (`0–3 kHz LSD = 1.366 dB`, `HF = 0.0082`, **100% exact Whisper Mandarin recall `1.000`**).
   - **T3a Delete Word (`Vision` / `Native WAV` zero-timestamp)**: Both excise `"shocked"` cleanly (`target_word_removed: true`, `surrounding_word_recall = 0.950`, `click = 98.8`, `delta = -0.311 s` Vision vs `-0.325 s` zero-timestamp Native Audio).
   - **T3b Gap Inpaint (`Vision` / `Native WAV`)**: Both preserve untouched speech sample-accurately (`+34.08 dB`), with `Vision` (`LSD = 1.952 dB`, `click = 20.42`) and `Native WAV` (`SI-SNR Full = +7.46 dB`, `Mel-L1 = 1.111 dB` best overall, `gap_ratio = 0.946`, `recall = 0.889`).
7. **Exp 7 — Fair Multi-Model Arena (`v0.3.0`, `scripts/v2/exp7_preflight.py`, `scripts/v2/exp7_multimodel_arena.py`, outputs in `scripts/v2/exp7_arena_outputs/`)**:
   - **Preflight Availability Gate (`results/exp7_preflight.json`)**: Live `ConversationService/CreateConversation` + `transcript.jsonl` verification confirms `gemini-4-neon-high`, `gemini-4-hydrogen-high`, and `gemini-3.8-flash-tiered` execute literally; `gemini-3.6-flash` and `gemini-3.1-pro` return HTTP 400 `unknown model` on this Antigravity server (documented honestly without substitution).
   - **33/33 Isolated & Audited LLM Runs (`11/11` canonical tasks × 3 LLMs)**: Byte-identical Exp 6 prompts via `outside-of-project` isolation, `100%` `exact_model_match`, `100%` `isolation_passed`, and `100%` `1-shot` execution (`0` modified scripts):
     - **`Exp 2` Geometry & Synth**: Both `Neon` (`32.49 c`) and `Hydrogen` (`32.49 c`) hit `3/3` triad recovery via `SVG → GL64`, whereas `3.8 Flash` triggers the W3C SVG `objectBoundingBox` trap on zero-height horizontal `<line y1==y2>` gradients (`879.04 c`, `1/3` triad). In `1-Shot Python Synth`, all 3 LLMs tie at `2.10 c` (`3/3` triad, $R^2 = 1.000$).
     - **`T1` Speech Denoise (`Blind` / `Vision` / `Native WAV`)**: `3.8 Flash Blind` preserves dry speech energy conservatively (`SI-SNR = +14.96 dB`, `floor = -35.16 dBFS`); `Neon Vision` yields the strongest LLM `LSD = 24.97 dB` (`+7.83 dB`); `Hydrogen Blind` drops the floor deepest (`-55.19 dBFS`, `Mel-L1 = 8.61 dB`). Compare anchors: `NB3 SoftMask` (`+7.08 dB`, `-64.50 dBFS`) and `Demucs htdemucs` (`+9.93 dB`, `LSD 21.80 dB`).
     - **`T2` Mandarin + Birdsong**: Under `Vision PNG`, all 3 LLMs keep `0–3 kHz` speech virtually lossless (`LSD = 0.09–0.15 dB` vs NB3's `6.95 dB`); under `Native WAV`, `Neon` and `3.8 Flash` transcribe 100% exact Mandarin by ear and hit `1.000` Simplified Whisper recall (`Hydrogen 0.947`).
     - **`T3a` Word Deletion & `T3b` Gap Inpaint**: All 3 LLMs locate `"shocked"` from raw WAV without timestamps (`duration_delta = -0.33` to `-0.36 s`, `surrounding_recall = 0.95`, `3.8 Flash Vision = 1.00`), and in `T3b` all 3 achieve `+34.08 dB` untouched SI-SNR (`Hydrogen Vision LSD = 1.505 dB`, `3.8 Flash Audio = 1.598 dB`, `Neon Audio Mel-L1 = 1.111 dB` with exact `"curiosity inside me"` reconstruction), outperforming `NB3 GL64` (`20.19 dB` LSD) and `NB3 Hybrid-Phase` (`2.25 dB` LSD).
   - Summary comparison plots: `results/plots/exp7_multimodel_matrix.png` and `results/plots/exp7_modality_and_ear.png`.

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
