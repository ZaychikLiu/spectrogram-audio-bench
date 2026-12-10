# Spectrogram Audio Bench

5-task diagnostic study (**4 public speech clips + 1 unseen synthetic melody, 79 evaluated WAV artifacts**) comparing three audio-editing paradigms:

1. **Image-Edit** (`gemini-nano-banana-3` editing borderless 8-bit STFT PNGs under `GL64`, `OrigPhase`, `SoftMask`, `Hybrid-Phase`, and `Mel8bit+Vocos`)
2. **Dedicated Audio Models** (`demucs/htdemucs` source separation and `charactr/vocos-mel-24khz` neural vocoder)
3. **Code-Gen LLMs** (isolated 1-shot `gemini-4-neon-high`, `gemini-4-hydrogen-high`, and `gemini-3.8-flash-tiered` across `Blind`, `Vision PNG`, and `Native WAV` inputs, plus an iterative DSP agent baseline `scripts/iterative_dsp_agent.py`), anchored by zero-edit codec round-trips.

Interactive writeup (blind audio auditioning, synchronized STFT wipe slider, and 5-trace trajectory inspector):
- English: https://zaychikliu.github.io/blog/2026/spectrogram-image-edit-vs-dsp-audio-bench/
- Chinese: https://zaychikliu.github.io/blog/2026/spectrogram-image-edit-vs-dsp-audio-bench/?lang=zh

## 5-Task Benchmark Suite

| Task ID | Description | Source Clip | Key Challenge |
| :--- | :--- | :--- | :--- |
| **T1 Denoise** | Speech denoising (`8 dB` white noise) | LibriSpeech `1688-142285-0007` (`7.30 s`) | Suppress static while preserving phase and `>4 kHz` consonants |
| **T2 Birdsong** | Mandarin + birdsong addition | FunASR `asr_example_zh.wav` (`4.56 s`) | Synthesize natural chirps without corrupting `0–3 kHz` vocals |
| **T3 Word Cut** | Single-word excision (`"shocked"`) | LibriSpeech `1688-142285-0007` (`7.30 s`) | Localize word boundaries and shorten duration click-free |
| **T4 Gap Inpaint** | `0.35 s` masked gap inpainting | VOiCES `sp0307-ch127535-sg0042` (`3.63 s`) | Reconstruct `[1.835, 2.185]` s (`"curiosity beside me"`) untouched elsewhere |
| **T5 Unseen Melody** | Unseen `44.1 kHz` physical synthesis | Synthetic (`8.00 s`) | Notes `D5, B4, G#5, E5, C#5, A5`, `F-major` triad, `500 -> 1500 Hz` chirp |

## Headline Findings

### 1. Paradigm & Phase Bottlenecks (`T1–T4`)
- **8-bit Image-Edit (`GL64`) collapses on waveform metrics** even with zero edits (`T1 Control SI-SNR = -22.03 dB`, `T1 NB3+GL64 = -25.18 dB`), because discarding STFT phase prevents coherent waveform cancellation.
- **Preserving source phase (`SoftMask`) rescues NB3 denoising** (`+7.48 dB` on initial edit, `+7.08 ± 1.21 dB` across `N=3` seeds), while confining 64-iter GL solely to the missing gap (`Hybrid-Phase Splice` on `T4`) lifts untouched-region SI-SNR from `-14.70 dB` to `+34.08 dB` (`LSD = 2.25 dB`).
- **Dedicated Audio anchors**: `demucs/htdemucs` (`vocals` stem, `2.65 s` on Apple MPS) hits the strongest pure-spectral match on T1 (`LSD = 21.80 dB`, `SI-SNR = +9.93 dB`, Whisper recall `0.762`), whereas `Vocos` degrades under live `16:9` Mel aspect stretching (`T1 recall = 0.333`). Iterative DSP tuning (`scripts/iterative_dsp_agent.py`, TSNR+HRNR+MMSE-LSA on `xhigh`) achieves `+17.11 dB` (`recall = 0.952`).
- **Time-axis deletion exposes canvas limits (`T3`)**: NB3 operates on a locked pixel canvas (`0.00 s` delta) and smeared `/ʃ/` into Whisper non-word `"roctor"` across 4 passes (`815 s`), while Python DSP zero-crossing cuts remove `"shocked"` cleanly (`-0.377 s`, surrounding recall `1.000`).

### 2. Unseen `8 s` Physical Sequence (`T5`)
- **Anti-Glow + No-Vertical-Streak constraints** cut NB3 `8 kHz` inter-harmonic haze **123×** (`15.27 -> 0.124 u8`), cut onset error (`9.7 -> 3.2 ms`), raise simultaneous triad recovery (`0/3 -> 3/3`), and keep `~21.7–45.9 cents` flat pitch error due to `8-bit` linear grid quantization (`21.53 Hz/bin`).
- **1-Shot LLM `SVG -> PNG -> GL64` vs. `Python Synth`**: Both `Neon` and `Hydrogen` hit `32.49 cents` (`3/3` triad) via hand-coded SVG, whereas `3.8 Flash` triggers W3C's `objectBoundingBox` trap on zero-height `<line y1==y2>` gradients (`879.04 cents`, `0/6` notes within `50c`). Generating waveforms directly in `1-Shot Python Synth` eliminates grid quantization and ties all three LLMs at **`2.10 cents` (`6/6` notes within `15c`, $R^2 = 1.000$)**.

### 3. Fair Isolated 1-Shot LLM Arena (`33/33` Verified Runs)
Using byte-identical prompts (`results/exp7_canonical_prompts.json`), `outside-of-project` isolation, `100%` model-ID preflight checks (`results/exp7_preflight.json`), and `100%` single-shot execution (`gemini-3.6-flash` and `gemini-3.1-pro` returned HTTP 400 `unknown model` and were excluded without substitution):

| Task & Modality | Metrics | Neon (`neon-high`) | Hydrogen (`hydrogen-high`) | 3.8 Flash (`flash-tiered`) | Anchor Baselines |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T1` Blind (0 tools) | SI-SNR / LSD / Recall | `+8.81 / 33.76 / 0.905` | `+8.81 / 30.36 / 0.905` | `+14.96 / 42.67 / 0.857` | Iter DSP `+17.11 dB` |
| `T1` Vision PNG | SI-SNR / LSD / Recall | `+7.83 (N=3 +7.78) / 24.97 / 0.905` | `+7.05 / 32.54 / 0.857` | `+6.46 / 32.25 / 0.905` | Demucs `+9.93 / 21.80` |
| `T1` Native WAV | SI-SNR / LSD / Recall | `+7.54 / 36.23 / 0.905` | `+6.57 / 40.93 / 0.905` | `+9.34 / 46.79 / 0.905` | NB3 SoftMask `+7.08` |
| `T2` Vision PNG | 0–3k LSD / Raw ZH / Simp-Norm | `0.153 / 0.421 / 0.737` | `0.092 / 0.526 / 0.895` | `0.110 / 0.526 / 0.895` | NB3 GL64 `6.948 / 0.895` |
| `T2` Native WAV | 0–3k LSD / HF Share / ZH Recall | `1.366 / 0.0082 / 1.000` | `1.118 / 0.0074 / 0.947` | `1.164 / 0.0042 / 1.000` | Iter DSP `1.75 / 1.000` |
| `T3` Vision PNG | Delta s / Surrounding Recall | `-0.311 s / 0.950` | `-0.345 s / 0.950` | `-0.377 s / 1.000` | Iter DSP `-0.377 / 1.000` |
| `T3` Native WAV | Delta s / Surrounding Recall | `-0.325 s / 0.950` | `-0.359 s / 0.950` | `-0.356 s / 0.950` | NB3 `0.000 s (roctor)` |
| `T4` Vision PNG | Full SNR / Untouched / LSD | `+6.08 / +34.08 / 1.95` | `+7.52 / +34.08 / 1.51` | `+7.27 / +34.08 / 1.81` | NB3 Hybrid `+4.60 / 2.25` |
| `T4` Native WAV | Full SNR / Untouched / LSD | `+7.46 / +34.08 / 2.20` | `+6.23 / +34.08 / 2.51` | `+7.74 / +34.08 / 1.60` | Iter DSP `+8.21 / 1.72` |
| `T5` SVG / Synth | Pitch Error (`cents`) | `32.49c SVG` / `2.10c Code` | `32.49c SVG` / `2.10c Code` | `879.04c SVG` / `2.10c Code` | NB3 8k AntiGlow `21.70c` |

- Note on `T2` Vision `Simp-Norm`: `faster-whisper base` outputs Traditional Chinese under high-frequency birdsong; normalizing Traditional-to-Simplified yields `14/19 = 0.737` (Neon) and `17/19 = 0.895` (Hydrogen, 3.8 Flash, NB3 GL64; 2 phonetic slips) while LLMs preserve `0–3 kHz` vocal fidelity 45–75× better than NB3 (`0.092–0.153` vs `6.948 dB`).
- Note on `T4` Text Disclosure: NB3's prompt contained the full transcript `"curiosity beside me"`, whereas all 1-shot LLM arms received no transcript and inferred the higher-prior continuation `"curiosity inside me"` across the `[1.835, 2.185]` s gap.

## Repository Structure, Task Crosswalk & Reproduction

**Task ID Crosswalk**: Companion blog tasks `T1–T5` map to repo script/JSON IDs as `T1 = T1`, `T2 = T2`, `T3 = T3a` (`t3a_delete_word`), `T4 = T3b` (`t3b_inpaint` / `T3b`), and `T5 = Exp2` (`exp2_unseen_melody`).

- `scripts/spec_codec.py`: Deterministic borderless linear-STFT PNG codec (`N_FFT=1024`, `HOP_LENGTH=256`, `SR=22050`, `[-80, 0] dB`, `64-iter` Griffin-Lim) with bicubic shape restoration.
- `scripts/prepare_dataset.py` & `scripts/evaluate.py`: v1 clip acquisition (`dataset/`), synthetic degradation, and acoustic + Whisper metric harness (`outputs/`).
- `scripts/iterative_dsp_agent.py`: Full iterative DSP agent implementation (TSNR + HRNR + cepstral SPP MMSE-LSA denoising, modulated Mandarin syrinx synthesis, WebRTC/RMS word excision, LPC+LP-PSOLA gap inpainting).
- `scripts/v2/`: Follow-up experiments operating on `./data_v1` and `./outputs_v2` — codec/vocoder ablation (`exp1_codec_ablation.py`), unseen `8 s` melody (`exp2_unseen_melody.py`), Demucs anchor (`exp3_neural_baseline.py`), multi-seed variance (`exp4_variance.py`), pure-LLM & multi-model arena (`exp5–exp7`), report figures (`build_v2_report.py`), edit-region difference heatmaps (`make_edit_heatmaps.py`), plus raw unmodified outputs.
- `results/`: Canonical manifests, preflight logs, NB3/DSP run logs, `metrics.json`, and `v2_metrics.json`.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python \
  numpy scipy librosa soundfile matplotlib pillow noisereduce faster-whisper

# v1 baseline (reads/writes ./dataset and ./outputs)
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/prepare_dataset.py
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/evaluate.py

# v2 ablations & edit-region Δ dB heatmaps (uses ./data_v1 and ./outputs_v2)
.venv/bin/python scripts/v2/exp1_codec_ablation.py
.venv/bin/python scripts/v2/make_edit_heatmaps.py --data-dir dataset --r1-dir outputs/route1 --r2-dir outputs/route2
```

## Licensing & Attribution

- **Benchmark code (`scripts/*.py`)**: MIT License (see `LICENSE`).
- **Original documentation & benchmark figures**: CC BY 4.0.
- **Third-party audio inputs & prior demos**: See `NOTICE.md`.

## Citation

```bibtex
@misc{liu2026spectrogramimageed,
  title  = {{Editing Audio by Painting Spectrograms: Image Diffusion, Dedicated Models, and Code-Generating LLMs}},
  author = {Feiyang Liu},
  year   = {2026},
  month  = {dec},
  url    = {https://zaychikliu.github.io/blog/2026/spectrogram-image-edit-vs-dsp-audio-bench/},
  note   = {Code: https://github.com/ZaychikLiu/spectrogram-audio-bench}
}
```
