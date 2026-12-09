"""Prepare benchmark audio dataset, derived noisy/gapped inputs, Whisper metadata, and Control round-trips."""

import json
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from spec_codec import SR, png_to_wav, wav_to_png

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
CONTROL_DIR = ROOT / "outputs" / "control"

SOURCES = {
    "clip1_en": "https://download.pytorch.org/torchaudio/tutorial-assets/ctc-decoding/1688-142285-0007.wav",
    "clip2_zh": "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
    "clip3_en": "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav",
}


def download_and_standardize(name: str, url: str, target_peak: float = 0.85) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"{name}_raw.wav"
    if not raw_path.exists():
        urllib.request.urlretrieve(url, str(raw_path))

    y, _ = librosa.load(str(raw_path), sr=SR, mono=True)
    # Trim excessive outer silence cleanly (top_db=35 keeps natural speech breath)
    y_trimmed, _ = librosa.effects.trim(y, top_db=35)
    # Add small 120ms silence padding on both ends for clean visual/spectral margins
    pad = np.zeros(int(0.12 * SR), dtype=np.float32)
    y_padded = np.concatenate([pad, y_trimmed, pad])

    # Cap to <= 8.0 seconds if longer, keeping from the start
    max_len = int(8.0 * SR)
    if len(y_padded) > max_len:
        y_padded = y_padded[:max_len]

    peak = float(np.max(np.abs(y_padded)))
    if peak > 1e-8:
        y_padded = (y_padded / peak) * target_peak

    out_path = DATASET_DIR / f"{name}_clean.wav"
    sf.write(str(out_path), y_padded, SR, subtype="PCM_16")
    return out_path


def make_noisy(clean_path: Path, out_path: Path, snr_db: float = 8.0, seed: int = 42) -> float:
    y, _ = librosa.load(str(clean_path), sr=SR, mono=True)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(y))
    sig_power = float(np.mean(y ** 2))
    noise_power = float(np.mean(noise ** 2))
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / (noise_power + 1e-12))
    y_noisy = y + scaled_noise
    peak = float(np.max(np.abs(y_noisy)))
    if peak > 0.98:
        y_noisy = y_noisy / peak * 0.98
    sf.write(str(out_path), y_noisy, SR, subtype="PCM_16")
    # Compute actual realized SNR
    y_clean_loaded, _ = librosa.load(str(clean_path), sr=SR, mono=True)
    y_noisy_loaded, _ = librosa.load(str(out_path), sr=SR, mono=True)
    diff = y_noisy_loaded - y_clean_loaded
    realized_snr = 10.0 * np.log10(np.mean(y_clean_loaded ** 2) / (np.mean(diff ** 2) + 1e-12))
    return float(realized_snr)


def make_gapped(
    clean_path: Path,
    out_path: Path,
    t0: float,
    t1: float,
    taper_ms: float = 5.0,
) -> None:
    y, _ = librosa.load(str(clean_path), sr=SR, mono=True)
    y_gap = y.copy()
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(y_gap), int(round(t1 * SR)))
    taper_len = min(int(round((taper_ms / 1000.0) * SR)), (i1 - i0) // 4)

    y_gap[i0:i1] = 0.0
    if taper_len > 0:
        fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, taper_len)))
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, taper_len)))
        if i0 - taper_len >= 0:
            y_gap[i0 - taper_len : i0] *= fade_out
        if i1 + taper_len <= len(y_gap):
            y_gap[i1 : i1 + taper_len] *= fade_in

    sf.write(str(out_path), y_gap, SR, subtype="PCM_16")


def transcribe(model: WhisperModel, wav_path: Path, language: str | None = None) -> dict:
    segments, info = model.transcribe(
        str(wav_path),
        language=language,
        word_timestamps=True,
        vad_filter=False,
    )
    words = []
    texts = []
    for seg in segments:
        texts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                words.append(
                    {
                        "word": w.word.strip(),
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                    }
                )
    return {
        "language": info.language,
        "text": " ".join(texts).strip(),
        "words": words,
    }


def pick_target_word(words: list[dict], duration: float) -> dict:
    """Pick a clear middle content word (>=4 chars) for T3a deletion."""
    candidates = [
        w
        for w in words
        if len("".join(c for c in w["word"] if c.isalpha())) >= 4
        and 0.25 * duration <= (w["start"] + w["end"]) / 2 <= 0.75 * duration
    ]
    if not candidates:
        candidates = words[1:-1] if len(words) > 2 else words
    # Prefer the longest candidate near the middle
    mid = duration / 2.0
    chosen = max(
        candidates,
        key=lambda w: (
            len("".join(c for c in w["word"] if c.isalpha())),
            -abs((w["start"] + w["end"]) / 2 - mid),
        ),
    )
    return chosen


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)

    c1_clean = download_and_standardize("clip1_en", SOURCES["clip1_en"])
    c2_clean = download_and_standardize("clip2_zh", SOURCES["clip2_zh"])
    c3_clean = download_and_standardize("clip3_en", SOURCES["clip3_en"])

    c1_noisy = DATASET_DIR / "clip1_en_noisy.wav"
    realized_snr = make_noisy(c1_clean, c1_noisy, snr_db=8.0, seed=42)

    whisper = WhisperModel("base", device="cpu", compute_type="int8")
    tr1 = transcribe(whisper, c1_clean, language="en")
    tr2 = transcribe(whisper, c2_clean, language="zh")
    tr3 = transcribe(whisper, c3_clean, language="en")

    d1 = float(librosa.get_duration(path=str(c1_clean)))
    d2 = float(librosa.get_duration(path=str(c2_clean)))
    d3 = float(librosa.get_duration(path=str(c3_clean)))

    target_word = pick_target_word(tr1["words"], d1)

    # Choose 0.35s gap over active speech near midpoint of clip3
    if tr3["words"]:
        mid_word = tr3["words"][len(tr3["words"]) // 2]
        center = 0.5 * (mid_word["start"] + mid_word["end"])
    else:
        center = 0.5 * d3
    gap_t0 = round(max(0.2, center - 0.175), 3)
    gap_t1 = round(min(d3 - 0.2, gap_t0 + 0.35), 3)
    c3_gapped = DATASET_DIR / "clip3_en_gapped.wav"
    make_gapped(c3_clean, c3_gapped, t0=gap_t0, t1=gap_t1)

    # Control round-trip baseline (encode -> decode with zero edits)
    control_items = {}
    for key, path in [
        ("clip1_en_clean", c1_clean),
        ("clip1_en_noisy", c1_noisy),
        ("clip2_zh_clean", c2_clean),
        ("clip3_en_clean", c3_clean),
    ]:
        png_p = CONTROL_DIR / f"{key}.png"
        meta_p = CONTROL_DIR / f"{key}.meta.json"
        wav_p = CONTROL_DIR / f"{key}_roundtrip.wav"
        meta = wav_to_png(path, png_p, meta_p)
        png_to_wav(png_p, meta_p, wav_p)
        control_items[key] = {
            "png": str(png_p),
            "meta": str(meta_p),
            "wav": str(wav_p),
            "shape_frames_bins": [meta["n_frames"], meta["n_bins"]],
        }

    manifest = {
        "sample_rate": SR,
        "clips": {
            "clip1_en_clean": {
                "path": str(c1_clean),
                "duration_s": round(d1, 3),
                "transcript": tr1["text"],
                "words": tr1["words"],
            },
            "clip1_en_noisy": {
                "path": str(c1_noisy),
                "duration_s": round(d1, 3),
                "clean_ref": str(c1_clean),
                "target_snr_db": 8.0,
                "realized_snr_db": round(realized_snr, 3),
            },
            "clip2_zh_clean": {
                "path": str(c2_clean),
                "duration_s": round(d2, 3),
                "transcript": tr2["text"],
                "words": tr2["words"],
            },
            "clip3_en_clean": {
                "path": str(c3_clean),
                "duration_s": round(d3, 3),
                "transcript": tr3["text"],
                "words": tr3["words"],
            },
            "clip3_en_gapped": {
                "path": str(c3_gapped),
                "duration_s": round(d3, 3),
                "clean_ref": str(c3_clean),
                "gap_window_s": [gap_t0, gap_t1],
                "gap_fraction": [round(gap_t0 / d3, 4), round(gap_t1 / d3, 4)],
            },
        },
        "tasks": {
            "T1_denoise": {
                "input_wav": str(c1_noisy),
                "clean_ref_wav": str(c1_clean),
                "description": "Remove broadband Gaussian white noise while preserving clean English speech.",
            },
            "T2_birdsong": {
                "input_wav": str(c2_clean),
                "description": "Add realistic natural birdsong into the Chinese speech recording while keeping the speech clear.",
            },
            "T3a_delete_word": {
                "input_wav": str(c1_clean),
                "target_word": target_word,
                "time_fraction": [
                    round(target_word["start"] / d1, 4),
                    round(target_word["end"] / d1, 4),
                ],
                "description": f"Delete the word '{target_word['word']}' and join the surrounding speech naturally.",
            },
            "T3b_inpaint": {
                "input_wav": str(c3_gapped),
                "clean_ref_wav": str(c3_clean),
                "gap_window_s": [gap_t0, gap_t1],
                "gap_fraction": [round(gap_t0 / d3, 4), round(gap_t1 / d3, 4)],
                "description": f"Naturally bridge/inpaint the 0.35s zeroed gap between {gap_t0}s and {gap_t1}s.",
            },
        },
        "control_roundtrip": control_items,
    }

    manifest_path = DATASET_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("MANIFEST_READY:", manifest_path)
    print("Clip1:", d1, "s |", tr1["text"])
    print("Target word T3a:", target_word)
    print("Clip2:", d2, "s |", tr2["text"])
    print("Clip3:", d3, "s |", tr3["text"], "| Gap:", [gap_t0, gap_t1])


if __name__ == "__main__":
    main()
