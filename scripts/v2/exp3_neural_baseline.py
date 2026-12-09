"""Experiment 3: Dedicated Neural Audio Denoising Baseline (Route 3 - Demucs htdemucs)."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from faster_whisper import WhisperModel

SR_EVAL = 22050


def load_wav(path: str | Path, sr: int = SR_EVAL) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float64)


def align_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(a), len(b))
    return a[:n], b[:n]


def si_snr(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = align_pair(est, ref)
    est = est - np.mean(est)
    ref = ref - np.mean(ref)
    proj = (np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)) * ref
    noise = est - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def log_spectral_distance(est: np.ndarray, ref: np.ndarray, fmin: float = 0.0, fmax: float | None = None) -> float:
    est, ref = align_pair(est, ref)
    S_est = np.abs(librosa.stft(est, n_fft=1024, hop_length=256)) + 1e-7
    S_ref = np.abs(librosa.stft(ref, n_fft=1024, hop_length=256)) + 1e-7
    freqs = librosa.fft_frequencies(sr=SR_EVAL, n_fft=1024)
    mask = freqs >= fmin
    if fmax is not None:
        mask &= freqs <= fmax
    S_est_n = S_est[mask] / (np.max(S_est[mask]) + 1e-9)
    S_ref_n = S_ref[mask] / (np.max(S_ref[mask]) + 1e-9)
    diff_db = np.clip(20.0 * np.log10(S_est_n + 1e-7) - 20.0 * np.log10(S_ref_n + 1e-7), -80.0, 80.0)
    return float(np.mean(np.sqrt(np.mean(diff_db ** 2, axis=0))))


def mel_l1_db(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = align_pair(est, ref)
    M_est = librosa.feature.melspectrogram(y=est, sr=SR_EVAL, n_fft=1024, hop_length=256, n_mels=80)
    M_ref = librosa.feature.melspectrogram(y=ref, sr=SR_EVAL, n_fft=1024, hop_length=256, n_mels=80)
    return float(np.mean(np.abs(librosa.power_to_db(M_est + 1e-9, ref=np.max) - librosa.power_to_db(M_ref + 1e-9, ref=np.max))))


def noise_floor_dbfs(y: np.ndarray) -> float:
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    return float(20.0 * np.log10(max(float(np.percentile(rms, 10)), 1e-7)))


def normalize_words(text: str) -> list[str]:
    return [w for w in "".join(c.lower() if (c.isalnum() or c.isspace()) else " " for c in text).split() if w]


def word_recall(ref_words: list[str], hyp_words: list[str]) -> float:
    hyp_set = list(hyp_words)
    hits = 0
    for w in ref_words:
        if w in hyp_set:
            hits += 1
            hyp_set.remove(w)
    return round(hits / max(len(ref_words), 1), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Demucs htdemucs Route 3 Baseline")
    parser.add_argument("--v1-root", default="./data_v1")
    parser.add_argument("--v2-root", default="./outputs_v2")
    args = parser.parse_args()

    v1 = Path(args.v1_root)
    v2 = Path(args.v2_root)
    out_dir = v2 / "outputs" / "exp3"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((v1 / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    noisy_p = Path(manifest["clips"]["clip1_en_noisy"]["path"])
    clean_p = Path(manifest["clips"]["clip1_en_clean"]["path"])
    ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])

    t_load0 = time.time()
    model = get_model("htdemucs")
    model.eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    load_s = time.time() - t_load0

    y_44k, _ = librosa.load(str(noisy_p), sr=model.samplerate, mono=True)
    # htdemucs expects stereo [batch, 2, samples]
    mix = torch.from_numpy(np.stack([y_44k, y_44k], axis=0).astype(np.float32)).unsqueeze(0).to(device)

    t_inf0 = time.time()
    with torch.no_grad():
        sources = apply_model(model, mix, shifts=1, split=True, overlap=0.25, progress=False)
    inf_s = time.time() - t_inf0

    vocals_idx = model.sources.index("vocals")
    vocals_44k = sources[0, vocals_idx].mean(dim=0).cpu().numpy().astype(np.float64)
    out_44k = out_dir / "t1_r3_demucs_vocals_44k.wav"
    sf.write(str(out_44k), vocals_44k, model.samplerate, subtype="PCM_16")

    vocals_22k = librosa.resample(vocals_44k, orig_sr=model.samplerate, target_sr=SR_EVAL)
    out_22k = out_dir / "t1_r3_demucs_vocals_22k.wav"
    sf.write(str(out_22k), vocals_22k, SR_EVAL, subtype="PCM_16")

    y_clean = load_wav(clean_p, sr=SR_EVAL)
    whisper = WhisperModel("base", device="cpu", compute_type="int8")
    segs, _ = whisper.transcribe(str(out_22k), language="en", vad_filter=False)
    tr = " ".join(s.text.strip() for s in segs).strip()

    res = {
        "model_id": "demucs/htdemucs",
        "stem": "vocals",
        "sources": list(model.sources),
        "device": device,
        "model_load_s": round(load_s, 3),
        "inference_s": round(inf_s, 3),
        "wav_44k": str(out_44k),
        "wav_22k": str(out_22k),
        "metrics": {
            "si_snr_db": round(si_snr(vocals_22k, y_clean), 3),
            "lsd_full_db": round(log_spectral_distance(vocals_22k, y_clean), 3),
            "lsd_speech_0_4k_db": round(log_spectral_distance(vocals_22k, y_clean, 0.0, 4000.0), 3),
            "mel_l1_db": round(mel_l1_db(vocals_22k, y_clean), 3),
            "noise_floor_dbfs": round(noise_floor_dbfs(vocals_22k), 3),
            "asr_transcript": tr,
            "word_recall": word_recall(ref_words, normalize_words(tr)),
        },
    }
    (out_dir / "exp3_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
