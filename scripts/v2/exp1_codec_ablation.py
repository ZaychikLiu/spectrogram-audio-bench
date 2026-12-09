"""Experiment 1: Codec, Original-Phase Soft-Mask, Hybrid Splicing & Mel+Vocos Ablation."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from PIL import Image
from vocos import Vocos

SR_LIN = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
VOCOS_SR = 24000
VOCOS_MODEL_ID = "charactr/vocos-mel-24khz"


def load_wav(path: str | Path, sr: int = SR_LIN) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float64)


def align_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(a), len(b))
    return a[:n], b[:n]


def si_snr(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = align_pair(est, ref)
    est = est - np.mean(est)
    ref = ref - np.mean(ref)
    ref_energy = np.dot(ref, ref) + 1e-12
    proj = (np.dot(est, ref) / ref_energy) * ref
    noise = est - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def log_spectral_distance(est: np.ndarray, ref: np.ndarray, fmin: float = 0.0, fmax: float | None = None) -> float:
    est, ref = align_pair(est, ref)
    S_est = np.abs(librosa.stft(est, n_fft=N_FFT, hop_length=HOP_LENGTH)) + 1e-7
    S_ref = np.abs(librosa.stft(ref, n_fft=N_FFT, hop_length=HOP_LENGTH)) + 1e-7
    freqs = librosa.fft_frequencies(sr=SR_LIN, n_fft=N_FFT)
    mask = freqs >= fmin
    if fmax is not None:
        mask &= freqs <= fmax
    S_est_n = S_est[mask] / (np.max(S_est[mask]) + 1e-9)
    S_ref_n = S_ref[mask] / (np.max(S_ref[mask]) + 1e-9)
    diff_db = 20.0 * np.log10(S_est_n + 1e-7) - 20.0 * np.log10(S_ref_n + 1e-7)
    diff_db = np.clip(diff_db, -80.0, 80.0)
    return float(np.mean(np.sqrt(np.mean(diff_db ** 2, axis=0))))


def mel_l1_db(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = align_pair(est, ref)
    M_est = librosa.feature.melspectrogram(y=est, sr=SR_LIN, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=80)
    M_ref = librosa.feature.melspectrogram(y=ref, sr=SR_LIN, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=80)
    d_est = librosa.power_to_db(M_est + 1e-9, ref=np.max)
    d_ref = librosa.power_to_db(M_ref + 1e-9, ref=np.max)
    return float(np.mean(np.abs(d_est - d_ref)))


def noise_floor_dbfs(y: np.ndarray) -> float:
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    p10 = float(np.percentile(rms, 10))
    return float(20.0 * np.log10(max(p10, 1e-7)))


def click_spike_ratio(y: np.ndarray) -> float:
    if len(y) < 10:
        return 0.0
    dy = np.abs(np.diff(y))
    return float(np.max(dy) / (np.median(dy) + 1e-6))


def normalize_words(text: str) -> list[str]:
    cleaned = "".join(c.lower() if (c.isalnum() or c.isspace()) else " " for c in text)
    return [w for w in cleaned.split() if w]


def word_recall(ref_words: list[str], hyp_words: list[str]) -> float:
    if not ref_words:
        return 1.0
    hyp_set = list(hyp_words)
    hits = 0
    for w in ref_words:
        if w in hyp_set:
            hits += 1
            hyp_set.remove(w)
    return round(hits / len(ref_words), 4)


def asr_text(whisper: WhisperModel, path: Path) -> str:
    segs, _ = whisper.transcribe(str(path), language="en", vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def save_wav(path: Path, y: np.ndarray, sr: int = SR_LIN) -> None:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.99:
        y = y / peak * 0.99
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.astype(np.float32), sr, subtype="PCM_16")


def decode_png_mag(png_path: Path, meta: dict) -> np.ndarray:
    """Decode borderless grayscale linear-STFT PNG back into linear magnitude matrix (n_bins x n_frames)."""
    n_frames = int(meta["n_frames"])
    n_bins = int(meta["n_bins"])
    db_min = float(meta["db_min"])
    db_max = float(meta["db_max"])
    ref_max = float(meta["ref_max"])
    img = Image.open(str(png_path)).convert("L")
    if img.size != (n_frames, n_bins):
        img = img.resize((n_frames, n_bins), resample=Image.Resampling.BICUBIC)
    arr = np.flipud(np.asarray(img, dtype=np.float32))
    S_db = db_min + (arr / 255.0) * (db_max - db_min)
    return ref_max * np.power(10.0, S_db / 20.0)


def istft_with_orig_phase(mag: np.ndarray, orig_wav: np.ndarray, orig_len: int) -> np.ndarray:
    Z_orig = librosa.stft(orig_wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    n_f = min(mag.shape[1], Z_orig.shape[1])
    phase = np.exp(1j * np.angle(Z_orig[:, :n_f]))
    Z_rec = mag[:, :n_f] * phase
    return librosa.istft(Z_rec, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, n_fft=N_FFT, length=orig_len)


def reconstruct_softmask_t1(in_png: Path, edited_png: Path, meta: dict, noisy_wav: np.ndarray) -> np.ndarray:
    """Use edited-vs-input spectrogram ratio as a soft Wiener mask on original complex noisy STFT."""
    S_in = decode_png_mag(in_png, meta)
    S_edit = decode_png_mag(edited_png, meta)
    # Suppress near-zero black floor explicitly, cap amplification to prevent ringing
    Z_noisy = librosa.stft(noisy_wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    n_f = min(S_in.shape[1], S_edit.shape[1], Z_noisy.shape[1])
    mask = np.clip((S_edit[:, :n_f] + 1e-6) / (S_in[:, :n_f] + 1e-6), 0.0, 1.25)
    # Where edited PNG is near pure black (-75 dB relative), force clean attenuation
    ref_max = float(meta["ref_max"])
    mask[S_edit[:, :n_f] < ref_max * (10.0 ** (-72.0 / 20.0))] = 0.0
    Z_out = mask * Z_noisy[:, :n_f]
    return librosa.istft(Z_out, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, n_fft=N_FFT, length=int(meta["orig_len"]))


def reconstruct_hybrid_t3b(edited_gl_wav: np.ndarray, gapped_wav: np.ndarray, t0_s: float, t1_s: float) -> np.ndarray:
    """Keep exact original waveform outside [t0, t1] and splice GL reconstruction inside gap with 20ms crossfade."""
    n = min(len(edited_gl_wav), len(gapped_wav))
    out = gapped_wav[:n].copy()
    i0 = max(0, int(round(t0_s * SR_LIN)))
    i1 = min(n, int(round(t1_s * SR_LIN)))
    fade = min(int(round(0.020 * SR_LIN)), (i1 - i0) // 4)
    # Match RMS scale at boundaries using surrounding context (0.25s left + right)
    ctx_l = gapped_wav[max(0, i0 - int(0.25 * SR_LIN)) : i0]
    ctx_r = gapped_wav[i1 : min(n, i1 + int(0.25 * SR_LIN))]
    ctx_ed_l = edited_gl_wav[max(0, i0 - int(0.25 * SR_LIN)) : i0]
    ctx_ed_r = edited_gl_wav[i1 : min(n, i1 + int(0.25 * SR_LIN))]
    rms_ref = float(np.sqrt(np.mean(np.concatenate([ctx_l, ctx_r]) ** 2)) + 1e-9)
    rms_ed = float(np.sqrt(np.mean(np.concatenate([ctx_ed_l, ctx_ed_r]) ** 2)) + 1e-9)
    seg = edited_gl_wav[i0:i1] * (rms_ref / rms_ed)

    w = np.ones(i1 - i0, dtype=np.float64)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        w[:fade] = ramp
        w[-fade:] = ramp[::-1]
    out[i0:i1] = (1.0 - w) * out[i0:i1] + w * seg
    return out


def mel_encode_to_png(vocos: Vocos, wav_path: Path, png_path: Path, meta_path: Path) -> dict:
    """Encode audio into Vocos 24kHz 100-band log-Mel 8-bit grayscale PNG + metadata."""
    y24, _ = librosa.load(str(wav_path), sr=VOCOS_SR, mono=True)
    y_t = torch.from_numpy(y24.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        mel = vocos.feature_extractor(y_t).squeeze(0).cpu().numpy()  # (100, n_frames)
    mel_min = float(np.min(mel))
    mel_max = float(np.max(mel))
    norm = (mel - mel_min) / max(mel_max - mel_min, 1e-6)
    u8 = np.round(np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)
    u8 = np.flipud(u8)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="L").save(str(png_path), format="PNG")
    meta = {
        "vocos_model": VOCOS_MODEL_ID,
        "sr": VOCOS_SR,
        "n_mels": int(mel.shape[0]),
        "n_frames": int(mel.shape[1]),
        "mel_min": mel_min,
        "mel_max": mel_max,
        "orig_len_24k": int(len(y24)),
        "orig_len_22k": int(round(len(y24) * SR_LIN / VOCOS_SR)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def mel_decode_png(vocos: Vocos, png_path: Path, meta: dict, out_24k_wav: Path, out_22k_wav: Path) -> np.ndarray:
    """Decode edited 8-bit Mel spectrogram PNG via Vocos back to 24kHz & 22.05kHz WAV."""
    n_mels = int(meta["n_mels"])
    n_frames = int(meta["n_frames"])
    mel_min = float(meta["mel_min"])
    mel_max = float(meta["mel_max"])
    img = Image.open(str(png_path)).convert("L")
    if img.size != (n_frames, n_mels):
        img = img.resize((n_frames, n_mels), resample=Image.Resampling.BICUBIC)
    arr = np.flipud(np.asarray(img, dtype=np.float32))
    mel_rec = mel_min + (arr / 255.0) * (mel_max - mel_min)
    mel_t = torch.from_numpy(mel_rec.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        y24 = vocos.decode(mel_t).squeeze(0).cpu().numpy().astype(np.float64)
    y24 = y24[: int(meta["orig_len_24k"])]
    save_wav(out_24k_wav, y24, sr=VOCOS_SR)
    y22 = librosa.resample(y24, orig_sr=VOCOS_SR, target_sr=SR_LIN)
    save_wav(out_22k_wav, y22, sr=SR_LIN)
    return y22


def eval_t1_row(whisper: WhisperModel, wav_path: Path, clean_ref: np.ndarray, ref_words: list[str]) -> dict:
    y = load_wav(wav_path, sr=SR_LIN)
    tr = asr_text(whisper, wav_path)
    return {
        "wav": str(wav_path),
        "duration_s": round(len(y) / SR_LIN, 3),
        "si_snr_db": round(si_snr(y, clean_ref), 3),
        "lsd_full_db": round(log_spectral_distance(y, clean_ref), 3),
        "lsd_speech_0_4k_db": round(log_spectral_distance(y, clean_ref, 0.0, 4000.0), 3),
        "mel_l1_db": round(mel_l1_db(y, clean_ref), 3),
        "noise_floor_dbfs": round(noise_floor_dbfs(y), 3),
        "asr_transcript": tr,
        "word_recall": word_recall(ref_words, normalize_words(tr)),
    }


def eval_t3b_row(
    whisper: WhisperModel,
    wav_path: Path,
    clean_ref: np.ndarray,
    ref_words: list[str],
    t0: float,
    t1: float,
) -> dict:
    y = load_wav(wav_path, sr=SR_LIN)
    n = min(len(y), len(clean_ref))
    y_a, ref_a = y[:n], clean_ref[:n]
    i0, i1 = int(t0 * SR_LIN), int(t1 * SR_LIN)
    out_mask = np.ones(n, dtype=bool)
    out_mask[i0:i1] = False

    gap_rms = float(np.sqrt(np.mean(y_a[i0:i1] ** 2)))
    speech_rms = float(np.sqrt(np.mean(y_a[out_mask] ** 2)) + 1e-9)
    margin = int(0.05 * SR_LIN)
    b_left = y_a[max(0, i0 - margin) : min(n, i0 + margin)]
    b_right = y_a[max(0, i1 - margin) : min(n, i1 + margin)]
    tr = asr_text(whisper, wav_path)
    return {
        "wav": str(wav_path),
        "duration_s": round(len(y) / SR_LIN, 3),
        "si_snr_full_db": round(si_snr(y_a, ref_a), 3),
        "untouched_si_snr_db": round(si_snr(y_a[out_mask], ref_a[out_mask]), 3),
        "lsd_full_db": round(log_spectral_distance(y_a, ref_a), 3),
        "lsd_speech_0_4k_db": round(log_spectral_distance(y_a, ref_a, 0.0, 4000.0), 3),
        "mel_l1_db": round(mel_l1_db(y_a, ref_a), 3),
        "gap_energy_ratio": round(gap_rms / speech_rms, 4),
        "boundary_click_ratio": round(max(click_spike_ratio(b_left), click_spike_ratio(b_right)), 2),
        "asr_transcript": tr,
        "word_recall": word_recall(ref_words, normalize_words(tr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Codec, Phase & Vocos Ablation")
    parser.add_argument("--v1-root", default="./data_v1")
    parser.add_argument("--v2-root", default="./outputs_v2")
    parser.add_argument("--t1-mel-edited", default="")
    parser.add_argument("--t3b-mel-edited", default="")
    args = parser.parse_args()

    v1 = Path(args.v1_root)
    v2 = Path(args.v2_root)
    out_dir = v2 / "outputs" / "exp1"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((v1 / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    c1_clean_p = Path(manifest["clips"]["clip1_en_clean"]["path"])
    c1_noisy_p = Path(manifest["clips"]["clip1_en_noisy"]["path"])
    c3_clean_p = Path(manifest["clips"]["clip3_en_clean"]["path"])
    c3_gapped_p = Path(manifest["clips"]["clip3_en_gapped"]["path"])
    t0, t1 = manifest["tasks"]["T3b_inpaint"]["gap_window_s"]

    c1_ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])
    c3_ref_words = normalize_words(manifest["clips"]["clip3_en_clean"]["transcript"])

    y1_clean = load_wav(c1_clean_p)
    y1_noisy = load_wav(c1_noisy_p)
    y3_clean = load_wav(c3_clean_p)
    y3_gapped = load_wav(c3_gapped_p)

    # Load Part 1 metadata & generate 1B OrigPhase + 1C SoftMask/Hybrid WAVs
    t1_meta = json.loads((v1 / "outputs" / "route1" / "t1_meta.json").read_text(encoding="utf-8"))
    t3b_meta = json.loads((v1 / "outputs" / "route1" / "t3b_meta.json").read_text(encoding="utf-8"))
    c1_clean_meta = json.loads((v1 / "outputs" / "control" / "clip1_en_clean.meta.json").read_text(encoding="utf-8"))
    c1_noisy_meta = json.loads((v1 / "outputs" / "control" / "clip1_en_noisy.meta.json").read_text(encoding="utf-8"))
    c3_clean_meta = json.loads((v1 / "outputs" / "control" / "clip3_en_clean.meta.json").read_text(encoding="utf-8"))

    # T1 linear phase variants
    save_wav(
        out_dir / "t1_ctrl_clean_origphase.wav",
        istft_with_orig_phase(
            decode_png_mag(v1 / "outputs" / "control" / "clip1_en_clean.png", c1_clean_meta),
            y1_clean,
            int(c1_clean_meta["orig_len"]),
        ),
    )
    save_wav(
        out_dir / "t1_ctrl_noisy_origphase.wav",
        istft_with_orig_phase(
            decode_png_mag(v1 / "outputs" / "control" / "clip1_en_noisy.png", c1_noisy_meta),
            y1_noisy,
            int(c1_noisy_meta["orig_len"]),
        ),
    )
    save_wav(
        out_dir / "t1_r1_origphase_direct.wav",
        istft_with_orig_phase(
            decode_png_mag(v1 / "outputs" / "route1" / "t1_edited.png", t1_meta),
            y1_noisy,
            int(t1_meta["orig_len"]),
        ),
    )
    save_wav(
        out_dir / "t1_r1_softmask_origphase.wav",
        reconstruct_softmask_t1(
            v1 / "outputs" / "route1" / "t1_in.png",
            v1 / "outputs" / "route1" / "t1_edited.png",
            t1_meta,
            y1_noisy,
        ),
    )

    # T3b linear phase variants
    save_wav(
        out_dir / "t3b_ctrl_clean_origphase.wav",
        istft_with_orig_phase(
            decode_png_mag(v1 / "outputs" / "control" / "clip3_en_clean.png", c3_clean_meta),
            y3_clean,
            int(c3_clean_meta["orig_len"]),
        ),
    )
    save_wav(
        out_dir / "t3b_r1_origphase_direct.wav",
        istft_with_orig_phase(
            decode_png_mag(v1 / "outputs" / "route1" / "t3b_edited.png", t3b_meta),
            y3_gapped,
            int(t3b_meta["orig_len"]),
        ),
    )
    t3b_gl_wav = load_wav(v1 / "outputs" / "route1" / "t3b_inpaint.wav")
    save_wav(
        out_dir / "t3b_r1_hybrid_phase.wav",
        reconstruct_hybrid_t3b(t3b_gl_wav, y3_gapped, t0, t1),
    )

    # Load Vocos and run Mel encoding + Control Mel->Vocos roundtrips
    vocos = Vocos.from_pretrained(VOCOS_MODEL_ID)
    mel_inputs = {
        "t1_clean": (c1_clean_p, out_dir / "t1_clean_mel.png", out_dir / "t1_clean_mel.meta.json"),
        "t1_noisy": (c1_noisy_p, out_dir / "t1_mel_in.png", out_dir / "t1_mel_in.meta.json"),
        "t3b_clean": (c3_clean_p, out_dir / "t3b_clean_mel.png", out_dir / "t3b_clean_mel.meta.json"),
        "t3b_gapped": (c3_gapped_p, out_dir / "t3b_mel_in.png", out_dir / "t3b_mel_in.meta.json"),
    }
    mel_metas = {}
    for key, (wp, pp, mp) in mel_inputs.items():
        meta = mel_encode_to_png(vocos, wp, pp, mp)
        mel_metas[key] = meta
        mel_decode_png(
            vocos,
            pp,
            meta,
            out_dir / f"{key}_mel_ctrl_24k.wav",
            out_dir / f"{key}_mel_ctrl_22k.wav",
        )

    # Decode edited Mel spectrograms if provided
    if args.t1_mel_edited and Path(args.t1_mel_edited).exists():
        mel_decode_png(
            vocos,
            Path(args.t1_mel_edited),
            mel_metas["t1_noisy"],
            out_dir / "t1_r1_mel_vocos_24k.wav",
            out_dir / "t1_r1_mel_vocos_22k.wav",
        )
    if args.t3b_mel_edited and Path(args.t3b_mel_edited).exists():
        mel_decode_png(
            vocos,
            Path(args.t3b_mel_edited),
            mel_metas["t3b_gapped"],
            out_dir / "t3b_r1_mel_vocos_24k.wav",
            out_dir / "t3b_r1_mel_vocos_22k.wav",
        )

    # Run full evaluation across all existing arms
    whisper = WhisperModel("base", device="cpu", compute_type="int8")

    t1_arms = {
        "Input Noisy WAV": c1_noisy_p,
        "Control Clean (Linear+GL64)": v1 / "outputs" / "control" / "clip1_en_clean_roundtrip.wav",
        "Control Clean (Linear+OrigPhase)": out_dir / "t1_ctrl_clean_origphase.wav",
        "Control Clean (Mel8bit+Vocos)": out_dir / "t1_clean_mel_ctrl_22k.wav",
        "Control Noisy (Linear+GL64)": v1 / "outputs" / "control" / "clip1_en_noisy_roundtrip.wav",
        "Control Noisy (Mel8bit+Vocos)": out_dir / "t1_noisy_mel_ctrl_22k.wav",
        "Route 1 (Linear+GL64)": v1 / "outputs" / "route1" / "t1_denoise.wav",
        "Route 1 (OrigPhase-Direct)": out_dir / "t1_r1_origphase_direct.wav",
        "Route 1 (SoftMask+OrigPhase)": out_dir / "t1_r1_softmask_origphase.wav",
        "Route 1 (Mel8bit+Vocos)": out_dir / "t1_r1_mel_vocos_22k.wav",
        "Route 2 (Python DSP)": v1 / "outputs" / "route2" / "t1_denoise.wav",
    }

    t3b_arms = {
        "Input Gapped WAV": c3_gapped_p,
        "Control Clean (Linear+GL64)": v1 / "outputs" / "control" / "clip3_en_clean_roundtrip.wav",
        "Control Clean (Linear+OrigPhase)": out_dir / "t3b_ctrl_clean_origphase.wav",
        "Control Clean (Mel8bit+Vocos)": out_dir / "t3b_clean_mel_ctrl_22k.wav",
        "Control Gapped (Mel8bit+Vocos)": out_dir / "t3b_gapped_mel_ctrl_22k.wav",
        "Route 1 (Linear+GL64)": v1 / "outputs" / "route1" / "t3b_inpaint.wav",
        "Route 1 (OrigPhase-Direct)": out_dir / "t3b_r1_origphase_direct.wav",
        "Route 1 (Hybrid-Phase Splice)": out_dir / "t3b_r1_hybrid_phase.wav",
        "Route 1 (Mel8bit+Vocos)": out_dir / "t3b_r1_mel_vocos_22k.wav",
        "Route 2 (Python DSP)": v1 / "outputs" / "route2" / "t3b_inpaint.wav",
    }

    res = {"T1_denoise": {}, "T3b_inpaint": {}, "mel_metas": mel_metas}
    for name, wp in t1_arms.items():
        if wp.exists():
            res["T1_denoise"][name] = eval_t1_row(whisper, wp, y1_clean, c1_ref_words)
    for name, wp in t3b_arms.items():
        if wp.exists():
            res["T3b_inpaint"][name] = eval_t3b_row(whisper, wp, y3_clean, c3_ref_words, t0, t1)

    out_json = out_dir / "exp1_metrics.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
