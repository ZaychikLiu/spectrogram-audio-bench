"""Deterministic, borderless grayscale linear-STFT spectrogram codec."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from PIL import Image

SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
DB_MIN = -80.0
DB_MAX = 0.0


def wav_to_png(wav_path: str | Path, png_path: str | Path, meta_path: str | Path) -> dict:
    """Encode a mono WAV file into a borderless grayscale linear-STFT spectrogram PNG."""
    y, _ = librosa.load(str(wav_path), sr=SR, mono=True)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH))
    ref_max = float(np.max(S) + 1e-12)
    n_bins, n_frames = int(S.shape[0]), int(S.shape[1])

    S_db = 20.0 * np.log10(np.maximum(S, 1e-12) / ref_max)
    S_clipped = np.clip(S_db, DB_MIN, DB_MAX)
    norm = (S_clipped - DB_MIN) / (DB_MAX - DB_MIN)
    img_u8 = np.round(norm * 255.0).astype(np.uint8)
    img_u8 = np.flipud(img_u8)

    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(img_u8, mode="L").save(str(png_path), format="PNG")
    meta = {
        "sr": SR,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "win_length": WIN_LENGTH,
        "db_min": DB_MIN,
        "db_max": DB_MAX,
        "ref_max": ref_max,
        "orig_len": int(len(y)),
        "n_bins": n_bins,
        "n_frames": n_frames,
    }
    Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def png_to_wav(
    png_path: str | Path,
    meta_path: str | Path,
    out_wav_path: str | Path,
    n_iter: int = 64,
) -> dict:
    """Decode a grayscale linear-STFT spectrogram PNG back into a 16-bit PCM WAV."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    sr = int(meta["sr"])
    n_fft = int(meta["n_fft"])
    hop_length = int(meta["hop_length"])
    win_length = int(meta["win_length"])
    db_min = float(meta["db_min"])
    db_max = float(meta["db_max"])
    ref_max = float(meta["ref_max"])
    orig_len = int(meta["orig_len"])
    n_bins = int(meta["n_bins"])
    n_frames = int(meta["n_frames"])

    img = Image.open(str(png_path)).convert("L")
    orig_img_size = img.size
    if img.size != (n_frames, n_bins):
        img = img.resize((n_frames, n_bins), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(img, dtype=np.float32)
    arr = np.flipud(arr)
    S_db = db_min + (arr / 255.0) * (db_max - db_min)
    S_mag = ref_max * np.power(10.0, S_db / 20.0)

    y = librosa.griffinlim(
        S_mag,
        n_iter=n_iter,
        hop_length=hop_length,
        win_length=win_length,
        n_fft=n_fft,
        length=orig_len,
        random_state=42,
    )

    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak > 0.99:
        y = y / peak * 0.99

    Path(out_wav_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), y, sr, subtype="PCM_16")
    return {
        "input_png_size": list(orig_img_size),
        "resized_to": [n_frames, n_bins],
        "out_wav_path": str(out_wav_path),
        "duration_s": float(len(y) / sr),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Borderless grayscale STFT PNG codec")
    sub = parser.add_subparsers(dest="cmd", required=True)

    enc = sub.add_parser("encode", help="Encode WAV to spectrogram PNG + meta JSON")
    enc.add_argument("wav_path")
    enc.add_argument("png_path")
    enc.add_argument("meta_path")

    dec = sub.add_parser("decode", help="Decode spectrogram PNG + meta JSON to WAV")
    dec.add_argument("png_path")
    dec.add_argument("meta_path")
    dec.add_argument("out_wav_path")
    dec.add_argument("--n-iter", type=int, default=64)

    args = parser.parse_args()
    if args.cmd == "encode":
        res = wav_to_png(args.wav_path, args.png_path, args.meta_path)
    else:
        res = png_to_wav(args.png_path, args.meta_path, args.out_wav_path, n_iter=args.n_iter)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
