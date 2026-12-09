"""Experiment 4: Multi-Seed Variance Analysis (N=3 Independent Seeds for T1 Denoise & Exp 2 CondD)."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import numpy as np
from faster_whisper import WhisperModel

from exp1_codec_ablation import (
    N_FFT,
    HOP_LENGTH,
    WIN_LENGTH,
    SR_LIN,
    decode_png_mag,
    eval_t1_row,
    load_wav,
    normalize_words,
    reconstruct_softmask_t1,
    save_wav,
)


def griffinlim_from_png(png_path: Path, meta: dict) -> np.ndarray:
    mag = decode_png_mag(png_path, meta)
    return librosa.griffinlim(
        mag,
        n_iter=64,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_fft=N_FFT,
        length=int(meta["orig_len"]),
        random_state=42,
    )


def summarize_stats(rows: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if not vals:
            continue
        out[k] = {
            "mean": round(float(np.mean(vals)), 3),
            "std_ddof1": round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else 0.0,
            "min": round(float(np.min(vals)), 3),
            "max": round(float(np.max(vals)), 3),
            "values": [round(v, 3) for v in vals],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Multi-Seed Variance (N=3)")
    parser.add_argument("--v1-root", default="./data_v1")
    parser.add_argument("--v2-root", default="./outputs_v2")
    parser.add_argument("--t1-seed2", required=True)
    parser.add_argument("--t1-seed3", required=True)
    args = parser.parse_args()

    v1 = Path(args.v1_root)
    v2 = Path(args.v2_root)
    out_dir = v2 / "outputs" / "exp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((v1 / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    c1_clean_p = Path(manifest["clips"]["clip1_en_clean"]["path"])
    c1_noisy_p = Path(manifest["clips"]["clip1_en_noisy"]["path"])
    y1_clean = load_wav(c1_clean_p)
    y1_noisy = load_wav(c1_noisy_p)
    c1_ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])

    t1_meta = json.loads((v1 / "outputs" / "route1" / "t1_meta.json").read_text(encoding="utf-8"))
    t1_in_png = v1 / "outputs" / "route1" / "t1_in.png"

    seed_imgs = {
        "seed1": v1 / "outputs" / "route1" / "t1_edited.png",
        "seed2": Path(args.t1_seed2),
        "seed3": Path(args.t1_seed3),
    }

    whisper = WhisperModel("base", device="cpu", compute_type="int8")

    t1_gl_rows = []
    t1_sm_rows = []
    for s_name, img_p in seed_imgs.items():
        if s_name == "seed1":
            gl_wav_p = v1 / "outputs" / "route1" / "t1_denoise.wav"
            sm_wav_p = v2 / "outputs" / "exp1" / "t1_r1_softmask_origphase.wav"
        else:
            gl_wav_p = out_dir / f"t1_gl_{s_name}.wav"
            sm_wav_p = out_dir / f"t1_softmask_{s_name}.wav"
            save_wav(gl_wav_p, griffinlim_from_png(img_p, t1_meta))
            save_wav(sm_wav_p, reconstruct_softmask_t1(t1_in_png, img_p, t1_meta, y1_noisy))

        r_gl = eval_t1_row(whisper, gl_wav_p, y1_clean, c1_ref_words)
        r_gl["seed"] = s_name
        t1_gl_rows.append(r_gl)

        r_sm = eval_t1_row(whisper, sm_wav_p, y1_clean, c1_ref_words)
        r_sm["seed"] = s_name
        t1_sm_rows.append(r_sm)

    # Exp 2 CondD N=3 metrics (already evaluated by exp2_unseen_melody.py)
    condd_files = {
        "seed1": v2 / "outputs" / "exp2" / "condD_4k_antiglow_seed1.json",
        "seed2": out_dir / "condD_seed2.json",
        "seed3": out_dir / "condD_seed3.json",
    }
    condd_rows = []
    for s_name, jp in condd_files.items():
        m = json.loads(jp.read_text(encoding="utf-8"))["metrics"]
        m["seed"] = s_name
        condd_rows.append(m)

    res = {
        "T1_denoise_GL64": {
            "n_seeds": len(t1_gl_rows),
            "per_seed": t1_gl_rows,
            "summary": summarize_stats(
                t1_gl_rows, ["si_snr_db", "lsd_full_db", "mel_l1_db", "noise_floor_dbfs", "word_recall"]
            ),
        },
        "T1_denoise_SoftMask": {
            "n_seeds": len(t1_sm_rows),
            "per_seed": t1_sm_rows,
            "summary": summarize_stats(
                t1_sm_rows, ["si_snr_db", "lsd_full_db", "mel_l1_db", "noise_floor_dbfs", "word_recall"]
            ),
        },
        "Exp2_CondD_4k_AntiGlow": {
            "n_seeds": len(condd_rows),
            "per_seed": [
                {k: v for k, v in r.items() if k not in ("notes", "triad_details")} for r in condd_rows
            ],
            "summary": summarize_stats(
                condd_rows,
                [
                    "median_abs_cents_err",
                    "mean_abs_cents_err",
                    "mean_abs_onset_err_ms",
                    "triad_hits_of_3",
                    "chirp_r2",
                    "inband_haze_mean_u8",
                    "onset_bar_u8",
                ],
            ),
        },
    }
    out_json = out_dir / "exp4_metrics.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"T1_GL": res["T1_denoise_GL64"]["summary"], "T1_SoftMask": res["T1_denoise_SoftMask"]["summary"], "Exp2D": res["Exp2_CondD_4k_AntiGlow"]["summary"]}, indent=2))


if __name__ == "__main__":
    main()
