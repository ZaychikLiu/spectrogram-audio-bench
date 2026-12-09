"""Experiment 5: Evaluate unmodified Pure-LLM Gemini Pro & Flash arms across Exp 2 & Exp 1 tasks."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from faster_whisper import WhisperModel
from PIL import Image

from exp1_codec_ablation import eval_t1_row, eval_t3b_row, load_wav, normalize_words
from exp2_unseen_melody import decode_band_spectrogram, encode_gt_band_png, evaluate_melody


def run_script(cmd: list[str]) -> dict:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "runtime_s": round(dt, 3),
        "stdout": proc.stdout.strip()[:400],
        "stderr": proc.stderr.strip()[:600],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: Pure-LLM Gemini Evaluator")
    parser.add_argument("--v1-root", default="./data_v1")
    parser.add_argument("--v2-root", default="./outputs_v2")
    args = parser.parse_args()

    v1 = Path(args.v1_root)
    v2 = Path(args.v2_root)
    exp5_dir = v2 / "outputs" / "exp5"
    py = sys.executable

    manifest = json.loads((v1 / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    c1_clean_p = Path(manifest["clips"]["clip1_en_clean"]["path"])
    c1_noisy_p = Path(manifest["clips"]["clip1_en_noisy"]["path"])
    c3_clean_p = Path(manifest["clips"]["clip3_en_clean"]["path"])
    c3_gapped_p = Path(manifest["clips"]["clip3_en_gapped"]["path"])
    t0, t1 = manifest["tasks"]["T3b_inpaint"]["gap_window_s"]
    c1_ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])
    c3_ref_words = normalize_words(manifest["clips"]["clip3_en_clean"]["transcript"])

    y1_clean = load_wav(c1_clean_p)
    y3_clean = load_wav(c3_clean_p)

    # 5A: Decode & evaluate rasterized Gemini Pro / Flash SVGs via exact same 64-iter GL Exp 2 pipeline
    exp5a = {}
    for arm_key, png_name in [("Arm5A_Gemini_Pro_SVG", "gemini_pro_svg_4k"), ("Arm5A_Gemini_Flash_SVG", "gemini_flash_svg_4k")]:
        png_p = exp5_dir / f"{png_name}.png"
        wav_p = exp5_dir / f"{png_name}.wav"
        roi_arr, y_dec, dec_info = decode_band_spectrogram(png_p, 4000.0, wav_p)
        m = evaluate_melody(roi_arr, y_dec, 4000.0)
        exp5a[arm_key] = {"png": str(png_p), "wav": str(wav_p), "decode": dec_info, "metrics": m}

    # 5B: Execute unmodified Gemini Pro 1-shot Python waveform synthesizer
    wav_5b = exp5_dir / "gemini_pro_code_synth.wav"
    png_5b = exp5_dir / "gemini_pro_code_synth_4k.png"
    run_5b = run_script([py, str(exp5_dir / "arm5b_pro_synth.py"), str(wav_5b)])
    exp5b = {"execution": run_5b, "wav": str(wav_5b)}
    if run_5b["ok"] and wav_5b.exists():
        encode_gt_band_png(wav_5b, 4000.0, png_5b)
        roi_5b = np.asarray(Image.open(png_5b).convert("L"), dtype=np.float32)
        y_5b = load_wav(wav_5b, sr=44100)
        exp5b["png"] = str(png_5b)
        exp5b["metrics"] = evaluate_melody(roi_5b, y_5b, 4000.0)

    # 5C: Execute unmodified Gemini Pro 1-shot DSP scripts for T1 (Blind, Vision) & T3b (Vision)
    whisper = WhisperModel("base", device="cpu", compute_type="int8")

    wav_t1_blind = exp5_dir / "t1_gemini_pro_blind_dsp.wav"
    run_t1_blind = run_script([py, str(exp5_dir / "arm5c_t1_blind_dsp.py"), str(c1_noisy_p), str(wav_t1_blind)])
    t1_blind_res = {"execution": run_t1_blind}
    if run_t1_blind["ok"] and wav_t1_blind.exists():
        t1_blind_res["metrics"] = eval_t1_row(whisper, wav_t1_blind, y1_clean, c1_ref_words)

    wav_t1_vis = exp5_dir / "t1_gemini_pro_vision_dsp.wav"
    run_t1_vis = run_script([py, str(exp5_dir / "arm5c_t1_vision_dsp.py"), str(c1_noisy_p), str(wav_t1_vis)])
    t1_vis_res = {"execution": run_t1_vis}
    if run_t1_vis["ok"] and wav_t1_vis.exists():
        t1_vis_res["metrics"] = eval_t1_row(whisper, wav_t1_vis, y1_clean, c1_ref_words)

    wav_t3b_vis = exp5_dir / "t3b_gemini_pro_vision_dsp.wav"
    run_t3b_vis = run_script([py, str(exp5_dir / "arm5c_t3b_vision_dsp.py"), str(c3_gapped_p), str(wav_t3b_vis)])
    t3b_vis_res = {"execution": run_t3b_vis}
    if run_t3b_vis["ok"] and wav_t3b_vis.exists():
        t3b_vis_res["metrics"] = eval_t3b_row(whisper, wav_t3b_vis, y3_clean, c3_ref_words, t0, t1)

    out = {
        "exp5A_svg_spectrogram": exp5a,
        "exp5B_oneshot_synth_code": exp5b,
        "exp5C_oneshot_speech_dsp": {
            "T1_Gemini_Pro_Blind_DSP": t1_blind_res,
            "T1_Gemini_Pro_Vision_DSP": t1_vis_res,
            "T3b_Gemini_Pro_Vision_DSP": t3b_vis_res,
        },
    }
    (exp5_dir / "exp5_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary
    summary = {
        "5A_Pro_SVG": {k: exp5a["Arm5A_Gemini_Pro_SVG"]["metrics"][k] for k in ["median_abs_cents_err", "mean_abs_onset_err_ms", "triad_hits_of_3", "chirp_r2", "inband_haze_mean_u8"]},
        "5A_Flash_SVG": {k: exp5a["Arm5A_Gemini_Flash_SVG"]["metrics"][k] for k in ["median_abs_cents_err", "mean_abs_onset_err_ms", "triad_hits_of_3", "chirp_r2", "inband_haze_mean_u8"]},
        "5B_Pro_Code": {k: exp5b.get("metrics", {}).get(k) for k in ["median_abs_cents_err", "mean_abs_onset_err_ms", "triad_hits_of_3", "chirp_r2", "inband_haze_mean_u8"]},
        "5C_T1_Blind": t1_blind_res.get("metrics", t1_blind_res),
        "5C_T1_Vision": t1_vis_res.get("metrics", t1_vis_res),
        "5C_T3b_Vision": t3b_vis_res.get("metrics", t3b_vis_res),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
