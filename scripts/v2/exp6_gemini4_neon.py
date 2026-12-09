"""Experiment 6: Evaluate unmodified Gemini 4 Neon (gemini-4-neon-high) arms across Exp 2 & Exp 1 + Native Audio."""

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
    parser = argparse.ArgumentParser(description="Experiment 6: Gemini 4 Neon Evaluator")
    parser.add_argument("--v1-root", default="./data_v1")
    parser.add_argument("--v2-root", default="./outputs_v2")
    args = parser.parse_args()

    v1 = Path(args.v1_root)
    v2 = Path(args.v2_root)
    exp6_dir = v2 / "outputs" / "exp6"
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

    # 6A: Decode & evaluate rasterized Neon SVG via exact same 64-iter GL Exp 2 pipeline
    png_6a = exp6_dir / "neon_svg_4k.png"
    wav_6a = exp6_dir / "neon_svg_4k.wav"
    roi_arr, y_dec, dec_info = decode_band_spectrogram(png_6a, 4000.0, wav_6a)
    exp6a = {
        "model_id": "gemini-4-neon-high",
        "png": str(png_6a),
        "wav": str(wav_6a),
        "decode": dec_info,
        "metrics": evaluate_melody(roi_arr, y_dec, 4000.0),
    }

    # 6B: Execute unmodified Neon 1-shot Python waveform synthesizer
    wav_6b = exp6_dir / "neon_code_synth.wav"
    png_6b = exp6_dir / "neon_code_synth_4k.png"
    run_6b = run_script([py, str(exp6_dir / "arm6b_neon_synth.py"), str(wav_6b)])
    exp6b = {"model_id": "gemini-4-neon-high", "execution": run_6b, "wav": str(wav_6b)}
    if run_6b["ok"] and wav_6b.exists():
        encode_gt_band_png(wav_6b, 4000.0, png_6b)
        roi_6b = np.asarray(Image.open(png_6b).convert("L"), dtype=np.float32)
        y_6b = load_wav(wav_6b, sr=44100)
        exp6b["png"] = str(png_6b)
        exp6b["metrics"] = evaluate_melody(roi_6b, y_6b, 4000.0)

    # 6C & 6D: Execute unmodified Neon 1-shot DSP scripts
    whisper = WhisperModel("base", device="cpu", compute_type="int8")

    speech_arms = [
        ("T1_Gemini_4_Neon_Blind_DSP", "arm6c_t1_blind_dsp.py", c1_noisy_p, "t1_neon_blind_dsp.wav", "t1"),
        ("T1_Gemini_4_Neon_Vision_DSP", "arm6c_t1_vision_dsp.py", c1_noisy_p, "t1_neon_vision_dsp.wav", "t1"),
        ("T1_Gemini_4_Neon_NativeAudio_DSP", "arm6d_t1_audio_dsp.py", c1_noisy_p, "t1_neon_audio_dsp.wav", "t1"),
        ("T3b_Gemini_4_Neon_Vision_DSP", "arm6c_t3b_vision_dsp.py", c3_gapped_p, "t3b_neon_vision_dsp.wav", "t3b"),
    ]
    exp6cd = {}
    for arm_name, script_fn, in_p, out_fn, kind in speech_arms:
        out_p = exp6_dir / out_fn
        run_info = run_script([py, str(exp6_dir / script_fn), str(in_p), str(out_p)])
        entry = {"model_id": "gemini-4-neon-high", "execution": run_info}
        if run_info["ok"] and out_p.exists():
            if kind == "t1":
                entry["metrics"] = eval_t1_row(whisper, out_p, y1_clean, c1_ref_words)
            else:
                entry["metrics"] = eval_t3b_row(whisper, out_p, y3_clean, c3_ref_words, t0, t1)
        exp6cd[arm_name] = entry

    convs_file = exp6_dir / "conversations.json"
    convs = json.loads(convs_file.read_text(encoding="utf-8")) if convs_file.exists() else {}

    out = {
        "verified_model_ids": {
            "exp5_pro_tier": "gemini-4-hydrogen-tiered-xhigh",
            "exp5_flash_tier": "gemini-4-hydrogen-tiered-high",
            "exp6_neon": "gemini-4-neon-high",
            "exp6_conversation_ids": convs,
        },
        "exp6A_svg_spectrogram": {"Arm6A_Neon_SVG": exp6a},
        "exp6B_oneshot_synth_code": exp6b,
        "exp6CD_oneshot_speech_dsp": exp6cd,
    }
    (exp6_dir / "exp6_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "6A_SVG": {k: exp6a["metrics"][k] for k in ["median_abs_cents_err", "mean_abs_onset_err_ms", "triad_hits_of_3", "chirp_r2", "inband_haze_mean_u8"]},
        "6B_Code": {k: exp6b.get("metrics", {}).get(k) for k in ["median_abs_cents_err", "mean_abs_onset_err_ms", "triad_hits_of_3", "chirp_r2", "inband_haze_mean_u8"]},
        "6C_6D": {k: v.get("metrics", v["execution"]) for k, v in exp6cd.items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
