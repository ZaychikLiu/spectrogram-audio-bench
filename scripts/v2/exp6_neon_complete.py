"""Experiment 6 Complete: Evaluate T2 Birdsong, T3a Delete Word, T3b Native Audio, and T1 Vision N=3 on Gemini 4 Neon."""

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

from exp1_codec_ablation import (
    SR_LIN,
    click_spike_ratio,
    eval_t1_row,
    eval_t3b_row,
    load_wav,
    log_spectral_distance,
    noise_floor_dbfs,
    normalize_words,
    word_recall,
)
from exp4_variance import summarize_stats
import librosa


def calc_band_energy_ratio(y: np.ndarray, f_low: float, f_high: float | None = None) -> float:
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=SR_LIN, n_fft=1024)
    mask = freqs >= f_low
    if f_high is not None:
        mask &= freqs <= f_high
    return float(np.sum(S[mask]) / (np.sum(S) + 1e-12))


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


def asr_lang(whisper: WhisperModel, wav_path: Path, lang: str) -> str:
    segs, _ = whisper.transcribe(str(wav_path), language=lang, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def char_recall_zh(ref_text: str, hyp_text: str) -> float:
    ref_chars = [c for c in ref_text if "\u4e00" <= c <= "\u9fff"]
    hyp_chars = [c for c in hyp_text if "\u4e00" <= c <= "\u9fff"]
    pool = list(hyp_chars)
    hits = 0
    for c in ref_chars:
        if c in pool:
            hits += 1
            pool.remove(c)
    return round(hits / max(len(ref_chars), 1), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 6 Complete Neon Evaluator")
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
    c2_clean_p = Path(manifest["clips"]["clip2_zh_clean"]["path"])
    c3_clean_p = Path(manifest["clips"]["clip3_en_clean"]["path"])
    c3_gapped_p = Path(manifest["clips"]["clip3_en_gapped"]["path"])
    t0, t1 = manifest["tasks"]["T3b_inpaint"]["gap_window_s"]

    y1_clean = load_wav(c1_clean_p)
    y2_clean = load_wav(c2_clean_p)
    y3_clean = load_wav(c3_clean_p)

    c1_ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])
    c2_ref_text = manifest["clips"]["clip2_zh_clean"]["transcript"]
    c3_ref_words = normalize_words(manifest["clips"]["clip3_en_clean"]["transcript"])
    target_word_norm = "shocked"
    expected_remaining = [w for w in c1_ref_words if w != target_word_norm]

    whisper = WhisperModel("base", device="cpu", compute_type="int8")

    # 1. T2 Birdsong (Vision PNG + Native Audio WAV)
    t2_res = {}
    ref_hf_ratio = calc_band_energy_ratio(y2_clean, 2500.0, 8000.0)
    for arm_name, script_fn, out_fn in [
        ("T2_Neon_Vision_DSP", "arm6e_t2_vision_dsp.py", "t2_neon_vision_birdsong.wav"),
        ("T2_Neon_NativeAudio_DSP", "arm6e_t2_audio_dsp.py", "t2_neon_audio_birdsong.wav"),
    ]:
        out_p = exp6_dir / out_fn
        run_info = run_script([py, str(exp6_dir / script_fn), str(c2_clean_p), str(out_p)])
        entry = {"model_id": "gemini-4-neon-high", "execution": run_info}
        if run_info["ok"] and out_p.exists():
            y = load_wav(out_p)
            tr_zh = asr_lang(whisper, out_p, "zh")
            entry["metrics"] = {
                "wav": str(out_p),
                "duration_s": round(len(y) / SR_LIN, 3),
                "speech_band_lsd_0_3k_db": round(log_spectral_distance(y, y2_clean, fmin=0.0, fmax=3000.0), 3),
                "hf_2500_8000_ratio": round(calc_band_energy_ratio(y, 2500.0, 8000.0), 4),
                "ref_hf_2500_8000_ratio": round(ref_hf_ratio, 4),
                "noise_floor_dbfs": round(noise_floor_dbfs(y), 3),
                "asr_transcript": tr_zh,
                "zh_char_recall": char_recall_zh(c2_ref_text, tr_zh),
            }
        t2_res[arm_name] = entry

    # 2. T3a Delete Word (Vision PNG + Native Audio Blind Timestamp)
    t3a_res = {}
    orig_dur = round(len(y1_clean) / SR_LIN, 3)
    for arm_name, script_fn, out_fn in [
        ("T3a_Neon_Vision_DSP", "arm6f_t3a_vision_dsp.py", "t3a_neon_vision_delete.wav"),
        ("T3a_Neon_NativeAudio_DSP", "arm6f_t3a_audio_dsp.py", "t3a_neon_audio_delete.wav"),
    ]:
        out_p = exp6_dir / out_fn
        run_info = run_script([py, str(exp6_dir / script_fn), str(c1_clean_p), str(out_p)])
        entry = {"model_id": "gemini-4-neon-high", "execution": run_info}
        if run_info["ok"] and out_p.exists():
            y = load_wav(out_p)
            dur = round(len(y) / SR_LIN, 3)
            tr_en = asr_lang(whisper, out_p, "en")
            hyp_w = normalize_words(tr_en)
            entry["metrics"] = {
                "wav": str(out_p),
                "duration_s": dur,
                "duration_delta_s": round(dur - orig_dur, 3),
                "target_word_removed": target_word_norm not in hyp_w,
                "surrounding_word_recall": word_recall(expected_remaining, hyp_w),
                "click_spike_ratio": round(click_spike_ratio(y), 3),
                "noise_floor_dbfs": round(noise_floor_dbfs(y), 3),
                "asr_transcript": tr_en,
            }
        t3a_res[arm_name] = entry

    # 3. T3b Native Audio
    t3b_audio_p = exp6_dir / "t3b_neon_audio_dsp.wav"
    run_t3b_audio = run_script([py, str(exp6_dir / "arm6g_t3b_audio_dsp.py"), str(c3_gapped_p), str(t3b_audio_p)])
    t3b_audio_entry = {"model_id": "gemini-4-neon-high", "execution": run_t3b_audio}
    if run_t3b_audio["ok"] and t3b_audio_p.exists():
        t3b_audio_entry["metrics"] = eval_t3b_row(whisper, t3b_audio_p, y3_clean, c3_ref_words, t0, t1)

    # 4. T1 Neon Vision N=3 Variance (Seed 1 from exp6_metrics + Seed 2 & Seed 3)
    exp6_prev = json.loads((exp6_dir / "exp6_metrics.json").read_text(encoding="utf-8"))
    seed1_row = dict(exp6_prev["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Vision_DSP"]["metrics"])
    seed1_row["seed"] = "seed1"
    t1_n3_rows = [seed1_row]
    for s_name, script_fn, out_fn in [
        ("seed2", "arm6h_t1_vision_seed2.py", "t1_neon_vision_seed2.wav"),
        ("seed3", "arm6h_t1_vision_seed3.py", "t1_neon_vision_seed3.wav"),
    ]:
        out_p = exp6_dir / out_fn
        run_info = run_script([py, str(exp6_dir / script_fn), str(c1_noisy_p), str(out_p)])
        if run_info["ok"] and out_p.exists():
            row = eval_t1_row(whisper, out_p, y1_clean, c1_ref_words)
            row["seed"] = s_name
            row["runtime_s"] = run_info["runtime_s"]
            t1_n3_rows.append(row)

    t1_variance = {
        "model_id": "gemini-4-neon-high",
        "n_seeds": len(t1_n3_rows),
        "per_seed": t1_n3_rows,
        "summary": summarize_stats(
            t1_n3_rows, ["si_snr_db", "lsd_full_db", "mel_l1_db", "noise_floor_dbfs", "word_recall"]
        ),
    }

    convs_comp_p = exp6_dir / "conversations_complete.json"
    convs_comp = json.loads(convs_comp_p.read_text(encoding="utf-8")) if convs_comp_p.exists() else {}

    out = {
        "model_id": "gemini-4-neon-high",
        "conversation_ids": convs_comp,
        "T2_birdsong": t2_res,
        "T3a_delete_word": t3a_res,
        "T3b_native_audio": t3b_audio_entry,
        "T1_vision_N3_variance": t1_variance,
    }
    (exp6_dir / "exp6_complete_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "T2": {k: v.get("metrics", v["execution"]) for k, v in t2_res.items()},
        "T3a": {k: v.get("metrics", v["execution"]) for k, v in t3a_res.items()},
        "T3b_audio": t3b_audio_entry.get("metrics", t3b_audio_entry["execution"]),
        "T1_Neon_N3": t1_variance["summary"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
