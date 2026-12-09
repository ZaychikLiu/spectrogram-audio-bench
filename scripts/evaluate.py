"""Automated objective evaluator and interactive blind-listening HTML generator."""

import base64
import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "dataset" / "dataset_manifest.json"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
SR = 22050


def load_wav(path: str | Path) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=SR, mono=True)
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


def log_spectral_distance(
    est: np.ndarray,
    ref: np.ndarray,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> float:
    est, ref = align_pair(est, ref)
    S_est = np.abs(librosa.stft(est, n_fft=1024, hop_length=256)) + 1e-7
    S_ref = np.abs(librosa.stft(ref, n_fft=1024, hop_length=256)) + 1e-7
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    mask = freqs >= fmin
    if fmax is not None:
        mask &= freqs <= fmax
    # Peak-normalize spectra so global gain doesn't dominate LSD
    S_est_n = S_est[mask] / (np.max(S_est[mask]) + 1e-9)
    S_ref_n = S_ref[mask] / (np.max(S_ref[mask]) + 1e-9)
    diff_db = 20.0 * np.log10(S_est_n + 1e-7) - 20.0 * np.log10(S_ref_n + 1e-7)
    diff_db = np.clip(diff_db, -80.0, 80.0)
    return float(np.mean(np.sqrt(np.mean(diff_db ** 2, axis=0))))


def noise_floor_dbfs(y: np.ndarray) -> float:
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    p10 = float(np.percentile(rms, 10))
    return float(20.0 * np.log10(max(p10, 1e-7)))


def band_energy_ratio(y: np.ndarray, f_low: float, f_high: float | None = None) -> float:
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    mask = freqs >= f_low
    if f_high is not None:
        mask &= freqs <= f_high
    total = float(np.sum(S) + 1e-12)
    return float(np.sum(S[mask]) / total)


def click_spike_ratio(y: np.ndarray) -> float:
    if len(y) < 10:
        return 0.0
    dy = np.abs(np.diff(y))
    med = float(np.median(dy) + 1e-6)
    return float(np.max(dy) / med)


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


def asr_text(model: WhisperModel, path: Path, lang: str) -> str:
    segs, _ = model.transcribe(str(path), language=lang, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def make_plot(wav_path: Path, plot_path: Path, title: str) -> None:
    y = load_wav(wav_path)
    S_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
    fig, ax = plt.subplots(figsize=(6.5, 2.6), dpi=130)
    librosa.display.specshow(S_db, sr=SR, hop_length=256, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, SR // 2)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plot_path))
    plt.close(fig)


def b64_uri(path: Path, mime: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists() and p.stat().st_size > 100:
            return p
    return None


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    whisper = WhisperModel("base", device="cpu", compute_type="int8")

    c1_clean_p = Path(manifest["clips"]["clip1_en_clean"]["path"])
    c1_noisy_p = Path(manifest["clips"]["clip1_en_noisy"]["path"])
    c2_clean_p = Path(manifest["clips"]["clip2_zh_clean"]["path"])
    c3_clean_p = Path(manifest["clips"]["clip3_en_clean"]["path"])
    c3_gapped_p = Path(manifest["clips"]["clip3_en_gapped"]["path"])

    y1_clean = load_wav(c1_clean_p)
    y1_noisy = load_wav(c1_noisy_p)
    y2_clean = load_wav(c2_clean_p)
    y3_clean = load_wav(c3_clean_p)

    c1_ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])
    c2_ref_text = manifest["clips"]["clip2_zh_clean"]["transcript"]
    c3_ref_words = normalize_words(manifest["clips"]["clip3_en_clean"]["transcript"])

    r1_dir = ROOT / "outputs" / "route1"
    r2_dir = ROOT / "outputs" / "route2"
    ctrl_dir = ROOT / "outputs" / "control"

    # Candidate file paths per task
    tasks_spec = {
        "T1_denoise": {
            "label": "T1：英文人声去白噪音（SNR=8dB）",
            "input": c1_noisy_p,
            "ref": c1_clean_p,
            "lang": "en",
            "samples": {
                "Control (Zero-Edit STFT Round-Trip on Clean)": ctrl_dir / "clip1_en_clean_roundtrip.wav",
                "Control (Zero-Edit STFT Round-Trip on Noisy)": ctrl_dir / "clip1_en_noisy_roundtrip.wav",
                "Route 1 (Spectrogram Image-Edit)": find_first_existing([r1_dir / "t1_denoise.wav"]),
                "Route 2 (Python DSP)": find_first_existing([r2_dir / "t1_denoise.wav"]),
            },
        },
        "T2_birdsong": {
            "label": "T2：中文人声加入自然鸟鸣",
            "input": c2_clean_p,
            "ref": c2_clean_p,
            "lang": "zh",
            "samples": {
                "Control (Zero-Edit STFT Round-Trip)": ctrl_dir / "clip2_zh_clean_roundtrip.wav",
                "Route 1 (Spectrogram Image-Edit)": find_first_existing([r1_dir / "t2_birdsong.wav"]),
                "Route 2 (Python DSP)": find_first_existing(
                    [r2_dir / "t2_birdsong_puredsp.wav", r2_dir / "t2_birdsong.wav"]
                ),
            },
        },
        "T3a_delete_word": {
            "label": f"T3a：删除词 '{manifest['tasks']['T3a_delete_word']['target_word']['word']}' 并自然衔接",
            "input": c1_clean_p,
            "ref": c1_clean_p,
            "lang": "en",
            "samples": {
                "Control (Zero-Edit STFT Round-Trip)": ctrl_dir / "clip1_en_clean_roundtrip.wav",
                "Route 1 (Spectrogram Image-Edit)": find_first_existing([r1_dir / "t3a_delete_word.wav"]),
                "Route 2 (Python DSP)": find_first_existing([r2_dir / "t3a_delete_word.wav"]),
            },
        },
        "T3b_inpaint": {
            "label": "T3b：0.35s 挖空片段自然补全",
            "input": c3_gapped_p,
            "ref": c3_clean_p,
            "lang": "en",
            "samples": {
                "Control (Zero-Edit STFT Round-Trip on Clean)": ctrl_dir / "clip3_en_clean_roundtrip.wav",
                "Route 1 (Spectrogram Image-Edit)": find_first_existing([r1_dir / "t3b_inpaint.wav"]),
                "Route 2 (Python DSP)": find_first_existing([r2_dir / "t3b_inpaint.wav"]),
            },
        },
    }

    noisy_sisnr = si_snr(y1_noisy, y1_clean)
    metrics: dict = {
        "baselines": {
            "clip1_noisy_si_snr_db": round(noisy_sisnr, 3),
            "clip1_noisy_noise_floor_dbfs": round(noise_floor_dbfs(y1_noisy), 3),
            "clip1_clean_noise_floor_dbfs": round(noise_floor_dbfs(y1_clean), 3),
        },
        "tasks": {},
    }

    rng = random.Random(42)
    blind_tasks = []

    target_word_norm = "".join(
        c.lower() for c in manifest["tasks"]["T3a_delete_word"]["target_word"]["word"] if c.isalnum()
    )
    t0, t1 = manifest["tasks"]["T3b_inpaint"]["gap_window_s"]

    for task_id, spec in tasks_spec.items():
        task_metrics = {}
        blind_items = []

        # Plot input reference
        in_plot = PLOTS_DIR / f"{task_id}_input.png"
        make_plot(spec["input"], in_plot, f"{task_id} Input")

        for route_name, wav_p in spec["samples"].items():
            if wav_p is None or not wav_p.exists():
                task_metrics[route_name] = {"status": "MISSING"}
                continue

            y = load_wav(wav_p)
            dur = round(len(y) / SR, 3)
            transcript = asr_text(whisper, wav_p, spec["lang"])
            row = {
                "status": "OK",
                "wav_path": str(wav_p),
                "duration_s": dur,
                "noise_floor_dbfs": round(noise_floor_dbfs(y), 3),
                "hf_gt4khz_ratio": round(band_energy_ratio(y, 4000.0), 4),
                "transcript": transcript,
            }

            if task_id == "T1_denoise":
                s_val = si_snr(y, y1_clean)
                row["si_snr_db"] = round(s_val, 3)
                row["delta_si_snr_db"] = round(s_val - noisy_sisnr, 3)
                row["lsd_db"] = round(log_spectral_distance(y, y1_clean), 3)
                row["word_recall"] = word_recall(c1_ref_words, normalize_words(transcript))
            elif task_id == "T2_birdsong":
                row["speech_band_lsd_0_3k_db"] = round(log_spectral_distance(y, y2_clean, fmin=0.0, fmax=3000.0), 3)
                row["hf_2500_8000_ratio"] = round(band_energy_ratio(y, 2500.0, 8000.0), 4)
                row["ref_hf_2500_8000_ratio"] = round(band_energy_ratio(y2_clean, 2500.0, 8000.0), 4)
                row["zh_ref_text"] = c2_ref_text
            elif task_id == "T3a_delete_word":
                hyp_words = normalize_words(transcript)
                expected_remaining = [w for w in c1_ref_words if w != target_word_norm]
                row["target_word_removed"] = target_word_norm not in hyp_words
                row["surrounding_word_recall"] = word_recall(expected_remaining, hyp_words)
                row["click_spike_ratio"] = round(click_spike_ratio(y), 3)
                row["duration_delta_s"] = round(dur - round(len(y1_clean) / SR, 3), 3)
            elif task_id == "T3b_inpaint":
                i0 = max(0, int(round(t0 * SR)))
                i1 = min(len(y), int(round(t1 * SR)))
                pad = int(0.25 * SR)
                flank = np.concatenate([y[max(0, i0 - pad) : i0], y[i1 : min(len(y), i1 + pad)]])
                gap_seg = y[i0:i1]
                rms_gap = float(np.sqrt(np.mean(gap_seg ** 2) + 1e-12)) if len(gap_seg) > 0 else 0.0
                rms_flank = float(np.sqrt(np.mean(flank ** 2) + 1e-12)) if len(flank) > 0 else 1e-6
                row["gap_to_flank_rms_ratio"] = round(rms_gap / rms_flank, 4)
                row["lsd_vs_clean_db"] = round(log_spectral_distance(y, y3_clean), 3)
                row["word_recall"] = word_recall(c3_ref_words, normalize_words(transcript))

            safe_tag = "".join(c if c.isalnum() else "_" for c in route_name)[:30]
            plot_p = PLOTS_DIR / f"{task_id}_{safe_tag}.png"
            make_plot(wav_p, plot_p, f"{task_id} — {route_name}")
            row["plot_path"] = str(plot_p)
            task_metrics[route_name] = row

            # Include Control + Route 1 + Route 2 in blind comparison (skip noisy control duplicate in T1)
            if "on Noisy" in route_name:
                continue
            blind_items.append(
                {
                    "route": route_name,
                    "audio_uri": b64_uri(wav_p, "audio/wav"),
                    "plot_uri": b64_uri(plot_p, "image/png"),
                    "metrics": row,
                }
            )

        rng.shuffle(blind_items)
        labels = ["Sample A", "Sample B", "Sample C", "Sample D"]
        for idx, item in enumerate(blind_items):
            item["blind_label"] = labels[idx]

        metrics["tasks"][task_id] = task_metrics
        blind_tasks.append(
            {
                "task_id": task_id,
                "title": spec["label"],
                "input_audio_uri": b64_uri(spec["input"], "audio/wav"),
                "input_plot_uri": b64_uri(in_plot, "image/png"),
                "items": blind_items,
            }
        )

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build self-contained blind_eval.html
    data_json = json.dumps(blind_tasks, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>AGY Audio Bench — 盲听评测面板</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px auto; max-width: 1120px; padding: 0 16px; background: #0f1117; color: #e6edf3; }}
  h1 {{ margin-bottom: 6px; }}
  .sub {{ color: #8b949e; margin-bottom: 24px; font-size: 14px; }}
  .task-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 18px; margin-bottom: 24px; }}
  .input-box {{ background: #0d1117; border: 1px dashed #30363d; border-radius: 8px; padding: 12px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
  .sample-card {{ background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 12px; }}
  .sample-card h3 {{ margin: 0 0 8px 0; font-size: 15px; color: #58a6ff; }}
  img {{ width: 100%; border-radius: 4px; margin: 8px 0; border: 1px solid #21262d; }}
  audio {{ width: 100%; margin: 6px 0; }}
  .rate-row {{ display: flex; justify-content: space-between; align-items: center; margin: 4px 0; font-size: 13px; }}
  select {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 4px; padding: 3px 6px; }}
  .reveal-badge {{ display: none; margin-top: 8px; padding: 8px; border-radius: 6px; background: #1c2430; border-left: 3px solid #3fb950; font-size: 12px; white-space: pre-wrap; }}
  .revealed .reveal-badge {{ display: block; }}
  .btn {{ background: #238636; color: #fff; border: none; border-radius: 6px; padding: 10px 18px; font-size: 14px; cursor: pointer; font-weight: 600; }}
  .btn:hover {{ background: #2ea043; }}
  .summary {{ display: none; background: #161b22; border: 1px solid #3fb950; border-radius: 10px; padding: 18px; margin-top: 20px; }}
  .revealed .summary {{ display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ border: 1px solid #30363d; padding: 6px 8px; text-align: left; }}
  th {{ background: #21262d; }}
</style>
</head>
<body>
<h1>AGY Audio Bench — 盲听对比评测</h1>
<div class="sub">样本顺序已随机打乱。请先试听输入原声与各候选音频并打分（1–5），完成后点击底部「揭晓路线 &amp; 汇总得分」。</div>
<div id="app"></div>
<button class="btn" onclick="revealAll()">揭晓路线 &amp; 汇总得分 (Reveal)</button>
<div id="summary" class="summary"></div>
<script>
const TASKS = {data_json};
const DIMS = [
  ["task_completion", "任务完成度"],
  ["audio_quality", "音质自然度"],
  ["artifact_tolerance", "无伪影/杂音"],
  ["shippable", "可交付程度"]
];

function render() {{
  const app = document.getElementById("app");
  app.innerHTML = TASKS.map((t, ti) => `
    <div class="task-card">
      <h2>${{t.title}}</h2>
      <div class="input-box">
        <strong>原始输入音频</strong>
        <audio controls src="${{t.input_audio_uri}}"></audio>
        <img src="${{t.input_plot_uri}}" alt="input spectrogram"/>
      </div>
      <div class="grid">
        ${{t.items.map((it, si) => `
          <div class="sample-card">
            <h3>${{it.blind_label}}</h3>
            <audio controls src="${{it.audio_uri}}"></audio>
            <img src="${{it.plot_uri}}" alt="sample spectrogram"/>
            ${{DIMS.map(([k, lbl]) => `
              <div class="rate-row">
                <span>${{lbl}}</span>
                <select id="r_${{ti}}_${{si}}_${{k}}">
                  <option value="0">未打分</option>
                  <option value="5">5 - 极佳</option>
                  <option value="4">4 - 良好</option>
                  <option value="3">3 - 一般</option>
                  <option value="2">2 - 较差</option>
                  <option value="1">1 - 不可用</option>
                </select>
              </div>
            `).join("")}}
            <div class="reveal-badge"><strong>真实路线：${{it.route}}</strong>\n${{JSON.stringify(it.metrics, null, 2)}}</div>
          </div>
        `).join("")}}
      </div>
    </div>
  `).join("");
}}

function revealAll() {{
  document.body.classList.add("revealed");
  const agg = {{}};
  TASKS.forEach((t, ti) => {{
    t.items.forEach((it, si) => {{
      if (!agg[it.route]) agg[it.route] = {{ sum: 0, cnt: 0 }};
      DIMS.forEach(([k]) => {{
        const v = Number(document.getElementById(`r_${{ti}}_${{si}}_${{k}}`).value);
        if (v > 0) {{ agg[it.route].sum += v; agg[it.route].cnt += 1; }}
      }});
    }});
  }});
  const rows = Object.entries(agg).map(([r, v]) => `
    <tr><td>${{r}}</td><td>${{v.cnt ? (v.sum / v.cnt).toFixed(2) : "未打分"}}</td><td>${{v.cnt}}</td></tr>
  `).join("");
  document.getElementById("summary").innerHTML = `
    <h2>盲听汇总得分</h2>
    <table><thead><tr><th>路线</th><th>平均分 (1-5)</th><th>有效评分数</th></tr></thead><tbody>${{rows}}</tbody></table>
  `;
}}
render();
</script>
</body>
</html>
"""
    html_path = RESULTS_DIR / "blind_eval.html"
    html_path.write_text(html, encoding="utf-8")
    print("EVAL_DONE:", metrics_path, html_path)


if __name__ == "__main__":
    main()
