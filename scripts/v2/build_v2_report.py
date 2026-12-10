"""Aggregate Exp 1-4 metrics, check WAV integrity, render 4 plots, and build v2_report.html."""

import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from PIL import Image

V1_ROOT = Path("./data_v1")
V2_ROOT = Path("./outputs_v2")
ART_DIR = Path("./artifacts")
RES_DIR = V2_ROOT / "results"
PLOTS_DIR = RES_DIR / "plots"

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial Unicode MS", "Helvetica"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})


def check_wav(path: Path) -> dict:
    if not path.exists() or path.stat().st_size < 100:
        return {"path": str(path), "ok": False, "error": "missing_or_tiny"}
    data, sr = sf.read(str(path), always_2d=False)
    arr = np.asarray(data, dtype=np.float64)
    finite = bool(np.all(np.isfinite(arr)))
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    dur = float(len(arr) / sr) if sr > 0 else 0.0
    ok = finite and arr.size > 0 and dur > 0.1 and peak > 1e-6
    return {
        "path": str(path),
        "ok": ok,
        "sr": int(sr),
        "duration_s": round(dur, 3),
        "peak": round(peak, 4),
        "finite": finite,
    }


def wav_to_mp3_b64(wav_path: Path) -> str:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "128k", tmp.name],
            check=True,
        )
        data = Path(tmp.name).read_bytes()
    return "data:audio/mpeg;base64," + base64.b64encode(data).decode("ascii")


def img_to_b64(img_path: Path, max_w: int = 1200) -> str:
    im = Image.open(img_path)
    if im.width > max_w:
        h = int(round(im.height * max_w / im.width))
        im = im.resize((max_w, h), resample=Image.Resampling.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        im.save(tmp.name, format="PNG")
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def plot_exp1(exp1: dict, exp3: dict, out_path: Path) -> None:
    t1 = exp1["T1_denoise"]
    t3b = exp1["T3b_inpaint"]

    t1_order = [
        ("Linear+GL64", t1["Route 1 (Linear+GL64)"], "#94a3b8"),
        ("OrigPhase", t1["Route 1 (OrigPhase-Direct)"], "#3b82f6"),
        ("SoftMask", t1["Route 1 (SoftMask+OrigPhase)"], "#0ea5e9"),
        ("Mel+Vocos", t1["Route 1 (Mel8bit+Vocos)"], "#f97316"),
        ("Route2 DSP", t1["Route 2 (Python DSP)"], "#10b981"),
        ("Demucs R3", exp3["metrics"], "#8b5cf6"),
    ]
    t3b_order = [
        ("Linear+GL64", t3b["Route 1 (Linear+GL64)"], "#94a3b8"),
        ("OrigPhase", t3b["Route 1 (OrigPhase-Direct)"], "#3b82f6"),
        ("HybridSplice", t3b["Route 1 (Hybrid-Phase Splice)"], "#0ea5e9"),
        ("Mel+Vocos", t3b["Route 1 (Mel8bit+Vocos)"], "#f97316"),
        ("Route2 DSP", t3b["Route 2 (Python DSP)"], "#10b981"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: T1 SI-SNR
    ax = axes[0, 0]
    labels = [x[0] for x in t1_order]
    vals = [x[1]["si_snr_db"] for x in t1_order]
    cols = [x[2] for x in t1_order]
    bars = ax.bar(labels, vals, color=cols, width=0.62, zorder=3)
    ax.axhline(0, color="#334155", linewidth=0.8, zorder=2)
    ax.grid(axis="y", zorder=0)
    ax.set_title("T1 Denoise: Waveform SI-SNR (dB, higher = better)", fontsize=11, fontweight="bold")
    ax.set_ylabel("SI-SNR (dB)")
    ax.set_ylim(-36, 24)
    ax.tick_params(axis="x", rotation=18)
    for b, v in zip(bars, vals):
        y_pos = v + (1.0 if v >= 0 else -2.6)
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:+.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: T1 LSD Full & Word Recall
    ax = axes[0, 1]
    vals_lsd = [x[1]["lsd_full_db"] for x in t1_order]
    bars = ax.bar(labels, vals_lsd, color=cols, width=0.62, zorder=3)
    ax.axhline(t1["Control Clean (Mel8bit+Vocos)"]["lsd_full_db"], color="#ea580c", linestyle=":", linewidth=1.3, label=f"Mel+Vocos Clean Ceiling ({t1['Control Clean (Mel8bit+Vocos)']['lsd_full_db']:.1f} dB)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("T1 Denoise: Full-Band LSD (dB, lower = better) & Word Recall", fontsize=11, fontweight="bold")
    ax.set_ylabel("LSD Full (dB)")
    ax.set_ylim(0, 48)
    ax.tick_params(axis="x", rotation=18)
    ax.legend(loc="upper right", fontsize=8.5)
    for b, item in zip(bars, t1_order):
        v = item[1]["lsd_full_db"]
        rec = item[1]["word_recall"]
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f} dB\n({rec:.2f})", ha="center", va="bottom", fontsize=8)

    # Panel C: T3b Untouched SI-SNR
    ax = axes[1, 0]
    labels3 = [x[0] for x in t3b_order]
    vals3 = [x[1]["untouched_si_snr_db"] for x in t3b_order]
    cols3 = [x[2] for x in t3b_order]
    bars = ax.bar(labels3, vals3, color=cols3, width=0.58, zorder=3)
    ax.axhline(0, color="#334155", linewidth=0.8, zorder=2)
    ax.grid(axis="y", zorder=0)
    ax.set_title("T3b Inpaint: Untouched-Region SI-SNR (dB, higher = better)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Untouched SI-SNR (dB)")
    ax.set_ylim(-30, 42)
    ax.tick_params(axis="x", rotation=15)
    for b, v in zip(bars, vals3):
        y_pos = v + (1.2 if v >= 0 else -3.5)
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:+.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel D: T3b LSD Full
    ax = axes[1, 1]
    vals3_lsd = [x[1]["lsd_full_db"] for x in t3b_order]
    bars = ax.bar(labels3, vals3_lsd, color=cols3, width=0.58, zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_title("T3b Inpaint: Full-Band LSD (dB, lower = better) & Word Recall", fontsize=11, fontweight="bold")
    ax.set_ylabel("LSD Full (dB)")
    ax.set_ylim(0, 26)
    ax.tick_params(axis="x", rotation=15)
    for b, item in zip(bars, t3b_order):
        v = item[1]["lsd_full_db"]
        rec = item[1]["word_recall"]
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f} dB ({rec:.2f})", ha="center", va="bottom", fontsize=8.2)

    fig.suptitle("Exp 1 & Exp 3: Phase Reconstruction, Mel+Vocos & Demucs htdemucs Ablation", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp2_grid(out_path: Path) -> None:
    from exp2_unseen_melody import crop_ruler_roi

    items = [
        ("GT Reference (0–4 kHz, 8s)", V2_ROOT / "inputs" / "exp2" / "unseen_melody_gt_4k.png", False),
        ("Cond A: 8k Naive (Haze=15.27, Triad 0/3)", ART_DIR / "conda_8k_naive_1796830496675.jpg", False),
        ("Cond B: 8k Anti-Glow (21.7c, Triad 3/3)", ART_DIR / "condb_8k_antiglow_1796830496800.jpg", False),
        ("Cond C: 4k Naive (Haze=2.67, Onset 11.6ms)", ART_DIR / "condc_4k_naive_v2_1796830658107.jpg", False),
        ("Cond D: 4k Anti-Glow Seed1 (32.2c, Onset 3.1ms)", ART_DIR / "condd_4k_antiglow_seed1_1796830583960.jpg", False),
        ("Cond E: 4k Ruler ROI (45.9c, Onset 3.5ms)", ART_DIR / "conde_4k_antiglow_ruler_1796830525728.jpg", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 6.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    for ax, (title, p, is_ruler) in zip(axes.ravel(), items):
        im = Image.open(p).convert("L")
        if is_ruler:
            im = crop_ruler_roi(im)
        arr = np.asarray(im)
        ax.imshow(arr, cmap="gray", aspect="auto", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Exp 2: Unseen Melody + F-Major Triad + Upward Chirp Spectrogram Comparison", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp2_metrics(exp2_rows: list[tuple[str, dict]], out_path: Path) -> None:
    labels = [r[0] for r in exp2_rows]
    cols = ["#f43f5e", "#0ea5e9", "#fb923c", "#10b981", "#6366f1"]
    haze = [r[1]["inband_haze_mean_u8"] for r in exp2_rows]
    onset = [r[1]["mean_abs_onset_err_ms"] for r in exp2_rows]
    cents = [r[1]["median_abs_cents_err"] for r in exp2_rows]
    triads = [r[1]["triad_hits_of_3"] for r in exp2_rows]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    panels = [
        (axes[0], haze, "In-Band Haze (mean u8, lower = cleaner)", "Pixel Luminance (0–255)", 18.0, "{:.2f}"),
        (axes[1], onset, "Mean |Onset Error| (ms, lower = sharper)", "Timing Error (ms)", 14.5, "{:.1f} ms"),
        (axes[2], cents, "Median |Pitch Error| (cents) & Triad Hits", "Pitch Error (cents)", 56.0, "{:.1f}c"),
    ]
    for idx, (ax, vals, title, ylabel, ymax, fmt) in enumerate(panels):
        bars = ax.bar(labels, vals, color=cols, width=0.58, zorder=3)
        ax.grid(axis="y", zorder=0)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="x", rotation=16)
        for i, (b, v) in enumerate(zip(bars, vals)):
            txt = fmt.format(v)
            if idx == 2:
                txt = f"{v:.1f}c\nTriad {triads[i]}/3"
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.025, txt, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.suptitle("Exp 2: 2x2 Frequency-Range x Anti-Glow (+ Exterior Ruler) Quantitative Ablation", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp4(exp4: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    seeds = ["Seed 1", "Seed 2", "Seed 3"]
    x = np.arange(3)

    # Panel 1: T1 GL64 vs SoftMask SI-SNR
    ax = axes[0]
    gl_vals = exp4["T1_denoise_GL64"]["summary"]["si_snr_db"]["values"]
    sm_vals = exp4["T1_denoise_SoftMask"]["summary"]["si_snr_db"]["values"]
    ax.plot(x, gl_vals, "o-", color="#94a3b8", linewidth=2, markersize=7, label=f"GL-64 ({exp4['T1_denoise_GL64']['summary']['si_snr_db']['mean']:+.2f}±{exp4['T1_denoise_GL64']['summary']['si_snr_db']['std_ddof1']:.2f})")
    ax.plot(x, sm_vals, "s-", color="#0ea5e9", linewidth=2, markersize=7, label=f"SoftMask ({exp4['T1_denoise_SoftMask']['summary']['si_snr_db']['mean']:+.2f}±{exp4['T1_denoise_SoftMask']['summary']['si_snr_db']['std_ddof1']:.2f})")
    ax.axhline(0, color="#475569", linewidth=0.8)
    ax.grid(True)
    ax.set_xticks(x, seeds)
    ax.set_ylabel("SI-SNR (dB)")
    ax.set_ylim(-32, 16)
    ax.set_title("T1 Denoise SI-SNR (N=3 Seeds)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8.2)
    for i in range(3):
        ax.text(i, sm_vals[i] + 1.3, f"{sm_vals[i]:+.1f}", ha="center", fontsize=8, color="#0369a1")
        ax.text(i, gl_vals[i] - 3.0, f"{gl_vals[i]:+.1f}", ha="center", fontsize=8, color="#475569")

    # Panel 2: T1 LSD Full across seeds
    ax = axes[1]
    gl_lsd = exp4["T1_denoise_GL64"]["summary"]["lsd_full_db"]["values"]
    sm_lsd = exp4["T1_denoise_SoftMask"]["summary"]["lsd_full_db"]["values"]
    ax.plot(x, gl_lsd, "o-", color="#94a3b8", linewidth=2, markersize=7, label=f"GL-64 ({exp4['T1_denoise_GL64']['summary']['lsd_full_db']['mean']:.2f}±{exp4['T1_denoise_GL64']['summary']['lsd_full_db']['std_ddof1']:.2f})")
    ax.plot(x, sm_lsd, "s-", color="#0ea5e9", linewidth=2, markersize=7, label=f"SoftMask ({exp4['T1_denoise_SoftMask']['summary']['lsd_full_db']['mean']:.2f}±{exp4['T1_denoise_SoftMask']['summary']['lsd_full_db']['std_ddof1']:.2f})")
    ax.grid(True)
    ax.set_xticks(x, seeds)
    ax.set_ylabel("LSD Full (dB)")
    ax.set_ylim(24, 34)
    ax.set_title("T1 Denoise LSD Stability (N=3 Seeds)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", fontsize=8.2)

    # Panel 3: Exp2 CondD Cents + Onset across seeds
    ax = axes[2]
    c_vals = exp4["Exp2_CondD_4k_AntiGlow"]["summary"]["median_abs_cents_err"]["values"]
    o_vals = exp4["Exp2_CondD_4k_AntiGlow"]["summary"]["mean_abs_onset_err_ms"]["values"]
    ax2 = ax.twinx()
    l1 = ax.plot(x, c_vals, "D-", color="#10b981", linewidth=2, markersize=7, label=f"Pitch Error ({exp4['Exp2_CondD_4k_AntiGlow']['summary']['median_abs_cents_err']['mean']:.2f}±{exp4['Exp2_CondD_4k_AntiGlow']['summary']['median_abs_cents_err']['std_ddof1']:.2f} c)")
    l2 = ax2.plot(x, o_vals, "^--", color="#8b5cf6", linewidth=2, markersize=7, label=f"Onset Error ({exp4['Exp2_CondD_4k_AntiGlow']['summary']['mean_abs_onset_err_ms']['mean']:.2f}±{exp4['Exp2_CondD_4k_AntiGlow']['summary']['mean_abs_onset_err_ms']['std_ddof1']:.2f} ms)")
    ax.grid(True)
    ax.set_xticks(x, seeds)
    ax.set_ylabel("Median |Cents Error|", color="#047857")
    ax2.set_ylabel("Mean |Onset Error| (ms)", color="#6d28d9")
    ax.set_ylim(25, 42)
    ax2.set_ylim(0, 8)
    ax.set_title("Exp 2 Cond D Repeatability (N=3 Seeds)", fontsize=10.5, fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.8)

    fig.suptitle("Exp 4: Multi-Seed Reproducibility Across Independent Runs (N=3)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp5(exp1: dict, exp2_conds: dict, exp3: dict, exp5: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Left: Exp 2 Unseen Melody Pitch Error (cents) + Triad Hits
    ax = axes[0]
    m_rows = [
        ("NB3 8k\nAntiGlow", exp2_conds["B_8k_antiglow"]["metrics"], "#0ea5e9"),
        ("NB3 4k\nAntiGlow", exp2_conds["D_4k_antiglow_seed1"]["metrics"], "#0284c7"),
        ("Gemini Flash\nSVG->GL", exp5["exp5A_svg_spectrogram"]["Arm5A_Gemini_Flash_SVG"]["metrics"], "#f59e0b"),
        ("Gemini Pro\nSVG->GL", exp5["exp5A_svg_spectrogram"]["Arm5A_Gemini_Pro_SVG"]["metrics"], "#d97706"),
        ("Gemini Pro\n1-Shot Code", exp5["exp5B_oneshot_synth_code"]["metrics"], "#10b981"),
    ]
    labels_l = [r[0] for r in m_rows]
    cents_l = [r[1]["median_abs_cents_err"] for r in m_rows]
    triads_l = [r[1]["triad_hits_of_3"] for r in m_rows]
    onsets_l = [r[1]["mean_abs_onset_err_ms"] for r in m_rows]
    cols_l = [r[2] for r in m_rows]
    bars = ax.bar(labels_l, cents_l, color=cols_l, width=0.58, zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_title("Unseen Melody: Pure-LLM (SVG & Code) vs. Nano Banana 3", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Median |Pitch Error| (cents, lower = better)")
    ax.set_ylim(0, 44)
    for b, c, tr, on in zip(bars, cents_l, triads_l, onsets_l):
        ax.text(b.get_x() + b.get_width() / 2, c + 1.0, f"{c:.1f}c\nTriad {tr}/3\n({on:.1f}ms)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Right: T1 Denoise Head-to-Head (SI-SNR vs LSD Full)
    ax = axes[1]
    t1 = exp1["T1_denoise"]
    d_rows = [
        ("NB3\nGL64", t1["Route 1 (Linear+GL64)"], "#94a3b8"),
        ("NB3\nSoftMask", t1["Route 1 (SoftMask+OrigPhase)"], "#0ea5e9"),
        ("Gemini Pro\n1-Shot Blind", exp5["exp5C_oneshot_speech_dsp"]["T1_Gemini_Pro_Blind_DSP"]["metrics"], "#10b981"),
        ("Gemini Pro\n1-Shot Vision", exp5["exp5C_oneshot_speech_dsp"]["T1_Gemini_Pro_Vision_DSP"]["metrics"], "#059669"),
        ("Part 1\nRoute2 DSP", t1["Route 2 (Python DSP)"], "#14b8a6"),
        ("Demucs\nhtdemucs", exp3["metrics"], "#8b5cf6"),
    ]
    x = np.arange(len(d_rows))
    w = 0.36
    sisnr_v = [r[1]["si_snr_db"] for r in d_rows]
    lsd_v = [r[1]["lsd_full_db"] for r in d_rows]
    rec_v = [r[1]["word_recall"] for r in d_rows]
    b1 = ax.bar(x - w / 2, sisnr_v, width=w, color="#0ea5e9", label="SI-SNR (dB, higher=better)", zorder=3)
    b2 = ax.bar(x + w / 2, lsd_v, width=w, color="#f97316", label="LSD Full (dB, lower=better)", zorder=3)
    ax.axhline(0, color="#334155", linewidth=0.8, zorder=2)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(x, [r[0] for r in d_rows])
    ax.set_ylabel("Decibels (dB)")
    ax.set_ylim(-32, 42)
    ax.set_title("T1 Speech Denoise: SI-SNR, LSD & ASR Recall", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    for b, v in zip(b1, sisnr_v):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.8 if v >= 0 else -3.5), f"{v:+.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, v, rec in zip(b2, lsd_v, rec_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}\n({rec:.2f})", ha="center", va="bottom", fontsize=7.4)

    fig.suptitle("Exp 5: Pure-LLM Gemini 4 Hydrogen (tiered-xhigh/high) Head-to-Head", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp6(exp1: dict, exp2_conds: dict, exp3: dict, exp5: dict, exp6: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Left: Unseen Melody — NB3 vs Hydrogen vs Neon
    ax = axes[0]
    m_rows = [
        ("NB3 8k\nAntiGlow", exp2_conds["B_8k_antiglow"]["metrics"], "#0ea5e9"),
        ("NB3 4k\nAntiGlow", exp2_conds["D_4k_antiglow_seed1"]["metrics"], "#0284c7"),
        ("Hydrogen\nSVG->GL", exp5["exp5A_svg_spectrogram"]["Arm5A_Gemini_Pro_SVG"]["metrics"], "#f59e0b"),
        ("Neon\nSVG->GL", exp6["exp6A_svg_spectrogram"]["Arm6A_Neon_SVG"]["metrics"], "#ec4899"),
        ("Hydrogen\n1-Shot Code", exp5["exp5B_oneshot_synth_code"]["metrics"], "#10b981"),
        ("Neon\n1-Shot Code", exp6["exp6B_oneshot_synth_code"]["metrics"], "#db2777"),
    ]
    labels_l = [r[0] for r in m_rows]
    cents_l = [r[1]["median_abs_cents_err"] for r in m_rows]
    triads_l = [r[1]["triad_hits_of_3"] for r in m_rows]
    cols_l = [r[2] for r in m_rows]
    bars = ax.bar(labels_l, cents_l, color=cols_l, width=0.58, zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_title("Unseen Melody: Neon vs. Hydrogen vs. Nano Banana 3", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Median |Pitch Error| (cents, lower = better)")
    ax.set_ylim(0, 44)
    for b, c, tr in zip(bars, cents_l, triads_l):
        ax.text(b.get_x() + b.get_width() / 2, c + 1.0, f"{c:.1f}c\nTriad {tr}/3", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Right: T1 Modality Ablation — Neon (Blind / Vision / Native Audio) vs Hydrogen vs NB3 & Demucs
    ax = axes[1]
    t1 = exp1["T1_denoise"]
    d_rows = [
        ("Neon\nBlind", exp6["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Blind_DSP"]["metrics"]),
        ("Neon\nVision PNG", exp6["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Vision_DSP"]["metrics"]),
        ("Neon\nNative WAV", exp6["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_NativeAudio_DSP"]["metrics"]),
        ("Hydrogen\nBlind", exp5["exp5C_oneshot_speech_dsp"]["T1_Gemini_Pro_Blind_DSP"]["metrics"]),
        ("Hydrogen\nVision PNG", exp5["exp5C_oneshot_speech_dsp"]["T1_Gemini_Pro_Vision_DSP"]["metrics"]),
        ("NB3\nSoftMask", t1["Route 1 (SoftMask+OrigPhase)"]),
        ("Demucs\nhtdemucs", exp3["metrics"]),
    ]
    x = np.arange(len(d_rows))
    w = 0.36
    sisnr_v = [r[1]["si_snr_db"] for r in d_rows]
    lsd_v = [r[1]["lsd_full_db"] for r in d_rows]
    rec_v = [r[1]["word_recall"] for r in d_rows]
    b1 = ax.bar(x - w / 2, sisnr_v, width=w, color="#0ea5e9", label="SI-SNR (dB, higher=better)", zorder=3)
    b2 = ax.bar(x + w / 2, lsd_v, width=w, color="#f97316", label="LSD Full (dB, lower=better)", zorder=3)
    ax.axhline(0, color="#334155", linewidth=0.8, zorder=2)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(x, [r[0] for r in d_rows])
    ax.set_ylabel("Decibels (dB)")
    ax.set_ylim(-2, 44)
    ax.set_title("T1 Denoise Modality Ablation: Blind vs. Vision vs. Native WAV", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2)
    for b, v in zip(b1, sisnr_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, v, rec in zip(b2, lsd_v, rec_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}\n({rec:.2f})", ha="center", va="bottom", fontsize=7.3)

    fig.suptitle("Exp 6: Verified Gemini 4 Neon (gemini-4-neon-high) vs. Hydrogen vs. NB3 & Demucs", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp6_full_coverage(v1_metrics: dict, exp4: dict, exp6: dict, exp6_comp: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: T2 Birdsong (0-3k Speech LSD vs HF Birdsong Ratio x100)
    ax = axes[0]
    t2_v1 = v1_metrics["tasks"]["T2_birdsong"]
    t2_c = exp6_comp["T2_birdsong"]
    t2_rows = [
        ("NB3\n(Img)", t2_v1["Route 1 (Spectrogram Image-Edit)"]["speech_band_lsd_0_3k_db"], t2_v1["Route 1 (Spectrogram Image-Edit)"]["hf_2500_8000_ratio"] * 100.0),
        ("Route 2\n(H-xhigh)", t2_v1["Route 2 (Python DSP)"]["speech_band_lsd_0_3k_db"], t2_v1["Route 2 (Python DSP)"]["hf_2500_8000_ratio"] * 100.0),
        ("Neon\nVision", t2_c["T2_Neon_Vision_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], t2_c["T2_Neon_Vision_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
        ("Neon\nAudio", t2_c["T2_Neon_NativeAudio_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], t2_c["T2_Neon_NativeAudio_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
    ]
    x = np.arange(len(t2_rows))
    w = 0.36
    b1 = ax.bar(x - w / 2, [r[1] for r in t2_rows], width=w, color="#0ea5e9", label="0–3k Speech LSD (dB, lower=better)", zorder=3)
    b2 = ax.bar(x + w / 2, [r[2] for r in t2_rows], width=w, color="#10b981", label="2.5–8k Birdsong Energy (%)", zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(x, [r[0] for r in t2_rows])
    ax.set_ylim(0, 11.5)
    ax.set_title("T2 Mandarin + Birdsong Coverage", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6)
    for b, r in zip(b1, t2_rows):
        ax.text(b.get_x() + b.get_width() / 2, r[1] + 0.25, f"{r[1]:.2f}", ha="center", va="bottom", fontsize=7.8)
    for b, r in zip(b2, t2_rows):
        ax.text(b.get_x() + b.get_width() / 2, r[2] + 0.25, f"{r[2]:.2f}%", ha="center", va="bottom", fontsize=7.8)

    # Panel 2: T3b Inpaint: Neon Vision vs Native Audio
    ax = axes[1]
    t3b_rows = [
        ("NB3\nGL64", v1_metrics["tasks"]["T3b_inpaint"]["Route 1 (Spectrogram Image-Edit)"]["lsd_vs_clean_db"], 1.48),
        ("Route 2\nDSP", v1_metrics["tasks"]["T3b_inpaint"]["Route 2 (Python DSP)"]["lsd_vs_clean_db"], 0.70),
        ("Neon\nVision", exp6["exp6CD_oneshot_speech_dsp"]["T3b_Gemini_4_Neon_Vision_DSP"]["metrics"]["lsd_full_db"], exp6["exp6CD_oneshot_speech_dsp"]["T3b_Gemini_4_Neon_Vision_DSP"]["metrics"]["gap_energy_ratio"]),
        ("Neon\nAudio", exp6_comp["T3b_native_audio"]["metrics"]["lsd_full_db"], exp6_comp["T3b_native_audio"]["metrics"]["gap_energy_ratio"]),
    ]
    x2 = np.arange(len(t3b_rows))
    bars = ax.bar(x2, [r[1] for r in t3b_rows], color=["#94a3b8", "#14b8a6", "#ec4899", "#db2777"], width=0.55, zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(x2, [r[0] for r in t3b_rows])
    ax.set_ylabel("Full-Band LSD (dB, lower = better)")
    ax.set_ylim(0, 25)
    ax.set_title("T3b Inpaint: Neon Vision vs. Native Audio", fontsize=10.5, fontweight="bold")
    for b, r in zip(bars, t3b_rows):
        ax.text(b.get_x() + b.get_width() / 2, r[1] + 0.5, f"{r[1]:.2f} dB\n(Gap {r[2]:.2f}x)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel 3: N=3 Repeatability — Neon T1 Vision vs NB3 T1 SoftMask & GL64
    ax = axes[2]
    seeds = ["Seed 1", "Seed 2", "Seed 3"]
    xs = np.arange(3)
    nb_gl = exp4["T1_denoise_GL64"]["summary"]["si_snr_db"]["values"]
    nb_sm = exp4["T1_denoise_SoftMask"]["summary"]["si_snr_db"]["values"]
    ne_vis = exp6_comp["T1_vision_N3_variance"]["summary"]["si_snr_db"]["values"]
    ax.plot(xs, ne_vis, "D-", color="#ec4899", linewidth=2.2, markersize=7, label=f"Neon Vision (+{exp6_comp['T1_vision_N3_variance']['summary']['si_snr_db']['mean']:.2f}±{exp6_comp['T1_vision_N3_variance']['summary']['si_snr_db']['std_ddof1']:.2f})")
    ax.plot(xs, nb_sm, "s-", color="#0ea5e9", linewidth=2.0, markersize=7, label=f"NB3 SoftMask (+{exp4['T1_denoise_SoftMask']['summary']['si_snr_db']['mean']:.2f}±{exp4['T1_denoise_SoftMask']['summary']['si_snr_db']['std_ddof1']:.2f})")
    ax.plot(xs, nb_gl, "o-", color="#94a3b8", linewidth=2.0, markersize=7, label=f"NB3 GL-64 ({exp4['T1_denoise_GL64']['summary']['si_snr_db']['mean']:.2f}±{exp4['T1_denoise_GL64']['summary']['si_snr_db']['std_ddof1']:.2f})")
    ax.axhline(0, color="#475569", linewidth=0.8)
    ax.grid(True)
    ax.set_xticks(xs, seeds)
    ax.set_ylabel("SI-SNR (dB)")
    ax.set_ylim(-32, 16)
    ax.set_title("T1 Multi-Seed Variance (N=3): Neon vs. NB3", fontsize=10.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=7.8)

    fig.suptitle("Exp 6 Complete: 100% Gemini 4 Neon Benchmark Coverage (T1–T3b + N=3)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp7_matrix(exp7: dict, out_path: Path) -> None:
    models = exp7["models"]
    nb3 = exp7["anchors"]["nano_banana_3"]
    dem = exp7["anchors"]["demucs_htdemucs"]["T1"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Exp 2 Pitch Error (SVG vs 1-Shot Synth vs NB3)
    ax = axes[0, 0]
    labels_a = [
        "NB3 8k\nAntiGlow",
        "NB3 4k\nAntiGlow\n(N=3)",
        "Neon\nSVG->GL64",
        "Hydrogen\nSVG->GL64",
        "3.8 Flash\nSVG->GL64*",
        "Neon\nCode",
        "Hydrogen\nCode",
        "3.8 Flash\nCode",
    ]
    vals_a = [
        nb3["Exp2_8k_AntiGlow"]["median_abs_cents_err"],
        nb3["Exp2_4k_AntiGlow_N3"]["median_abs_cents_err"]["mean"],
        models["neon"]["tasks"]["Exp2_SVG"]["metrics"]["median_abs_cents_err"],
        models["hydrogen"]["tasks"]["Exp2_SVG"]["metrics"]["median_abs_cents_err"],
        models["flash_3_8"]["tasks"]["Exp2_SVG"]["metrics"]["median_abs_cents_err"],
        models["neon"]["tasks"]["Exp2_CodeSynth"]["metrics"]["median_abs_cents_err"],
        models["hydrogen"]["tasks"]["Exp2_CodeSynth"]["metrics"]["median_abs_cents_err"],
        models["flash_3_8"]["tasks"]["Exp2_CodeSynth"]["metrics"]["median_abs_cents_err"],
    ]
    cols_a = ["#f97316", "#fb923c", "#ec4899", "#3b82f6", "#ef4444", "#be185d", "#1d4ed8", "#0d9488"]
    xa = np.arange(len(labels_a))
    bars_a = ax.bar(xa, vals_a, color=cols_a, width=0.62, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1, 2200)
    ax.grid(axis="y", which="both", alpha=0.5, zorder=0)
    ax.set_xticks(xa, labels_a, fontsize=8.2)
    ax.set_ylabel("Median |Pitch Error| (cents, log scale)")
    ax.set_title("Exp 2 Unseen Melody: SVG Geometry vs. 1-Shot Code vs. NB3", fontsize=10.8, fontweight="bold")
    for b, v in zip(bars_a, vals_a):
        txt = f"{v:.0f}c*" if v > 100 else f"{v:.1f}c"
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.text(0.02, 0.94, "*3.8 Flash SVG used 0-height <line> + objectBoundingBox grad", transform=ax.transAxes, fontsize=7.5, color="#b91c1c", va="top")

    # Panel B: T1 Speech Denoise SI-SNR (grouped by LLM modality + anchors)
    ax = axes[0, 1]
    t1_groups = ["Blind DSP", "Vision PNG DSP", "Native WAV DSP"]
    xg = np.arange(len(t1_groups))
    w = 0.24
    m_specs = [
        ("Neon (4-high)", "neon", "#ec4899"),
        ("Hydrogen (4-high)", "hydrogen", "#3b82f6"),
        ("3.8 Flash (tiered)", "flash_3_8", "#14b8a6"),
    ]
    t1_keys = ["T1_Blind_DSP", "T1_Vision_DSP", "T1_NativeAudio_DSP"]
    for idx, (m_label, slug, col) in enumerate(m_specs):
        offs = (idx - 1) * w
        vs = [models[slug]["tasks"][tk]["metrics"]["si_snr_db"] for tk in t1_keys]
        lsds = [models[slug]["tasks"][tk]["metrics"]["lsd_full_db"] for tk in t1_keys]
        bs = ax.bar(xg + offs, vs, width=w, color=col, label=m_label, zorder=3)
        for b, v, lsd in zip(bs, vs, lsds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.35,
                f"{v:+.1f}\n({lsd:.0f})",
                ha="center",
                va="bottom",
                fontsize=7.1,
                bbox={"facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
                zorder=5,
            )
    ax.axhline(nb3["T1_SoftMask_OrigPhase_N3"]["si_snr_db"]["mean"], color="#f97316", linestyle="--", linewidth=1.4, label=f"NB3 SoftMask (+{nb3['T1_SoftMask_OrigPhase_N3']['si_snr_db']['mean']:.2f} dB)")
    ax.axhline(dem["si_snr_db"], color="#8b5cf6", linestyle=":", linewidth=1.5, label=f"Demucs htdemucs (+{dem['si_snr_db']:.2f} dB)")
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(xg, t1_groups, fontsize=9)
    ax.set_ylabel("SI-SNR (dB, higher = better); (Full LSD)")
    ax.set_ylim(0, 19.2)
    ax.set_title("T1 Speech Denoise: 3 LLMs × 3 Modalities vs. NB3 & Demucs", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)

    # Panel C: T2 Mandarin + Birdsong (0-3k Speech LSD vs HF Birdsong Ratio)
    ax = axes[1, 0]
    t2_labels = [
        "NB3\nGL64",
        "Neon\nVision",
        "Hydrogen\nVision",
        "3.8 Flash\nVision",
        "Neon\nAudio",
        "Hydrogen\nAudio",
        "3.8 Flash\nAudio",
    ]
    t2_pairs = [
        (nb3["T2_GL64"]["speech_band_lsd_0_3k_db"], nb3["T2_GL64"]["hf_2500_8000_ratio"] * 100.0),
        (models["neon"]["tasks"]["T2_Vision_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], models["neon"]["tasks"]["T2_Vision_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
        (models["hydrogen"]["tasks"]["T2_Vision_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], models["hydrogen"]["tasks"]["T2_Vision_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
        (models["flash_3_8"]["tasks"]["T2_Vision_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], models["flash_3_8"]["tasks"]["T2_Vision_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
        (models["neon"]["tasks"]["T2_NativeAudio_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], models["neon"]["tasks"]["T2_NativeAudio_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
        (models["hydrogen"]["tasks"]["T2_NativeAudio_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], models["hydrogen"]["tasks"]["T2_NativeAudio_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
        (models["flash_3_8"]["tasks"]["T2_NativeAudio_DSP"]["metrics"]["speech_band_lsd_0_3k_db"], models["flash_3_8"]["tasks"]["T2_NativeAudio_DSP"]["metrics"]["hf_2500_8000_ratio"] * 100.0),
    ]
    xc = np.arange(len(t2_labels))
    wc = 0.36
    b_lsd = ax.bar(xc - wc / 2, [p[0] for p in t2_pairs], width=wc, color="#0ea5e9", label="0–3k Speech LSD (dB, lower=better)", zorder=3)
    b_hf = ax.bar(xc + wc / 2, [p[1] for p in t2_pairs], width=wc, color="#10b981", label="2.5–8k Birdsong Energy (%)", zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(xc, t2_labels, fontsize=8.2)
    ax.set_ylim(0, 11.2)
    ax.set_ylabel("Decibels (dB) / Energy Share (%)")
    ax.set_title("T2 Mandarin + Birdsong: Speech Distortion vs. Chirp Energy", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    for b, p in zip(b_lsd, t2_pairs):
        ax.text(b.get_x() + b.get_width() / 2, p[0] + 0.18, f"{p[0]:.2f}", ha="center", va="bottom", fontsize=7.2)
    for b, p in zip(b_hf, t2_pairs):
        ax.text(b.get_x() + b.get_width() / 2, p[1] + 0.18, f"{p[1]:.2f}%", ha="center", va="bottom", fontsize=7.2)

    # Panel D: T3b Inpaint Full-Band LSD (lower = better)
    ax = axes[1, 1]
    t3b_items = [
        ("NB3\nGL64", nb3["T3b_Linear_GL64"]["lsd_full_db"], nb3["T3b_Linear_GL64"]["si_snr_full_db"], "#94a3b8"),
        ("NB3\nHybrid", nb3["T3b_HybridPhase"]["lsd_full_db"], nb3["T3b_HybridPhase"]["si_snr_full_db"], "#f97316"),
        ("Neon\nVision", models["neon"]["tasks"]["T3b_Vision_DSP"]["metrics"]["lsd_full_db"], models["neon"]["tasks"]["T3b_Vision_DSP"]["metrics"]["si_snr_full_db"], "#ec4899"),
        ("Hydrogen\nVision", models["hydrogen"]["tasks"]["T3b_Vision_DSP"]["metrics"]["lsd_full_db"], models["hydrogen"]["tasks"]["T3b_Vision_DSP"]["metrics"]["si_snr_full_db"], "#3b82f6"),
        ("3.8 Flash\nVision", models["flash_3_8"]["tasks"]["T3b_Vision_DSP"]["metrics"]["lsd_full_db"], models["flash_3_8"]["tasks"]["T3b_Vision_DSP"]["metrics"]["si_snr_full_db"], "#14b8a6"),
        ("Neon\nAudio", models["neon"]["tasks"]["T3b_NativeAudio_DSP"]["metrics"]["lsd_full_db"], models["neon"]["tasks"]["T3b_NativeAudio_DSP"]["metrics"]["si_snr_full_db"], "#be185d"),
        ("Hydrogen\nAudio", models["hydrogen"]["tasks"]["T3b_NativeAudio_DSP"]["metrics"]["lsd_full_db"], models["hydrogen"]["tasks"]["T3b_NativeAudio_DSP"]["metrics"]["si_snr_full_db"], "#1d4ed8"),
        ("3.8 Flash\nAudio", models["flash_3_8"]["tasks"]["T3b_NativeAudio_DSP"]["metrics"]["lsd_full_db"], models["flash_3_8"]["tasks"]["T3b_NativeAudio_DSP"]["metrics"]["si_snr_full_db"], "#0f766e"),
    ]
    xd = np.arange(len(t3b_items))
    bars_d = ax.bar(xd, [it[1] for it in t3b_items], color=[it[3] for it in t3b_items], width=0.6, zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(xd, [it[0] for it in t3b_items], fontsize=8.1)
    ax.set_ylabel("Full-Band LSD (dB, lower = better)")
    ax.set_ylim(0, 24.5)
    ax.set_title("T3b 0.35s Gap Inpaint: Spectral Fidelity & Full SI-SNR", fontsize=10.8, fontweight="bold")
    for b, it in zip(bars_d, t3b_items):
        ax.text(b.get_x() + b.get_width() / 2, it[1] + 0.45, f"{it[1]:.2f} dB\n({it[2]:+.1f})", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    fig.suptitle(
        "Exp 7 Fair Multi-Model Arena: Gemini 4 Neon vs. Hydrogen vs. 3.8 Flash (+ NB3 & Demucs)\n(All 33 LLM runs verified via CreateConversation isolation & transcript.jsonl model audit; 3.6 Flash & 3.1 Pro unavailable)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp7_modality_and_ear(exp7: dict, out_path: Path) -> None:
    models = exp7["models"]
    slug_order = [
        ("Neon\n(gemini-4-neon-high)", "neon"),
        ("Hydrogen\n(gemini-4-hydrogen-high)", "hydrogen"),
        ("3.8 Flash\n(gemini-3.8-flash-tiered)", "flash_3_8"),
    ]
    task_rows = [
        ("Exp2_SVG", "Exp 2 SVG->GL64 (cents)"),
        ("Exp2_CodeSynth", "Exp 2 1-Shot Synth (cents)"),
        ("T1_Blind_DSP", "T1 Blind DSP (SI-SNR / rec)"),
        ("T1_Vision_DSP", "T1 Vision PNG (SI-SNR / rec)"),
        ("T1_NativeAudio_DSP", "T1 Native Audio (SI-SNR / rec)"),
        ("T2_Vision_DSP", "T2 Vision Bird (0-3k LSD)"),
        ("T2_NativeAudio_DSP", "T2 Native Audio (0-3k LSD / ZH)"),
        ("T3a_Vision_DSP", "T3a Vision Del (rm / surRec)"),
        ("T3a_NativeAudio_DSP", "T3a Blind Audio Del (rm / surRec)"),
        ("T3b_Vision_DSP", "T3b Vision Inpaint (LSD / SNR)"),
        ("T3b_NativeAudio_DSP", "T3b Native Audio (LSD / SNR)"),
    ]

    fig, (ax_hm, ax_mod) = plt.subplots(1, 2, figsize=(16.0, 7.0), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    # Left: 11-Task x 3-LLM Scorecard Matrix
    score_grid = np.zeros((len(task_rows), len(slug_order)), dtype=float)
    cell_texts = [["" for _ in slug_order] for _ in task_rows]
    for r, (tk, _) in enumerate(task_rows):
        for c, (_, slug) in enumerate(slug_order):
            info = models[slug]["tasks"][tk]
            met = info.get("metrics", {})
            ok = info.get("one_shot_success", False)
            if not ok:
                score_grid[r, c] = 0.0
                cell_texts[r][c] = "EXEC FAIL"
            elif tk == "Exp2_SVG":
                ce = met["median_abs_cents_err"]
                score_grid[r, c] = 0.35 if ce > 100 else 1.0
                cell_texts[r][c] = f"{ce:.1f}c\n({met['triad_hits_of_3']}/3 triad)"
            elif tk == "Exp2_CodeSynth":
                score_grid[r, c] = 1.0
                cell_texts[r][c] = f"{met['median_abs_cents_err']:.1f}c\n(R2={met['chirp_r2']:.3f})"
            elif tk.startswith("T1_"):
                score_grid[r, c] = 1.0
                cell_texts[r][c] = f"{met['si_snr_db']:+.2f} dB\nLSD {met['lsd_full_db']:.1f} | {met['word_recall']:.2f}"
            elif tk == "T2_Vision_DSP":
                score_grid[r, c] = 1.0
                cell_texts[r][c] = f"{met['speech_band_lsd_0_3k_db']:.3f} dB\nHF {met['hf_2500_8000_ratio']*100:.2f}%"
            elif tk == "T2_NativeAudio_DSP":
                score_grid[r, c] = 1.0
                cell_texts[r][c] = f"{met['speech_band_lsd_0_3k_db']:.2f} dB\nZH {met['zh_char_recall']:.2f}"
            elif tk.startswith("T3a_"):
                score_grid[r, c] = 1.0 if met["target_word_removed"] else 0.4
                cell_texts[r][c] = f"rm={met['target_word_removed']} ({met['duration_delta_s']:+.2f}s)\nrec={met['surrounding_word_recall']:.2f}"
            elif tk.startswith("T3b_"):
                score_grid[r, c] = 1.0
                cell_texts[r][c] = f"LSD {met['lsd_full_db']:.2f} dB\nfull {met['si_snr_full_db']:+.2f} dB"

    ax_hm.imshow(score_grid, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(len(slug_order)), [s[0] for s in slug_order], fontsize=9.0, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(task_rows)), [t[1] for t in task_rows], fontsize=8.4)
    ax_hm.set_xticks(np.arange(-0.5, len(slug_order), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(task_rows), 1), minor=True)
    ax_hm.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.8)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    for r in range(len(task_rows)):
        for c in range(len(slug_order)):
            ax_hm.text(c, r, cell_texts[r][c], ha="center", va="center", fontsize=7.6, color="#0f172a", fontweight="bold")
    ax_hm.set_title("11-Task × 3-LLM Standardized Scorecard (All 33/33 Isolated & Audited)", fontsize=10.5, fontweight="bold")

    # Right: Blind vs Vision vs Native Audio on T1 Full LSD (lower=better) & T3b Full LSD
    modal_x = np.arange(3)
    m_colors = [("Neon", "neon", "#ec4899"), ("Hydrogen", "hydrogen", "#3b82f6"), ("3.8 Flash", "flash_3_8", "#14b8a6")]
    y_offsets = {
        ("neon", 0): (0.0, 1.0, "center", "bottom"),
        ("neon", 1): (0.0, -2.2, "center", "top"),
        ("neon", 2): (0.12, -1.6, "left", "top"),
        ("hydrogen", 0): (0.0, 1.0, "center", "bottom"),
        ("hydrogen", 1): (0.0, 1.3, "center", "bottom"),
        ("hydrogen", 2): (0.0, 1.1, "center", "bottom"),
        ("flash_3_8", 0): (0.0, 1.0, "center", "bottom"),
        ("flash_3_8", 1): (-0.15, -0.2, "right", "center"),
        ("flash_3_8", 2): (0.0, 1.1, "center", "bottom"),
    }
    for lbl, slug, col in m_colors:
        t1_lsds = [models[slug]["tasks"][tk]["metrics"]["lsd_full_db"] for tk in ("T1_Blind_DSP", "T1_Vision_DSP", "T1_NativeAudio_DSP")]
        ax_mod.plot(modal_x, t1_lsds, "o-", linewidth=2.2, markersize=7, color=col, label=f"{lbl} T1 LSD (lower=better)", zorder=4)
        for idx_m, (xv, yv) in enumerate(zip(modal_x, t1_lsds)):
            dx, dy, ha, va = y_offsets[(slug, idx_m)]
            ax_mod.text(
                xv + dx,
                yv + dy,
                f"{yv:.1f}",
                ha=ha,
                va=va,
                fontsize=7.6,
                color=col,
                fontweight="bold",
                bbox={"facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.82, "pad": 0.4},
                zorder=6,
            )

    ax_mod_r = ax_mod.twinx()
    for lbl, slug, col in m_colors:
        t3b_lsds = [models[slug]["tasks"][tk]["metrics"]["lsd_full_db"] for tk in ("T3b_Vision_DSP", "T3b_NativeAudio_DSP")]
        ax_mod_r.plot([1, 2], t3b_lsds, "s--", linewidth=1.8, markersize=6, color=col, alpha=0.85, label=f"{lbl} T3b LSD (right)")
    ax_mod.set_xticks(modal_x, ["Blind\n(No Input)", "Vision\n(PNG Only)", "Native Audio\n(WAV Only)"], fontsize=9.2)
    ax_mod.set_xlim(-0.22, 2.38)
    ax_mod.set_ylabel("T1 Full-Band LSD (dB, solid lines, lower=better)")
    ax_mod_r.set_ylabel("T3b Full-Band LSD (dB, dashed lines, lower=better)")
    ax_mod.set_ylim(18, 52)
    ax_mod_r.set_ylim(0.5, 4.0)
    ax_mod.grid(True)
    ax_mod.set_title("Input Modality Effect: Blind vs. Vision vs. Native WAV", fontsize=10.5, fontweight="bold")
    lines1, labels1 = ax_mod.get_legend_handles_labels()
    lines2, labels2 = ax_mod_r.get_legend_handles_labels()
    ax_mod.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.4, ncol=1)

    fig.suptitle("Exp 7 Verification Scorecard & Input Modality Breakdown (Neon / Hydrogen / 3.8 Flash)", fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def audio_card(title: str, subtitle: str, wav_path: Path) -> str:
    uri = wav_to_mp3_b64(wav_path)
    return f"""
    <div class="card">
      <div class="card-title">{html.escape(title)}</div>
      <div class="card-sub">{html.escape(subtitle)}</div>
      <audio controls preload="none" src="{uri}"></audio>
    </div>"""


def main() -> None:
    import sys
    sys.path.insert(0, str(V2_ROOT / "scripts"))

    exp1 = json.loads((V2_ROOT / "outputs" / "exp1" / "exp1_metrics.json").read_text(encoding="utf-8"))
    exp2_gt = json.loads((V2_ROOT / "inputs" / "exp2" / "exp2_gt_selftest.json").read_text(encoding="utf-8"))
    exp3 = json.loads((V2_ROOT / "outputs" / "exp3" / "exp3_metrics.json").read_text(encoding="utf-8"))
    exp4 = json.loads((V2_ROOT / "outputs" / "exp4" / "exp4_metrics.json").read_text(encoding="utf-8"))
    exp5 = json.loads((V2_ROOT / "outputs" / "exp5" / "exp5_metrics.json").read_text(encoding="utf-8"))
    exp6 = json.loads((V2_ROOT / "outputs" / "exp6" / "exp6_metrics.json").read_text(encoding="utf-8"))
    exp6_comp = json.loads((V2_ROOT / "outputs" / "exp6" / "exp6_complete_metrics.json").read_text(encoding="utf-8"))
    exp7 = json.loads((V2_ROOT / "outputs" / "exp7" / "exp7_metrics.json").read_text(encoding="utf-8"))
    preflight = json.loads((V2_ROOT / "outputs" / "exp7" / "preflight.json").read_text(encoding="utf-8"))
    v1_metrics = json.loads((V1_ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))

    cond_paths = [
        ("Cond A (8k Naive)", "A_8k_naive", V2_ROOT / "outputs" / "exp2" / "condA_8k_naive.json", V2_ROOT / "outputs" / "exp2" / "condA_8k_naive.wav"),
        ("Cond B (8k Anti-Glow)", "B_8k_antiglow", V2_ROOT / "outputs" / "exp2" / "condB_8k_antiglow.json", V2_ROOT / "outputs" / "exp2" / "condB_8k_antiglow.wav"),
        ("Cond C (4k Naive)", "C_4k_naive", V2_ROOT / "outputs" / "exp2" / "condC_4k_naive.json", V2_ROOT / "outputs" / "exp2" / "condC_4k_naive.wav"),
        ("Cond D (4k Anti-Glow S1)", "D_4k_antiglow_seed1", V2_ROOT / "outputs" / "exp2" / "condD_4k_antiglow_seed1.json", V2_ROOT / "outputs" / "exp2" / "condD_4k_antiglow_seed1.wav"),
        ("Cond E (4k Ruler)", "E_4k_antiglow_ruler", V2_ROOT / "outputs" / "exp2" / "condE_4k_antiglow_ruler.json", V2_ROOT / "outputs" / "exp2" / "condE_4k_antiglow_ruler.wav"),
    ]
    exp2_conditions = {}
    exp2_plot_rows = []
    for label, key, jp, wp in cond_paths:
        obj = json.loads(jp.read_text(encoding="utf-8"))
        obj["wav"] = str(wp)
        exp2_conditions[key] = obj
        exp2_plot_rows.append((label, obj["metrics"]))

    # Verify every WAV produced across v2 (and referenced v1 files)
    wav_paths = set()
    for grp in ("T1_denoise", "T3b_inpaint"):
        for row in exp1[grp].values():
            wav_paths.add(Path(row["wav"]))
    wav_paths.add(Path(V2_ROOT / "inputs" / "exp2" / "unseen_melody_gt.wav"))
    wav_paths.add(Path(V2_ROOT / "inputs" / "exp2" / "unseen_melody_gt_4k_roundtrip.wav"))
    for _, _, _, wp in cond_paths:
        wav_paths.add(wp)
    wav_paths.add(Path(exp3["wav_44k"]))
    wav_paths.add(Path(exp3["wav_22k"]))
    for s in ("seed2", "seed3"):
        wav_paths.add(V2_ROOT / "outputs" / "exp4" / f"t1_gl_{s}.wav")
        wav_paths.add(V2_ROOT / "outputs" / "exp4" / f"t1_softmask_{s}.wav")
        wav_paths.add(V2_ROOT / "outputs" / "exp4" / f"condD_{s}.wav")
    for arm in exp5["exp5A_svg_spectrogram"].values():
        wav_paths.add(Path(arm["wav"]))
    wav_paths.add(Path(exp5["exp5B_oneshot_synth_code"]["wav"]))
    for arm in exp5["exp5C_oneshot_speech_dsp"].values():
        wav_paths.add(Path(arm["metrics"]["wav"]))
    for arm in exp6["exp6A_svg_spectrogram"].values():
        wav_paths.add(Path(arm["wav"]))
    wav_paths.add(Path(exp6["exp6B_oneshot_synth_code"]["wav"]))
    for arm in exp6["exp6CD_oneshot_speech_dsp"].values():
        wav_paths.add(Path(arm["metrics"]["wav"]))
    for arm in exp6_comp["T2_birdsong"].values():
        wav_paths.add(Path(arm["metrics"]["wav"]))
    for arm in exp6_comp["T3a_delete_word"].values():
        wav_paths.add(Path(arm["metrics"]["wav"]))
    wav_paths.add(Path(exp6_comp["T3b_native_audio"]["metrics"]["wav"]))
    for row in exp6_comp["T1_vision_N3_variance"]["per_seed"]:
        wav_paths.add(Path(row["wav"]))
    for slug in ("neon", "hydrogen", "flash_3_8"):
        for tinfo in exp7["models"][slug]["tasks"].values():
            w = tinfo.get("metrics", {}).get("wav")
            if w:
                wav_paths.add(Path(w))
    for w in (V1_ROOT / "outputs" / "route1" / "t2_birdsong.wav", V1_ROOT / "outputs" / "route1" / "t3a_delete_word.wav"):
        wav_paths.add(w)

    wav_checks = [check_wav(p) for p in sorted(wav_paths)]
    n_ok = sum(1 for c in wav_checks if c["ok"])
    wav_summary = {"total": len(wav_checks), "passed": n_ok, "failed": [c for c in wav_checks if not c["ok"]], "items": wav_checks}
    assert n_ok == len(wav_checks), f"WAV integrity failure: {wav_summary['failed']}"

    # Render plots
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = PLOTS_DIR / "exp1_codec_ablation.png"
    p2 = PLOTS_DIR / "exp2_unseen_melody_grid.png"
    p3 = PLOTS_DIR / "exp2_factorial_metrics.png"
    p4 = PLOTS_DIR / "exp4_multiseed_variance.png"
    p5 = PLOTS_DIR / "exp5_pure_llm_comparison.png"
    p6 = PLOTS_DIR / "exp6_neon_vs_hydrogen.png"
    p7 = PLOTS_DIR / "exp6_neon_full_coverage.png"
    p8 = PLOTS_DIR / "exp7_multimodel_matrix.png"
    p9 = PLOTS_DIR / "exp7_modality_and_ear.png"
    plot_exp1(exp1, exp3, p1)
    plot_exp2_grid(p2)
    plot_exp2_metrics(exp2_plot_rows, p3)
    plot_exp4(exp4, p4)
    plot_exp5(exp1, exp2_conditions, exp3, exp5, p5)
    plot_exp6(exp1, exp2_conditions, exp3, exp5, exp6, p6)
    plot_exp6_full_coverage(v1_metrics, exp4, exp6, exp6_comp, p7)
    plot_exp7_matrix(exp7, p8)
    plot_exp7_modality_and_ear(exp7, p9)

    coverage_matrix = {
        "T1_denoise": {
            "Part1_Route1": "gemini-nano-banana-3 (image-edit) + Hydrogen-xhigh orchestrator",
            "Part1_Route2": "gemini-4-hydrogen-tiered-xhigh (iterative DSP)",
            "Exp5_PureLLM_Hydrogen": "gemini-4-hydrogen-tiered-xhigh (Blind + Vision PNG)",
            "Exp6_PureLLM_Neon": "gemini-4-neon-high (Blind + Vision PNG N=3 + Native WAV)",
            "Exp3_Audio_NN": "demucs/htdemucs (non-LLM)",
        },
        "T2_birdsong": {
            "Part1_Route1": "gemini-nano-banana-3 (image-edit)",
            "Part1_Route2": "gemini-4-hydrogen-tiered-xhigh (iterative DSP)",
            "Exp6_PureLLM_Neon": "gemini-4-neon-high (Vision PNG + Native Chinese WAV)",
        },
        "T3a_delete_word": {
            "Part1_Route1": "gemini-nano-banana-3 (image-edit)",
            "Part1_Route2": "gemini-4-hydrogen-tiered-xhigh (iterative DSP)",
            "Exp6_PureLLM_Neon": "gemini-4-neon-high (Vision PNG + Native WAV zero-timestamp ear loc)",
        },
        "T3b_inpaint": {
            "Part1_Route1": "gemini-nano-banana-3 (image-edit)",
            "Part1_Route2": "gemini-4-hydrogen-tiered-xhigh (iterative DSP)",
            "Exp5_PureLLM_Hydrogen": "gemini-4-hydrogen-tiered-xhigh (Vision PNG)",
            "Exp6_PureLLM_Neon": "gemini-4-neon-high (Vision PNG + Native WAV)",
        },
        "Exp2_unseen_melody": {
            "Exp2_Diffusion": "gemini-nano-banana-3 (Conditions A-E, N=3 on Cond D)",
            "Exp5_PureLLM_Hydrogen": "gemini-4-hydrogen-tiered-xhigh/high (SVG->GL64 + 1-Shot Synth)",
            "Exp6_PureLLM_Neon": "gemini-4-neon-high (SVG->GL64 + 1-Shot Synth)",
        },
    }

    master = {
        "version": "0.3.0",
        "verified_model_ids": exp6["verified_model_ids"],
        "neon_coverage_matrix": coverage_matrix,
        "exp1_codec_vocoder_ablation": exp1,
        "exp2_unseen_melody_ablation": {
            "gt_selftest": exp2_gt,
            "conditions": exp2_conditions,
        },
        "exp3_neural_baseline": exp3,
        "exp4_multiseed_variance": exp4,
        "exp5_pure_llm_hydrogen": exp5,
        "exp6_gemini4_neon": exp6,
        "exp6_gemini4_neon_complete": exp6_comp,
        "exp7_multimodel_arena": {
            "preflight_verified": preflight.get("probes", {}),
            "results": exp7,
        },
        "wav_integrity_check": wav_summary,
    }
    (RES_DIR / "v2_metrics.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build self-contained HTML listening report
    t1 = exp1["T1_denoise"]
    t3b = exp1["T3b_inpaint"]
    t1_cards = "".join([
        audio_card("Input Noisy (8 dB SNR)", f"SI-SNR {t1['Input Noisy WAV']['si_snr_db']:+.2f} dB | Floor {t1['Input Noisy WAV']['noise_floor_dbfs']:.1f} dBFS", Path(t1["Input Noisy WAV"]["wav"])),
        audio_card("Clean Reference", "Original LibriSpeech 7.30s", V1_ROOT / "dataset" / "clip1_en_clean.wav"),
        audio_card("Route 1 (Linear + GL64)", f"SI-SNR {t1['Route 1 (Linear+GL64)']['si_snr_db']:+.2f} dB | LSD {t1['Route 1 (Linear+GL64)']['lsd_full_db']:.2f} dB | Recall {t1['Route 1 (Linear+GL64)']['word_recall']}", Path(t1["Route 1 (Linear+GL64)"]["wav"])),
        audio_card("Route 1 (OrigPhase-Direct)", f"SI-SNR {t1['Route 1 (OrigPhase-Direct)']['si_snr_db']:+.2f} dB | LSD {t1['Route 1 (OrigPhase-Direct)']['lsd_full_db']:.2f} dB", Path(t1["Route 1 (OrigPhase-Direct)"]["wav"])),
        audio_card("Route 1 (SoftMask + OrigPhase)", f"SI-SNR {t1['Route 1 (SoftMask+OrigPhase)']['si_snr_db']:+.2f} dB | Floor {t1['Route 1 (SoftMask+OrigPhase)']['noise_floor_dbfs']:.1f} dBFS", Path(t1["Route 1 (SoftMask+OrigPhase)"]["wav"])),
        audio_card("Route 1 (Mel 8-bit + Vocos)", f"LSD {t1['Route 1 (Mel8bit+Vocos)']['lsd_full_db']:.2f} dB | Recall {t1['Route 1 (Mel8bit+Vocos)']['word_recall']} (aspect/OOD failure)", Path(t1["Route 1 (Mel8bit+Vocos)"]["wav"])),
        audio_card("Route 2 (Python DSP)", f"SI-SNR {t1['Route 2 (Python DSP)']['si_snr_db']:+.2f} dB | Recall {t1['Route 2 (Python DSP)']['word_recall']}", Path(t1["Route 2 (Python DSP)"]["wav"])),
        audio_card("Route 3 (Demucs htdemucs)", f"SI-SNR {exp3['metrics']['si_snr_db']:+.2f} dB | LSD {exp3['metrics']['lsd_full_db']:.2f} dB | Mel-L1 {exp3['metrics']['mel_l1_db']:.2f} dB", Path(exp3["wav_22k"])),
    ])

    t3b_cards = "".join([
        audio_card("Input Gapped (0.35s zeroed)", f"Untouched SI-SNR {t3b['Input Gapped WAV']['untouched_si_snr_db']:+.2f} dB | Gap 0.000", Path(t3b["Input Gapped WAV"]["wav"])),
        audio_card("Clean Reference", "Original LibriSpeech 3.63s", V1_ROOT / "dataset" / "clip3_en_clean.wav"),
        audio_card("Route 1 (Linear + GL64)", f"Untouched SI-SNR {t3b['Route 1 (Linear+GL64)']['untouched_si_snr_db']:+.2f} dB | LSD {t3b['Route 1 (Linear+GL64)']['lsd_full_db']:.2f} dB", Path(t3b["Route 1 (Linear+GL64)"]["wav"])),
        audio_card("Route 1 (Hybrid-Phase Splice)", f"Untouched SI-SNR {t3b['Route 1 (Hybrid-Phase Splice)']['untouched_si_snr_db']:+.2f} dB | LSD {t3b['Route 1 (Hybrid-Phase Splice)']['lsd_full_db']:.2f} dB", Path(t3b["Route 1 (Hybrid-Phase Splice)"]["wav"])),
        audio_card("Route 1 (Mel 8-bit + Vocos)", f"LSD {t3b['Route 1 (Mel8bit+Vocos)']['lsd_full_db']:.2f} dB | Recall {t3b['Route 1 (Mel8bit+Vocos)']['word_recall']}", Path(t3b["Route 1 (Mel8bit+Vocos)"]["wav"])),
        audio_card("Route 2 (Python DSP)", f"Untouched SI-SNR {t3b['Route 2 (Python DSP)']['untouched_si_snr_db']:+.2f} dB | LSD {t3b['Route 2 (Python DSP)']['lsd_full_db']:.2f} dB", Path(t3b["Route 2 (Python DSP)"]["wav"])),
    ])

    exp2_cards = audio_card("Ground Truth (44.1 kHz Synth)", "6 unseen notes + F-maj triad + 500→1500Hz chirp", V2_ROOT / "inputs" / "exp2" / "unseen_melody_gt.wav")
    for label, _, jp, wp in cond_paths:
        m = json.loads(jp.read_text(encoding="utf-8"))["metrics"]
        exp2_cards += audio_card(label, f"Pitch {m['median_abs_cents_err']}c | Onset {m['mean_abs_onset_err_ms']}ms | Triad {m['triad_hits_of_3']}/3 | Haze {m['inband_haze_mean_u8']}", wp)

    exp4_cards = "".join([
        audio_card("T1 SoftMask — Seed 1", f"SI-SNR {exp4['T1_denoise_SoftMask']['per_seed'][0]['si_snr_db']:+.2f} dB | LSD {exp4['T1_denoise_SoftMask']['per_seed'][0]['lsd_full_db']:.2f} dB", Path(exp4["T1_denoise_SoftMask"]["per_seed"][0]["wav"])),
        audio_card("T1 SoftMask — Seed 2", f"SI-SNR {exp4['T1_denoise_SoftMask']['per_seed'][1]['si_snr_db']:+.2f} dB | LSD {exp4['T1_denoise_SoftMask']['per_seed'][1]['lsd_full_db']:.2f} dB", Path(exp4["T1_denoise_SoftMask"]["per_seed"][1]["wav"])),
        audio_card("T1 SoftMask — Seed 3", f"SI-SNR {exp4['T1_denoise_SoftMask']['per_seed'][2]['si_snr_db']:+.2f} dB | LSD {exp4['T1_denoise_SoftMask']['per_seed'][2]['lsd_full_db']:.2f} dB", Path(exp4["T1_denoise_SoftMask"]["per_seed"][2]["wav"])),
        audio_card("Exp2 CondD — Seed 1", f"Pitch {exp4['Exp2_CondD_4k_AntiGlow']['per_seed'][0]['median_abs_cents_err']}c | Triad {exp4['Exp2_CondD_4k_AntiGlow']['per_seed'][0]['triad_hits_of_3']}/3", V2_ROOT / "outputs" / "exp2" / "condD_4k_antiglow_seed1.wav"),
        audio_card("Exp2 CondD — Seed 2", f"Pitch {exp4['Exp2_CondD_4k_AntiGlow']['per_seed'][1]['median_abs_cents_err']}c | Triad {exp4['Exp2_CondD_4k_AntiGlow']['per_seed'][1]['triad_hits_of_3']}/3", V2_ROOT / "outputs" / "exp4" / "condD_seed2.wav"),
        audio_card("Exp2 CondD — Seed 3", f"Pitch {exp4['Exp2_CondD_4k_AntiGlow']['per_seed'][2]['median_abs_cents_err']}c | Triad {exp4['Exp2_CondD_4k_AntiGlow']['per_seed'][2]['triad_hits_of_3']}/3", V2_ROOT / "outputs" / "exp4" / "condD_seed3.wav"),
    ])

    exp5_cards = "".join([
        audio_card(
            "Exp5A: Gemini Pro SVG -> GL64",
            f"Pitch {exp5['exp5A_svg_spectrogram']['Arm5A_Gemini_Pro_SVG']['metrics']['median_abs_cents_err']}c | Triad {exp5['exp5A_svg_spectrogram']['Arm5A_Gemini_Pro_SVG']['metrics']['triad_hits_of_3']}/3 | Onset {exp5['exp5A_svg_spectrogram']['Arm5A_Gemini_Pro_SVG']['metrics']['mean_abs_onset_err_ms']}ms",
            Path(exp5["exp5A_svg_spectrogram"]["Arm5A_Gemini_Pro_SVG"]["wav"]),
        ),
        audio_card(
            "Exp5A: Gemini Flash SVG -> GL64",
            f"Pitch {exp5['exp5A_svg_spectrogram']['Arm5A_Gemini_Flash_SVG']['metrics']['median_abs_cents_err']}c | Triad {exp5['exp5A_svg_spectrogram']['Arm5A_Gemini_Flash_SVG']['metrics']['triad_hits_of_3']}/3 | Onset {exp5['exp5A_svg_spectrogram']['Arm5A_Gemini_Flash_SVG']['metrics']['mean_abs_onset_err_ms']}ms",
            Path(exp5["exp5A_svg_spectrogram"]["Arm5A_Gemini_Flash_SVG"]["wav"]),
        ),
        audio_card(
            "Exp5B: Gemini Pro 1-Shot Synth Code",
            f"Pitch {exp5['exp5B_oneshot_synth_code']['metrics']['median_abs_cents_err']}c | Triad {exp5['exp5B_oneshot_synth_code']['metrics']['triad_hits_of_3']}/3 | R2 {exp5['exp5B_oneshot_synth_code']['metrics']['chirp_r2']}",
            Path(exp5["exp5B_oneshot_synth_code"]["wav"]),
        ),
        audio_card(
            "Exp5C: Gemini Pro T1 Blind DSP (1-Shot)",
            f"SI-SNR {exp5['exp5C_oneshot_speech_dsp']['T1_Gemini_Pro_Blind_DSP']['metrics']['si_snr_db']:+.2f} dB | LSD {exp5['exp5C_oneshot_speech_dsp']['T1_Gemini_Pro_Blind_DSP']['metrics']['lsd_full_db']:.2f} dB | Recall {exp5['exp5C_oneshot_speech_dsp']['T1_Gemini_Pro_Blind_DSP']['metrics']['word_recall']}",
            Path(exp5["exp5C_oneshot_speech_dsp"]["T1_Gemini_Pro_Blind_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp5C: Gemini Pro T1 Vision DSP (1-Shot)",
            f"SI-SNR {exp5['exp5C_oneshot_speech_dsp']['T1_Gemini_Pro_Vision_DSP']['metrics']['si_snr_db']:+.2f} dB | LSD {exp5['exp5C_oneshot_speech_dsp']['T1_Gemini_Pro_Vision_DSP']['metrics']['lsd_full_db']:.2f} dB | Recall {exp5['exp5C_oneshot_speech_dsp']['T1_Gemini_Pro_Vision_DSP']['metrics']['word_recall']}",
            Path(exp5["exp5C_oneshot_speech_dsp"]["T1_Gemini_Pro_Vision_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp5C: Gemini Pro T3b Vision DSP (1-Shot)",
            f"Untouched {exp5['exp5C_oneshot_speech_dsp']['T3b_Gemini_Pro_Vision_DSP']['metrics']['untouched_si_snr_db']:+.2f} dB | LSD {exp5['exp5C_oneshot_speech_dsp']['T3b_Gemini_Pro_Vision_DSP']['metrics']['lsd_full_db']:.2f} dB | Click {exp5['exp5C_oneshot_speech_dsp']['T3b_Gemini_Pro_Vision_DSP']['metrics']['boundary_click_ratio']}",
            Path(exp5["exp5C_oneshot_speech_dsp"]["T3b_Gemini_Pro_Vision_DSP"]["metrics"]["wav"]),
        ),
    ])

    exp6_cards = "".join([
        audio_card(
            "Exp6A: Neon SVG -> GL64",
            f"Pitch {exp6['exp6A_svg_spectrogram']['Arm6A_Neon_SVG']['metrics']['median_abs_cents_err']}c | Triad {exp6['exp6A_svg_spectrogram']['Arm6A_Neon_SVG']['metrics']['triad_hits_of_3']}/3 | Onset {exp6['exp6A_svg_spectrogram']['Arm6A_Neon_SVG']['metrics']['mean_abs_onset_err_ms']}ms",
            Path(exp6["exp6A_svg_spectrogram"]["Arm6A_Neon_SVG"]["wav"]),
        ),
        audio_card(
            "Exp6B: Neon 1-Shot Synth Code",
            f"Pitch {exp6['exp6B_oneshot_synth_code']['metrics']['median_abs_cents_err']}c | Triad {exp6['exp6B_oneshot_synth_code']['metrics']['triad_hits_of_3']}/3 | R2 {exp6['exp6B_oneshot_synth_code']['metrics']['chirp_r2']}",
            Path(exp6["exp6B_oneshot_synth_code"]["wav"]),
        ),
        audio_card(
            "Exp6C: Neon T1 Blind DSP (1-Shot)",
            f"SI-SNR {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_Blind_DSP']['metrics']['si_snr_db']:+.2f} dB | LSD {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_Blind_DSP']['metrics']['lsd_full_db']:.2f} dB | Recall {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_Blind_DSP']['metrics']['word_recall']}",
            Path(exp6["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Blind_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6C: Neon T1 Vision DSP (PNG)",
            f"SI-SNR {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_Vision_DSP']['metrics']['si_snr_db']:+.2f} dB | LSD {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_Vision_DSP']['metrics']['lsd_full_db']:.2f} dB | Recall {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_Vision_DSP']['metrics']['word_recall']}",
            Path(exp6["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Vision_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6D: Neon T1 Native Audio DSP (WAV)",
            f"SI-SNR {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_NativeAudio_DSP']['metrics']['si_snr_db']:+.2f} dB | LSD {exp6['exp6CD_oneshot_speech_dsp']['T1_Gemini_4_Neon_NativeAudio_DSP']['metrics']['lsd_full_db']:.2f} dB | Ear ASR 100%",
            Path(exp6["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_NativeAudio_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6C: Neon T3b Vision DSP (1-Shot)",
            f"Untouched {exp6['exp6CD_oneshot_speech_dsp']['T3b_Gemini_4_Neon_Vision_DSP']['metrics']['untouched_si_snr_db']:+.2f} dB | LSD {exp6['exp6CD_oneshot_speech_dsp']['T3b_Gemini_4_Neon_Vision_DSP']['metrics']['lsd_full_db']:.2f} dB | Click {exp6['exp6CD_oneshot_speech_dsp']['T3b_Gemini_4_Neon_Vision_DSP']['metrics']['boundary_click_ratio']}",
            Path(exp6["exp6CD_oneshot_speech_dsp"]["T3b_Gemini_4_Neon_Vision_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6G: Neon T3b Native Audio DSP (WAV)",
            f"Full SI-SNR {exp6_comp['T3b_native_audio']['metrics']['si_snr_full_db']:+.2f} dB | Mel-L1 {exp6_comp['T3b_native_audio']['metrics']['mel_l1_db']:.2f} dB | Gap {exp6_comp['T3b_native_audio']['metrics']['gap_energy_ratio']:.2f}x",
            Path(exp6_comp["T3b_native_audio"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6E: Neon T2 Mandarin+Birdsong (Vision)",
            f"0–3k LSD {exp6_comp['T2_birdsong']['T2_Neon_Vision_DSP']['metrics']['speech_band_lsd_0_3k_db']:.3f} dB | Bird HF {exp6_comp['T2_birdsong']['T2_Neon_Vision_DSP']['metrics']['hf_2500_8000_ratio']:.4f}",
            Path(exp6_comp["T2_birdsong"]["T2_Neon_Vision_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6E: Neon T2 Mandarin+Birdsong (Audio)",
            f"0–3k LSD {exp6_comp['T2_birdsong']['T2_Neon_NativeAudio_DSP']['metrics']['speech_band_lsd_0_3k_db']:.3f} dB | ZH Recall {exp6_comp['T2_birdsong']['T2_Neon_NativeAudio_DSP']['metrics']['zh_char_recall']}",
            Path(exp6_comp["T2_birdsong"]["T2_Neon_NativeAudio_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6F: Neon T3a Delete Word (Vision)",
            f"Delta {exp6_comp['T3a_delete_word']['T3a_Neon_Vision_DSP']['metrics']['duration_delta_s']:+.3f}s | Removed {exp6_comp['T3a_delete_word']['T3a_Neon_Vision_DSP']['metrics']['target_word_removed']} | Recall {exp6_comp['T3a_delete_word']['T3a_Neon_Vision_DSP']['metrics']['surrounding_word_recall']}",
            Path(exp6_comp["T3a_delete_word"]["T3a_Neon_Vision_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6F: Neon T3a Delete Word (Blind Audio)",
            f"Delta {exp6_comp['T3a_delete_word']['T3a_Neon_NativeAudio_DSP']['metrics']['duration_delta_s']:+.3f}s | Removed {exp6_comp['T3a_delete_word']['T3a_Neon_NativeAudio_DSP']['metrics']['target_word_removed']} | Recall {exp6_comp['T3a_delete_word']['T3a_Neon_NativeAudio_DSP']['metrics']['surrounding_word_recall']}",
            Path(exp6_comp["T3a_delete_word"]["T3a_Neon_NativeAudio_DSP"]["metrics"]["wav"]),
        ),
        audio_card(
            "Exp6H: Neon T1 Vision (Seed 2)",
            f"SI-SNR {exp6_comp['T1_vision_N3_variance']['per_seed'][1]['si_snr_db']:+.2f} dB | LSD {exp6_comp['T1_vision_N3_variance']['per_seed'][1]['lsd_full_db']:.2f} dB | Recall {exp6_comp['T1_vision_N3_variance']['per_seed'][1]['word_recall']}",
            Path(exp6_comp["T1_vision_N3_variance"]["per_seed"][1]["wav"]),
        ),
        audio_card(
            "Exp6H: Neon T1 Vision (Seed 3)",
            f"SI-SNR {exp6_comp['T1_vision_N3_variance']['per_seed'][2]['si_snr_db']:+.2f} dB | LSD {exp6_comp['T1_vision_N3_variance']['per_seed'][2]['lsd_full_db']:.2f} dB | Recall {exp6_comp['T1_vision_N3_variance']['per_seed'][2]['word_recall']}",
            Path(exp6_comp["T1_vision_N3_variance"]["per_seed"][2]["wav"]),
        ),
    ])

    exp7_cards_list = []
    exp7_display = [
        ("T1_Vision_DSP", "T1 Denoise (Vision PNG)"),
        ("T1_NativeAudio_DSP", "T1 Denoise (Native WAV)"),
        ("T2_NativeAudio_DSP", "T2 Birdsong (Native WAV)"),
        ("T3a_NativeAudio_DSP", "T3a Delete 'shocked' (Blind WAV)"),
        ("T3b_Vision_DSP", "T3b Inpaint (Vision PNG)"),
        ("T3b_NativeAudio_DSP", "T3b Inpaint (Native WAV)"),
        ("Exp2_SVG", "Exp 2 SVG -> GL64"),
        ("Exp2_CodeSynth", "Exp 2 1-Shot Python Synth"),
    ]
    for tk, t_title in exp7_display:
        for m_name, slug in [("Neon", "neon"), ("Hydrogen", "hydrogen"), ("3.8 Flash", "flash_3_8")]:
            met = exp7["models"][slug]["tasks"][tk]["metrics"]
            if tk.startswith("T1_"):
                sub = f"SI-SNR {met['si_snr_db']:+.2f} dB | LSD {met['lsd_full_db']:.1f} dB | Recall {met['word_recall']}"
            elif tk.startswith("T2_"):
                sub = f"0-3k LSD {met['speech_band_lsd_0_3k_db']:.2f} dB | HF {met['hf_2500_8000_ratio']:.4f} | ZH {met['zh_char_recall']}"
            elif tk.startswith("T3a_"):
                sub = f"Delta {met['duration_delta_s']:+.3f}s | rm={met['target_word_removed']} | surRec {met['surrounding_word_recall']}"
            elif tk.startswith("T3b_"):
                sub = f"Full {met['si_snr_full_db']:+.2f} dB | LSD {met['lsd_full_db']:.2f} dB | Gap {met['gap_energy_ratio']:.2f}x"
            else:
                sub = f"Pitch {met['median_abs_cents_err']}c | Triad {met['triad_hits_of_3']}/3 | Onset {met['mean_abs_onset_err_ms']}ms"
            exp7_cards_list.append(audio_card(f"{m_name}: {t_title}", sub, Path(met["wav"])))
    exp7_cards = "".join(exp7_cards_list)

    ear_rows_html = ""
    for slug, m_name in [("neon", "Neon (gemini-4-neon-high)"), ("hydrogen", "Hydrogen (gemini-4-hydrogen-high)"), ("flash_3_8", "3.8 Flash (gemini-3.8-flash-tiered)")]:
        for tk in ("T1_NativeAudio_DSP", "T2_NativeAudio_DSP", "T3a_NativeAudio_DSP", "T3b_NativeAudio_DSP"):
            obs = html.escape(exp7["models"][slug]["tasks"][tk]["observation_preview"].replace("\n", " "))
            ear_rows_html += f"<tr><td><b>{html.escape(m_name)}</b></td><td><code>{tk}</code></td><td style='font-size:12px'>{obs}</td></tr>"

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Spectrogram Audio Bench v0.3 — Fair Multi-Model Arena</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; line-height: 1.55; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin-bottom: 6px; }}
  h2 {{ margin-top: 34px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; font-size: 19px; }}
  h3 {{ margin-top: 22px; font-size: 15.5px; color: #334155; }}
  .lead {{ color: #475569; margin-bottom: 20px; }}
  .fig {{ width: 100%; border-radius: 10px; border: 1px solid #cbd5e1; background: #fff; margin: 12px 0 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
  .card-title {{ font-weight: 700; font-size: 14px; margin-bottom: 4px; }}
  .card-sub {{ font-size: 12.5px; color: #475569; margin-bottom: 8px; }}
  audio {{ width: 100%; height: 34px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Spectrogram Audio Bench v0.3 多模型公平对照与全栈实验报告</h1>
  <p class="lead">涵盖 Exp 1–7：包含同系多模型（<b>Neon</b> / <b>Hydrogen</b> / <b>3.8 Flash</b>）与 <b>Nano Banana 3</b>、<b>Demucs htdemucs</b> 的 33/33 隔离实测（Preflight 实测 <code>3.6 Flash</code> 与 <code>3.1 Pro</code> 在当前 Antigravity 套餐服务端返回 <code>unknown model</code>，故如实排除）。全部 {n_ok}/{len(wav_checks)} 条 WAV 通过完整性和有限数值校验。</p>

  <h2>1. 实验一 &amp; 三：编码通道、原相位掩膜、Vocos 与 Demucs 对照</h2>
  <img class="fig" src="{img_to_b64(p1)}" alt="Exp 1 and Exp 3 chart" />
  <h3>T1 英文人声去噪试听（SNR = 8 dB）</h3>
  <div class="grid">{t1_cards}</div>
  <h3>T3b 0.35s 挖空补全试听</h3>
  <div class="grid">{t3b_cards}</div>

  <h2>2. 实验二：陌生 8 秒合成序列 + 2×2 频轴/反光晕 + 标尺对照</h2>
  <img class="fig" src="{img_to_b64(p2)}" alt="Exp 2 spectrogram grid" />
  <img class="fig" src="{img_to_b64(p3)}" alt="Exp 2 factorial metrics" />
  <div class="grid">{exp2_cards}</div>

  <h2>3. 实验四：N=3 独立随机种子复现性验证</h2>
  <img class="fig" src="{img_to_b64(p4)}" alt="Exp 4 variance chart" />
  <div class="grid">{exp4_cards}</div>

  <h2>4. 实验五：纯 LLM — Gemini 4 Hydrogen（tiered-xhigh / high）实测对比</h2>
  <img class="fig" src="{img_to_b64(p5)}" alt="Exp 5 pure-LLM comparison" />
  <div class="grid">{exp5_cards}</div>

  <h2>5. 实验六：Gemini 4 Neon（gemini-4-neon-high）全任务覆盖与多模态消融</h2>
  <img class="fig" src="{img_to_b64(p6)}" alt="Exp 6 Neon vs Hydrogen chart" />
  <img class="fig" src="{img_to_b64(p7)}" alt="Exp 6 Neon full coverage chart" />
  <div class="grid">{exp6_cards}</div>

  <h2>6. 实验七：多模型公平对照 Arena（Neon vs. Hydrogen vs. 3.8 Flash vs. NB3 &amp; Demucs）</h2>
  <img class="fig" src="{img_to_b64(p8)}" alt="Exp 7 Multi-Model Matrix" />
  <img class="fig" src="{img_to_b64(p9)}" alt="Exp 7 Modality and Ear Scorecard" />
  <h3>原生音频直听对比表（T1 / T2 / T3a / T3b）</h3>
  <table style="width:100%; border-collapse:collapse; background:#fff; border:1px solid #cbd5e1; margin-bottom:18px;">
    <thead><tr style="background:#f1f5f9; text-align:left;"><th style="padding:8px;border:1px solid #cbd5e1;">模型</th><th style="padding:8px;border:1px solid #cbd5e1;">任务</th><th style="padding:8px;border:1px solid #cbd5e1;">原生直听转录与声学观测摘要</th></tr></thead>
    <tbody>{ear_rows_html}</tbody>
  </table>
  <h3>三模型分任务音频对比试听</h3>
  <div class="grid">{exp7_cards}</div>
</div>
</body>
</html>"""
    (RES_DIR / "v2_report.html").write_text(doc, encoding="utf-8")
    print(json.dumps({"wav_integrity": f"{n_ok}/{len(wav_checks)}", "plots": [str(p1), str(p2), str(p3), str(p4), str(p5), str(p6), str(p7), str(p8), str(p9)], "report": str(RES_DIR / "v2_report.html")}, indent=2))


if __name__ == "__main__":
    main()
