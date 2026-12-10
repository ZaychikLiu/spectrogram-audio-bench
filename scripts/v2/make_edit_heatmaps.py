#!/usr/bin/env python3
"""Generate Edit-Region Difference Heatmaps (Δ dB) comparing Image-Edit (NB3) vs. Iterative DSP."""

import argparse
import json
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

SR = 22050
N_FFT = 1024
HOP = 256
REPO_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#111827",
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
    "text.color": "#111827",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.titleweight": "bold",
})


def load_mono(path: Path) -> np.ndarray:
    y, file_sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if file_sr != SR:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=SR)
    return y


def stft_db_shared(y: np.ndarray, ref: float) -> np.ndarray:
    mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    return np.clip(20.0 * np.log10(np.maximum(mag, 1e-10) / max(ref, 1e-10)), -80.0, 0.0)


def align_frames(s_ed: np.ndarray, target_frames: int) -> np.ndarray:
    if s_ed.shape[1] == target_frames:
        return s_ed
    if s_ed.shape[1] > target_frames:
        return s_ed[:, :target_frames]
    pad = np.full((s_ed.shape[0], target_frames - s_ed.shape[1]), -80.0)
    return np.concatenate([s_ed, pad], axis=1)


def render_pair(
    out_dir: Path,
    out_name: str,
    suptitle: str,
    d_nb3: np.ndarray,
    d_dsp: np.ndarray,
    dur_s: float,
    title_l: str,
    title_r: str,
    hlines: tuple = (),
    vspans: tuple = (),
    r_excised: tuple | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=100, sharey=True)
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.965)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#f1f5f9")
    extent = [0.0, dur_s, 0.0, SR / 2000.0]

    im = None
    for idx, (ax, diff, title) in enumerate(zip(axes, [d_nb3, d_dsp], [title_l, title_r])):
        im = ax.imshow(
            diff, origin="lower", aspect="auto", extent=extent,
            cmap=cmap, vmin=-35.0, vmax=35.0, interpolation="nearest",
        )
        ax.set_title(title, fontsize=10.0, pad=7)
        ax.set_xlabel("Time (s)", fontsize=9.2)
        if idx == 0:
            ax.set_ylabel("Frequency (kHz)", fontsize=9.2)

        for y_khz, lbl, va in hlines:
            ax.axhline(y_khz, color="#0f172a", linestyle="--", linewidth=1.3, alpha=0.88)
            ax.text(
                dur_s * 0.985, y_khz + (0.28 if va == "bottom" else -0.32), lbl,
                ha="right", va=va, fontsize=8.0, fontweight="bold", color="#0f172a",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "alpha": 0.85, "edgecolor": "#cbd5e1"},
            )

        for x0, x1, lbl in vspans:
            ax.axvline(x0, color="#0f172a", linestyle="--", linewidth=1.4, alpha=0.9)
            ax.axvline(x1, color="#0f172a", linestyle="--", linewidth=1.4, alpha=0.9)
            if lbl:
                ax.text(
                    0.5 * (x0 + x1), 10.45, lbl, ha="center", va="top",
                    fontsize=7.9, fontweight="bold", color="#0f172a",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "alpha": 1.0, "edgecolor": "#94a3b8"},
                    zorder=6,
                )

        if idx == 1 and r_excised is not None:
            ex0, ex1, ex_lbl = r_excised
            ax.axvspan(ex0, ex1, facecolor="#e2e8f0", edgecolor="#475569", hatch="///", alpha=0.92, zorder=4)
            ax.text(
                0.5 * (ex0 + ex1), 5.5, ex_lbl, ha="center", va="center", rotation=90,
                fontsize=8.3, fontweight="bold", color="#0f172a",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffffff", "alpha": 0.94, "edgecolor": "#64748b"},
                zorder=5,
            )

    fig.subplots_adjust(left=0.06, right=0.895, top=0.82, bottom=0.13, wspace=0.06)
    cax = fig.add_axes([0.912, 0.13, 0.017, 0.69])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Δ dB (Blue = Removed · White = 0 Untouched · Red = Added)", fontsize=8.4)
    fig.savefig(out_dir / out_name, dpi=100, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate T1-T4 signed STFT edit-region difference heatmaps.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_v1" / "dataset")
    parser.add_argument("--r1-dir", type=Path, default=REPO_ROOT / "outputs" / "route1")
    parser.add_argument("--r2-dir", type=Path, default=REPO_ROOT / "outputs" / "route2")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "plots")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    freqs_khz = librosa.fft_frequencies(sr=SR, n_fft=N_FFT) / 1000.0
    summary = {}

    # T1 Denoise
    y_in = load_mono(args.data_dir / "clip1_en_noisy.wav")
    y_clean = load_mono(args.data_dir / "clip1_en_clean.wav")
    y_nb3 = load_mono(args.r1_dir / "t1_denoise.wav")
    y_dsp = load_mono(args.r2_dir / "t1_denoise.wav")
    ref = float(np.max(np.abs(librosa.stft(y_in, n_fft=N_FFT, hop_length=HOP))))
    s_in = stft_db_shared(y_in, ref)
    s_clean = align_frames(stft_db_shared(y_clean, ref), s_in.shape[1])
    s_nb3 = align_frames(stft_db_shared(y_nb3, ref), s_in.shape[1])
    s_dsp = align_frames(stft_db_shared(y_dsp, ref), s_in.shape[1])
    d_nb3, d_dsp = s_nb3 - s_in, s_dsp - s_in
    lo_m = freqs_khz <= 4.0
    clean_frame_e = np.mean(s_clean[lo_m, :], axis=0)
    pause_f = clean_frame_e <= np.percentile(clean_frame_e, 25.0)
    speech_f = clean_frame_e >= np.percentile(clean_frame_e, 50.0)
    m1 = {
        "nb3_pause_cut_db": round(float(np.mean(d_nb3[:, pause_f])), 2),
        "nb3_speech_err_db": round(float(np.mean(np.abs(s_nb3[lo_m, :][:, speech_f] - s_clean[lo_m, :][:, speech_f]))), 2),
        "dsp_pause_cut_db": round(float(np.mean(d_dsp[:, pause_f])), 2),
        "dsp_speech_err_db": round(float(np.mean(np.abs(s_dsp[lo_m, :][:, speech_f] - s_clean[lo_m, :][:, speech_f]))), 2),
    }
    summary["T1"] = m1
    render_pair(
        args.out_dir, "diff_t1.png",
        "T1 Speech Denoise (8 dB White Noise): Signed STFT Change Heatmap (Δ dB vs. Noisy Input)",
        d_nb3, d_dsp, len(y_in) / SR,
        f"Image-Edit (NB3+GL64)\nPause cut: {m1['nb3_pause_cut_db']:+.2f} dB  |  0-4k speech err vs clean: {m1['nb3_speech_err_db']:.2f} dB",
        f"Iterative DSP (TSNR+HRNR)\nPause cut: {m1['dsp_pause_cut_db']:+.2f} dB  |  0-4k speech err vs clean: {m1['dsp_speech_err_db']:.2f} dB",
        hlines=((4.0, "4 kHz consonant edge", "bottom"),),
    )

    # T2 Birdsong
    y_in = load_mono(args.data_dir / "clip2_zh_clean.wav")
    y_nb3 = load_mono(args.r1_dir / "t2_birdsong.wav")
    y_dsp = load_mono(args.r2_dir / "t2_birdsong_puredsp.wav")
    ref = float(np.max(np.abs(librosa.stft(y_in, n_fft=N_FFT, hop_length=HOP))))
    s_in = stft_db_shared(y_in, ref)
    d_nb3 = align_frames(stft_db_shared(y_nb3, ref), s_in.shape[1]) - s_in
    d_dsp = align_frames(stft_db_shared(y_dsp, ref), s_in.shape[1]) - s_in
    v_m = freqs_khz <= 3.0
    b_m = (freqs_khz > 3.0) & (freqs_khz <= 8.0)
    m2 = {
        "nb3_vocal_abs_db": round(float(np.mean(np.abs(d_nb3[v_m, :]))), 2),
        "nb3_bird_added_db": round(float(np.mean(np.maximum(d_nb3[b_m, :], 0.0))), 2),
        "dsp_vocal_abs_db": round(float(np.mean(np.abs(d_dsp[v_m, :]))), 2),
        "dsp_bird_added_db": round(float(np.mean(np.maximum(d_dsp[b_m, :], 0.0))), 2),
    }
    summary["T2"] = m2
    render_pair(
        args.out_dir, "diff_t2.png",
        "T2 Mandarin + Birdsong Addition: Protected 0-3 kHz Speech vs. Target 3-8 kHz Chirps (Δ dB)",
        d_nb3, d_dsp, len(y_in) / SR,
        f"Image-Edit (NB3+GL64)\n0-3k collateral |Δ|: {m2['nb3_vocal_abs_db']:.2f} dB  |  3-8k added (+Δ): +{m2['nb3_bird_added_db']:.2f} dB",
        f"Iterative DSP (Syrinx Synth)\n0-3k collateral |Δ|: {m2['dsp_vocal_abs_db']:.2f} dB  |  3-8k added (+Δ): +{m2['dsp_bird_added_db']:.2f} dB",
        hlines=((3.0, "3 kHz boundary (Protected <3k / Target 3-8k)", "bottom"),),
    )

    # T3 Word Deletion (repo name: T3a)
    y_in = load_mono(args.data_dir / "clip1_en_clean.wav")
    y_nb3 = load_mono(args.r1_dir / "t3a_delete_word.wav")
    y_dsp = load_mono(args.r2_dir / "t3a_delete_word.wav")
    ref = float(np.max(np.abs(librosa.stft(y_in, n_fft=N_FFT, hop_length=HOP))))
    s_in = stft_db_shared(y_in, ref)
    d_nb3 = align_frames(stft_db_shared(y_nb3, ref), s_in.shape[1]) - s_in
    l_in, l_dsp = len(y_in), len(y_dsp)
    diff_head = np.where(np.abs(y_dsp - y_in[:l_dsp]) > 1e-4)[0]
    cut_s0 = int(diff_head[0]) if len(diff_head) else int(3.90 * SR)
    diff_tail = np.where(np.abs(y_dsp[::-1] - y_in[::-1][:l_dsp]) > 1e-4)[0]
    tail_keep = int(diff_tail[0]) if len(diff_tail) else int(len(y_in) - 4.18 * SR)
    cut_s1 = l_in - tail_keep

    t_frames = librosa.frames_to_time(np.arange(s_in.shape[1]), sr=SR, hop_length=HOP)
    nb3_tmask = (t_frames >= 3.90) & (t_frames <= 4.18)
    s_pref = stft_db_shared(np.concatenate([y_dsp[:cut_s0], np.zeros(l_in - cut_s0)]), ref)
    s_suff = stft_db_shared(np.concatenate([np.zeros(cut_s1), y_dsp[l_dsp - tail_keep:]]), ref)
    t_cut0, t_cut1 = cut_s0 / SR, cut_s1 / SR
    d_dsp_aligned = np.full_like(s_in, np.nan)
    pre_f, post_f = t_frames <= (t_cut0 - 0.025), t_frames >= (t_cut1 + 0.025)
    d_dsp_aligned[:, pre_f] = s_pref[:, pre_f] - s_in[:, pre_f]
    d_dsp_aligned[:, post_f] = s_suff[:, post_f] - s_in[:, post_f]
    m3 = {
        "nb3_target_abs_db": round(float(np.mean(np.abs(d_nb3[:, nb3_tmask]))), 2),
        "nb3_outside_abs_db": round(float(np.mean(np.abs(d_nb3[:, ~nb3_tmask]))), 2),
        "dsp_cut_s": [round(t_cut0, 3), round(t_cut1, 3)],
        "dsp_delta_s": round((l_dsp - l_in) / SR, 3),
        "dsp_outside_abs_db": round(float(np.mean(np.abs(d_dsp_aligned[:, pre_f | post_f]))), 4),
    }
    summary["T3"] = m3
    render_pair(
        args.out_dir, "diff_t3a.png",
        "T3 Single-Word Deletion ('shocked' [3.90, 4.18] s): Fixed Canvas Paint vs. Time Excision (Δ dB)",
        d_nb3, d_dsp_aligned, l_in / SR,
        f"Image-Edit (NB3 Fixed Canvas)\nTarget |Δ|: {m3['nb3_target_abs_db']:.2f} dB  |  Outside |Δ|: {m3['nb3_outside_abs_db']:.2f} dB",
        f"Iterative DSP (Aligned Timeline)\nExcised {m3['dsp_delta_s']:+.3f} s  |  Outside |Δ|: {m3['dsp_outside_abs_db']:.3f} dB",
        vspans=((3.90, 4.18, "Target 'shocked'"),),
        r_excised=(t_cut0, t_cut1, f"EXCISED ({m3['dsp_delta_s']:+.3f} s)"),
    )

    # T4 Gap Inpaint (repo name: T3b)
    y_in = load_mono(args.data_dir / "clip3_en_gapped.wav")
    y_nb3 = load_mono(args.r1_dir / "t3b_inpaint.wav")
    y_dsp = load_mono(args.r2_dir / "t3b_inpaint.wav")
    ref = float(np.max(np.abs(librosa.stft(y_in, n_fft=N_FFT, hop_length=HOP))))
    s_in = stft_db_shared(y_in, ref)
    d_nb3 = align_frames(stft_db_shared(y_nb3, ref), s_in.shape[1]) - s_in
    d_dsp = align_frames(stft_db_shared(y_dsp, ref), s_in.shape[1]) - s_in
    t_frames = librosa.frames_to_time(np.arange(s_in.shape[1]), sr=SR, hop_length=HOP)
    gap_f = (t_frames >= 1.835) & (t_frames <= 2.185)
    out_f = (t_frames < 1.80) | (t_frames > 2.22)
    m4 = {
        "nb3_gap_mean_db": round(float(np.mean(d_nb3[:, gap_f])), 2),
        "nb3_outside_abs_db": round(float(np.mean(np.abs(d_nb3[:, out_f]))), 2),
        "dsp_gap_mean_db": round(float(np.mean(d_dsp[:, gap_f])), 2),
        "dsp_outside_abs_db": round(float(np.mean(np.abs(d_dsp[:, out_f]))), 4),
    }
    summary["T4"] = m4
    render_pair(
        args.out_dir, "diff_t3b.png",
        "T4 0.35 s Gap Inpainting ([1.835, 2.185] s): Reconstructed Gap vs. Collateral Drift (Δ dB)",
        d_nb3, d_dsp, len(y_in) / SR,
        f"Image-Edit (NB3+GL64)\nIn-gap: {m4['nb3_gap_mean_db']:+.2f} dB  |  Outside |Δ|: {m4['nb3_outside_abs_db']:.2f} dB",
        f"Iterative DSP (LPC+LP-PSOLA)\nIn-gap: {m4['dsp_gap_mean_db']:+.2f} dB  |  Outside |Δ|: {m4['dsp_outside_abs_db']:.3f} dB",
        vspans=((1.835, 2.185, "0.35 s masked gap"),),
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
