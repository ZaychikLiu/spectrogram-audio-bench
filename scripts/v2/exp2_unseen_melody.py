"""Experiment 2: Unseen Synthetic Melody + 2x2 Axis/Anti-Glow (+ Ruler) Factorial Ablation."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

SR = 44100
DURATION_S = 8.0
N_SAMPLES = int(SR * DURATION_S)
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
DB_MIN = -80.0
DB_MAX = 0.0

SINGLE_NOTES = [
    {"idx": 1, "name": "D5", "t0": 0.0, "t1": 1.0, "f0": 587.33, "harmonics": [(1, 1.0), (2, 0.50), (3, 0.25)], "tau": 0.35},
    {"idx": 2, "name": "B4", "t0": 1.0, "t1": 2.0, "f0": 493.88, "harmonics": [(1, 1.0), (2, 0.50), (3, 0.25)], "tau": 0.35},
    {"idx": 3, "name": "G#5", "t0": 2.0, "t1": 3.0, "f0": 830.61, "harmonics": [(1, 1.0), (2, 0.50), (3, 0.25)], "tau": 0.35},
    {"idx": 4, "name": "E5", "t0": 3.0, "t1": 4.0, "f0": 659.25, "harmonics": [(1, 1.0), (2, 0.50), (3, 0.25)], "tau": 0.35},
    {"idx": 5, "name": "C#5", "t0": 4.0, "t1": 5.0, "f0": 554.37, "harmonics": [(1, 1.0), (2, 0.50), (3, 0.25)], "tau": 0.35},
    {"idx": 6, "name": "A5", "t0": 5.0, "t1": 6.0, "f0": 880.00, "harmonics": [(1, 1.0), (2, 0.50), (3, 0.25)], "tau": 0.35},
]
TRIAD_FREQS = [("F4", 349.23), ("C5", 523.25), ("A5", 880.00)]
CHIRP_SPEC = {"t0": 7.0, "t1": 8.0, "f_start": 500.0, "f_end": 1500.0, "h2_amp": 0.35}

RULER_W = 1152
RULER_H = 648
RULER_BOX = (128, 40, 1088, 552)  # (x0, y0, x1, y1) -> inner 960 x 512


def synthesize_ground_truth(out_wav: Path) -> np.ndarray:
    """Synthesize exact mathematical ground-truth 8.0 s unseen acoustic sequence at 44.1 kHz."""
    y = np.zeros(N_SAMPLES, dtype=np.float64)
    attack_n = int(0.010 * SR)
    release_n = int(0.025 * SR)

    for note in SINGLE_NOTES:
        i0 = int(round(note["t0"] * SR))
        i1 = int(round(note["t1"] * SR))
        n = i1 - i0
        t = np.arange(n, dtype=np.float64) / SR
        env = np.exp(-t / note["tau"])
        env[:attack_n] *= np.linspace(0.0, 1.0, attack_n)
        env[-release_n:] *= np.linspace(1.0, 0.0, release_n)
        seg = np.zeros(n, dtype=np.float64)
        for k, amp in note["harmonics"]:
            seg += amp * np.sin(2.0 * np.pi * (note["f0"] * k) * t)
        y[i0:i1] += 0.28 * env * seg

    # 6.0-7.0s F-major triad: F4 + C5 + A5, each with 1st and 2nd harmonics
    i0, i1 = int(6.0 * SR), int(7.0 * SR)
    n = i1 - i0
    t = np.arange(n, dtype=np.float64) / SR
    env = np.exp(-t / 0.45)
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n)
    env[-release_n:] *= np.linspace(1.0, 0.0, release_n)
    triad = np.zeros(n, dtype=np.float64)
    for _, f in TRIAD_FREQS:
        triad += 1.0 * np.sin(2.0 * np.pi * f * t) + 0.40 * np.sin(2.0 * np.pi * (2.0 * f) * t)
    y[i0:i1] += 0.14 * env * triad

    # 7.0-8.0s linear chirp 500 -> 1500 Hz (+ 0.35x 2nd harmonic 1000 -> 3000 Hz)
    i0, i1 = int(7.0 * SR), int(8.0 * SR)
    n = i1 - i0
    t = np.arange(n, dtype=np.float64) / SR
    slope = (CHIRP_SPEC["f_end"] - CHIRP_SPEC["f_start"]) / 1.0
    phase1 = 2.0 * np.pi * (CHIRP_SPEC["f_start"] * t + 0.5 * slope * (t ** 2))
    phase2 = 2.0 * phase1
    c_env = np.ones(n, dtype=np.float64)
    c_env[:attack_n] *= np.linspace(0.0, 1.0, attack_n)
    c_env[-release_n:] *= np.linspace(1.0, 0.0, release_n)
    y[i0:i1] += 0.25 * c_env * (np.sin(phase1) + CHIRP_SPEC["h2_amp"] * np.sin(phase2))

    peak = float(np.max(np.abs(y)))
    if peak > 0.95:
        y = y / peak * 0.95

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), y, SR, subtype="PCM_16")
    return y


def encode_gt_band_png(wav_path: Path, f_max: float, out_png: Path, width: int = 960, height: int = 512) -> None:
    """Render reference borderless 0..f_max Hz grayscale spectrogram PNG for comparison."""
    y, _ = librosa.load(str(wav_path), sr=SR, mono=True)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    max_bin = int(np.searchsorted(freqs, f_max, side="right")) - 1
    S_sub = S[: max_bin + 1, :]
    ref_max = float(np.max(S_sub) + 1e-12)
    S_db = np.clip(20.0 * np.log10(np.maximum(S_sub, 1e-12) / ref_max), DB_MIN, DB_MAX)
    u8 = np.round((S_db - DB_MIN) / (DB_MAX - DB_MIN) * 255.0).astype(np.uint8)
    u8 = np.flipud(u8)
    img = Image.fromarray(u8, mode="L").resize((width, height), resample=Image.Resampling.BICUBIC)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), format="PNG")


def create_ruler_canvas(out_png: Path) -> None:
    """Create blank 1152x648 canvas with exterior 0..4000 Hz & 0..8s ruler around pure-black 960x512 inner ROI."""
    img = Image.new("L", (RULER_W, RULER_H), color=0)
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = RULER_BOX
    # 2px mid-gray frame just outside ROI so ROI itself stays pure black
    draw.rectangle([x0 - 2, y0 - 2, x1 + 1, y1 + 1], outline=96, width=2)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font = ImageFont.load_default()

    # Frequency ticks on left margin (0..4000 Hz)
    for hz in range(0, 4500, 500):
        frac = hz / 4000.0
        yy = int(round(y1 - frac * (y1 - y0)))
        draw.line([(x0 - 12, yy), (x0 - 2, yy)], fill=210, width=2)
        label = f"{hz} Hz" if hz in (0, 2000, 4000) else f"{hz}"
        draw.text((16, yy - 9), label, fill=220, font=font)

    # Time ticks on bottom margin (0..8s)
    for sec in range(0, 9):
        frac = sec / 8.0
        xx = int(round(x0 + frac * (x1 - x0)))
        draw.line([(xx, y1 + 2), (xx, y1 + 12)], fill=210, width=2)
        draw.text((xx - 10, y1 + 18), f"{sec}s", fill=220, font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), format="PNG")


def crop_ruler_roi(img: Image.Image, debug_overlay_path: Path | None = None) -> Image.Image:
    """Crop inner spectrogram ROI from Condition E ruler canvas using frame refinement + 3px safety inset."""
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    nx0, ny0, nx1, ny1 = (
        RULER_BOX[0] / RULER_W,
        RULER_BOX[1] / RULER_H,
        RULER_BOX[2] / RULER_W,
        RULER_BOX[3] / RULER_H,
    )
    est_x0, est_y0 = int(round(nx0 * w)), int(round(ny0 * h))
    est_x1, est_y1 = int(round(nx1 * w)), int(round(ny1 * h))

    # Refine border lines locally within +/-4% of expected normalized coordinates
    rx = max(8, int(round(0.04 * w)))
    ry = max(8, int(round(0.04 * h)))

    def find_v_edge(est: int) -> int:
        lo, hi = max(2, est - rx), min(w - 2, est + rx)
        band = arr[max(0, est_y0 + 10) : min(h, est_y1 - 10), lo:hi]
        prof = np.mean(band, axis=0)
        return lo + int(np.argmax(prof))

    def find_h_edge(est: int) -> int:
        lo, hi = max(2, est - ry), min(h - 2, est + ry)
        band = arr[lo:hi, max(0, est_x0 + 10) : min(w, est_x1 - 10)]
        prof = np.mean(band, axis=1)
        return lo + int(np.argmax(prof))

    det_x0 = find_v_edge(est_x0)
    det_x1 = find_v_edge(est_x1)
    det_y0 = find_h_edge(est_y0)
    det_y1 = find_h_edge(est_y1)

    # Sanity guard: fallback to exact normalized box if border search drifts too far
    if not (det_x1 - det_x0 > 0.65 * w and det_y1 - det_y0 > 0.55 * h):
        det_x0, det_y0, det_x1, det_y1 = est_x0, est_y0, est_x1, est_y1

    inset = 2
    cx0, cy0, cx1, cy1 = det_x0 + inset, det_y0 + inset, det_x1 - inset, det_y1 - inset

    if debug_overlay_path is not None:
        vis = img.convert("RGB")
        draw = ImageDraw.Draw(vis)
        draw.rectangle([cx0, cy0, cx1, cy1], outline=(0, 255, 100), width=3)
        debug_overlay_path.parent.mkdir(parents=True, exist_ok=True)
        vis.save(str(debug_overlay_path))

    return img.convert("L").crop((cx0, cy0, cx1, cy1))


def decode_band_spectrogram(
    img_path: Path,
    f_max: float,
    out_wav_path: Path,
    is_ruler: bool = False,
    debug_overlay_path: Path | None = None,
    n_iter: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decode a 0..f_max Hz grayscale spectrogram image into 44.1 kHz WAV and return ROI array + waveform."""
    img = Image.open(str(img_path)).convert("L")
    raw_size = img.size
    roi_img = crop_ruler_roi(img, debug_overlay_path=debug_overlay_path) if is_ruler else img
    roi_arr = np.asarray(roi_img, dtype=np.float32)

    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    max_bin = int(np.searchsorted(freqs, f_max, side="right")) - 1
    n_target_bins = max_bin + 1

    # Expected frame count for N_SAMPLES at HOP_LENGTH with center=True
    n_frames = 1 + N_SAMPLES // HOP_LENGTH
    resized = roi_img.resize((n_frames, n_target_bins), resample=Image.Resampling.BICUBIC)
    arr = np.flipud(np.asarray(resized, dtype=np.float32))
    S_db = DB_MIN + (arr / 255.0) * (DB_MAX - DB_MIN)
    S_sub = np.power(10.0, S_db / 20.0)

    S_full = np.zeros((N_FFT // 2 + 1, n_frames), dtype=np.float32)
    S_full[:n_target_bins, :] = S_sub

    y = librosa.griffinlim(
        S_full,
        n_iter=n_iter,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_fft=N_FFT,
        length=N_SAMPLES,
        random_state=42,
    )
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.99:
        y = y / peak * 0.99

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), y, SR, subtype="PCM_16")
    info = {
        "raw_image_size": list(raw_size),
        "roi_size": list(roi_img.size),
        "f_max_hz": float(f_max),
        "max_bin": int(max_bin),
        "duration_s": float(len(y) / SR),
    }
    return roi_arr, y.astype(np.float64), info


def hz_to_cents_err(f_meas: float, f_target: float) -> float:
    if f_meas <= 0 or f_target <= 0:
        return 9999.0
    return float(1200.0 * np.log2(f_meas / f_target))


def parabolic_peak_freq(spectrum_1d: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> tuple[float, float]:
    """Find interpolated spectral peak frequency (Hz) and peak value within [f_lo, f_hi]."""
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return 0.0, 0.0
    sub = spectrum_1d[idxs]
    k_rel = int(np.argmax(sub))
    k = int(idxs[k_rel])
    peak_val = float(spectrum_1d[k])
    if 0 < k < len(spectrum_1d) - 1:
        y0, y1, y2 = float(spectrum_1d[k - 1]), float(spectrum_1d[k]), float(spectrum_1d[k + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    df = float(freqs[1] - freqs[0])
    return float((k + delta) * df), peak_val


def evaluate_melody(roi_arr: np.ndarray, y: np.ndarray, f_max: float) -> dict:
    """Measure pitch cents error, onset timing, harmonic ratios, triad detection, chirp R^2, and background haze."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=HOP_LENGTH)

    note_results = []
    abs_cents_list = []
    abs_onset_ms_list = []
    harm_ratio_errs = []

    for note in SINGLE_NOTES:
        t0, t1, f0 = note["t0"], note["t1"], note["f0"]
        # Steady body window inside note [t0+0.08, t0+0.65] for pitch/harmonics
        win_mask = (times >= t0 + 0.08) & (times <= t0 + 0.65)
        avg_spec = np.mean(S[:, win_mask], axis=1)

        # Search global fundamental peak in [350, 1100] Hz
        f_meas, f_amp = parabolic_peak_freq(avg_spec, freqs, 350.0, 1100.0)
        c_err = hz_to_cents_err(f_meas, f0)
        abs_cents_list.append(abs(c_err))

        # Harmonics around 2*f_meas and 3*f_meas
        h2_f, h2_amp = parabolic_peak_freq(avg_spec, freqs, max(600.0, 1.75 * f0), min(f_max - 50.0, 2.25 * f0))
        h3_f, h3_amp = parabolic_peak_freq(avg_spec, freqs, max(900.0, 2.65 * f0), min(f_max - 50.0, 3.35 * f0))
        h2_err_pct = abs(h2_f / max(f_meas, 1e-6) - 2.0) / 2.0 * 100.0 if h2_amp > 0.08 * f_amp else None
        h3_err_pct = abs(h3_f / max(f_meas, 1e-6) - 3.0) / 3.0 * 100.0 if h3_amp > 0.05 * f_amp else None
        if h2_err_pct is not None:
            harm_ratio_errs.append(h2_err_pct)
        if h3_err_pct is not None:
            harm_ratio_errs.append(h3_err_pct)

        # Onset time: first frame in [max(0, t0-0.25), t1-0.2] crossing 25% of peak envelope in expected f0 +/- 120Hz band
        search_lo = max(0.0, t0 - 0.25)
        t_mask = (times >= search_lo) & (times <= t1 - 0.15)
        f_band = (freqs >= max(250.0, f0 - 150.0)) & (freqs <= min(f_max, f0 + 150.0))
        env = np.mean(S[np.ix_(f_band, t_mask)], axis=0)
        t_sub = times[t_mask]
        e_peak = float(np.max(env)) if len(env) else 0.0
        e_base = float(np.percentile(env, 10)) if len(env) else 0.0
        thresh = e_base + 0.25 * max(e_peak - e_base, 1e-9)
        hit = np.where(env >= thresh)[0]
        t_onset = float(t_sub[hit[0]]) if len(hit) else float(t0)
        onset_err_ms = (t_onset - t0) * 1000.0
        abs_onset_ms_list.append(abs(onset_err_ms))

        note_results.append({
            "note": note["name"],
            "target_hz": f0,
            "measured_hz": round(f_meas, 2),
            "cents_err": round(c_err, 2),
            "onset_s": round(t_onset, 4),
            "onset_err_ms": round(onset_err_ms, 1),
            "h2_hz": round(h2_f, 2),
            "h3_hz": round(h3_f, 2),
            "h2_ratio_err_pct": round(h2_err_pct, 3) if h2_err_pct is not None else None,
            "h3_ratio_err_pct": round(h3_err_pct, 3) if h3_err_pct is not None else None,
        })

    # 6.0-7.0s Triad check
    triad_mask = (times >= 6.08) & (times <= 6.75)
    triad_spec = np.mean(S[:, triad_mask], axis=1)
    triad_global_max = float(np.max(triad_spec[(freqs >= 250.0) & (freqs <= 1200.0)]) + 1e-9)
    triad_hits = []
    for t_name, t_f in TRIAD_FREQS:
        f_m, amp_m = parabolic_peak_freq(triad_spec, freqs, t_f * 0.88, t_f * 1.12)
        c_e = hz_to_cents_err(f_m, t_f)
        present = (abs(c_e) <= 50.0) and (amp_m >= 0.12 * triad_global_max)
        triad_hits.append({
            "note": t_name,
            "target_hz": t_f,
            "measured_hz": round(f_m, 2),
            "cents_err": round(c_e, 2),
            "rel_amp": round(amp_m / triad_global_max, 3),
            "hit_50c": bool(present),
        })

    # 7.0-8.0s Chirp tracking
    chirp_mask = (times >= 7.06) & (times <= 7.94)
    c_times = times[chirp_mask]
    c_band = (freqs >= 350.0) & (freqs <= 1800.0)
    c_freqs_grid = freqs[c_band]
    S_chirp = S[np.ix_(c_band, chirp_mask)]
    peak_freqs = []
    valid_t = []
    for col in range(S_chirp.shape[1]):
        if float(np.max(S_chirp[:, col])) > 1e-5:
            pf, _ = parabolic_peak_freq(S[:, np.where(chirp_mask)[0][col]], freqs, 350.0, 1800.0)
            peak_freqs.append(pf)
            valid_t.append(float(c_times[col] - 7.0))

    if len(valid_t) >= 5:
        vt = np.asarray(valid_t)
        vf = np.asarray(peak_freqs)
        slope, intercept = np.polyfit(vt, vf, 1)
        pred = slope * vt + intercept
        ss_res = float(np.sum((vf - pred) ** 2))
        ss_tot = float(np.sum((vf - np.mean(vf)) ** 2) + 1e-12)
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        f_start_est = float(intercept)
        f_end_est = float(slope * 1.0 + intercept)
    else:
        slope, f_start_est, f_end_est, r2 = 0.0, 0.0, 0.0, 0.0

    # 1) High-band silent floor (3200-3900 Hz for 4k / 5500-7800 Hz for 8k during 0..6s)
    h_roi, w_roi = roi_arr.shape
    silent_f_lo = 3200.0 if f_max <= 4500.0 else 5500.0
    silent_f_hi = 3900.0 if f_max <= 4500.0 else 7800.0
    row_top = max(0, int(round((1.0 - silent_f_hi / f_max) * h_roi)))
    row_bot = min(h_roi, int(round((1.0 - silent_f_lo / f_max) * h_roi)))
    col_end = int(round(0.75 * w_roi))
    bg_patch = roi_arr[row_top:row_bot, :col_end]
    bg_haze_u8 = float(np.mean(bg_patch)) if bg_patch.size else 0.0
    bg_haze_p95 = float(np.percentile(bg_patch, 95)) if bg_patch.size else 0.0

    # 2) In-band inter-harmonic haze (0..2800 Hz during 0..6s, masking +/-50 Hz around target harmonics)
    #    Directly measures fog/halo/bleed around the drawn strokes where Naive prompts fail.
    inband_pixels = []
    for note in SINGLE_NOTES:
        c0 = int(round((note["t0"] + 0.04) / DURATION_S * w_roi))
        c1 = int(round((note["t1"] - 0.04) / DURATION_S * w_roi))
        r_top = max(0, int(round((1.0 - 2800.0 / f_max) * h_roi)))
        r_bot = min(h_roi, int(round((1.0 - 150.0 / f_max) * h_roi)))
        keep_rows = np.ones(r_bot - r_top, dtype=bool)
        for k, _ in note["harmonics"]:
            fk = note["f0"] * k
            for f_excl_lo, f_excl_hi in [(fk - 65.0, fk + 65.0)]:
                rt = max(r_top, int(round((1.0 - f_excl_hi / f_max) * h_roi))) - r_top
                rb = min(r_bot, int(round((1.0 - f_excl_lo / f_max) * h_roi))) - r_top
                if rb > rt:
                    keep_rows[rt:rb] = False
        sub = roi_arr[r_top:r_bot, c0:c1][keep_rows, :]
        if sub.size:
            inband_pixels.append(sub.ravel())
    inband_all = np.concatenate(inband_pixels) if inband_pixels else np.array([0.0], dtype=np.float32)
    inband_haze_u8 = float(np.mean(inband_all))
    inband_haze_p95 = float(np.percentile(inband_all, 95))

    # 3) Vertical onset bar artifact metric at note boundaries t=1,2,3,4,5s inside high band 2750..3500 Hz
    onset_vals = []
    r_on_top = max(0, int(round((1.0 - 3500.0 / f_max) * h_roi)))
    r_on_bot = min(h_roi, int(round((1.0 - 2750.0 / f_max) * h_roi)))
    for sec in range(1, 6):
        cx = int(round((sec / DURATION_S) * w_roi))
        patch = roi_arr[r_on_top:r_on_bot, max(0, cx - 3) : min(w_roi, cx + 4)]
        if patch.size:
            onset_vals.append(float(np.mean(patch)))
    onset_bar_u8 = float(np.mean(onset_vals)) if onset_vals else 0.0

    # Decoded waveform silent-band ratio during 0..6s
    m_06 = (times >= 0.0) & (times <= 6.0)
    band_hi = (freqs >= silent_f_lo) & (freqs <= silent_f_hi)
    band_lo = (freqs >= 300.0) & (freqs <= 2800.0)
    hi_pow = float(np.sum(S[np.ix_(band_hi, m_06)] ** 2))
    lo_pow = float(np.sum(S[np.ix_(band_lo, m_06)] ** 2) + 1e-12)
    haze_energy_db = float(10.0 * np.log10(max(hi_pow / lo_pow, 1e-12)))

    return {
        "median_abs_cents_err": round(float(np.median(abs_cents_list)), 2),
        "mean_abs_cents_err": round(float(np.mean(abs_cents_list)), 2),
        "notes_within_15c": int(sum(1 for c in abs_cents_list if c <= 15.0)),
        "notes_within_50c": int(sum(1 for c in abs_cents_list if c <= 50.0)),
        "mean_abs_onset_err_ms": round(float(np.mean(abs_onset_ms_list)), 1),
        "mean_harmonic_ratio_err_pct": round(float(np.mean(harm_ratio_errs)), 3) if harm_ratio_errs else None,
        "triad_hits_of_3": int(sum(1 for item in triad_hits if item["hit_50c"])),
        "triad_details": triad_hits,
        "chirp_r2": round(float(r2), 4),
        "chirp_slope_hz_per_s": round(float(slope), 1),
        "chirp_start_hz": round(float(f_start_est), 1),
        "chirp_end_hz": round(float(f_end_est), 1),
        "bg_haze_mean_u8": round(bg_haze_u8, 3),
        "bg_haze_p95_u8": round(bg_haze_p95, 3),
        "inband_haze_mean_u8": round(inband_haze_u8, 3),
        "inband_haze_p95_u8": round(inband_haze_p95, 3),
        "onset_bar_u8": round(onset_bar_u8, 3),
        "silent_band_energy_rel_db": round(haze_energy_db, 2),
        "notes": note_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 2 Unseen Melody generator, decoder, and evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Generate GT audio, GT spectrograms, and ruler template")
    prep.add_argument("--out-dir", required=True)

    eval_cmd = sub.add_parser("eval", help="Decode and evaluate a generated spectrogram image")
    eval_cmd.add_argument("--img", required=True)
    eval_cmd.add_argument("--f-max", type=float, required=True)
    eval_cmd.add_argument("--out-wav", required=True)
    eval_cmd.add_argument("--out-json", required=True)
    eval_cmd.add_argument("--ruler", action="store_true")
    eval_cmd.add_argument("--debug-overlay", default="")

    args = parser.parse_args()
    if args.cmd == "prepare":
        out_dir = Path(args.out_dir)
        gt_wav = out_dir / "unseen_melody_gt.wav"
        y_gt = synthesize_ground_truth(gt_wav)
        gt_4k = out_dir / "unseen_melody_gt_4k.png"
        gt_8k = out_dir / "unseen_melody_gt_8k.png"
        ruler_png = out_dir / "ruler_canvas_4k.png"
        encode_gt_band_png(gt_wav, 4000.0, gt_4k)
        encode_gt_band_png(gt_wav, 8000.0, gt_8k)
        create_ruler_canvas(ruler_png)

        # Self-test evaluator directly on GT WAV and GT 4k roundtrip
        roi_4k = np.asarray(Image.open(gt_4k).convert("L"), dtype=np.float32)
        gt_direct_metrics = evaluate_melody(roi_4k, y_gt, 4000.0)
        _, y_rt4, _ = decode_band_spectrogram(gt_4k, 4000.0, out_dir / "unseen_melody_gt_4k_roundtrip.wav")
        rt4_metrics = evaluate_melody(roi_4k, y_rt4, 4000.0)
        summary = {
            "gt_wav": str(gt_wav),
            "gt_4k_png": str(gt_4k),
            "gt_8k_png": str(gt_8k),
            "ruler_canvas_png": str(ruler_png),
            "self_test_gt_direct": gt_direct_metrics,
            "self_test_gt_4k_roundtrip": rt4_metrics,
        }
        (out_dir / "exp2_gt_selftest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({
            "gt_direct_cents": gt_direct_metrics["median_abs_cents_err"],
            "gt_direct_triad": gt_direct_metrics["triad_hits_of_3"],
            "gt_direct_chirp_r2": gt_direct_metrics["chirp_r2"],
            "rt4_cents": rt4_metrics["median_abs_cents_err"],
            "rt4_onset_ms": rt4_metrics["mean_abs_onset_err_ms"],
            "rt4_triad": rt4_metrics["triad_hits_of_3"],
            "rt4_chirp_r2": rt4_metrics["chirp_r2"],
        }, indent=2))
    else:
        overlay = Path(args.debug_overlay) if args.debug_overlay else None
        roi_arr, y, dec_info = decode_band_spectrogram(
            Path(args.img), args.f_max, Path(args.out_wav), is_ruler=args.ruler, debug_overlay_path=overlay
        )
        metrics = evaluate_melody(roi_arr, y, args.f_max)
        res = {"decode": dec_info, "metrics": metrics}
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()
