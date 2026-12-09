import sys
import numpy as np
import soundfile as sf
import librosa
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_toeplitz
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, lfilter


GAP_START_SEC = 1.835
GAP_END_SEC = 2.185


def lpc_autocorr(frame: np.ndarray, order: int) -> np.ndarray:
    """Stable autocorrelation LPC via regularized Yule-Walker equations."""
    n = len(frame)
    if n <= order + 1:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a
    corr = np.correlate(frame, frame, mode="full")
    r = corr[n - 1 : n + order].astype(np.float64)
    if r[0] <= 1e-12:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a
    r[0] = r[0] * 1.0002 + 1e-10
    try:
        a_tail = solve_toeplitz(r[:order], -r[1 : order + 1])
    except Exception:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a
    a = np.concatenate(([1.0], a_tail))
    roots = np.roots(a)
    if np.any(np.abs(roots) >= 0.998):
        mags = np.abs(roots)
        roots = np.where(mags >= 0.998, 0.995 * roots / np.maximum(mags, 1e-12), roots)
        a = np.real(np.poly(roots))
    return a


def extract_formants(
    frame: np.ndarray, sr: int, order: int = 24, pre_emph: float = 0.95
) -> list[tuple[float, float]]:
    """Extract sorted (frequency_Hz, bandwidth_Hz) formant candidates via LPC roots."""
    if len(frame) <= order + 4 or np.mean(frame * frame) < 1e-10:
        return []
    w = frame * np.hanning(len(frame))
    w_pre = lfilter([1.0, -pre_emph], [1.0], w)
    a = lpc_autocorr(w_pre, order)
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 1e-3]
    if len(roots) == 0:
        return []
    freqs = np.angle(roots) * (sr / (2.0 * np.pi))
    bws = -np.log(np.clip(np.abs(roots), 1e-6, 0.999999)) * (sr / np.pi)
    cands = [
        (float(f), float(bw))
        for f, bw in zip(freqs, bws)
        if 180.0 <= f <= 4800.0 and bw <= 550.0
    ]
    cands.sort(key=lambda pair: pair[0])
    return cands


def lpc_extrapolate_forward(
    ctx: np.ndarray,
    n_out: int,
    order: int = 20,
    noise_mix: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    """Autoregressive forward LPC continuation from the tail of ctx."""
    if n_out <= 0:
        return np.zeros(0, dtype=np.float64)
    if len(ctx) <= order + 4 or np.mean(ctx * ctx) < 1e-12:
        return np.zeros(n_out, dtype=np.float64)

    fit_seg = ctx[-min(len(ctx), 550) :]
    a = lpc_autocorr(fit_seg, order)
    res_ctx = lfilter(a, [1.0], fit_seg)
    sigma_e = float(np.std(res_ctx[order:])) if len(res_ctx) > order + 4 else 0.0

    rng = np.random.default_rng(seed)
    buf = np.empty(order + n_out, dtype=np.float64)
    buf[:order] = ctx[-order:]
    a_rev = a[1:][::-1]
    clip_lim = max(2.5 * float(np.max(np.abs(fit_seg))), 0.05)

    for i in range(n_out):
        idx = order + i
        pred = -float(np.dot(a_rev, buf[idx - order : idx]))
        if noise_mix > 0.0 and sigma_e > 0.0:
            ramp = min(1.0, i / 48.0)
            pred += noise_mix * ramp * sigma_e * float(rng.standard_normal())
        if pred > clip_lim:
            pred = clip_lim
        elif pred < -clip_lim:
            pred = -clip_lim
        buf[idx] = pred

    return buf[order:]


def estimate_speaker_stats(
    x: np.ndarray, sr: int, start_idx: int, end_idx: int
) -> dict:
    """Estimate speaker F0, vocal tract scale, edge formants, voicing, and RMS."""
    max_scan = int(round(0.005 * sr))
    left_end = start_idx
    for k in range(max_scan):
        if start_idx - 1 - k >= 0 and abs(x[start_idx - 1 - k]) > 1e-5:
            left_end = start_idx - k
            break

    right_start = end_idx
    for k in range(max_scan):
        if end_idx + k < len(x) and abs(x[end_idx + k]) > 1e-5:
            right_start = end_idx + k
            break

    hop = 128
    frame_len = 1024
    left_ctx_start = max(0, left_end - int(round(1.5 * sr)))
    right_ctx_end = min(len(x), right_start + int(round(1.3 * sr)))
    left_ctx = x[left_ctx_start:left_end]
    right_ctx = x[right_start:right_ctx_end]

    def run_pyin(seg: np.ndarray):
        if len(seg) < frame_len:
            return np.array([]), np.array([], dtype=bool), np.array([])
        f0, vflag, vprob = librosa.pyin(
            seg,
            fmin=65.0,
            fmax=280.0,
            sr=sr,
            frame_length=frame_len,
            hop_length=hop,
        )
        return f0, vflag, vprob

    f0_L, vf_L, vp_L = run_pyin(left_ctx)
    f0_R, vf_R, vp_R = run_pyin(right_ctx)

    voiced_L = f0_L[vf_L & np.isfinite(f0_L)] if len(f0_L) else np.array([])
    voiced_R = f0_R[vf_R & np.isfinite(f0_R)] if len(f0_R) else np.array([])
    all_voiced = np.concatenate([voiced_L, voiced_R])
    f0_med = float(np.median(all_voiced)) if len(all_voiced) > 0 else 122.0

    f0_left = float(np.median(voiced_L[-4:])) if len(voiced_L) >= 1 else f0_med
    f0_right = float(np.median(voiced_R[:5])) if len(voiced_R) >= 1 else f0_left

    # Local RMS estimates
    w35 = int(round(0.035 * sr))
    left_tail = x[max(0, left_end - w35) : left_end]
    right_head = x[right_start : min(len(x), right_start + w35)]
    rms_left = float(np.sqrt(np.mean(left_tail**2))) if len(left_tail) else 0.05
    rms_right_edge = float(np.sqrt(np.mean(right_head**2))) if len(right_head) else 0.02

    # Right voiced RMS (from vowel after initial /s/ of "-side")
    rms_right_voiced = rms_left
    if len(vf_R) > 0 and np.any(vf_R):
        v_indices = np.where(vf_R)[0]
        v_first = int(v_indices[0]) * hop
        seg_rv = right_ctx[v_first : min(len(right_ctx), v_first + int(0.09 * sr))]
        if len(seg_rv) > 64:
            rms_right_voiced = float(np.sqrt(np.mean(seg_rv**2)))

    # Vocal tract length scale from median F3 across voiced speech
    f3_vals = []
    tilt_vals = []
    win_f = int(round(0.025 * sr))
    for seg, vf in ((left_ctx, vf_L), (right_ctx, vf_R)):
        if len(vf) == 0:
            continue
        for idx in np.where(vf)[0][::2]:
            c = idx * hop
            s0 = max(0, c - win_f // 2)
            s1 = min(len(seg), s0 + win_f)
            if s1 - s0 < win_f:
                continue
            fr = seg[s0:s1]
            e0 = float(np.dot(fr, fr))
            if e0 < 1e-6:
                continue
            r1 = float(np.dot(fr[:-1], fr[1:]))
            tilt_vals.append(r1 / e0)
            fmts = extract_formants(fr, sr, order=24, pre_emph=0.95)
            if len(fmts) >= 3 and 2100.0 <= fmts[2][0] <= 3300.0:
                f3_vals.append(fmts[2][0])

    f3_med = float(np.median(f3_vals)) if len(f3_vals) >= 3 else 2550.0
    vtl_scale = float(np.clip(f3_med / 2550.0, 0.88, 1.15))
    alpha_spk = float(np.clip(np.median(tilt_vals), 0.88, 0.96)) if tilt_vals else 0.94

    # Measure left-edge formants right before the gap
    left_fmt_frame = x[max(0, left_end - int(round(0.030 * sr))) : left_end]
    fmts_L = extract_formants(left_fmt_frame, sr, order=24, pre_emph=alpha_spk)
    default_L = [360.0, 1950.0 * vtl_scale, 2700.0 * vtl_scale, 3600.0 * vtl_scale]
    if len(fmts_L) >= 3:
        f1_L = float(np.clip(fmts_L[0][0], 250.0, 620.0))
        f2_L = float(np.clip(fmts_L[1][0], 1350.0, 2400.0))
        f3_L = float(np.clip(fmts_L[2][0], 2250.0, 3250.0))
        f4_L = (
            float(np.clip(fmts_L[3][0], 3150.0, 4200.0))
            if len(fmts_L) >= 4
            else default_L[3]
        )
        left_formants = [f1_L, f2_L, f3_L, f4_L]
    else:
        left_formants = default_L

    # Detect whether right edge begins with unvoiced frication (e.g., /s/ of "-side")
    right_is_unvoiced = True
    if len(right_head) >= 128:
        spec = np.abs(np.fft.rfft(right_head * np.hanning(len(right_head))))
        freqs_fft = np.fft.rfftfreq(len(right_head), d=1.0 / sr)
        centroid = float(np.sum(freqs_fft * spec) / (np.sum(spec) + 1e-12))
        zcr = float(np.mean(right_head[:-1] * right_head[1:] < 0))
        right_is_unvoiced = (centroid > 2300.0) or (zcr > 0.18)

    # Select best clean voiced segment for glottal residual harvesting
    best_seg = np.array([], dtype=np.float64)
    best_f0 = f0_med
    best_score = -1.0
    seg_len = int(round(0.18 * sr))
    for seg, f0_arr, vf, vp in (
        (left_ctx, f0_L, vf_L, vp_L),
        (right_ctx, f0_R, vf_R, vp_R),
    ):
        if len(vf) < 10:
            continue
        win_frames = max(6, seg_len // hop)
        for i in range(0, len(vf) - win_frames + 1, 2):
            sub_vf = vf[i : i + win_frames]
            if np.mean(sub_vf) < 0.85:
                continue
            s0 = i * hop
            s1 = min(len(seg), s0 + seg_len)
            cand = seg[s0:s1]
            rms_c = float(np.sqrt(np.mean(cand**2)))
            prob_c = float(np.mean(vp[i : i + win_frames]))
            score = rms_c * prob_c
            if score > best_score:
                best_score = score
                best_seg = cand
                valid_f0 = f0_arr[i : i + win_frames][sub_vf & np.isfinite(f0_arr[i : i + win_frames])]
                if len(valid_f0) > 0:
                    best_f0 = float(np.median(valid_f0))

    return {
        "left_end": left_end,
        "right_start": right_start,
        "f0_left": f0_left,
        "f0_right": f0_right,
        "f0_med": f0_med,
        "rms_left": max(rms_left, 1e-4),
        "rms_right_edge": max(rms_right_edge, 1e-4),
        "rms_right_voiced": max(rms_right_voiced, 1e-4),
        "vtl_scale": vtl_scale,
        "alpha_spk": alpha_spk,
        "left_formants": left_formants,
        "right_is_unvoiced": right_is_unvoiced,
        "right_head": right_head,
        "best_voiced_seg": best_seg,
        "best_voiced_f0": best_f0,
    }


def whiten_lpc_ola(
    seg: np.ndarray, sr: int, order: int = 24, alpha: float = 0.94
) -> np.ndarray:
    """Compute whitened LPC residual via 50%-overlap Hann OLA."""
    n = len(seg)
    pre = lfilter([1.0, -alpha], [1.0], seg)
    frame_len = int(round(0.024 * sr))
    if frame_len % 2 == 1:
        frame_len += 1
    hop = frame_len // 2
    if n < frame_len + order:
        a = lpc_autocorr(pre, order)
        return lfilter(a, [1.0], pre)

    win = np.hanning(frame_len)
    res = np.zeros(n, dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    for start in range(0, n - frame_len + 1, hop):
        end = start + frame_len
        a = lpc_autocorr(pre[start:end] * win, order)
        pad_start = max(0, start - order)
        chunk = lfilter(a, [1.0], pre[pad_start:end])
        chunk = chunk[start - pad_start :]
        res[start:end] += chunk * win
        wsum[start:end] += win

    mask = wsum > 1e-6
    res[mask] /= wsum[mask]
    return res


def harvest_glottal_bank(
    v_seg: np.ndarray, sr: int, f0_est: float, alpha_spk: float
) -> tuple[list[np.ndarray], float]:
    """Extract a bank of pitch-synchronous whitened glottal residual grains."""
    if len(v_seg) < int(round(0.06 * sr)):
        return [], 1.0
    res = whiten_lpc_ola(v_seg, sr, order=24, alpha=alpha_spk)
    if np.std(res) < 1e-8:
        return [], 1.0

    # Orient polarity so primary GCI spikes are positive
    polarity = 1.0
    if np.percentile(res, 99.5) < abs(np.percentile(res, 0.5)):
        res = -res
        polarity = -1.0

    t0 = sr / float(np.clip(f0_est, 65.0, 280.0))
    half_w = max(20, int(round(t0)))
    smooth = np.convolve(res, [0.25, 0.5, 0.25], mode="same")

    # Track GCI peaks across the voiced segment
    lo0 = half_w
    hi0 = min(len(res) - half_w - 1, lo0 + int(round(1.2 * t0)))
    if hi0 <= lo0:
        return [], polarity
    p_cur = lo0 + int(np.argmax(smooth[lo0:hi0]))
    marks = [p_cur]
    while True:
        s_lo = p_cur + int(round(0.72 * t0))
        s_hi = p_cur + int(round(1.28 * t0))
        if s_hi >= len(res) - half_w:
            break
        p_next = s_lo + int(np.argmax(smooth[s_lo:s_hi]))
        # Snap to exact local peak of raw residual within +/- 3 samples
        r_lo = max(half_w, p_next - 3)
        r_hi = min(len(res) - half_w, p_next + 4)
        p_next = r_lo + int(np.argmax(res[r_lo:r_hi]))
        marks.append(p_next)
        p_cur = p_next

    win = np.hanning(2 * half_w + 1)
    bank = []
    for m in marks:
        g = res[m - half_w : m + half_w + 1] * win
        rms = float(np.sqrt(np.mean(g * g)))
        if rms > 1e-8:
            bank.append(g / rms)
        if len(bank) >= 16:
            break
    return bank, polarity


def detect_last_gci_offset(
    left_tail: np.ndarray, sr: int, f0_left: float, alpha_spk: float, polarity: float
) -> float:
    """Measure sample offset from the last GCI before the gap to the gap start."""
    t0 = sr / float(np.clip(f0_left, 65.0, 280.0))
    if len(left_tail) < int(round(1.5 * t0)):
        return 0.5 * t0
    res = whiten_lpc_ola(left_tail, sr, order=24, alpha=alpha_spk) * polarity
    win_len = min(len(res), int(round(1.25 * t0)))
    tail_res = res[-win_len:]
    peak_idx = int(np.argmax(tail_res))
    dt = float(win_len - peak_idx)
    return float(np.clip(dt, 0.0, t0))


def rosenberg_derivative_grain(half_p: int, t0: float) -> np.ndarray:
    """Flat-spectrum Rosenberg glottal closure derivative grain centered at half_p."""
    length = 2 * half_p + 1
    flow = np.zeros(length, dtype=np.float64)
    t_open = min(half_p - 1, max(8, int(round(0.62 * t0))))
    t_peak = max(4, int(round(0.42 * t0)))
    t_peak = min(t_peak, t_open - 2)
    start = half_p - t_open
    for k in range(t_open + 1):
        if k <= t_peak:
            flow[start + k] = 0.5 * (1.0 - np.cos(np.pi * k / t_peak))
        else:
            flow[start + k] = np.cos(
                0.5 * np.pi * (k - t_peak) / max(1, t_open - t_peak)
            )
    dg = -np.diff(flow, prepend=0.0)
    dg = lfilter([1.0, -0.94], [1.0], dg)
    dg *= np.hanning(length)
    rms = float(np.sqrt(np.mean(dg * dg)))
    return dg / max(rms, 1e-12)


def synthesize_excitation(
    n_samples: int,
    sr: int,
    f0_contour: np.ndarray,
    bank: list[np.ndarray],
    dt_init: float,
    seed: int = 42,
) -> np.ndarray:
    """Phase-locked PSOLA glottal excitation from speaker residual + LF blend."""
    rng = np.random.default_rng(seed)
    exc = np.zeros(n_samples, dtype=np.float64)

    t0_0 = sr / float(f0_contour[0])
    phi = (2.0 * np.pi * (dt_init / t0_0)) % (2.0 * np.pi)
    marks = []
    for n in range(n_samples):
        phi += 2.0 * np.pi * float(f0_contour[n]) / sr
        if phi >= 2.0 * np.pi:
            phi -= 2.0 * np.pi
            marks.append(n)

    n_bank = len(bank)
    for k, pos in enumerate(marks):
        t0 = sr / float(f0_contour[pos])
        half_p = max(16, int(round(t0)))
        length = 2 * half_p + 1
        g_lf = rosenberg_derivative_grain(half_p, t0)

        if n_bank > 0:
            if n_bank == 1:
                idx = 0
            else:
                cycle = 2 * (n_bank - 1)
                m = k % cycle
                idx = m if m < n_bank else cycle - m
            g_src = bank[idx]
            g_real = np.zeros(length, dtype=np.float64)
            src_half = len(g_src) // 2
            if src_half >= half_p:
                g_real[:] = g_src[src_half - half_p : src_half + half_p + 1] * np.hanning(length)
            else:
                off = half_p - src_half
                g_real[off : off + len(g_src)] = g_src
            rms_r = float(np.sqrt(np.mean(g_real * g_real)))
            if rms_r > 1e-10:
                g_real /= rms_r
                grain = 0.78 * g_real + 0.22 * g_lf
            else:
                grain = g_lf
        else:
            grain = g_lf

        grain /= max(float(np.sqrt(np.mean(grain * grain))), 1e-12)

        start = pos - half_p
        end = pos + half_p + 1
        g_start = 0
        g_end = length
        if start < 0:
            g_start = -start
            start = 0
        if end > n_samples:
            g_end -= end - n_samples
            end = n_samples
        if end > start:
            exc[start:end] += grain[g_start:g_end]

    # Subtle natural glottal aspiration
    exc += 0.04 * rng.standard_normal(n_samples)
    env = np.sqrt(gaussian_filter1d(exc * exc, sigma=int(round(0.012 * sr)), mode="nearest") + 1e-12)
    exc /= np.maximum(env, 0.1 * float(np.median(env)))
    return exc


def cascade_resonators_tv(
    x: np.ndarray, sr: int, freqs: np.ndarray, bws: np.ndarray
) -> np.ndarray:
    """Time-varying cascade of 2nd-order Direct Form I formant resonators."""
    n = len(x)
    cur = x.astype(np.float64, copy=True)
    for k in range(freqs.shape[0]):
        fk = np.clip(freqs[k], 80.0, 0.46 * sr)
        bk = np.clip(bws[k], 35.0, 1200.0)
        r = np.exp(-np.pi * bk / sr)
        w = 2.0 * np.pi * fk / sr
        a1 = (-2.0 * r * np.cos(w)).tolist()
        a2 = (r * r).tolist()
        g = (1.0 - 2.0 * r * np.cos(w) + r * r).tolist()
        x_l = cur.tolist()
        y_l = [0.0] * n
        y1 = 0.0
        y2 = 0.0
        for i in range(n):
            yn = g[i] * x_l[i] - a1[i] * y1 - a2[i] * y2
            y2 = y1
            y1 = yn
            y_l[i] = yn
        cur = np.asarray(y_l, dtype=np.float64)
    return cur


def apply_nasal_branch(x: np.ndarray, sr: int, fz: float, bz: float) -> np.ndarray:
    """Apply nasal anti-formant (zero) and cavity wall low-pass damping."""
    r_z = np.exp(-np.pi * bz / sr)
    w_z = 2.0 * np.pi * fz / sr
    b_zero = np.array([1.0, -2.0 * r_z * np.cos(w_z), r_z * r_z], dtype=np.float64)
    b_zero /= np.sum(b_zero)
    y = lfilter(b_zero, [1.0], x)
    b_lp, a_lp = butter(1, min(1900.0 / (0.5 * sr), 0.95), btype="low")
    return lfilter(b_lp, a_lp, y)


def synthesize_matched_frication(
    n_samples: int, sr: int, right_head: np.ndarray, right_is_unvoiced: bool, seed: int = 123
) -> np.ndarray:
    """Generate unit-RMS /s/ frication matched to the right-edge sibilant spectrum."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n_samples)
    if right_is_unvoiced and len(right_head) >= 128 and np.mean(right_head**2) > 1e-10:
        a_fric = lpc_autocorr(right_head * np.hanning(len(right_head)), order=16)
        fric = lfilter([1.0], a_fric, w)
        b_hp, a_hp = butter(2, min(1800.0 / (0.5 * sr), 0.9), btype="high")
        fric = lfilter(b_hp, a_hp, fric)
    else:
        b_bp, a_bp = butter(
            3,
            [min(3600.0 / (0.5 * sr), 0.8), min(8500.0 / (0.5 * sr), 0.95)],
            btype="band",
        )
        fric = lfilter(b_bp, a_bp, w)
    rms = float(np.sqrt(np.mean(fric * fric)))
    return fric / max(rms, 1e-12)


def reconstruct_gap(x: np.ndarray, sr: int, start_idx: int, end_idx: int) -> np.ndarray:
    """Reconstruct the missing '-ty in-' segment strictly within [start_idx, end_idx)."""
    n_gap = end_idx - start_idx
    stats = estimate_speaker_stats(x, sr, start_idx, end_idx)

    s = stats["vtl_scale"]
    alpha_spk = stats["alpha_spk"]
    f1_L, f2_L, f3_L, f4_L = stats["left_formants"]

    u = np.linspace(0.0, 1.0, n_gap, dtype=np.float64)

    # Smooth F0 contour across the gap with natural micro-prosody for '-ty in-'
    f0_knots_u = np.array([0.00, 0.08, 0.28, 0.45, 0.62, 0.80, 1.00])
    f0_mid = 0.5 * (stats["f0_left"] + stats["f0_right"])
    f0_knots_v = np.array([
        stats["f0_left"],
        stats["f0_left"] * 0.97,
        f0_mid * 1.02,
        f0_mid * 0.99,
        f0_mid * 0.97,
        stats["f0_right"] * 0.96,
        stats["f0_right"],
    ])
    f0_contour = PchipInterpolator(f0_knots_u, f0_knots_v)(u)
    f0_contour = np.clip(f0_contour, 65.0, 280.0)

    # Harvest speaker glottal excitation bank and phase-lock to left edge
    bank, polarity = harvest_glottal_bank(
        stats["best_voiced_seg"], sr, stats["best_voiced_f0"], alpha_spk
    )
    left_tail_gci = x[max(0, stats["left_end"] - int(round(0.050 * sr))) : stats["left_end"]]
    dt_init = detect_last_gci_offset(left_tail_gci, sr, stats["f0_left"], alpha_spk, polarity)
    exc = synthesize_excitation(n_gap, sr, f0_contour, bank, dt_init)

    # Phonetic keyframe knots across [0, 1] (~350 ms):
    # left-edge -> alveolar flap /ɾ/ -> /i/ (-ty) -> hiatus -> /ɪ/ (in-) -> /n/ -> /s/ onset
    ku = np.array([0.00, 0.07, 0.14, 0.28, 0.43, 0.56, 0.67, 0.79, 0.89, 0.94, 1.00])

    f1_k = np.array([f1_L, 270.0, 310.0, 310.0, 360.0, 430.0, 340.0, 275.0, 280.0, 290.0, 300.0])
    f2_k = np.array([f2_L, 1850 * s, 2120 * s, 2220 * s, 2050 * s, 1880 * s, 1650 * s, 1350 * s, 1600 * s, 1700 * s, 1750 * s])
    f3_k = np.array([f3_L, 2700 * s, 2850 * s, 2900 * s, 2750 * s, 2600 * s, 2500 * s, 2420 * s, 2500 * s, 2550 * s, 2600 * s])
    f4_k = np.array([f4_L, 3600 * s, 3650 * s, 3700 * s, 3600 * s, 3550 * s, 3500 * s, 3450 * s, 3500 * s, 3550 * s, 3600 * s])

    b1_k = np.array([75.0, 95.0, 65.0, 55.0, 70.0, 70.0, 85.0, 75.0, 90.0, 100.0, 110.0])
    b2_k = np.array([110.0, 135.0, 105.0, 95.0, 105.0, 105.0, 145.0, 190.0, 180.0, 180.0, 180.0])
    b3_k = np.array([150.0, 180.0, 145.0, 135.0, 145.0, 145.0, 175.0, 200.0, 200.0, 200.0, 200.0])
    b4_k = np.array([210.0, 220.0, 210.0, 200.0, 210.0, 210.0, 220.0, 240.0, 240.0, 240.0, 240.0])

    amp_v_k = np.array([1.00, 0.26, 0.72, 0.95, 0.70, 0.90, 0.65, 0.50, 0.16, 0.00, 0.00])
    nasal_k = np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.15, 0.70, 1.00, 0.85, 0.50, 0.00])
    fric_k = np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.30, 0.85, 1.00])

    # Build 8-resonator formant matrix (F1..F4 dynamic + F5..F8 vocal-tract brightness)
    freqs = np.zeros((8, n_gap), dtype=np.float64)
    bws = np.zeros((8, n_gap), dtype=np.float64)
    freqs[0] = PchipInterpolator(ku, f1_k)(u)
    freqs[1] = PchipInterpolator(ku, f2_k)(u)
    freqs[2] = PchipInterpolator(ku, f3_k)(u)
    freqs[3] = PchipInterpolator(ku, f4_k)(u)
    bws[0] = PchipInterpolator(ku, b1_k)(u)
    bws[1] = PchipInterpolator(ku, b2_k)(u)
    bws[2] = PchipInterpolator(ku, b3_k)(u)
    bws[3] = PchipInterpolator(ku, b4_k)(u)

    high_fmts = [(4550.0, 270.0), (5550.0, 340.0), (6650.0, 420.0), (7850.0, 500.0)]
    for idx_h, (fh, bh) in enumerate(high_fmts):
        freqs[4 + idx_h] = min(fh * s, 0.45 * sr)
        bws[4 + idx_h] = bh

    amp_voiced = np.clip(PchipInterpolator(ku, amp_v_k)(u), 0.0, 1.2)
    nasal_mix = np.clip(PchipInterpolator(ku, nasal_k)(u), 0.0, 1.0)
    fric_mix = np.clip(PchipInterpolator(ku, fric_k)(u), 0.0, 1.0)

    # Vocal tract filtering + speaker-matched spectral tilt (de-emphasis)
    y_oral = cascade_resonators_tv(exc, sr, freqs, bws)
    y_oral = lfilter([1.0], [1.0, -alpha_spk], y_oral)
    b_dc, a_dc = butter(2, 65.0 / (0.5 * sr), btype="high")
    y_oral = lfilter(b_dc, a_dc, y_oral)

    y_nasal = apply_nasal_branch(y_oral, sr, fz=1750.0 * s, bz=160.0)
    y_voiced = (1.0 - nasal_mix) * y_oral + nasal_mix * y_nasal

    # Normalize local voiced RMS before imposing target loudness contour
    rms_raw = np.sqrt(
        gaussian_filter1d(y_voiced * y_voiced, sigma=int(round(0.010 * sr)), mode="nearest")
        + 1e-12
    )
    rms_floor = 0.08 * float(np.median(rms_raw))
    y_voiced_norm = y_voiced / np.maximum(rms_raw, rms_floor)

    rms_ref = (1.0 - u) * stats["rms_left"] + u * stats["rms_right_voiced"]
    y_voiced_shaped = y_voiced_norm * (rms_ref * amp_voiced)

    # Subtle alveolar release burst at the end of /ɾ/ (~u = 0.11..0.15)
    rng_burst = np.random.default_rng(99)
    b_rel, a_rel = butter(
        2,
        [min(2400.0 / (0.5 * sr), 0.8), min(5600.0 / (0.5 * sr), 0.95)],
        btype="band",
    )
    burst_noise = lfilter(b_rel, a_rel, rng_burst.standard_normal(n_gap))
    burst_noise /= max(float(np.sqrt(np.mean(burst_noise**2))), 1e-12)
    burst_env = np.exp(-0.5 * ((u - 0.125) / 0.014) ** 2)
    y_burst = burst_noise * burst_env * (0.10 * stats["rms_left"])

    # Right-edge /s/ frication transition into "-side"
    fric_unit = synthesize_matched_frication(
        n_gap, sr, stats["right_head"], stats["right_is_unvoiced"]
    )
    y_fric = fric_unit * (stats["rms_right_edge"] * fric_mix)

    fill = y_voiced_shaped + y_burst + y_fric

    # Click-free left boundary blend (without modifying samples < start_idx)
    fade_L = min(int(round(0.012 * sr)), n_gap // 6)
    left_edge_rms = float(np.sqrt(np.mean(x[max(0, start_idx - 44) : start_idx] ** 2)))
    if left_edge_rms > 1e-4 and abs(x[start_idx - 1]) > 0.0:
        fwd = lpc_extrapolate_forward(
            x[max(0, start_idx - 550) : start_idx], fade_L, order=20, noise_mix=0.0
        )
        w_L = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_L) / fade_L))
        fill[:fade_L] = w_L * fwd + (1.0 - w_L) * fill[:fade_L]
    else:
        ram_L = min(int(round(0.003 * sr)), n_gap // 10)
        w_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(ram_L) / max(1, ram_L)))
        fill[:ram_L] *= w_in

    # Click-free right boundary blend (without modifying samples >= end_idx)
    fade_R = min(int(round(0.015 * sr)), n_gap // 6)
    right_edge_rms = float(np.sqrt(np.mean(x[end_idx : min(len(x), end_idx + 44)] ** 2)))
    if right_edge_rms > 1e-4 and abs(x[end_idx]) > 0.0:
        noise_mix_R = 1.0 if stats["right_is_unvoiced"] else 0.0
        bwd = lpc_extrapolate_forward(
            x[end_idx : min(len(x), end_idx + 550)][::-1],
            fade_R,
            order=18,
            noise_mix=noise_mix_R,
            seed=19,
        )[::-1]
        w_R = 0.5 * (1.0 - np.cos(np.pi * (np.arange(fade_R) + 1) / fade_R))
        fill[-fade_R:] = (1.0 - w_R) * fill[-fade_R:] + w_R * bwd
    else:
        ram_R = min(int(round(0.003 * sr)), n_gap // 10)
        w_out = 0.5 * (1.0 + np.cos(np.pi * (np.arange(ram_R) + 1) / max(1, ram_R)))
        fill[-ram_R:] *= w_out

    # Soft headroom protection against PCM_16 clipping
    peak = float(np.max(np.abs(fill)))
    if peak > 0.95:
        fill = 0.95 * np.tanh(fill / 0.95)

    return fill


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    data_i16, sr = sf.read(in_wav, dtype="int16", always_2d=False)

    start_idx = int(round(GAP_START_SEC * sr))
    end_idx = int(round(GAP_END_SEC * sr))
    n_samples = data_i16.shape[0]
    start_idx = max(0, min(start_idx, n_samples))
    end_idx = max(start_idx, min(end_idx, n_samples))

    out_i16 = data_i16.copy()
    if end_idx > start_idx:
        if data_i16.ndim == 1:
            x = data_i16.astype(np.float64) / 32768.0
            fill = reconstruct_gap(x, sr, start_idx, end_idx)
            fill_i16 = np.rint(
                np.clip(fill, -1.0, 32767.0 / 32768.0) * 32768.0
            ).astype(np.int16)
            out_i16[start_idx:end_idx] = fill_i16
        else:
            for ch in range(data_i16.shape[1]):
                x = data_i16[:, ch].astype(np.float64) / 32768.0
                fill = reconstruct_gap(x, sr, start_idx, end_idx)
                fill_i16 = np.rint(
                    np.clip(fill, -1.0, 32767.0 / 32768.0) * 32768.0
                ).astype(np.int16)
                out_i16[start_idx:end_idx, ch] = fill_i16

    sf.write(out_wav, out_i16, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()