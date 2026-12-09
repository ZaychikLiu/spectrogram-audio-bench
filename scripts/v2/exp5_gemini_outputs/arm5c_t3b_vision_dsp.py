import sys
import numpy as np
from scipy import signal
import librosa
import soundfile as sf


GAP_START_SEC = 1.835
GAP_END_SEC = 2.185
PRE_EMPH = 0.97
LPC_ORDER = 24


def burg_lpc(x: np.ndarray, order: int, gamma: float = 0.997) -> np.ndarray:
    """Compute guaranteed-stable Burg LPC coefficients with gentle bandwidth expansion."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    energy = float(np.dot(x, x))
    if n <= order or energy < 1e-18:
        return a

    # Small white regularization avoids near-unit-circle poles on pure tones
    reg_x = x + 1e-6 * np.sqrt(energy / n) * np.sin(np.arange(n, dtype=np.float64) * 1.6180339)
    ef = reg_x[1:].copy()
    eb = reg_x[:-1].copy()
    for m in range(1, order + 1):
        num = -2.0 * float(np.dot(ef, eb))
        den = float(np.dot(ef, ef) + np.dot(eb, eb)) + 1e-18
        k = float(np.clip(num / den, -0.999, 0.999))
        a_prev = a[:m].copy()
        a[1:m] = a_prev[1:m] + k * a_prev[m - 1 : 0 : -1]
        a[m] = k
        if m < order:
            ef_new = ef[1:] + k * eb[1:]
            eb_new = eb[:-1] + k * ef[:-1]
            ef = ef_new
            eb = eb_new

    if gamma < 1.0:
        a *= gamma ** np.arange(order + 1, dtype=np.float64)
    return a


def lpc_to_lsf(a: np.ndarray) -> np.ndarray:
    """Convert even-order stable LPC coefficients to sorted Line Spectral Frequencies in (0, pi)."""
    p = len(a) - 1
    fallback = np.pi * np.arange(1, p + 1, dtype=np.float64) / (p + 1)
    if np.max(np.abs(a[1:])) < 1e-12:
        return fallback

    a_pad = np.concatenate([a, [0.0]])
    a_rev = a_pad[::-1]
    p_poly = a_pad + a_rev
    q_poly = a_pad - a_rev

    try:
        p_red, _ = np.polydiv(p_poly, np.array([1.0, 1.0], dtype=np.float64))
        q_red, _ = np.polydiv(q_poly, np.array([1.0, -1.0], dtype=np.float64))
        roots_p = np.roots(p_red)
        roots_q = np.roots(q_red)
        pos_p = roots_p[np.argsort(roots_p.imag)[-(p // 2) :]]
        pos_q = roots_q[np.argsort(roots_q.imag)[-(p // 2) :]]
        ang_p = np.sort(np.mod(np.angle(pos_p), 2.0 * np.pi))
        ang_q = np.sort(np.mod(np.angle(pos_q), 2.0 * np.pi))
        if len(ang_p) != p // 2 or len(ang_q) != p // 2:
            return fallback
        lsf = np.empty(p, dtype=np.float64)
        lsf[0::2] = ang_p
        lsf[1::2] = ang_q
        lsf = np.clip(lsf, 1e-4, np.pi - 1e-4)
        for i in range(1, p):
            if lsf[i] <= lsf[i - 1] + 1e-4:
                lsf[i] = min(np.pi - 1e-4, lsf[i - 1] + 1e-4)
        for i in range(p - 2, -1, -1):
            if lsf[i] >= lsf[i + 1] - 1e-4:
                lsf[i] = max(1e-4, lsf[i + 1] - 1e-4)
        if not np.all(np.isfinite(lsf)):
            return fallback
        return lsf
    except Exception:
        return fallback


def lsf_to_lpc(lsf: np.ndarray) -> np.ndarray:
    """Reconstruct guaranteed-stable LPC coefficients from interleaved LSFs."""
    p = len(lsf)
    p_poly = np.array([1.0, 1.0], dtype=np.float64)
    q_poly = np.array([1.0, -1.0], dtype=np.float64)
    for w in lsf[0::2]:
        p_poly = np.convolve(p_poly, np.array([1.0, -2.0 * np.cos(w), 1.0], dtype=np.float64))
    for w in lsf[1::2]:
        q_poly = np.convolve(q_poly, np.array([1.0, -2.0 * np.cos(w), 1.0], dtype=np.float64))
    a_pad = 0.5 * (p_poly + q_poly)
    return a_pad[: p + 1]


def estimate_boundary_lsf(y_pre: np.ndarray, sr: int, order: int, from_end: bool) -> np.ndarray:
    """Estimate boundary spectral envelope via recency-weighted LSF averaging near the gap."""
    win_len = min(len(y_pre), max(order * 4, int(0.025 * sr)))
    hop = max(1, win_len // 2)
    frames = []
    for k in range(3):
        if from_end:
            end = len(y_pre) - k * hop
            start = end - win_len
        else:
            start = k * hop
            end = start + win_len
        if start < 0 or end > len(y_pre) or end - start <= order:
            continue
        seg = y_pre[start:end] * np.hanning(end - start)
        frames.append((k, lpc_to_lsf(burg_lpc(seg, order))))

    if not frames:
        seg = y_pre[-win_len:] if from_end else y_pre[:win_len]
        return lpc_to_lsf(burg_lpc(seg * np.hanning(len(seg)), order))

    weights = np.array([1.0 / (1.0 + k) for k, _ in frames], dtype=np.float64)
    weights /= np.sum(weights)
    lsf = np.zeros(order, dtype=np.float64)
    for w, (_, f_lsf) in zip(weights, frames):
        lsf += w * f_lsf
    return np.clip(lsf, 1e-4, np.pi - 1e-4)


def estimate_pitch_voicing(ctx: np.ndarray, sr: int, from_end: bool) -> tuple[float, float]:
    """Estimate boundary F0 (Hz) and voicing confidence in [0, 1] using YIN + low-band NACF."""
    win = min(len(ctx), int(0.10 * sr))
    seg = (ctx[-win:] if from_end else ctx[:win]).astype(np.float64)
    seg = seg - np.mean(seg)
    if len(seg) < 64 or float(np.std(seg)) < 1e-6:
        return 140.0, 0.0

    seg_yin = seg
    if len(seg_yin) < 1024:
        pad_amt = 1024 - len(seg_yin)
        seg_yin = np.pad(seg_yin, (pad_amt, 0) if from_end else (0, pad_amt))

    f0_frames = librosa.yin(
        seg_yin, fmin=65.0, fmax=400.0, sr=sr, frame_length=1024, hop_length=256
    )
    f0_sub = f0_frames[-3:] if from_end else f0_frames[:3]
    f0_yin = float(np.median(f0_sub)) if len(f0_sub) > 0 else 140.0

    cutoff = min(0.9, 1000.0 / (0.5 * sr))
    sos = signal.butter(4, cutoff, btype="low", output="sos")
    seg_lp = signal.sosfiltfilt(sos, seg)

    lp_win = min(len(seg_lp), int(0.065 * sr))
    seg_lp = seg_lp[-lp_win:] if from_end else seg_lp[:lp_win]
    lag_min = max(1, int(sr / 400.0))
    lag_max = min(len(seg_lp) // 2, int(sr / 65.0))
    if lag_max <= lag_min + 2:
        return float(np.clip(f0_yin, 65.0, 400.0)), 0.0

    m = len(seg_lp) - lag_max
    nacf = np.zeros(lag_max + 1, dtype=np.float64)
    ref = seg_lp[-m:] if from_end else seg_lp[:m]
    ref_norm = float(np.linalg.norm(ref)) + 1e-12
    for lag in range(lag_min, lag_max + 1):
        shifted = seg_lp[-m - lag : -lag] if from_end else seg_lp[lag : lag + m]
        nacf[lag] = float(np.dot(ref, shifted)) / (ref_norm * (float(np.linalg.norm(shifted)) + 1e-12))

    lag_yin = sr / float(np.clip(f0_yin, 65.0, 400.0))
    lo = max(lag_min, int(0.82 * lag_yin))
    hi = min(lag_max, int(1.18 * lag_yin))
    best_lag = lo + int(np.argmax(nacf[lo : hi + 1]))
    best_r = float(nacf[best_lag])

    global_lag = lag_min + int(np.argmax(nacf[lag_min : lag_max + 1]))
    global_r = float(nacf[global_lag])
    if best_r < 0.7 * global_r and global_r > 0.45:
        # Pick earliest strong peak to resist subharmonic octave doubling
        cand = np.where(nacf[lag_min : lag_max + 1] >= 0.90 * global_r)[0]
        if len(cand) > 0:
            best_lag = lag_min + int(cand[0])
            best_r = float(nacf[best_lag])

    f0 = float(np.clip(sr / best_lag, 65.0, 400.0))
    voicing = float(np.clip(best_r, 0.0, 1.0))
    return f0, voicing


def synthesize_direct_form1(
    exc: np.ndarray,
    lsf_start: np.ndarray,
    lsf_end: np.ndarray,
    gap_len: int,
    y_pre_init: np.ndarray,
    y_init_sample: float,
    pre_coef: float = PRE_EMPH,
    lsf_step: int = 16,
) -> np.ndarray:
    """Synthesize through smoothly time-varying LSF->LPC Direct Form I filter and de-emphasis."""
    n_samp = len(exc)
    p = len(lsf_start)
    n_chk = (n_samp + lsf_step - 1) // lsf_step + 1
    a_chk = np.empty((n_chk, p + 1), dtype=np.float64)
    for c in range(n_chk):
        u = min(1.0, (c * lsf_step) / max(1, gap_len))
        a_chk[c] = lsf_to_lpc((1.0 - u) * lsf_start + u * lsf_end)

    y_pre_buf = np.zeros(p + n_samp, dtype=np.float64)
    y_pre_buf[:p] = y_pre_init

    for n in range(n_samp):
        c = n // lsf_step
        frac = (n - c * lsf_step) / lsf_step
        a_cur = (1.0 - frac) * a_chk[c] + frac * a_chk[min(c + 1, n_chk - 1)]
        a_neg = -a_cur[1:][::-1]
        y_pre_buf[p + n] = exc[n] + float(np.dot(a_neg, y_pre_buf[n : n + p]))

    y_out, _ = signal.lfilter(
        [1.0], [1.0, -pre_coef], y_pre_buf[p:], zi=[pre_coef * float(y_init_sample)]
    )
    return y_out


def build_residual_excitation(
    total_len: int,
    gap_len: int,
    r_L: np.ndarray,
    r_R: np.ndarray,
    T0_L: int,
    T0_R: int,
    v_L: float,
    v_R: float,
    m_L: int,
    m_R: int,
    order: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct phase-locked LP-PSOLA + noise-blended excitation spanning [0, total_len)."""
    rms_L = float(np.std(r_L[-min(len(r_L), max(3 * T0_L, 256)) :])) + 1e-9
    rms_R = float(np.std(r_R[order : min(len(r_R), order + max(3 * T0_R, 256))])) + 1e-9

    u_grid = np.clip(np.arange(total_len, dtype=np.float64) / max(1, gap_len), 0.0, 1.0)
    v_curve = (1.0 - u_grid) * v_L + u_grid * v_R
    v_weight = np.clip((v_curve - 0.18) / 0.42, 0.0, 1.0)
    rms_curve = np.exp((1.0 - u_grid) * np.log(rms_L) + u_grid * np.log(rms_R))

    noise_exc = rng.standard_normal(total_len)

    if max(v_L, v_R) <= 0.30:
        return noise_exc * rms_curve

    # Extract clean single-cycle Hann-windowed glottal residual grains near boundaries
    search_L_lo = max(T0_L, len(r_L) - int(2.6 * T0_L))
    search_L_hi = max(search_L_lo + 1, len(r_L) - T0_L)
    sgn = 1.0 if float(np.max(r_L[search_L_lo:])) >= abs(float(np.min(r_L[search_L_lo:]))) else -1.0
    if v_R > v_L:
        seg_sgn = r_R[order : min(len(r_R), order + int(2.6 * T0_R))]
        if len(seg_sgn) > 0:
            sgn = 1.0 if float(np.max(seg_sgn)) >= abs(float(np.min(seg_sgn))) else -1.0

    c_L = search_L_lo + int(np.argmax(sgn * r_L[search_L_lo:search_L_hi]))
    c_L = int(np.clip(c_L, T0_L, len(r_L) - T0_L - 1))
    g_L_raw = r_L[c_L - T0_L : c_L + T0_L + 1].copy()
    g_L_raw /= float(np.std(g_L_raw)) + 1e-12
    g_L_win = g_L_raw * np.hanning(len(g_L_raw))

    search_R_lo = max(order + T0_R, int(order + T0_R))
    search_R_hi = min(len(r_R) - T0_R - 1, order + int(2.6 * T0_R))
    if search_R_hi <= search_R_lo:
        c_R = min(max(T0_R, order + T0_R), len(r_R) - T0_R - 1)
    else:
        c_R = search_R_lo + int(np.argmax(sgn * r_R[search_R_lo:search_R_hi]))
    g_R_raw = r_R[c_R - T0_R : c_R + T0_R + 1].copy()
    g_R_raw /= float(np.std(g_R_raw)) + 1e-12
    g_R_win = g_R_raw * np.hanning(len(g_R_raw))

    if v_L <= 0.30:
        g_L_win = g_R_win.copy()
    if v_R <= 0.30:
        g_R_win = g_L_win.copy()

    # Place pitch marks smoothly from m_L to m_R (locked if both voiced)
    if v_L > 0.30 and v_R > 0.30 and m_R > m_L + 2:
        span = float(m_R - m_L)
        ts = np.linspace(0.0, 1.0, 2048)
        t0_traj = np.exp((1.0 - ts) * np.log(T0_L) + ts * np.log(T0_R))
        k_float = float(np.trapezoid(span / t0_traj, ts)) if hasattr(np, "trapezoid") else float(np.trapz(span / t0_traj, ts))
        k_int = max(1, int(round(k_float)))
        t0_scale = k_float / k_int

        marks = [float(m_L)]
        cur = float(m_L)
        for _ in range(k_int):
            u = float(np.clip((cur - m_L) / span, 0.0, 1.0))
            t0_cur = float(np.exp((1.0 - u) * np.log(T0_L) + u * np.log(T0_R))) * t0_scale
            cur += t0_cur
            marks.append(cur)
        # Snap final mark accurately and continue past total_len
        drift = (m_R - marks[-1]) / max(1, k_int)
        marks = [marks[i] + i * drift for i in range(len(marks))]
        while marks[-1] < total_len + T0_R:
            marks.append(marks[-1] + float(T0_R))
    elif v_L > 0.30:
        marks = [float(m_L)]
        while marks[-1] < total_len + T0_L:
            marks.append(marks[-1] + float(T0_L))
    else:
        marks = [float(m_R)]
        while marks[0] > -T0_R:
            marks.insert(0, marks[0] - float(T0_R))
        while marks[-1] < total_len + T0_R:
            marks.append(marks[-1] + float(T0_R))

    ola = np.zeros(total_len, dtype=np.float64)
    w_sum = np.zeros(total_len, dtype=np.float64)

    for idx_m, mk in enumerate(marks):
        center = int(round(mk))
        if idx_m < len(marks) - 1:
            t0_k = max(16, int(round(marks[idx_m + 1] - mk)))
        else:
            t0_k = T0_R if v_R > 0.30 else T0_L
        if center + t0_k < 0 or center - t0_k >= total_len:
            continue

        alpha = float(np.clip(center / max(1, gap_len), 0.0, 1.0))
        grid_k = np.linspace(0.0, 1.0, 2 * t0_k + 1)
        gL_k = np.interp(grid_k, np.linspace(0.0, 1.0, len(g_L_win)), g_L_win)
        gR_k = np.interp(grid_k, np.linspace(0.0, 1.0, len(g_R_win)), g_R_win)

        grain = np.sqrt(1.0 - alpha) * gL_k + np.sqrt(alpha) * gR_k
        win_k = np.hanning(2 * t0_k + 1)

        s0 = max(0, center - t0_k)
        s1 = min(total_len, center + t0_k + 1)
        g0_idx = s0 - (center - t0_k)
        g1_idx = g0_idx + (s1 - s0)

        ola[s0:s1] += grain[g0_idx:g1_idx]
        w_sum[s0:s1] += win_k[g0_idx:g1_idx]

    voiced_exc = ola / np.maximum(w_sum, 0.20)
    voiced_rms = float(np.std(voiced_exc[:gap_len])) + 1e-12
    voiced_exc /= voiced_rms

    # Gentle interior aspiration noise prevents overly static periodicity while staying pure at edges
    interior_taper = np.sin(np.pi * u_grid) ** 2
    eff_v = v_weight * (1.0 - 0.12 * interior_taper)
    mixed_exc = eff_v * voiced_exc + np.sqrt(np.maximum(0.0, 1.0 - eff_v * eff_v)) * noise_exc
    return mixed_exc * rms_curve


def synthesize_reverse_tail(
    y_right: np.ndarray,
    sr: int,
    fade_len: int,
    T0_R: int,
    v_R: float,
    order: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Extrapolate backward from g1 using reverse-time Burg LPC for exact C0/C1 right anchoring."""
    if len(y_right) <= order + 4:
        return np.zeros(fade_len, dtype=np.float64)

    y_rev = y_right[::-1].copy()
    y_rev_pre = signal.lfilter([1.0, -PRE_EMPH], [1.0], y_rev)
    a_rev = burg_lpc(
        y_rev_pre[-min(len(y_rev_pre), max(order * 4, int(0.025 * sr))) :]
        * np.hanning(min(len(y_rev_pre), max(order * 4, int(0.025 * sr)))),
        order,
    )
    r_rev = signal.lfilter(a_rev, [1.0], y_rev_pre)

    if v_R > 0.35 and len(r_rev) >= T0_R + order:
        cyc = r_rev[-T0_R:]
        reps = (fade_len + len(cyc) - 1) // len(cyc)
        e_rev = np.tile(cyc, reps)[:fade_len]
    else:
        r_rms = float(np.std(r_rev[-min(len(r_rev), int(0.03 * sr)) :])) + 1e-9
        e_rev = rng.standard_normal(fade_len) * r_rms

    y_pre_buf = np.zeros(order + fade_len, dtype=np.float64)
    y_pre_buf[:order] = y_rev_pre[-order:]
    a_neg = -a_rev[1:][::-1]
    for n in range(fade_len):
        y_pre_buf[order + n] = e_rev[n] + float(np.dot(a_neg, y_pre_buf[n : n + order]))

    ext_rev, _ = signal.lfilter(
        [1.0], [1.0, -PRE_EMPH], y_pre_buf[order:], zi=[PRE_EMPH * float(y_rev[-1])]
    )
    return ext_rev[::-1].copy()


def smooth_active_envelope(mag: np.ndarray, active_mask: np.ndarray, sigma_bins: float = 6.0) -> np.ndarray:
    """Normalized Gaussian frequency smoothing restricted strictly to active speech bins."""
    radius = int(np.ceil(3.0 * sigma_bins))
    kx = np.arange(-radius, radius + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / sigma_bins) ** 2)
    ker /= np.sum(ker)
    num = np.convolve(mag * active_mask, ker, mode="same")
    den = np.convolve(active_mask, ker, mode="same") + 1e-12
    return np.where(active_mask > 0.5, num / den, mag)


def apply_spectral_matching(
    y: np.ndarray,
    s_init: np.ndarray,
    g0: int,
    g1: int,
    sr: int,
) -> np.ndarray:
    """Match smoothly interpolated active spectral envelope and enforce exact upper-band silence."""
    gap_len = g1 - g0
    pad = 2048
    n_fft = 1024
    hop = 256

    if g0 >= pad:
        left_pad = y[g0 - pad : g0]
    else:
        left_pad = np.pad(y[:g0], (pad - g0, 0))
    if len(y) - g1 >= pad:
        right_pad = y[g1 : g1 + pad]
    else:
        right_pad = np.pad(y[g1:], (0, pad - (len(y) - g1)))

    buf = np.concatenate([left_pad, s_init, right_pad])
    stft_mat = librosa.stft(buf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window="hann", center=False)
    n_bins, n_frames = stft_mat.shape

    # Measure active speech bandwidth and floor directly from 1 s surrounding context
    ctx_l = y[max(0, g0 - sr) : g0]
    ctx_r = y[g1 : min(len(y), g1 + sr)]
    ctx_specs = []
    if len(ctx_l) >= n_fft:
        ctx_specs.append(np.abs(librosa.stft(ctx_l, n_fft=n_fft, hop_length=hop, window="hann")))
    if len(ctx_r) >= n_fft:
        ctx_specs.append(np.abs(librosa.stft(ctx_r, n_fft=n_fft, hop_length=hop, window="hann")))

    if ctx_specs:
        s_ctx = np.concatenate(ctx_specs, axis=1)
        p95_bin = np.percentile(s_ctx, 95, axis=1)
    else:
        p95_bin = np.max(np.abs(stft_mat), axis=1)

    peak_spec = float(np.max(p95_bin)) + 1e-12
    active_mask = (p95_bin >= 3e-4 * peak_spec).astype(np.float64)
    if np.sum(active_mask) < 5:
        active_mask = np.ones(n_bins, dtype=np.float64)

    left_frames = [j for j in range(n_frames) if j * hop + n_fft <= pad]
    right_frames = [j for j in range(n_frames) if j * hop >= pad + gap_len]
    if not left_frames:
        left_frames = [0]
    if not right_frames:
        right_frames = [n_frames - 1]

    mag = np.abs(stft_mat)
    lw = np.arange(1, len(left_frames) + 1, dtype=np.float64)
    lw /= np.sum(lw)
    mag_L = mag[:, left_frames] @ lw

    rw = np.arange(len(right_frames), 0, -1, dtype=np.float64)
    rw /= np.sum(rw)
    mag_R = mag[:, right_frames] @ rw

    env_L = smooth_active_envelope(mag_L, active_mask, sigma_bins=6.0)
    env_R = smooth_active_envelope(mag_R, active_mask, sigma_bins=6.0)

    gain = np.ones_like(mag)
    for j in range(n_frames):
        f_start = j * hop
        f_end = f_start + n_fft
        if f_end <= pad or f_start >= pad + gap_len:
            continue

        center_j = f_start + n_fft // 2
        u_j = float(np.clip((center_j - pad) / max(1, gap_len), 0.0, 1.0))
        dist_in = min(center_j - pad, (pad + gap_len) - center_j)
        w_gap = float(np.sin(0.5 * np.pi * np.clip(dist_in / (n_fft // 2), 0.0, 1.0)) ** 2) if dist_in > 0 else 0.0

        env_target = np.exp((1.0 - u_j) * np.log(env_L + 1e-12) + u_j * np.log(env_R + 1e-12))
        env_cur = smooth_active_envelope(mag[:, j], active_mask, sigma_bins=6.0)
        g_active = np.clip(env_target / (env_cur + 1e-9), 0.15, 5.0)
        g_silent = np.minimum(1.0, (p95_bin + 1e-12) / (mag[:, j] + 1e-12))

        gain_j = np.where(active_mask > 0.5, 1.0 + w_gap * (g_active - 1.0), g_silent)
        gain[:, j] = gain_j

    buf_out = librosa.istft(
        stft_mat * gain, hop_length=hop, win_length=n_fft, window="hann", center=False, length=len(buf)
    )
    return buf_out[pad : pad + gap_len].copy()


def apply_boundary_bridge(s: np.ndarray, left_anchor: np.ndarray, right_anchor: np.ndarray) -> np.ndarray:
    """Enforce exact C0 + C1 continuity at g0 and g1 via overshoot-free 2.5 ms cosine bridges."""
    out = s.copy()
    gap_len = len(out)
    k = min(64, gap_len // 8)
    if k < 4:
        out[0] = left_anchor[0]
        out[-1] = right_anchor[-1]
        return out

    n = np.arange(k, dtype=np.float64)
    w = 0.5 * (1.0 + np.cos(np.pi * n / k))
    damp = np.exp(-np.maximum(0.0, n - 1.0) / max(1.0, k / 4.0))

    d0 = float(left_anchor[0] - out[0])
    d1 = float(left_anchor[1] - out[1])
    b_l = d1 / max(1e-6, float(w[1])) - d0
    corr_l = (d0 + b_l * n * damp) * w
    out[:k] += corr_l

    e0 = float(right_anchor[-1] - out[-1])
    e1 = float(right_anchor[-2] - out[-2])
    b_r = e1 / max(1e-6, float(w[1])) - e0
    corr_r = (e0 + b_r * n * damp) * w
    out[-k:] += corr_r[::-1]
    return out


def reconstruct_channel(y: np.ndarray, sr: int, g0: int, g1: int) -> np.ndarray:
    """Reconstruct ONLY y[g0:g1] for a single 1D channel."""
    gap_len = g1 - g0
    if gap_len <= 0:
        return np.empty(0, dtype=np.float64)

    ctx_len = int(0.25 * sr)
    y_L = y[max(0, g0 - ctx_len) : g0].astype(np.float64)
    y_R = y[g1 : min(len(y), g1 + ctx_len)].astype(np.float64)
    if len(y_L) <= LPC_ORDER + 4 or len(y_R) <= LPC_ORDER + 4:
        return np.zeros(gap_len, dtype=np.float64)

    y_L_pre = signal.lfilter([1.0, -PRE_EMPH], [1.0], y_L)
    y_R_pre = signal.lfilter([1.0, -PRE_EMPH], [1.0], y_R)

    lsf_L = estimate_boundary_lsf(y_L_pre, sr, LPC_ORDER, from_end=True)
    lsf_R = estimate_boundary_lsf(y_R_pre, sr, LPC_ORDER, from_end=False)
    a_L = lsf_to_lpc(lsf_L)
    a_R = lsf_to_lpc(lsf_R)

    r_L = signal.lfilter(a_L, [1.0], y_L_pre)
    r_R = signal.lfilter(a_R, [1.0], y_R_pre)

    f0_L, v_L = estimate_pitch_voicing(y_L, sr, from_end=True)
    f0_R, v_R = estimate_pitch_voicing(y_R, sr, from_end=False)
    T0_L = max(16, int(round(sr / f0_L)))
    T0_R = max(16, int(round(sr / f0_R)))

    # Locate boundary glottal peaks (m_L < 0, m_R >= gap_len)
    seg_L = r_L[max(0, len(r_L) - int(1.15 * T0_L)) :]
    sgn_L = 1.0 if float(np.max(seg_L)) >= abs(float(np.min(seg_L))) else -1.0
    seg_R = r_R[LPC_ORDER : min(len(r_R), LPC_ORDER + int(1.15 * T0_R))]
    sgn_R = 1.0 if (len(seg_R) == 0 or float(np.max(seg_R)) >= abs(float(np.min(seg_R)))) else -1.0
    sgn = sgn_L if v_L >= v_R else sgn_R

    m_L = -len(seg_L) + int(np.argmax(sgn * seg_L))
    if len(seg_R) > 0:
        m_R = gap_len + LPC_ORDER + int(np.argmax(sgn * seg_R))
    else:
        m_R = gap_len + T0_R // 2

    align_pad = min(len(y_R), int(0.025 * sr))
    total_len = gap_len + align_pad
    y_pre_init = y_L_pre[-LPC_ORDER:]
    y_init_sample = float(y_L[-1])
    rng = np.random.default_rng(42)

    exc = build_residual_excitation(
        total_len, gap_len, r_L, r_R, T0_L, T0_R, v_L, v_R, m_L, m_R, LPC_ORDER, rng
    )
    s_fwd = synthesize_direct_form1(exc, lsf_L, lsf_R, gap_len, y_pre_init, y_init_sample)

    # Fine-tune right-boundary pitch-mark target by maximizing waveform correlation at g1
    if v_R > 0.35 and align_pad >= max(64, T0_R // 2):
        max_shift = min(T0_R // 3, int(0.005 * sr))
        align_len = align_pad - max_shift
        if align_len >= 64:
            target_seg = y_R[:align_len]
            t_norm = float(np.linalg.norm(target_seg)) + 1e-12
            corr0 = float(np.dot(s_fwd[gap_len : gap_len + align_len], target_seg)) / (
                (float(np.linalg.norm(s_fwd[gap_len : gap_len + align_len])) + 1e-12) * t_norm
            )
            best_lag = 0
            best_corr = corr0
            for lag in range(-max_shift, max_shift + 1):
                cand = s_fwd[gap_len + lag : gap_len + lag + align_len]
                c = float(np.dot(cand, target_seg)) / ((float(np.linalg.norm(cand)) + 1e-12) * t_norm)
                if c > best_corr:
                    best_corr = c
                    best_lag = lag
            if best_lag != 0 and best_corr > corr0 + 0.04 and best_corr > 0.35 and (m_R - best_lag) > m_L + 4:
                rng = np.random.default_rng(42)
                exc = build_residual_excitation(
                    total_len, gap_len, r_L, r_R, T0_L, T0_R, v_L, v_R, m_L, m_R - best_lag, LPC_ORDER, rng
                )
                s_fwd = synthesize_direct_form1(exc, lsf_L, lsf_R, gap_len, y_pre_init, y_init_sample)

    fade_r = min(gap_len // 3, int(0.020 * sr))
    s_bwd_tail = synthesize_reverse_tail(y_R, sr, fade_r, T0_R, v_R, LPC_ORDER, np.random.default_rng(99))

    s_init = s_fwd[:gap_len].copy()
    if fade_r >= 4:
        a_seg = s_init[gap_len - fade_r : gap_len]
        b_seg = s_bwd_tail
        rho = float(np.dot(a_seg, b_seg)) / ((float(np.linalg.norm(a_seg)) * float(np.linalg.norm(b_seg))) + 1e-12)
        rho = float(np.clip(rho, 0.0, 1.0))
        alpha = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_r, dtype=np.float64) / max(1, fade_r - 1)))
        norm = np.sqrt((1.0 - alpha) ** 2 + alpha ** 2 + 2.0 * rho * (1.0 - alpha) * alpha)
        s_init[gap_len - fade_r : gap_len] = ((1.0 - alpha) * a_seg + alpha * b_seg) / np.maximum(norm, 1e-12)

    left_anchor = s_fwd[:2].copy()
    right_anchor = s_bwd_tail[-2:].copy() if len(s_bwd_tail) >= 2 else s_init[-2:].copy()

    s_shaped = apply_spectral_matching(y, s_init, g0, g1, sr)
    s_final = apply_boundary_bridge(s_shaped, left_anchor, right_anchor)

    # Gentle soft limiting strictly inside the gap to avoid PCM_16 clipping
    peak = float(np.max(np.abs(s_final))) if len(s_final) > 0 else 0.0
    if peak > 0.98:
        s_final = 0.98 * np.tanh(s_final / 0.98)
    return np.clip(s_final, -0.9999, 0.9999)


def detect_gap_bounds(y: np.ndarray, sr: int) -> tuple[int, int]:
    """Locate the exact zeroed sample range within [1.835, 2.185] s without touching outside audio."""
    n_samples = len(y)
    nom_floor = max(0, int(np.floor(GAP_START_SEC * sr)))
    nom_ceil = min(n_samples, int(np.ceil(GAP_END_SEC * sr)))
    nom_round0 = max(0, min(n_samples, int(round(GAP_START_SEC * sr))))
    nom_round1 = max(0, min(n_samples, int(round(GAP_END_SEC * sr))))

    mono_abs = np.abs(y) if y.ndim == 1 else np.max(np.abs(y), axis=1)
    mid = (nom_floor + nom_ceil) // 2
    if nom_floor < mid < nom_ceil and mono_abs[mid] <= 1e-6:
        g0 = mid
        while g0 > nom_floor and mono_abs[g0 - 1] <= 1e-6:
            g0 -= 1
        g1 = mid + 1
        while g1 < nom_ceil and mono_abs[g1] <= 1e-6:
            g1 += 1
        if (g1 - g0) >= int(0.8 * max(1, nom_ceil - nom_floor)):
            return g0, g1

    return nom_round0, nom_round1


def main() -> None:
    if len(sys.argv) != 3:
        sys.stderr.write(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>\n")
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    info = sf.info(in_wav)
    y_float, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    g0, g1 = detect_gap_bounds(y_float, sr)

    if y_float.ndim == 1:
        gap_rec = reconstruct_channel(y_float, sr, g0, g1)
    else:
        gap_rec = np.column_stack(
            [reconstruct_channel(y_float[:, ch], sr, g0, g1) for ch in range(y_float.shape[1])]
        )

    if info.subtype == "PCM_16":
        y_i16, _ = sf.read(in_wav, dtype="int16", always_2d=False)
        out_i16 = y_i16.copy()
        gap_i16 = np.clip(np.round(gap_rec * 32768.0), -32768, 32767).astype(np.int16)
        out_i16[g0:g1] = gap_i16
        sf.write(out_wav, out_i16, sr, subtype="PCM_16")
    else:
        out_float = y_float.copy()
        out_float[g0:g1] = gap_rec
        sf.write(out_wav, out_float, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
