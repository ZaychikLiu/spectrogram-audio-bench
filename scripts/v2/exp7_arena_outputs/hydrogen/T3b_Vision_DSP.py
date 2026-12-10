import sys
import numpy as np
import scipy.signal
import librosa
import soundfile as sf

GAP_START_SEC = 1.835
GAP_END_SEC = 2.185


def estimate_f0_and_voicing(seg: np.ndarray, sr: int) -> tuple[float, bool]:
    """Estimate fundamental frequency (Hz) and voicing flag from a short speech segment."""
    if len(seg) < 64 or float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
        return 0.0, False

    yin_flen = max(2048, int(2 ** np.ceil(np.log2(3.0 * sr / 65.0))))
    pad_seg = seg if len(seg) >= yin_flen else np.pad(seg, (0, yin_flen - len(seg)))
    f0_frames = librosa.yin(
        pad_seg,
        fmin=65.0,
        fmax=400.0,
        sr=sr,
        frame_length=yin_flen,
        hop_length=128,
    )
    f0 = float(np.median(f0_frames))
    if not np.isfinite(f0) or f0 <= 0.0:
        return 0.0, False

    # Validate periodicity via normalized autocorrelation near the YIN lag
    ac_len = min(len(seg), int(round(0.05 * sr)))
    s = seg[-ac_len:] - np.mean(seg[-ac_len:])
    lag = int(round(sr / f0))
    best_r = 0.0
    for d in range(max(1, lag - 2), min(ac_len // 2, lag + 3)):
        a = s[:-d]
        b = s[d:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom > 1e-12:
            best_r = max(best_r, float(np.dot(a, b) / denom))

    return f0, (best_r > 0.35)


def split_env_fine(mag: np.ndarray, sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """Separate log-magnitude spectrum into smooth cepstral envelope and harmonic fine structure."""
    eps = 1e-7
    log_mag = np.log(mag + eps)
    ceps = np.fft.irfft(log_mag, n=n_fft)

    q_cut = max(8, int(round(0.0015 * sr)))
    q_half = max(4, q_cut // 2)
    q_cut = min(q_cut, n_fft // 2 - 1)
    q_half = min(q_half, q_cut - 1)

    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[:q_half] = 1.0
    taper = 0.5 * (1.0 + np.cos(np.pi * np.arange(q_cut - q_half) / (q_cut - q_half)))
    lifter[q_half:q_cut] = taper
    lifter[n_fft - q_cut + 1 : n_fft - q_half + 1] = taper[::-1]
    lifter[n_fft - q_half + 1 :] = 1.0

    log_env = np.fft.rfft(ceps * lifter, n=n_fft).real
    fine = log_mag - log_env
    return log_env, fine


def lpc_extrapolate(seg: np.ndarray, n_out: int, forward: bool = True, order: int = 24) -> np.ndarray:
    """Predict n_out samples forward (or backward) from seg using stabilized LPC."""
    if n_out <= 0:
        return np.zeros(0, dtype=np.float64)
    work = seg if forward else seg[::-1]
    if len(work) < order + 2 or float(np.max(np.abs(work))) < 1e-8:
        return np.zeros(n_out, dtype=np.float64)

    p = min(order, len(work) // 4)
    rng = np.random.default_rng(42)
    jitter = work + 1e-7 * float(np.std(work)) * rng.standard_normal(len(work))
    try:
        a = librosa.lpc(jitter, order=p)
    except Exception:
        return np.zeros(n_out, dtype=np.float64)

    if not np.all(np.isfinite(a)):
        return np.zeros(n_out, dtype=np.float64)

    # Mild bandwidth expansion ensures all poles stay strictly inside the unit circle
    a_stab = a * (0.994 ** np.arange(len(a)))
    coeffs = -a_stab[1:]

    buf = np.zeros(p + n_out, dtype=np.float64)
    buf[:p] = work[-p:]
    for i in range(n_out):
        buf[p + i] = float(np.dot(coeffs, buf[p + i - 1 : i - 1 : -1] if i > 0 else buf[p - 1 :: -1]))
    out = buf[p:]
    return out if forward else out[::-1]


def synthesize_harmonic_init(
    left_ctx: np.ndarray,
    right_ctx: np.ndarray,
    M_target: np.ndarray,
    gap_frames: np.ndarray,
    frame_pos: np.ndarray,
    ctx_left: int,
    L_gap: int,
    sr: int,
    n_fft: int,
    win_sum: float,
    f0_l: float,
    voiced_l: bool,
    f0_r: float,
    voiced_r: bool,
) -> np.ndarray:
    """Synthesize a phase-continuous harmonic signal across the gap anchored at boundaries."""
    if not (voiced_l or voiced_r):
        return np.zeros(L_gap, dtype=np.float64)

    f0_start = f0_l if voiced_l else f0_r
    f0_end = f0_r if voiced_r else f0_l
    f0_inst = np.linspace(f0_start, f0_end, L_gap, dtype=np.float64)

    # Measure initial harmonic phases at sample g0 from the tail of left_ctx
    W_p = min(len(left_ctx), max(64, int(round(2.0 * sr / f0_start))))
    n_rel = np.arange(-W_p, 0, dtype=np.float64)
    tail_win = left_ctx[-W_p:] * np.hanning(W_p)

    # Sample-to-gap-frame coordinate mapping for amplitude lookup
    gap_centers = frame_pos[gap_frames] - ctx_left
    sample_idx = np.arange(L_gap, dtype=np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    df = freqs[1] - freqs[0]

    max_f0 = max(f0_start, f0_end)
    h_max = min(60, int(4500.0 / max(max_f0, 65.0)))
    x_harm = np.zeros(L_gap, dtype=np.float64)

    cum_phase_base = 2.0 * np.pi * np.cumsum(f0_inst / sr)
    # Taper harmonic amplitude if one side is unvoiced
    v_weight = np.ones(L_gap, dtype=np.float64)
    if voiced_l and not voiced_r:
        v_weight = np.linspace(1.0, 0.25, L_gap)
    elif voiced_r and not voiced_l:
        v_weight = np.linspace(0.25, 1.0, L_gap)

    for h in range(1, h_max + 1):
        f_h_0 = h * f0_start
        if voiced_l:
            c_h = np.sum(tail_win * np.exp(-1j * 2.0 * np.pi * (f_h_0 / sr) * n_rel))
            phi0 = float(np.angle(c_h))
        else:
            phi0 = 0.0

        # Look up interpolated harmonic bin magnitude across gap frames
        f_h_frames = h * np.interp(gap_centers, sample_idx, f0_inst)
        bin_idx = np.clip(np.round(f_h_frames / df).astype(int), 0, len(freqs) - 1)
        frame_mags = M_target[bin_idx, np.arange(len(gap_frames))]
        amp_sample = np.interp(sample_idx, gap_centers, frame_mags) * (2.0 / win_sum) * v_weight
        x_harm += amp_sample * np.cos(phi0 + h * cum_phase_base)

    return x_harm


def inpaint_channel(y: np.ndarray, sr: int, g0: int, g1: int) -> np.ndarray:
    """Reconstruct [g0, g1] of a 1D float64 audio channel with sample-accurate exterior."""
    L_gap = g1 - g0
    if L_gap <= 0:
        return y.copy()

    n_fft = max(512, int(2 ** np.round(np.log2(0.046 * sr))))
    hop_length = max(64, n_fft // 8)
    win_length = n_fft
    win = scipy.signal.get_window("hann", win_length, fftbins=True)
    win_sum = float(np.sum(win))

    ctx_sec = 0.25
    ctx_left = min(g0, int(round(ctx_sec * sr)))
    ctx_right = min(len(y) - g1, int(round(ctx_sec * sr)))
    left_ctx = y[g0 - ctx_left : g0].astype(np.float64, copy=False)
    right_ctx = y[g1 : g1 + ctx_right].astype(np.float64, copy=False)

    buf = np.concatenate([left_ctx, np.zeros(L_gap, dtype=np.float64), right_ctx])
    S_clean = librosa.stft(
        buf,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
    )

    frame_pos = np.arange(S_clean.shape[1]) * hop_length
    half_win = win_length // 2
    left_frames = np.where(frame_pos + half_win <= ctx_left)[0]
    right_frames = np.where(frame_pos - half_win >= ctx_left + L_gap)[0]
    if len(left_frames) == 0:
        left_frames = np.array([0])
    if len(right_frames) == 0:
        right_frames = np.array([S_clean.shape[1] - 1])

    m_left_end = int(left_frames[-1])
    m_right_start = int(right_frames[0])
    gap_frames = np.arange(m_left_end + 1, m_right_start)

    if len(gap_frames) > 0:
        n_avg_l = min(3, len(left_frames))
        n_avg_r = min(3, len(right_frames))
        mag_l_rms = np.sqrt(np.mean(np.abs(S_clean[:, left_frames[-n_avg_l:]]) ** 2, axis=1))
        mag_r_rms = np.sqrt(np.mean(np.abs(S_clean[:, right_frames[:n_avg_r]]) ** 2, axis=1))
        mag_l = 0.6 * np.abs(S_clean[:, m_left_end]) + 0.4 * mag_l_rms
        mag_r = 0.6 * np.abs(S_clean[:, m_right_start]) + 0.4 * mag_r_rms

        env_l, fine_l = split_env_fine(mag_l, sr, n_fft)
        env_r, fine_r = split_env_fine(mag_r, sr, n_fft)

        f0_win = min(len(left_ctx), max(2048, int(round(0.12 * sr))))
        f0_l, voiced_l = estimate_f0_and_voicing(left_ctx[-f0_win:], sr)
        f0_win_r = min(len(right_ctx), max(2048, int(round(0.12 * sr))))
        f0_r, voiced_r = estimate_f0_and_voicing(right_ctx[:f0_win_r], sr)

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        w_harm_freq = np.zeros_like(freqs)
        w_harm_freq[freqs <= 3500.0] = 1.0
        trans_mask = (freqs > 3500.0) & (freqs < 5000.0)
        w_harm_freq[trans_mask] = 0.5 * (
            1.0 + np.cos(np.pi * (freqs[trans_mask] - 3500.0) / 1500.0)
        )

        M_target = np.zeros((S_clean.shape[0], len(gap_frames)), dtype=np.float64)
        denom = float(m_right_start - m_left_end)
        for i, m in enumerate(gap_frames):
            a = (m - m_left_end) / denom
            log_env_m = (1.0 - a) * env_l + a * env_r
            if voiced_l and voiced_r:
                f0_m = (1.0 - a) * f0_l + a * f0_r
                fine_lw = np.interp(freqs * (f0_l / f0_m), freqs, fine_l, left=fine_l[0], right=fine_l[-1])
                fine_rw = np.interp(freqs * (f0_r / f0_m), freqs, fine_r, left=fine_r[0], right=fine_r[-1])
                fine_w = (1.0 - a) * fine_lw + a * fine_rw
                fine_u = (1.0 - a) * fine_l + a * fine_r
                fine_m = w_harm_freq * fine_w + (1.0 - w_harm_freq) * fine_u
            else:
                fine_m = (1.0 - a) * fine_l + a * fine_r
            M_target[:, i] = np.maximum(np.exp(log_env_m + fine_m) - 1e-7, 0.0)

        # Cap interpolated magnitude to avoid any spectral overshoot
        mag_cap = max(float(np.max(mag_l)), float(np.max(mag_r)), 1e-8) * 1.2
        M_target = np.minimum(M_target, mag_cap)

        # Phase-coherent harmonic + shaped stochastic residual initialization
        x_harm = synthesize_harmonic_init(
            left_ctx,
            right_ctx,
            M_target,
            gap_frames,
            frame_pos,
            ctx_left,
            L_gap,
            sr,
            n_fft,
            win_sum,
            f0_l,
            voiced_l,
            f0_r,
            voiced_r,
        )

        harm_buf = np.concatenate([left_ctx, x_harm, right_ctx])
        S_harm = librosa.stft(
            harm_buf, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window="hann", center=True
        )
        M_res = np.sqrt(np.maximum(M_target ** 2 - np.abs(S_harm[:, gap_frames]) ** 2, 0.0))

        rng = np.random.default_rng(0)
        noise_buf = np.concatenate([left_ctx, rng.standard_normal(L_gap), right_ctx])
        S_noise = librosa.stft(
            noise_buf, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window="hann", center=True
        )
        S_noise_shaped = S_noise.copy()
        S_noise_shaped[:, gap_frames] = M_res * np.exp(1j * np.angle(S_noise[:, gap_frames]))
        noise_shaped = librosa.istft(
            S_noise_shaped, hop_length=hop_length, win_length=win_length, window="hann", center=True, length=len(buf)
        )

        buf_cur = np.concatenate([left_ctx, x_harm + noise_shaped[ctx_left : ctx_left + L_gap], right_ctx])

        # Boundary-constrained Fast Griffin-Lim followed by standard GL settling
        prev_S = S_clean[:, gap_frames].copy()
        n_fast, n_settle = 60, 10
        for it in range(n_fast + n_settle):
            alpha = 0.99 if it < n_fast else 0.0
            S_cur = librosa.stft(
                buf_cur, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window="hann", center=True
            )
            S_upd = M_target * np.exp(1j * np.angle(S_cur[:, gap_frames]))
            S_mom = S_cur.copy()
            if alpha > 0.0:
                S_mom[:, gap_frames] = S_upd + alpha * (S_upd - prev_S)
            else:
                S_mom[:, gap_frames] = S_upd
            prev_S = S_upd
            buf_cur = librosa.istft(
                S_mom, hop_length=hop_length, win_length=win_length, window="hann", center=True, length=len(buf)
            )
            buf_cur[:ctx_left] = left_ctx
            buf_cur[ctx_left + L_gap :] = right_ctx

        x_gap = buf_cur[ctx_left : ctx_left + L_gap].copy()
    else:
        x_gap = np.zeros(L_gap, dtype=np.float64)

    # Smooth 12 ms LPC-anchored boundary crossfade inside [g0, g1] for zero-click continuity
    L_cf = min(L_gap // 3, int(round(0.012 * sr)))
    if L_cf >= 8:
        lpc_win = int(round(0.030 * sr))
        if len(left_ctx) >= 32:
            lpc_fwd = lpc_extrapolate(left_ctx[-min(len(left_ctx), lpc_win) :], L_cf, forward=True)
            w_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, L_cf)))
            x_gap[:L_cf] = (1.0 - w_in) * lpc_fwd + w_in * x_gap[:L_cf]
        if len(right_ctx) >= 32:
            lpc_bwd = lpc_extrapolate(right_ctx[: min(len(right_ctx), lpc_win)], L_cf, forward=False)
            w_out = 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, L_cf)))
            x_gap[-L_cf:] = (1.0 - w_out) * lpc_bwd + w_out * x_gap[-L_cf:]

    out = y.copy()
    out[g0:g1] = x_gap
    return out


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    info = sf.info(in_wav)
    is_pcm16 = info.subtype == "PCM_16"

    if is_pcm16:
        raw_i16, sr = sf.read(in_wav, dtype="int16", always_2d=False)
        y_float = raw_i16.astype(np.float64) / 32768.0
    else:
        y_float, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    n_samples = y_float.shape[0]
    g0 = max(0, min(n_samples, int(round(GAP_START_SEC * sr))))
    g1 = max(g0, min(n_samples, int(round(GAP_END_SEC * sr))))

    if y_float.ndim == 1:
        y_rec = inpaint_channel(y_float, sr, g0, g1)
    else:
        y_rec = np.column_stack(
            [inpaint_channel(y_float[:, c], sr, g0, g1) for c in range(y_float.shape[1])]
        )

    if is_pcm16:
        out_i16 = raw_i16.copy()
        gap_i16 = np.clip(np.rint(y_rec[g0:g1] * 32768.0), -32768, 32767).astype(np.int16)
        out_i16[g0:g1] = gap_i16
        sf.write(out_wav, out_i16, sr, subtype="PCM_16")
    else:
        sf.write(out_wav, np.clip(y_rec, -1.0, 1.0 - 1.0 / 32768.0), sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
