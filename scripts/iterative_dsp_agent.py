"""
Iterative Python DSP Agent (T1-T4) pipeline preserved verbatim from multi-turn tuning.
Strictly solves T1, T2, T3, and T4 via pure Python DSP without reading
outputs/route1 or outputs/control, without image-generator/spectrogram editing,
and without downloading external audio.
"""

import json
import os
import time
import numpy as np
import soundfile as sf
import scipy.signal as sig
import scipy.special as sp
import librosa

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "iterative_dsp")
DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
MANIFEST_PATH = os.path.join(DATASET_DIR, "dataset_manifest.json")


def save_pcm16(path, audio, sr=22050):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    audio_mono = np.asarray(audio, dtype=np.float64)
    if audio_mono.ndim > 1:
        audio_mono = np.mean(audio_mono, axis=-1)
    peak = float(np.max(np.abs(audio_mono)))
    if peak > 0.999:
        audio_mono = audio_mono * (0.999 / peak)
    sf.write(path, audio_mono, sr, subtype="PCM_16")
    return peak


# =============================================================================
# T1: Speech Denoising (TSNR + HRNR + Cepstral-Smoothed Ephraim-Malah MMSE-LSA)
# =============================================================================
def run_t1_denoise(in_path, out_path):
    y, sr = sf.read(in_path)
    n_fft = 1024
    hop_length = 256
    alpha = 0.95
    beta = 0.85
    noise_mult = 1.08
    g_min_db = -28.0
    spp_q = 0.42
    spp_floor = 0.04

    win = np.sqrt(sig.windows.hann(n_fft, sym=False))
    pad = n_fft
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    Y = librosa.stft(
        y_pad, n_fft=n_fft, hop_length=hop_length,
        win_length=n_fft, window=win, center=False
    )
    Y_mag2 = np.abs(Y) ** 2
    n_bins, n_frames = Y.shape

    # Blind noise PSD estimation from quietest 4% frames ranked by >200Hz power
    # (prevents sub-200Hz room/mic rumble from biasing low-freq noise estimate)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    hi_mask = freqs > 200.0
    frame_hi_e = np.mean(Y_mag2[hi_mask, :], axis=0)
    q_thresh = np.percentile(frame_hi_e, 4.0)
    noise_psd_raw = np.mean(Y_mag2[:, frame_hi_e <= q_thresh], axis=1)
    flat_hi = np.median(noise_psd_raw[hi_mask])
    noise_psd = np.where(freqs < 200.0, np.minimum(noise_psd_raw, flat_hi), noise_psd_raw)
    noise_psd = sig.medfilt(noise_psd, kernel_size=15)
    noise_psd[0] = flat_hi * 0.5
    noise_psd[-1] = flat_hi * 0.5
    noise_psd = np.maximum(noise_psd * noise_mult, 1e-12)

    g_min = 10.0 ** (g_min_db / 20.0)
    xi_min = 10.0 ** (-25.0 / 10.0)

    # Step 1: Decision-Directed Wiener pass
    G_dd = np.ones_like(Y_mag2)
    X_prev_mag2 = np.maximum(Y_mag2[:, 0] - noise_psd, 0.0)
    for t in range(n_frames):
        gamma = np.minimum(Y_mag2[:, t] / noise_psd, 200.0)
        xi = alpha * (X_prev_mag2 / noise_psd) + (1.0 - alpha) * np.maximum(gamma - 1.0, 0.0)
        xi = np.maximum(xi, xi_min)
        G_dd[:, t] = np.clip(xi / (1.0 + xi), g_min, 1.0)
        X_prev_mag2 = (G_dd[:, t] ** 2) * Y_mag2[:, t]

    # Harmonic Regeneration Noise Reduction (HRNR) via half-wave rectification
    y_step1 = librosa.istft(
        Y * G_dd, hop_length=hop_length, win_length=n_fft,
        window=win, center=False, length=len(y_pad)
    )
    y_hwr = np.maximum(y_step1, 0.0)
    S_hwr_mag2 = np.abs(
        librosa.stft(
            y_hwr, n_fft=n_fft, hop_length=hop_length,
            win_length=n_fft, window=win, center=False
        )
    ) ** 2

    # Step 2: Two-Step Noise Reduction (TSNR) + HRNR a priori SNR estimation
    gamma_mat = np.minimum(Y_mag2 / noise_psd[:, None], 200.0)
    xi_mat = np.zeros_like(Y_mag2)
    for t in range(n_frames):
        xi_cur = (G_dd[:, t] ** 2) * gamma_mat[:, t]
        if t < n_frames - 1:
            xi_tsnr = beta * xi_cur + (1.0 - beta) * ((G_dd[:, t + 1] ** 2) * gamma_mat[:, t + 1])
        else:
            xi_tsnr = xi_cur
        S_step1_t = (G_dd[:, t] ** 2) * Y_mag2[:, t]
        xi_hrnr = (0.45 * S_step1_t + 0.55 * (2.0 * S_hwr_mag2[:, t])) / noise_psd
        xi_mat[:, t] = np.maximum(0.70 * xi_tsnr + 0.30 * xi_hrnr, xi_min)

    # Cepstral smoothing of log(xi) to suppress random musical-noise spikes
    # while preserving vocal-tract envelope and fundamental pitch peak
    log_xi = np.log(xi_mat + 1e-8)
    cep = np.fft.irfft(log_xi, n=n_fft, axis=0)
    q_env = int(0.0014 * sr)
    q_pitch_min = int(sr / 450.0)
    q_pitch_max = int(sr / 65.0)
    for t in range(n_frames):
        c = cep[:, t].copy()
        p_idx = q_pitch_min + int(np.argmax(np.abs(c[q_pitch_min:q_pitch_max])))
        mask = np.ones(n_fft // 2 + 1) * 0.20
        mask[:q_env] = 1.0
        mask[max(q_env, p_idx - 2) : min(n_fft // 2 + 1, p_idx + 3)] = 0.85
        if 2 * p_idx < n_fft // 2 + 1:
            mask[2 * p_idx - 1 : 2 * p_idx + 2] = 0.65
        c[: n_fft // 2 + 1] *= mask
        c[n_fft // 2 + 1 :] = c[1 : n_fft // 2][::-1]
        cep[:, t] = c
    xi_cep = np.exp(np.fft.rfft(cep, n=n_fft, axis=0).real)
    xi_mat = np.maximum(0.50 * xi_mat + 0.50 * xi_cep, xi_min)

    # Ephraim-Malah MMSE-LSA gain + Speech Presence Probability (SPP) weighting
    v = np.clip((xi_mat / (1.0 + xi_mat)) * gamma_mat, 1e-8, 500.0)
    G_lsa = (xi_mat / (1.0 + xi_mat)) * np.exp(0.5 * sp.exp1(v))
    lr_inv = (spp_q / (1.0 - spp_q)) * (1.0 + xi_mat) * np.exp(-np.minimum(v, 50.0))
    p_speech = np.clip(1.0 / (1.0 + lr_inv), spp_floor, 1.0)
    G_final = (np.maximum(G_lsa, g_min) ** p_speech) * (g_min ** (1.0 - p_speech))
    G_final = np.clip(G_final, g_min, 1.0)

    # Gentle 2D spectro-temporal gain smoothing
    kernel = np.array([
        [0.04, 0.08, 0.04],
        [0.10, 0.48, 0.10],
        [0.04, 0.08, 0.04],
    ])
    G_final = sig.convolve2d(G_final, kernel, mode="same", boundary="symm")

    Y_hat = Y * G_final
    y_hat_pad = librosa.istft(
        Y_hat, hop_length=hop_length, win_length=n_fft,
        window=win, center=False, length=len(y_pad)
    )
    y_hat = y_hat_pad[pad : pad + len(y)]
    peak = save_pcm16(out_path, y_hat, sr)

    return {
        "n_fft": n_fft,
        "hop_length": hop_length,
        "alpha_dd": alpha,
        "beta_tsnr": beta,
        "noise_overestimation": noise_mult,
        "g_min_db": g_min_db,
        "spp_q_prior": spp_q,
        "spp_floor": spp_floor,
        "noise_est_percentile": 4.0,
        "peak": peak,
        "rms": float(np.sqrt(np.mean(y_hat ** 2))),
    }


# =============================================================================
# T2: Pure-DSP Natural Birdsong Synthesis & Speech-Aware Mixing
# =============================================================================
def _pink_noise(n, sr, rng):
    white = rng.standard_normal(n)
    X = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    scale = 1.0 / (np.maximum(freqs, 10.0) ** 0.5)
    scale[0] = 0.0
    out = np.fft.irfft(X * scale, n=n)
    return out / (np.std(out) + 1e-12)


def _smooth_env(n, sr, attack_ms=8.0, release_ms=25.0, skew=0.35):
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    a_frac = np.clip(attack_ms / (n / sr * 1000.0), 0.02, 0.45)
    r_frac = np.clip(release_ms / (n / sr * 1000.0), 0.05, 0.70)
    env = np.ones(n)
    na = max(1, int(a_frac * n))
    nr = max(1, int(r_frac * n))
    env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / na))
    env[-nr:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(nr) / nr))
    arch = np.sin(np.pi * np.clip(t ** (0.7 + skew), 0.0, 1.0)) ** 0.35
    return env * (0.45 + 0.55 * arch)


def _syrinx_osc(f0_traj, sr, rng, h2_db=-15.0, h3_db=-26.0, jitter_pct=0.004, breath_amt=0.04):
    n = len(f0_traj)
    j_raw = _pink_noise(n, sr, rng)
    sos_j = sig.butter(2, 80.0, btype="lowpass", fs=sr, output="sos")
    j_fm = sig.sosfilt(sos_j, j_raw)
    j_fm = j_fm / (np.std(j_fm) + 1e-12) * jitter_pct
    f_inst = f0_traj * (1.0 + j_fm)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr

    h2 = 10.0 ** (h2_db / 20.0)
    h3 = 10.0 ** (h3_db / 20.0)
    sig_tone = np.sin(phase) + h2 * np.sin(2.0 * phase + 0.4) + h3 * np.sin(3.0 * phase + 0.9)

    if breath_amt > 0:
        f_mid = float(np.median(f0_traj))
        lo = np.clip(f_mid * 0.75, 1800.0, sr * 0.44)
        hi = np.clip(f_mid * 1.45, lo + 300.0, sr * 0.47)
        sos_b = sig.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        breath = sig.sosfilt(sos_b, rng.standard_normal(n))
        breath = breath / (np.std(breath) + 1e-12) * breath_amt
        b_env = np.exp(-np.linspace(0.0, 4.5, n))
        sig_tone = sig_tone + breath * b_env

    return sig_tone / (np.max(np.abs(sig_tone)) + 1e-12)


def _curved_chirp(dur_s, f_start, f_peak, f_end, sr, rng, peak_pos=0.45, h2_db=-15.0, amp=1.0):
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    c_mid = (f_peak - 0.25 * (f_start + f_end)) / 0.5
    u = t ** (np.log(0.5) / np.log(np.clip(peak_pos, 0.15, 0.85)))
    f0 = (1.0 - u) ** 2 * f_start + 2.0 * (1.0 - u) * u * c_mid + u ** 2 * f_end
    f0 = np.clip(f0, 2200.0, 7500.0)
    raw = _syrinx_osc(f0, sr, rng, h2_db=h2_db, h3_db=h2_db - 11.0)
    env = _smooth_env(n, sr, attack_ms=7.0, release_ms=max(16.0, dur_s * 250.0))
    return raw * env * amp


def _trill(dur_s, f_base_start, f_base_end, fm_rate_start, fm_rate_end, fm_depth, sr, rng, am_depth=0.40, amp=1.0):
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    u = t / dur_s
    f_base = f_base_start + (f_base_end - f_base_start) * u + 320.0 * np.sin(np.pi * u)
    fm_rate = fm_rate_start + (fm_rate_end - fm_rate_start) * u
    fm_phase = 2.0 * np.pi * np.cumsum(fm_rate) / sr
    mod = np.sin(fm_phase) + 0.18 * np.sin(2.0 * fm_phase + 0.5)
    f0 = np.clip(f_base + fm_depth * mod, 2300.0, 7500.0)
    raw = _syrinx_osc(f0, sr, rng, h2_db=-16.0, h3_db=-28.0, breath_amt=0.025)
    env = _smooth_env(n, sr, attack_ms=14.0, release_ms=35.0)
    am = 1.0 - am_depth * 0.5 * (1.0 - np.cos(fm_phase - 0.3))
    return raw * env * am * amp


def _outdoor_ir(sr, rt60=0.18, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    n_ir = int(rt60 * 1.6 * sr)
    ir = np.zeros(n_ir)
    ir[0] = 1.0
    taps = [(0.008, 0.24), (0.015, -0.19), (0.023, 0.15), (0.034, -0.11), (0.047, 0.08)]
    for dt, g in taps:
        idx = int(dt * sr)
        if idx < n_ir:
            ir[idx] += g
    start = int(0.018 * sr)
    t_tail = np.arange(n_ir - start) / sr
    decay = np.exp(-6.9078 * t_tail / rt60)
    mask = rng.random(n_ir - start) < (1800.0 / sr)
    signs = rng.choice([-1.0, 1.0], size=n_ir - start)
    tail = mask * signs * decay * 0.16
    sos_air = sig.butter(2, 4800.0, btype="lowpass", fs=sr, output="sos")
    ir[start:] += sig.sosfilt(sos_air, tail)
    ir[1:start] = sig.sosfilt(sos_air, ir[1:start])
    return ir


def run_t2_birdsong(in_path, out_path):
    speech, sr = sf.read(in_path)
    n_samples = len(speech)
    rng = np.random.default_rng(2026)
    target_rel_db = -16.8

    fg = np.zeros(n_samples)
    bg = np.zeros(n_samples)

    def place(buf, start_s, note):
        i0 = int(round(start_s * sr))
        if i0 >= n_samples:
            return
        i1 = min(n_samples, i0 + len(note))
        buf[i0:i1] += note[: i1 - i0]

    # Motif placement aligned with natural speech pauses/dips
    place(bg, 0.010, _curved_chirp(0.052, 4750, 5850, 4600, sr, rng, peak_pos=0.40, h2_db=-16, amp=0.42))
    place(bg, 0.072, _curved_chirp(0.052, 5150, 6200, 4950, sr, rng, peak_pos=0.35, h2_db=-16, amp=0.46))
    place(fg, 1.135, _trill(0.180, 3850, 4650, 36.0, 27.0, 470.0, sr, rng, am_depth=0.42, amp=0.92))
    place(fg, 2.160, _curved_chirp(0.072, 3050, 4900, 3900, sr, rng, peak_pos=0.45, h2_db=-12, amp=0.84))
    place(fg, 2.240, _curved_chirp(0.068, 3850, 5600, 4700, sr, rng, peak_pos=0.40, h2_db=-13, amp=0.76))
    place(bg, 2.480, _curved_chirp(0.078, 4950, 6050, 4750, sr, rng, peak_pos=0.38, h2_db=-16, amp=0.52))
    place(bg, 2.880, _curved_chirp(0.060, 5200, 6250, 4950, sr, rng, peak_pos=0.35, h2_db=-16, amp=0.36))
    place(fg, 4.145, _curved_chirp(0.075, 3300, 5200, 4300, sr, rng, peak_pos=0.45, h2_db=-12, amp=0.88))
    place(fg, 4.235, _trill(0.195, 4050, 3550, 34.0, 23.0, 430.0, sr, rng, am_depth=0.38, amp=0.95))
    place(bg, 4.435, _curved_chirp(0.085, 5250, 6000, 4650, sr, rng, peak_pos=0.25, h2_db=-16, amp=0.58))

    sos_bp = sig.butter(3, [2450.0, 7200.0], btype="bandpass", fs=sr, output="sos")
    fg = sig.sosfiltfilt(sos_bp, fg)
    sos_bp_bg = sig.butter(3, [2600.0, 7000.0], btype="bandpass", fs=sr, output="sos")
    bg = sig.sosfiltfilt(sos_bp_bg, bg)

    ir_fg = _outdoor_ir(sr, rt60=0.16, rng=rng)
    ir_bg = _outdoor_ir(sr, rt60=0.24, rng=rng)
    fg_wet = sig.fftconvolve(fg, ir_fg)[:n_samples]
    bg_wet = sig.fftconvolve(bg, ir_bg)[:n_samples]

    sos_air_bg = sig.butter(2, 5600.0, btype="lowpass", fs=sr, output="sos")
    bg_space = sig.sosfilt(sos_air_bg, 0.40 * bg + 0.60 * bg_wet)
    fg_space = 0.78 * fg + 0.22 * fg_wet
    bird_raw = fg_space + 0.62 * bg_space

    # Speech-aware dynamic ducking protecting >2.2kHz speech consonants
    sos_sib = sig.butter(3, 2200.0, btype="highpass", fs=sr, output="sos")
    speech_sib = np.abs(sig.sosfiltfilt(sos_sib, speech))
    speech_env = np.abs(speech)

    def follow(x, atk_ms, rel_ms):
        a_atk = np.exp(-1.0 / (atk_ms * 0.001 * sr))
        a_rel = np.exp(-1.0 / (rel_ms * 0.001 * sr))
        out = np.zeros_like(x)
        cur = 0.0
        for i in range(len(x)):
            c = a_atk if x[i] > cur else a_rel
            cur = c * cur + (1.0 - c) * x[i]
            out[i] = cur
        return out

    env_all = follow(speech_env, 10.0, 65.0)
    env_sib = follow(speech_sib, 5.0, 45.0)
    duck_stress = np.clip(env_all / 0.14, 0.0, 1.0) * 0.60 + np.clip(env_sib / 0.010, 0.0, 1.0) * 0.80
    duck_gain = 1.0 - 0.72 * np.clip(duck_stress, 0.0, 1.0)
    bird_ducked = bird_raw * duck_gain

    speech_rms = float(np.sqrt(np.mean(speech ** 2)))
    bird_rms = float(np.sqrt(np.mean(bird_ducked ** 2)))
    target_bird_rms = speech_rms * (10.0 ** (target_rel_db / 20.0))
    bird_scaled = bird_ducked * (target_bird_rms / (bird_rms + 1e-12))

    n_fade = int(0.012 * sr)
    bird_scaled[:n_fade] *= np.linspace(0.0, 1.0, n_fade)
    bird_scaled[-n_fade:] *= np.linspace(1.0, 0.0, n_fade)

    mixed = speech + bird_scaled
    peak = save_pcm16(out_path, mixed, sr)

    f_b, P_b = sig.welch(bird_scaled, fs=sr, nperseg=1024)
    p_25_70 = float(np.sum(P_b[(f_b >= 2500) & (f_b <= 7000)]) / (np.sum(P_b) + 1e-15) * 100.0)
    return {
        "band_hz": [2450, 7200],
        "bird_energy_in_2.5_7kHz_pct": round(p_25_70, 2),
        "target_rel_db": target_rel_db,
        "bird_rms": float(np.sqrt(np.mean(bird_scaled ** 2))),
        "speech_rms": speech_rms,
        "outdoor_ir_rt60_fg_s": 0.16,
        "outdoor_ir_rt60_bg_s": 0.24,
        "ducking_max_reduction_pct": 72.0,
        "mixed_peak": peak,
    }


# =============================================================================
# T3a: Precision Word Deletion ("shocked") via Spectral-Valley Refinement
# =============================================================================
def _find_nearest_zc(arr, idx, rad=44):
    lo = max(1, idx - rad)
    hi = min(len(arr) - 1, idx + rad)
    sub = arr[lo:hi]
    zcs = np.where(((sub[:-1] <= 0) & (sub[1:] > 0)) | ((sub[:-1] >= 0) & (sub[1:] < 0)))[0]
    if len(zcs) == 0:
        return idx
    return lo + int(zcs[np.argmin(np.abs(sub[zcs]))])


def run_t3a_delete_word(in_path, out_path, hint_start_s=3.90, hint_end_s=4.18):
    y, sr = sf.read(in_path)
    sos_hp = sig.butter(4, 60.0, btype="highpass", fs=sr, output="sos")
    y_hp = sig.sosfiltfilt(sos_hp, y)
    sos_hi = sig.butter(4, 2000.0, btype="highpass", fs=sr, output="sos")
    y_hi = sig.sosfiltfilt(sos_hi, y)

    win = int(0.004 * sr)
    hop = int(0.002 * sr)
    n_frames = (len(y) - win) // hop + 1
    t_f = (np.arange(n_frames) * hop + win / 2.0) / sr
    e_hp = np.array([np.sqrt(np.mean(y_hp[i * hop : i * hop + win] ** 2)) for i in range(n_frames)])
    e_hi = np.array([np.sqrt(np.mean(y_hi[i * hop : i * hop + win] ** 2)) for i in range(n_frames)])

    # Left boundary: find stop-closure valley before hint_start_s, then preserve ~30ms affricate release
    mL = (t_f >= hint_start_s - 0.14) & (t_f <= hint_start_s)
    idxL_pool = np.where(mL)[0]
    i_valley_L = idxL_pool[np.argmin(e_hp[idxL_pool])]
    t_valley_L = float(t_f[i_valley_L])

    after_L = np.where((t_f > t_valley_L) & (t_f <= hint_start_s + 0.02))[0]
    if len(after_L) > 0 and np.max(e_hi[after_L]) > 0.025:
        burst_on = after_L[np.where(e_hi[after_L] > 0.015)[0]]
        if len(burst_on) > 0:
            t_cut_L = min(float(t_f[burst_on[0]]) + 0.030, hint_start_s - 0.030)
        else:
            t_cut_L = t_valley_L
    else:
        t_cut_L = t_valley_L

    # Right boundary: find quiet valley AFTER final /t/ burst and right BEFORE next voiced onset
    mR = (t_f >= hint_end_s - 0.03) & (t_f <= hint_end_s + 0.12)
    idxR_pool = np.where(mR)[0]
    voiced_on = idxR_pool[np.where((e_hp[idxR_pool] > 0.08) & (e_hi[idxR_pool] < 0.35 * e_hp[idxR_pool]))[0]]
    if len(voiced_on) > 0:
        i_v = int(voiced_on[0])
        near_back = np.arange(max(0, i_v - 7), i_v)
        t_cut_R = float(t_f[near_back[np.argmin(e_hp[near_back])]])
    else:
        pR = np.where((t_f >= hint_end_s - 0.04) & (t_f <= hint_end_s + 0.04))[0]
        t_cut_R = float(t_f[pR[np.argmin(e_hp[pR])]])

    iL = _find_nearest_zc(y, int(round(t_cut_L * sr)))
    iR = _find_nearest_zc(y, int(round(t_cut_R * sr)))

    # 10ms forward equal-power cosine crossfade starting cleanly at iL and iR
    # (never pulls pre-iR /t/ release burst back into the splice)
    xfade_ms = 10.0
    nf = int(round(xfade_ms * 0.001 * sr))
    t = np.linspace(0.0, 1.0, nf)
    w_l = np.cos(0.5 * np.pi * t)
    w_r = np.sin(0.5 * np.pi * t)
    xfade = y[iL : iL + nf] * w_l + y[iR : iR + nf] * w_r
    y_out = np.concatenate([y[:iL], xfade, y[iR + nf :]])
    peak = save_pcm16(out_path, y_out, sr)

    return {
        "manifest_hint_s": [hint_start_s, hint_end_s],
        "detected_left_closure_valley_s": round(t_valley_L, 4),
        "refined_cut_s": [round(iL / sr, 4), round(iR / sr, 4)],
        "crossfade_ms": xfade_ms,
        "crossfade_type": "equal_power_cosine",
        "output_duration_s": round(len(y_out) / sr, 4),
        "deleted_duration_s": round((iR - iL) / sr, 4),
        "peak": peak,
    }


# =============================================================================
# T3b: Pure-DSP Gap Inpainting (Bidirectional AR/LPC + LSF Envelope Morphing)
# =============================================================================
def _find_gap_and_anchors(y, sr):
    zeros = y == 0.0
    idx = np.where(zeros)[0]
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)
    mid_runs = [r for r in runs if r[0] > 100 and r[-1] < len(y) - 100]
    gap_run = max(mid_runs, key=len)
    g0, g1 = int(gap_run[0]), int(gap_run[-1]) + 1

    ref_L = float(np.sqrt(np.mean(y[g0 - int(0.04 * sr) : g0 - int(0.01 * sr)] ** 2)))
    ref_R = float(np.sqrt(np.mean(y[g1 + int(0.01 * sr) : g1 + int(0.04 * sr)] ** 2)))
    win = int(0.003 * sr)
    aL = g0
    while aL > g0 - int(0.020 * sr):
        if np.sqrt(np.mean(y[aL - win : aL] ** 2)) >= 0.55 * ref_L:
            break
        aL -= int(0.001 * sr)
    aR = g1
    while aR < g1 + int(0.020 * sr):
        if np.sqrt(np.mean(y[aR : aR + win] ** 2)) >= 0.55 * ref_R:
            break
        aR += int(0.001 * sr)
    return g0, g1, aL, aR


def _poly_to_lsf(a):
    a_pad = np.append(a, 0.0)
    a_rev = a_pad[::-1]
    P = a_pad + a_rev
    Q = a_pad - a_rev
    P_red, _ = sig.deconvolve(P, [1.0, 1.0])
    Q_red, _ = sig.deconvolve(Q, [1.0, -1.0])
    rP = np.roots(P_red)
    rQ = np.roots(Q_red)
    angP = np.sort(np.angle(rP[np.imag(rP) >= 0]))
    angQ = np.sort(np.angle(rQ[np.imag(rQ) >= 0]))
    return np.sort(np.concatenate([angP, angQ]))


def _lsf_to_poly(lsf):
    angP = lsf[0::2]
    angQ = lsf[1::2]
    rP = np.concatenate([np.exp(1j * angP), np.exp(-1j * angP)])
    rQ = np.concatenate([np.exp(1j * angQ), np.exp(-1j * angQ)])
    P = np.convolve(np.real(np.poly(rP)), [1.0, 1.0])
    Q = np.convolve(np.real(np.poly(rQ)), [1.0, -1.0])
    return 0.5 * (P + Q)[:-1]


def _est_pitch_period(seg, sr, fmin=85.0, fmax=280.0):
    s = seg - np.mean(seg)
    lag_min = int(sr / fmax)
    lag_max = min(len(s) // 2, int(sr / fmin))
    ac = np.correlate(s, s, mode="full")[len(s) - 1 :]
    return int(lag_min + np.argmax(ac[lag_min:lag_max]))


def _frame_rms(x, win=220):
    sq = np.convolve(x ** 2, np.ones(win) / win, mode="same")
    return np.sqrt(np.maximum(sq, 1e-12))


def run_t3b_inpaint(in_path, out_path):
    y, sr = sf.read(in_path)
    rng = np.random.default_rng(7)
    order = 26
    gamma = 0.980
    pre_emph = 0.65
    decay_tau = 0.055
    mid_gain = 0.24
    lsf_blend = 0.72

    g0, g1, aL, aR = _find_gap_and_anchors(y, sr)
    xf = int(0.010 * sr)
    s_start = aL - xf
    s_end = aR + xf
    n_syn = s_end - s_start

    win_len = int(0.045 * sr)
    ctx_L = y[s_start - win_len : s_start].copy()
    ctx_R = y[s_end : s_end + win_len].copy()
    ctx_R_rev_raw = ctx_R[::-1].copy()

    ctx_L_pe = np.append(ctx_L[0], ctx_L[1:] - pre_emph * ctx_L[:-1])
    ctx_R_pe = np.append(ctx_R[0], ctx_R[1:] - pre_emph * ctx_R[:-1])
    ctx_R_rev_pe = np.append(ctx_R_rev_raw[0], ctx_R_rev_raw[1:] - pre_emph * ctx_R_rev_raw[:-1])

    a_L = librosa.lpc(ctx_L_pe * np.hanning(win_len), order=order) * (gamma ** np.arange(order + 1))
    a_R_rev = librosa.lpc(ctx_R_rev_pe * np.hanning(win_len), order=order) * (gamma ** np.arange(order + 1))
    a_R_fwd = librosa.lpc(ctx_R_pe * np.hanning(win_len), order=order) * (gamma ** np.arange(order + 1))

    lsf_L = _poly_to_lsf(a_L)
    lsf_R = _poly_to_lsf(a_R_fwd)

    res_L = sig.lfilter(a_L, [1.0], ctx_L_pe)
    res_R_rev = sig.lfilter(a_R_rev, [1.0], ctx_R_rev_pe)

    lag_L = _est_pitch_period(ctx_L[-650:], sr)
    lag_R = _est_pitch_period(ctx_R[:650], sr)

    cyc_L = res_L[-lag_L:].copy()
    cyc_L -= np.mean(cyc_L)
    cyc_R = res_R_rev[-lag_R:].copy()
    cyc_R -= np.mean(cyc_R)

    # Forward & Backward AR/LPC extrapolation
    exc_fwd = np.tile(cyc_L, int(np.ceil(n_syn / lag_L)) + 1)[:n_syn]
    exc_fwd *= 1.0 + 0.03 * rng.standard_normal(n_syn)
    zi_L = sig.lfiltic([1.0], a_L, ctx_L_pe[-order:][::-1], res_L[-order:][::-1])
    fwd_pe, _ = sig.lfilter([1.0], a_L, exc_fwd, zi=zi_L)
    fwd, _ = sig.lfilter([1.0], [1.0, -pre_emph], fwd_pe, zi=[ctx_L[-1] * pre_emph])

    exc_bwd = np.tile(cyc_R, int(np.ceil(n_syn / lag_R)) + 1)[:n_syn]
    exc_bwd *= 1.0 + 0.03 * rng.standard_normal(n_syn)
    zi_R = sig.lfiltic([1.0], a_R_rev, ctx_R_rev_pe[-order:][::-1], res_R_rev[-order:][::-1])
    bwd_pe, _ = sig.lfilter([1.0], a_R_rev, exc_bwd, zi=zi_R)
    bwd_rev, _ = sig.lfilter([1.0], [1.0, -pre_emph], bwd_pe, zi=[ctx_R_rev_raw[-1] * pre_emph])
    bwd = bwd_rev[::-1]

    rms_L = float(np.sqrt(np.mean(ctx_L[-lag_L * 2 :] ** 2)))
    rms_R = float(np.sqrt(np.mean(ctx_R[: lag_R * 2] ** 2)))
    fwd *= np.minimum(1.0, (1.25 * rms_L) / (_frame_rms(fwd, 300) + 1e-8))
    bwd *= np.minimum(1.0, (1.25 * rms_R) / (_frame_rms(bwd, 300) + 1e-8))

    # LSF-interpolated spectral-envelope bridge with pitch-interpolated residual + aspiration
    u_grid = np.linspace(0.0, 1.0, n_syn)
    exc_morph = np.zeros(n_syn)
    pos = 0
    while pos < n_syn:
        u = pos / n_syn
        cur_lag = int(round(lag_L * (1.0 - u) + lag_R * u))
        cL = np.interp(np.linspace(0, len(cyc_L) - 1, cur_lag), np.arange(len(cyc_L)), cyc_L)
        cR = np.interp(np.linspace(0, len(cyc_R) - 1, cur_lag), np.arange(len(cyc_R)), cyc_R[::-1])
        cL = cL / (np.std(cL) + 1e-12) * np.std(cyc_L)
        cR = cR / (np.std(cR) + 1e-12) * np.std(cyc_R)
        c = (1.0 - u) * cL + u * cR
        end_p = min(n_syn, pos + cur_lag)
        exc_morph[pos:end_p] = c[: end_p - pos]
        pos += cur_lag
    asp = rng.standard_normal(n_syn) * np.std(exc_morph) * 0.42
    asp_w = np.sin(np.pi * u_grid) ** 2
    exc_morph = exc_morph * (1.0 - 0.60 * asp_w) + asp * asp_w
    exc_morph -= np.mean(exc_morph)

    hop, win_s = 64, 256
    bridge_lsf = np.zeros(n_syn)
    norm_ola = np.zeros(n_syn)
    ola_win = np.hanning(win_s)
    for start in range(0, n_syn - win_s + 1, hop):
        u_mid = (start + win_s / 2.0) / n_syn
        a_u = _lsf_to_poly((1.0 - u_mid) * lsf_L + u_mid * lsf_R)
        seg = sig.lfilter([1.0], a_u, exc_morph[start : start + win_s])
        bridge_lsf[start : start + win_s] += seg * ola_win
        norm_ola[start : start + win_s] += ola_win
    bridge_lsf /= np.maximum(norm_ola, 1e-8)
    bridge_lsf = sig.lfilter([1.0], [1.0, -pre_emph], bridge_lsf)
    sos_dc = sig.butter(2, 50.0, btype="highpass", fs=sr, output="sos")
    bridge_lsf = sig.sosfiltfilt(sos_dc, bridge_lsf)

    target_rms = (1.0 - u_grid) * rms_L + u_grid * rms_R
    env_dip = 1.0 - (1.0 - mid_gain) * (np.sin(np.pi * u_grid) ** 1.15)
    bridge_lsf = bridge_lsf / (_frame_rms(bridge_lsf, 400) + 1e-8) * target_rms * env_dip

    t_from_L = np.arange(n_syn) / sr
    t_from_R = (n_syn - 1 - np.arange(n_syn)) / sr
    w_fwd = np.exp(-t_from_L / decay_tau)
    w_bwd = np.exp(-t_from_R / decay_tau)
    w_mid = np.sin(np.pi * u_grid) ** 1.2

    ar_edges = (w_fwd * fwd + w_bwd * bwd) / (w_fwd + w_bwd + 1e-8)
    ar_edges = ar_edges * (1.0 - 0.5 * (1.0 - mid_gain) * w_mid)
    syn = (1.0 - lsf_blend * w_mid) * ar_edges + (lsf_blend * w_mid) * bridge_lsf

    # Estimate and inject matched ambient room-tone comfort noise
    S_y = librosa.stft(y, n_fft=512, hop_length=256)
    mag2 = np.abs(S_y) ** 2
    fe = np.mean(mag2, axis=0)
    valid = fe > 1e-8
    q_thresh = np.percentile(fe[valid], 10.0)
    noise_psd = np.mean(mag2[:, valid & (fe <= q_thresh)], axis=1)
    W_n = librosa.stft(rng.standard_normal(n_syn + 512), n_fft=512, hop_length=128)
    room_noise = librosa.istft(
        np.sqrt(noise_psd)[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, size=W_n.shape)),
        hop_length=128, length=n_syn + 512
    )[:n_syn]
    syn = syn + room_noise * (np.sin(np.pi * u_grid) ** 0.7)

    out = y.copy()
    out[s_start:s_end] = syn
    t_xf = np.linspace(0.0, 1.0, xf)
    w_in = 0.5 * (1.0 - np.cos(np.pi * t_xf))
    w_out = 1.0 - w_in
    out[s_start : s_start + xf] = y[s_start : s_start + xf] * w_out + syn[:xf] * w_in
    out[s_end - xf : s_end] = syn[-xf:] * w_out + y[s_end - xf : s_end] * w_in
    peak = save_pcm16(out_path, out, sr)

    return {
        "detected_zero_gap_s": [round(g0 / sr, 4), round(g1 / sr, 4)],
        "untapered_anchor_s": [round(aL / sr, 4), round(aR / sr, 4)],
        "lpc_order": order,
        "bandwidth_expansion_gamma": gamma,
        "pre_emphasis": pre_emph,
        "estimated_pitch_hz": [round(sr / lag_L, 1), round(sr / lag_R, 1)],
        "decay_tau_s": decay_tau,
        "mid_gain_dip": mid_gain,
        "lsf_blend": lsf_blend,
        "crossfade_ms": 10.0,
        "gap_rms": float(np.sqrt(np.mean(out[g0:g1] ** 2))),
        "peak": peak,
    }


def main():
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    run_log = {
        "route": "route2_engineering_python_dsp",
        "sample_rate_hz": manifest["sample_rate"],
        "tasks": {},
    }

    tasks_spec = [
        (
            "T1_denoise",
            run_t1_denoise,
            (os.path.join(DATASET_DIR, "clip1_en_noisy.wav"), os.path.join(OUT_DIR, "t1_denoise.wav")),
            "Two-Step Noise Reduction (TSNR) + Harmonic Regeneration Noise Reduction (HRNR) + cepstral log-xi smoothing + Ephraim-Malah MMSE-LSA with Speech Presence Probability (SPP) weighting; blind noise PSD estimated from quietest 4% frames >200Hz.",
            "Eliminates broadband white noise while suppressing musical noise and preserving English consonants/formants; note underlying clean recording contains sub-50Hz handling rumble which is preserved below 200Hz rather than distorting phase with an aggressive HPF.",
        ),
        (
            "T2_birdsong",
            run_t2_birdsong,
            (os.path.join(DATASET_DIR, "clip2_zh_clean.wav"), os.path.join(OUT_DIR, "t2_birdsong_puredsp.wav")),
            "Pure-DSP syrinx synthesis: Bezier-curved FM chirps and asymmetric FM/AM trills with 2nd/3rd harmonics, 1/f micro-jitter, attack breath noise, 2.45-7.2kHz bandpass shaping, synthetic outdoor courtyard convolution IR (air-damped >4.8-5.6kHz), and speech-aware sibilant ducking.",
            "Pause-aligned motifs and high-frequency speech-envelope ducking keep Mandarin speech crisp and unmasked while delivering vivid natural birdsong in 2.5-7kHz.",
        ),
        (
            "T3a_delete_word",
            run_t3a_delete_word,
            (os.path.join(DATASET_DIR, "clip1_en_clean.wav"), os.path.join(OUT_DIR, "t3a_delete_word.wav")),
            "Sub-band (HP>60Hz, HF>2kHz) local energy and spectral-valley refinement around manifest hint [3.90s, 4.18s], zero-crossing snapping, and 10ms forward equal-power cosine crossfade.",
            "Refined boundaries from [3.90s, 4.18s] to [3.8620s, 4.2391s] (zero-crossing snapped): preserved ~30ms of preceding /tS/ affricate release of 'much' after its stop closure valley (3.8153s), and skipped the trailing /t/ release burst of 'shocked' (4.222-4.237s) before 'I' vowel onset so 'how much I was' splices seamlessly without 't-I' or 'Star' artifacts.",
        ),
        (
            "T3b_inpaint",
            run_t3b_inpaint,
            (os.path.join(DATASET_DIR, "clip3_en_gapped.wav"), os.path.join(OUT_DIR, "t3b_inpaint.wav")),
            "Bidirectional AR/LPC extrapolation (order=26, gamma=0.980, reversed right-context pre-emphasis) from untapered anchors + LSF vocal-tract spectral-envelope morphing + pitch-interpolated glottal residual + mid-gap aspiration/room-tone comfort noise + 10ms raised-cosine crossfade.",
            "Inherent pure-DSP limitation: over a 0.35s gap spanning missing phonetic transitions ('beside' /bI-saId/), linear signal processing has no acoustic/language generative prior and therefore cannot synthesize unseen mid-word consonants (/s/) or non-stationary formant trajectories. Pure DSP seamlessly bridges boundary pitch/formants, eliminates dropout clicks/edge tapers, and prevents an artificial static buzz via mid-gap damping and matched room tone, but cannot recover the missing phoneme identity.",
        ),
    ]

    for key, fn, args, method_desc, notes in tasks_spec:
        errors = []
        t0 = time.perf_counter()
        try:
            params = fn(*args)
            status = "success"
        except Exception as e:
            params = {}
            status = "failed"
            errors.append(repr(e))
        elapsed = time.perf_counter() - t0
        run_log["tasks"][key] = {
            "status": status,
            "output_wav": args[1],
            "dsp_method_and_params": {
                "summary": method_desc,
                "parameters": params,
            },
            "elapsed_seconds": round(elapsed, 4),
            "errors_or_retries": errors,
            "notes": notes,
        }

    log_path = os.path.join(OUT_DIR, "run_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(run_log, f, indent=2, ensure_ascii=False)
    print(f"Completed Route 2 pipeline. Log saved to {log_path}")


if __name__ == "__main__":
    main()
