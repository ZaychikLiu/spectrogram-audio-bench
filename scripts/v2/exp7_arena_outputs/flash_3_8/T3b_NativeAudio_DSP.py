import sys
import numpy as np
import scipy.signal
import soundfile as sf
import librosa


def reconstruct_audio_gap(in_wav: str, out_wav: str, t_start: float = 1.835, t_end: float = 2.185):
    # Read original audio preserving exact 16-bit integer representation
    data_int16, sr = sf.read(in_wav, dtype='int16')
    is_mono = (data_int16.ndim == 1)
    if not is_mono:
        # If multi-channel, preserve channel structure
        audio_channels = [data_int16[:, ch] for ch in range(data_int16.shape[1])]
    else:
        audio_channels = [data_int16]

    reconstructed_channels = []

    for raw_int16 in audio_channels:
        # Convert to float64 for DSP operations
        audio = raw_int16.astype(np.float64) / 32768.0

        # Locate exact gap boundaries
        nominal_start = int(round(t_start * sr))
        nominal_end = int(round(t_end * sr))

        # Fine-tune boundaries to match the exact zeroed-out segment if present
        search_margin = int(0.04 * sr)
        s_min = max(0, nominal_start - search_margin)
        s_max = min(len(raw_int16), nominal_end + search_margin)

        is_zero = (raw_int16[s_min:s_max] == 0)
        if np.sum(is_zero) > int(0.20 * sr):
            diff = np.diff(np.pad(is_zero.astype(np.int8), (1, 1), 'constant'))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            longest_idx = np.argmax(ends - starts)
            gap_start = s_min + starts[longest_idx]
            gap_end = s_min + ends[longest_idx]
        else:
            gap_start = nominal_start
            gap_end = nominal_end

        N = gap_end - gap_start
        order = 16  # Optimal LPC order for 22 kHz speech

        # --- 1. Forward Extrapolation (LPC + Pitch-Synchronous Residual Extension) ---
        ctx_len = int(0.25 * sr)
        pre_start = max(0, gap_start - ctx_len)
        pre_audio = audio[pre_start:gap_start]

        a_fwd = librosa.lpc(pre_audio, order=order)
        res_fwd = scipy.signal.lfilter(a_fwd, [1.0], pre_audio)

        # Estimate pitch period via autocorrelation on the LPC residual
        res_tail = res_fwd[-int(0.12 * sr):]
        corr = np.correlate(res_tail - np.mean(res_tail), res_tail - np.mean(res_tail), mode='full')
        corr = corr[len(res_tail) - 1:]
        min_lag = int(sr / 300)  # ~73 samples (300 Hz)
        max_lag = int(sr / 75)   # ~294 samples (75 Hz)
        pitch_lag = min_lag + np.argmax(corr[min_lag:max_lag])

        # Repeat residual pitch periods forward
        template_len = 3 * pitch_lag
        template_fwd = res_fwd[-template_len:] if len(res_fwd) >= template_len else res_fwd
        repeats_fwd = int(np.ceil(N / len(template_fwd))) + 1
        exc_fwd = np.tile(template_fwd, repeats_fwd)[:N]
        exc_fwd *= np.linspace(1.0, 0.45, N)  # natural energy decay across vowel tail

        # All-pole synthesis initialized with the exact preceding context state
        zi_fwd = scipy.signal.lfiltic([1.0], a_fwd, y=pre_audio[-1:-order-1:-1])
        y_fwd, _ = scipy.signal.lfilter([1.0], a_fwd, exc_fwd, zi=zi_fwd)

        # --- 2. Backward Extrapolation (Reversed LPC from Post-Gap Context) ---
        post_end = min(len(audio), gap_end + ctx_len)
        post_audio = audio[gap_end:post_end]
        rev_post = post_audio[::-1]

        a_bwd = librosa.lpc(rev_post, order=order)
        res_bwd = scipy.signal.lfilter(a_bwd, [1.0], rev_post)

        # Right boundary is /s/ fricative onset; blend residual template with matched-variance noise
        res_edge = res_bwd[-int(0.06 * sr):]
        edge_var = max(np.var(res_edge), 1e-6)
        rng = np.random.RandomState(42)
        noise_bwd = rng.normal(0, np.sqrt(edge_var), N)

        reps_bwd = int(np.ceil(N / len(res_edge))) + 1
        looped_bwd = np.tile(res_edge, reps_bwd)[:N]
        exc_bwd = (0.6 * looped_bwd + 0.4 * noise_bwd) * np.linspace(1.0, 0.45, N)

        zi_bwd = scipy.signal.lfiltic([1.0], a_bwd, y=rev_post[-1:-order-1:-1])
        y_bwd_rev, _ = scipy.signal.lfilter([1.0], a_bwd, exc_bwd, zi=zi_bwd)
        y_bwd = y_bwd_rev[::-1]

        # --- 3. Bidirectional Smooth Blending ---
        fade = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, N)))
        y_recon = fade * y_fwd + (1.0 - fade) * y_bwd

        # Energy normalization against context envelope
        target_rms = 0.5 * (np.sqrt(np.mean(pre_audio**2)) + np.sqrt(np.mean(post_audio**2)))
        curr_rms = np.sqrt(np.mean(y_recon**2)) + 1e-8
        if curr_rms > 1.5 * target_rms:
            y_recon *= (target_rms / curr_rms)

        # --- 4. Boundary Continuity Correction (C^1 Click-Free Matching) ---
        if gap_start >= 2 and gap_end + 2 <= len(audio):
            slope_start = 2.0 * audio[gap_start - 1] - audio[gap_start - 2]
            err_start = y_recon[0] - slope_start
            corr_start = err_start * np.exp(-np.arange(N) / 25.0)

            slope_end = 2.0 * audio[gap_end] - audio[gap_end + 1]
            err_end = y_recon[-1] - slope_end
            corr_end = err_end * np.exp(-(N - 1 - np.arange(N)) / 25.0)

            y_recon = y_recon - corr_start - corr_end

        # Convert reconstructed portion to 16-bit PCM integer
        recon_int16 = np.clip(np.round(y_recon * 32768.0), -32768, 32767).astype(np.int16)

        # Keep all speech outside the gap 100% bit-accurate
        out_channel = raw_int16.copy()
        out_channel[gap_start:gap_end] = recon_int16
        reconstructed_channels.append(out_channel)

    if is_mono:
        final_int16 = reconstructed_channels[0]
    else:
        final_int16 = np.column_stack(reconstructed_channels)

    # Save with identical sample rate, length, and 16-bit PCM encoding
    sf.write(out_wav, final_int16, sr, subtype='PCM_16')
    print(f"Successfully reconstructed [{t_start:.3f}, {t_end:.3f}]s -> {out_wav}")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>")
        sys.exit(1)
    reconstruct_audio_gap(sys.argv[1], sys.argv[2])
