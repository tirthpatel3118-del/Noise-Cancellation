"""Pure NumPy spectral subtraction for removing steady background noise.

No noise-reduction libraries are used here—only NumPy array math and FFTs.
Each function is kept short so beginners can read and explain every step.
"""

import numpy as np


def estimate_noise_spectrum(noise_signal, frame_size, hop_size, window):
    """Estimate the average magnitude spectrum from a noise-only audio slice.

    Always pass the original *unpadded* audio slice so leading zeros do not
    lower the estimated noise level.
    """
    if len(noise_signal) == 0:
        return np.zeros(frame_size // 2 + 1, dtype=np.float64)

    # If the slice is shorter than one frame, zero-pad it to fit one frame.
    if len(noise_signal) < frame_size:
        frame = np.pad(noise_signal, (0, frame_size - len(noise_signal)))
        return np.abs(np.fft.rfft(frame * window))

    magnitudes = []
    for start in range(0, len(noise_signal) - frame_size + 1, hop_size):
        frame = noise_signal[start : start + frame_size]
        spectrum = np.fft.rfft(frame * window)
        magnitudes.append(np.abs(spectrum))

    return np.mean(magnitudes, axis=0)


def spectral_subtract(
    audio,
    sample_rate,
    noise_duration=0.7,
    alpha=1.5,
    beta=0.05,
    frame_size=512,
):
    """Remove steady background noise using magnitude spectral subtraction.

    Parameters
    ----------
    audio : np.ndarray
        1D mono audio signal (usually floats in [-1, 1]).
    sample_rate : int
        Number of audio samples per second (Hz).
    noise_duration : float
        Seconds at the start of the clip assumed to be steady background noise.
    alpha : float
        Over-subtraction strength (0.0 leaves audio unchanged; higher removes more).
    beta : float
        Spectral floor fraction (keeps a tiny amount of original magnitude to
        reduce robotic "musical noise" artifacts).
    frame_size : int
        Number of samples per FFT frame (512 samples = 32 ms at 16 kHz).
    """
    audio_f64 = np.asarray(audio, dtype=np.float64).reshape(-1)
    original_length = len(audio_f64)
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)

    if original_length == 0:
        empty_spec = np.zeros(frame_size // 2 + 1, dtype=np.float64)
        return {
            "cleaned": np.array([], dtype=np.float32),
            "freqs": freqs,
            "noise_mag": empty_spec,
            "before_avg_mag": empty_spec,
            "after_avg_mag": empty_spec,
            "noise_samples": 0,
        }

    hop_size = frame_size // 2  # 50% overlap between consecutive frames
    window = np.hanning(frame_size)

    # Step 1: Learn the noise profile from the unpadded start of the recording.
    noise_samples = max(1, min(int(round(noise_duration * sample_rate)), original_length))
    noise_mag = estimate_noise_spectrum(
        audio_f64[:noise_samples], frame_size, hop_size, window
    )

    # Step 2: Zero-pad both the start and the end by one full frame.
    # This ensures every original sample is covered by overlapping windows.
    padded = np.pad(audio_f64, (frame_size, frame_size), mode="constant")
    output = np.zeros_like(padded)
    window_sum = np.zeros_like(padded)

    # Step 3: Process one overlapping frame at a time.
    for start in range(0, len(padded) - frame_size + 1, hop_size):
        end = start + frame_size
        frame = padded[start:end]

        # Convert frame from time domain to frequency domain.
        spectrum = np.fft.rfft(frame * window)
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)

        # Subtract scaled noise magnitude, clamping at the spectral floor.
        # When alpha == 0.0 and beta <= 1.0, cleaned_mag equals magnitude.
        cleaned_mag = np.maximum(magnitude - alpha * noise_mag, beta * magnitude)

        # Rebuild the complex spectrum using the original phase.
        cleaned_spectrum = cleaned_mag * np.exp(1j * phase)
        cleaned_frame = np.fft.irfft(cleaned_spectrum, n=frame_size)

        # Overlap-add with a synthesis window to stitch frames smoothly.
        output[start:end] += cleaned_frame * window
        window_sum[start:end] += window ** 2

    # Step 4: Trim off the one-frame start and end padding and normalize windows.
    output = output[frame_size : frame_size + original_length]
    window_sum = window_sum[frame_size : frame_size + original_length]
    cleaned = output / np.maximum(window_sum, 1e-8)

    # Keep the original loudness scale; only scale down if clipping would occur.
    peak = np.max(np.abs(cleaned))
    if peak > 1.0:
        cleaned = cleaned / peak

    # Average spectra for the before/after frequency comparison graph.
    before_avg_mag = estimate_noise_spectrum(audio_f64, frame_size, hop_size, window)
    after_avg_mag = estimate_noise_spectrum(cleaned, frame_size, hop_size, window)

    return {
        "cleaned": cleaned.astype(np.float32),
        "freqs": freqs,
        "noise_mag": noise_mag,
        "before_avg_mag": before_avg_mag,
        "after_avg_mag": after_avg_mag,
        "noise_samples": noise_samples,
    }


def mean_power(signal):
    """Return average squared amplitude (signal power)."""
    if len(signal) == 0:
        return 0.0
    return float(np.mean(np.square(signal, dtype=np.float64)))


def estimate_snr_db(signal_and_noise, noise_only):
    """Estimate SNR (dB) by subtracting noise power from speech-section power.

    Returns None when the result cannot be measured (for example, when noise
    power is zero or the subtracted signal power is not positive).
    """
    noise_power = mean_power(noise_only)
    total_power = mean_power(signal_and_noise)
    signal_power = total_power - noise_power

    if noise_power <= 0.0 or signal_power <= 0.0:
        return None
    return float(10.0 * np.log10(signal_power / noise_power))


def compute_metrics(before, after, sample_rate, noise_duration):
    """Compute simple before/after noise reduction metrics in decibels (dB)."""
    before_f64 = np.asarray(before, dtype=np.float64).reshape(-1)
    after_f64 = np.asarray(after, dtype=np.float64).reshape(-1)

    noise_samples = min(int(round(noise_duration * sample_rate)), len(before_f64))
    if noise_samples <= 0 or len(after_f64) < noise_samples:
        return {
            "noise_drop_db": None,
            "snr_before_db": None,
            "snr_after_db": None,
            "snr_gain_db": None,
        }

    before_noise_power = mean_power(before_f64[:noise_samples])
    after_noise_power = mean_power(after_f64[:noise_samples])
    if before_noise_power > 0.0 and after_noise_power > 0.0:
        noise_drop_db = float(10.0 * np.log10(before_noise_power / after_noise_power))
    else:
        noise_drop_db = None

    if len(before_f64) <= noise_samples or len(after_f64) <= noise_samples:
        return {
            "noise_drop_db": noise_drop_db,
            "snr_before_db": None,
            "snr_after_db": None,
            "snr_gain_db": None,
        }

    snr_before_db = estimate_snr_db(
        before_f64[noise_samples:], before_f64[:noise_samples]
    )
    snr_after_db = estimate_snr_db(
        after_f64[noise_samples:], after_f64[:noise_samples]
    )

    if snr_before_db is not None and snr_after_db is not None:
        snr_gain_db = float(snr_after_db - snr_before_db)
    else:
        snr_gain_db = None

    return {
        "noise_drop_db": noise_drop_db,
        "snr_before_db": snr_before_db,
        "snr_after_db": snr_after_db,
        "snr_gain_db": snr_gain_db,
    }
