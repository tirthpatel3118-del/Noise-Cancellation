"""Automated checks for spectral_subtraction.py.

Run with:
    python test_spectral_subtraction.py
"""

import numpy as np

from spectral_subtraction import compute_metrics, mean_power, spectral_subtract


def true_snr_db(clean_reference, estimate):
    """Exact SNR (dB) when the clean ground-truth signal is known."""
    signal_power = mean_power(clean_reference)
    error_power = mean_power(estimate - clean_reference)
    if signal_power <= 0.0 or error_power <= 0.0:
        return None
    return float(10.0 * np.log10(signal_power / error_power))


def test_alpha_zero_reproduces_input():
    print("=== Test 1: alpha = 0 reproduces input ===")
    sample_rate = 16000
    rng = np.random.default_rng(7)

    # Deliberately NOT a multiple of hop_size (256) to verify padding + trim.
    num_samples = sample_rate * 2 + 137
    t = np.arange(num_samples) / sample_rate
    audio = (
        0.35 * np.sin(2 * np.pi * 300 * t)
        + 0.15 * np.sin(2 * np.pi * 1100 * t)
        + 0.05 * rng.standard_normal(num_samples)
    )
    audio = np.clip(audio, -0.95, 0.95).astype(np.float32)

    for beta in (0.05, 0.0):
        result = spectral_subtract(
            audio,
            sample_rate,
            noise_duration=0.7,
            alpha=0.0,
            beta=beta,
            frame_size=512,
        )
        cleaned = result["cleaned"]
        assert cleaned.shape == audio.shape, f"Shape mismatch: {cleaned.shape} vs {audio.shape}"
        max_abs_err = float(np.max(np.abs(cleaned - audio)))
        print(f"beta={beta:.2f}: max_abs_err = {max_abs_err:.2e}")
        assert np.allclose(cleaned, audio, atol=1e-5), (
            f"alpha=0 failed to reproduce input (beta={beta}, max_abs_err={max_abs_err})"
        )
    print("PASS\n")


def test_synthetic_known_clean_true_snr():
    print("=== Test 2: Synthetic clip with known clean audio (true SNR) ===")
    sample_rate = 16000
    noise_duration = 1.0
    total_duration = 3.0
    rng = np.random.default_rng(42)

    t = np.arange(int(sample_rate * total_duration)) / sample_rate
    noise_samples = int(sample_rate * noise_duration)

    # Clean signal: 1.0 s silence, then 2.0 s speech-like modulated harmonic tones.
    clean = np.zeros_like(t)
    t_speech = t[noise_samples:] - noise_duration
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 2.0 * t_speech - np.pi / 2))
    speech = envelope * (
        0.25 * np.sin(2 * np.pi * 220 * t_speech)
        + 0.18 * np.sin(2 * np.pi * 440 * t_speech)
        + 0.10 * np.sin(2 * np.pi * 660 * t_speech)
    )
    clean[noise_samples:] = speech

    # Steady background noise: 120 Hz hum + white noise.
    noise = 0.08 * np.sin(2 * np.pi * 120 * t) + 0.03 * rng.standard_normal(len(t))
    noisy = (clean + noise).astype(np.float32)

    result = spectral_subtract(
        noisy,
        sample_rate,
        noise_duration=noise_duration,
        alpha=1.5,
        beta=0.05,
        frame_size=512,
    )
    cleaned = result["cleaned"]
    metrics = compute_metrics(noisy, cleaned, sample_rate, noise_duration)

    true_full_before = true_snr_db(clean, noisy)
    true_full_after = true_snr_db(clean, cleaned)
    true_speech_before = true_snr_db(clean[noise_samples:], noisy[noise_samples:])
    true_speech_after = true_snr_db(clean[noise_samples:], cleaned[noise_samples:])

    print(f"True SNR (full clip)   : {true_full_before:.2f} dB -> {true_full_after:.2f} dB (gain {true_full_after - true_full_before:+.2f} dB)")
    print(f"True SNR (speech only) : {true_speech_before:.2f} dB -> {true_speech_after:.2f} dB (gain {true_speech_after - true_speech_before:+.2f} dB)")
    print(f"Est. SNR (power subtr.): {metrics['snr_before_db']:.2f} dB -> {metrics['snr_after_db']:.2f} dB (gain {metrics['snr_gain_db']:+.2f} dB)")
    print(f"Noise-section drop     : {metrics['noise_drop_db']:.2f} dB")

    assert np.all(np.isfinite(cleaned)), "Cleaned audio contains NaN or Inf"
    assert float(np.max(np.abs(cleaned))) <= 1.0, "Cleaned audio exceeds [-1, 1]"
    assert metrics["noise_drop_db"] is not None and metrics["noise_drop_db"] > 10.0, (
        f"Expected > 10 dB noise drop, got {metrics['noise_drop_db']}"
    )
    assert true_full_after > true_full_before, "Full-clip true SNR did not improve"
    assert true_speech_after > true_speech_before, "Speech-only true SNR did not improve"
    print("PASS\n")


def test_not_measurable_edge_cases():
    print("=== Test 3: Edge cases ('Not measurable') ===")
    sample_rate = 16000

    # All zeros (silent clip)
    silence = np.zeros(sample_rate * 2, dtype=np.float32)
    sil_res = spectral_subtract(silence, sample_rate, noise_duration=0.7, alpha=1.5, beta=0.05, frame_size=512)
    sil_metrics = compute_metrics(silence, sil_res["cleaned"], sample_rate, 0.7)
    print(f"Silent clip metrics     : {sil_metrics}")
    assert all(v is None for v in sil_metrics.values()), f"Expected all None for silence, got {sil_metrics}"

    # Speech section quieter than noise section (negative subtracted power)
    rng = np.random.default_rng(1)
    loud_noise_first = np.concatenate([
        0.30 * rng.standard_normal(sample_rate),
        0.05 * rng.standard_normal(sample_rate),
    ]).astype(np.float32)
    ln_res = spectral_subtract(loud_noise_first, sample_rate, noise_duration=1.0, alpha=1.5, beta=0.05, frame_size=512)
    ln_metrics = compute_metrics(loud_noise_first, ln_res["cleaned"], sample_rate, 1.0)
    print(f"Quieter speech metrics  : {ln_metrics}")
    assert ln_metrics["snr_before_db"] is None, "Expected snr_before_db=None when P_speech <= P_noise"

    # Clip equal to noise duration (no speech section)
    short_clip = 0.05 * rng.standard_normal(sample_rate).astype(np.float32)
    sc_res = spectral_subtract(short_clip, sample_rate, noise_duration=1.0, alpha=1.5, beta=0.05, frame_size=512)
    sc_metrics = compute_metrics(short_clip, sc_res["cleaned"], sample_rate, 1.0)
    print(f"Short clip metrics      : {sc_metrics}")
    assert sc_metrics["snr_before_db"] is None
    assert sc_metrics["snr_after_db"] is None
    assert sc_metrics["snr_gain_db"] is None
    print("PASS\n")


if __name__ == "__main__":
    test_alpha_zero_reproduces_input()
    test_synthetic_known_clean_true_snr()
    test_not_measurable_edge_cases()
    print("All tests passed.")
