"""Automated tests for playback loudness matching in app.py.

Run with:
    python test_level_matching.py
"""

import numpy as np

import app as app_mod
from spectral_subtraction import spectral_subtract


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def test_loudness_matches_within_1db_and_peak_safe():
    print("=== Test 1: Cleaned speech RMS matches original within 1 dB & peak <= 0.95 ===")
    sr = 16000
    noise_duration = 1.0
    rng = np.random.default_rng(42)
    t = np.arange(sr * 3) / float(sr)
    ns = int(round(noise_duration * sr))

    clean = np.zeros_like(t)
    ts = t[ns:] - noise_duration
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * ts - np.pi / 2.0))
    clean[ns:] = env * (
        0.22 * np.sin(2.0 * np.pi * 220.0 * ts)
        + 0.14 * np.sin(2.0 * np.pi * 440.0 * ts)
    )
    noise = 0.09 * np.sin(2.0 * np.pi * 120.0 * t) + 0.04 * rng.standard_normal(len(t))
    noisy = (clean + noise).astype(np.float32)

    res = spectral_subtract(noisy, sr, noise_duration=noise_duration, alpha=2.5, beta=0.05, frame_size=512)
    cleaned = res["cleaned"]

    gain = app_mod.compute_playback_gain(noisy, cleaned, sr, noise_duration)
    boosted = cleaned * gain

    orig_rms = rms(noisy[ns:])
    unboosted_rms = rms(cleaned[ns:])
    boosted_rms = rms(boosted[ns:])
    diff_db = abs(20.0 * np.log10(boosted_rms / orig_rms))
    peak = float(np.max(np.abs(boosted)))
    gain_db = 20.0 * np.log10(gain)

    print(
        f"orig_rms={orig_rms:.4f}, unboosted_rms={unboosted_rms:.4f}, "
        f"boosted_rms={boosted_rms:.4f}, gain={gain_db:+.2f} dB, "
        f"diff={diff_db:.3f} dB, peak={peak:.4f}"
    )
    assert diff_db <= 1.0, f"Speech RMS mismatch too large: {diff_db:.3f} dB"
    assert peak <= 0.95 + 1e-6, f"Peak exceeded 0.95: {peak:.4f}"
    print("PASS\n")


def test_gain_caps_and_zero_rms():
    print("=== Test 2: Peak limit (0.95), +12 dB cap, and zero-RMS fallback ===")
    sr = 16000
    noise_duration = 0.5
    ns = int(round(noise_duration * sr))

    # Case A: +12 dB cap (raw gain = 10x = +20 dB)
    orig_loud = np.concatenate([np.zeros(ns), np.full(sr, 0.1)]).astype(np.float32)
    cln_quiet = np.concatenate([np.zeros(ns), np.full(sr, 0.01)]).astype(np.float32)
    g_cap = app_mod.compute_playback_gain(orig_loud, cln_quiet, sr, noise_duration)
    g_cap_db = 20.0 * np.log10(g_cap)
    print(f"+12 dB cap case: gain = {g_cap_db:.2f} dB")
    assert abs(g_cap_db - 12.0) < 0.01, f"Expected 12 dB cap, got {g_cap_db:.2f} dB"

    # Case B: Peak limit (0.95) prevents clipping even when gain < 12 dB
    cln_spiky = np.concatenate([np.zeros(ns), np.full(sr, 0.05)]).astype(np.float32)
    cln_spiky[ns + 100] = 0.80
    orig_spiky = np.concatenate([np.zeros(ns), np.full(sr, 0.15)]).astype(np.float32)
    g_peak = app_mod.compute_playback_gain(orig_spiky, cln_spiky, sr, noise_duration)
    boosted_peak = float(np.max(np.abs(cln_spiky * g_peak)))
    print(f"Peak limit case: gain = {20.0 * np.log10(g_peak):+.2f} dB, boosted_peak = {boosted_peak:.4f}")
    assert boosted_peak <= 0.95 + 1e-6, f"Expected peak <= 0.95, got {boosted_peak:.4f}"

    # Case C: Zero RMS -> gain = 1.0
    zeros = np.zeros(sr * 2, dtype=np.float32)
    assert app_mod.compute_playback_gain(zeros, cln_quiet, sr, noise_duration) == 1.0
    assert app_mod.compute_playback_gain(orig_loud, zeros, sr, noise_duration) == 1.0
    print("Zero-RMS fallback case: gain = 1.00")
    print("PASS\n")


def test_analyser_before_gain_in_html():
    print("=== Test 3: AnalyserNode connected BEFORE GainNode in custom player ===")
    sr = 16000
    sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr * 2) / sr).astype(np.float32)
    wav_bytes = app_mod.to_wav_bytes(sig, sr)
    html = app_mod.build_dual_player_html(
        wav_bytes, wav_bytes, sig, sig, sr, noise_duration=0.7, clean_playback_gain=2.0
    )
    assert '"cleanPlaybackGain": 2.0' in html
    assert "src.connect(analyser);" in html
    assert "analyser.connect(gainNode);" in html
    assert "gainNode.connect(panel.ctx.destination);" in html
    print("PASS\n")


if __name__ == "__main__":
    test_loudness_matches_within_1db_and_peak_safe()
    test_gain_caps_and_zero_rms()
    test_analyser_before_gain_in_html()
    print("All level matching tests passed.")

