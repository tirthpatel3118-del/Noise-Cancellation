"""Experiment page for benchmarking spectral subtraction across noise types and SNRs.

Upload one clean speech WAV file, mix it with steady synthetic noises at
target SNRs of 0, 5, 10, and 15 dB, inspect a table of true SNR before/after/gain,
plot true SNR gain vs. alpha (0.0 to 5.0 in steps of 0.25), and download CSVs.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import load_wav_bytes  # noqa: E402
from spectral_subtraction import mean_power, spectral_subtract  # noqa: E402

TARGET_SNRS_DB = [0, 5, 10, 15]
ALPHAS_SWEEP = np.round(np.arange(0.0, 5.0 + 1e-9, 0.25), 2)
NOISE_TYPES = [
    "White noise (hiss)",
    "Pink noise (1/f fan airflow)",
    "Mains hum (60 Hz + harmonics)",
    "Fan motor drone (hum + rumble)",
]


def generate_noise(noise_type, length, sample_rate, rng):
    """Generate a deterministic steady noise signal normalized to unit RMS."""
    t = np.arange(length, dtype=np.float64) / float(sample_rate)

    if noise_type == "White noise (hiss)":
        noise = rng.standard_normal(length)
    elif noise_type == "Pink noise (1/f fan airflow)":
        white = rng.standard_normal(length)
        freqs = np.fft.rfftfreq(length, d=1.0 / sample_rate)
        shaping = np.ones_like(freqs)
        shaping[1:] = 1.0 / np.sqrt(freqs[1:])
        noise = np.fft.irfft(np.fft.rfft(white) * shaping, n=length)
    elif noise_type == "Mains hum (60 Hz + harmonics)":
        noise = (
            1.0 * np.sin(2.0 * np.pi * 60.0 * t)
            + 0.55 * np.sin(2.0 * np.pi * 120.0 * t)
            + 0.30 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.10 * rng.standard_normal(length)
        )
    elif noise_type == "Fan motor drone (hum + rumble)":
        # Low-frequency pink rumble plus motor blade harmonics
        white = rng.standard_normal(length)
        freqs = np.fft.rfftfreq(length, d=1.0 / sample_rate)
        shaping = np.where(freqs <= 500.0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.08)
        rumble = np.fft.irfft(np.fft.rfft(white) * shaping, n=length)
        rumble = rumble / max(np.sqrt(mean_power(rumble)), 1e-12)
        hum = (
            0.7 * np.sin(2.0 * np.pi * 100.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 200.0 * t)
        )
        hum = hum / max(np.sqrt(mean_power(hum)), 1e-12)
        noise = 0.7 * rumble + 0.3 * hum
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    rms = np.sqrt(mean_power(noise))
    if rms <= 0.0:
        return np.zeros(length, dtype=np.float64)
    return noise / rms


def true_snr_db(clean_reference, estimate):
    """Compute exact SNR (dB) against a known clean reference signal."""
    signal_power = mean_power(clean_reference)
    error_power = mean_power(estimate - clean_reference)
    if signal_power <= 0.0 or error_power <= 0.0:
        return None
    return float(10.0 * np.log10(signal_power / error_power))


def mix_at_target_snr(clean_full, speech_start_idx, noise_unit_rms, target_snr_db):
    """Scale steady noise to achieve target_snr_db over the speech region.

    Returns (clean_scaled, noisy_scaled) scaled together only if needed to avoid
    clipping beyond [-1, 1], keeping the true SNR unchanged.
    """
    speech_power = mean_power(clean_full[speech_start_idx:])
    speech_noise_power = max(mean_power(noise_unit_rms[speech_start_idx:]), 1e-12)
    target_noise_power = speech_power / (10.0 ** (target_snr_db / 10.0))
    noise_scale = np.sqrt(target_noise_power / speech_noise_power)
    noisy = clean_full + noise_scale * noise_unit_rms

    # Scale clean and noisy together if the mixture exceeds 0.99 so
    # spectral_subtract's peak limiter does not alter the amplitude scale.
    peak = float(np.max(np.abs(noisy)))
    if peak > 0.99:
        factor = 0.99 / peak
        return clean_full * factor, noisy * factor
    return clean_full, noisy


def run_snr_table_experiment(
    clean_full,
    speech_start_idx,
    sample_rate,
    selected_noises,
    noise_duration,
    alpha,
    beta,
    frame_size,
):
    """Run spectral subtraction across noise types and target SNRs (0, 5, 10, 15 dB)."""
    rows = []
    for noise_idx, noise_type in enumerate(selected_noises):
        # Use a deterministic per-noise RNG so numbers are reproducible.
        rng = np.random.default_rng(100 + noise_idx)
        noise_unit = generate_noise(noise_type, len(clean_full), sample_rate, rng)

        for target_snr in TARGET_SNRS_DB:
            clean_ref, noisy = mix_at_target_snr(
                clean_full, speech_start_idx, noise_unit, target_snr
            )
            result = spectral_subtract(
                noisy,
                sample_rate,
                noise_duration=noise_duration,
                alpha=alpha,
                beta=beta,
                frame_size=frame_size,
            )
            cleaned = result["cleaned"].astype(np.float64)

            snr_before = true_snr_db(
                clean_ref[speech_start_idx:], noisy[speech_start_idx:]
            )
            snr_after = true_snr_db(
                clean_ref[speech_start_idx:], cleaned[speech_start_idx:]
            )
            gain = (
                snr_after - snr_before
                if snr_before is not None and snr_after is not None
                else None
            )

            rows.append(
                {
                    "Noise Type": noise_type,
                    "Target SNR (dB)": target_snr,
                    "True SNR Before (dB)": round(snr_before, 2) if snr_before is not None else None,
                    "True SNR After (dB)": round(snr_after, 2) if snr_after is not None else None,
                    "True SNR Gain (dB)": round(gain, 2) if gain is not None else None,
                }
            )

    return pd.DataFrame(rows)


def run_alpha_sweep(
    clean_full,
    speech_start_idx,
    sample_rate,
    selected_noises,
    sweep_target_snr,
    noise_duration,
    beta,
    frame_size,
):
    """Evaluate true SNR gain across alpha = 0.0 to 5.0 (step 0.25) for each noise."""
    rows = []
    for noise_idx, noise_type in enumerate(selected_noises):
        rng = np.random.default_rng(100 + noise_idx)
        noise_unit = generate_noise(noise_type, len(clean_full), sample_rate, rng)
        clean_ref, noisy = mix_at_target_snr(
            clean_full, speech_start_idx, noise_unit, sweep_target_snr
        )
        snr_before = true_snr_db(
            clean_ref[speech_start_idx:], noisy[speech_start_idx:]
        )

        for alpha_val in ALPHAS_SWEEP:
            result = spectral_subtract(
                noisy,
                sample_rate,
                noise_duration=noise_duration,
                alpha=float(alpha_val),
                beta=beta,
                frame_size=frame_size,
            )
            cleaned = result["cleaned"].astype(np.float64)
            snr_after = true_snr_db(
                clean_ref[speech_start_idx:], cleaned[speech_start_idx:]
            )
            gain = (
                snr_after - snr_before
                if snr_before is not None and snr_after is not None
                else None
            )
            rows.append(
                {
                    "Noise Type": noise_type,
                    "Target SNR (dB)": sweep_target_snr,
                    "Alpha": float(alpha_val),
                    "True SNR Before (dB)": round(snr_before, 2) if snr_before is not None else None,
                    "True SNR After (dB)": round(snr_after, 2) if snr_after is not None else None,
                    "True SNR Gain (dB)": round(gain, 2) if gain is not None else None,
                }
            )

    return pd.DataFrame(rows)


def main():
    st.set_page_config(page_title="Experiment — Audio Noise Canceller", layout="wide")
    st.title("Experiment — Controlled SNR Benchmark")
    st.write(
        "Upload one **clean speech WAV** file. The app mixes it with different steady "
        "noise types at **0, 5, 10, and 15 dB** true SNR, runs spectral subtraction, "
        "measures **true SNR before, after, and gain**, and sweeps **α from 0 to 5**."
    )

    with st.sidebar:
        st.header("Experiment Settings")
        selected_noises = st.multiselect(
            "Noise types",
            options=NOISE_TYPES,
            default=NOISE_TYPES,
            help="Synthetic steady noises mixed into your clean speech.",
        )
        noise_duration = st.slider(
            "Noise sample duration (seconds)",
            min_value=0.2,
            max_value=2.0,
            value=0.7,
            step=0.1,
        )
        alpha_table = st.slider(
            "Table α (subtraction strength)",
            min_value=0.0,
            max_value=5.0,
            value=1.5,
            step=0.1,
            help="Strength used for the 0 / 5 / 10 / 15 dB comparison table.",
        )
        beta = st.slider(
            "Spectral floor (β)",
            min_value=0.00,
            max_value=0.25,
            value=0.05,
            step=0.01,
        )
        frame_size = st.selectbox(
            "Frame size (samples)",
            options=[256, 512, 1024, 2048],
            index=1,
        )
        sweep_target_snr = st.selectbox(
            "Target SNR for α sweep plot (dB)",
            options=TARGET_SNRS_DB,
            index=1,  # Default: 5 dB
            help="Noise level used when plotting True SNR Gain vs. Alpha (0 to 5).",
        )
        prepend_silence = st.checkbox(
            "Prepend quiet noise-estimation intro",
            value=True,
            help=(
                "Adds noise_duration seconds of silence before your speech so the "
                "algorithm can measure the noise without eating into speech. Uncheck "
                "if your WAV already starts with silence."
            ),
        )

    uploaded_clean = st.file_uploader(
        "Upload a clean speech WAV file",
        type=["wav"],
    )

    if uploaded_clean is None:
        st.info("Upload a clean speech `.wav` file above to run the experiment.")
        return

    if not selected_noises:
        st.warning("Select at least one noise type in the sidebar.")
        return

    try:
        sample_rate, clean_audio = load_wav_bytes(uploaded_clean.getvalue())
    except Exception as exc:
        st.error(f"Could not read the uploaded WAV file ({exc}).")
        return

    clean_f64 = clean_audio.astype(np.float64)
    noise_samples = int(round(noise_duration * sample_rate))

    if prepend_silence:
        if len(clean_f64) < int(round(0.5 * sample_rate)):
            st.warning("Please upload a clean speech clip at least 0.5 seconds long.")
            return
        clean_full = np.concatenate([np.zeros(noise_samples, dtype=np.float64), clean_f64])
        speech_start_idx = noise_samples
    else:
        if len(clean_f64) <= int(round((noise_duration + 1.0) * sample_rate)):
            st.warning(
                f"Without a prepended intro, the WAV must be longer than "
                f"{noise_duration + 1.0:.2f} s."
            )
            return
        clean_full = clean_f64
        speech_start_idx = noise_samples

    if mean_power(clean_full[speech_start_idx:]) <= 0.0:
        st.warning("The speech portion of the uploaded WAV is silent (zero power).")
        return

    st.caption(
        f"**Clean speech:** {uploaded_clean.name} — "
        f"{len(clean_audio) / sample_rate:.2f} s @ {sample_rate} Hz"
    )

    with st.spinner("Running spectral subtraction experiment..."):
        table_df = run_snr_table_experiment(
            clean_full=clean_full,
            speech_start_idx=speech_start_idx,
            sample_rate=sample_rate,
            selected_noises=selected_noises,
            noise_duration=noise_duration,
            alpha=alpha_table,
            beta=beta,
            frame_size=frame_size,
        )
        sweep_df = run_alpha_sweep(
            clean_full=clean_full,
            speech_start_idx=speech_start_idx,
            sample_rate=sample_rate,
            selected_noises=selected_noises,
            sweep_target_snr=sweep_target_snr,
            noise_duration=noise_duration,
            beta=beta,
            frame_size=frame_size,
        )

    st.subheader(f"1. True SNR Table (α = {alpha_table:.1f}, β = {beta:.2f})")
    st.dataframe(table_df, width="stretch", hide_index=True)

    st.download_button(
        label="Download SNR Table (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="spectral_subtraction_snr_results.csv",
        mime="text/csv",
    )

    st.subheader(
        f"2. True SNR Gain vs. Alpha (0.0 to 5.0, step 0.25) at {sweep_target_snr} dB Input SNR"
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for noise_type in selected_noises:
        sub = sweep_df[sweep_df["Noise Type"] == noise_type]
        ax.plot(
            sub["Alpha"],
            sub["True SNR Gain (dB)"],
            marker="o",
            markersize=4,
            linewidth=1.8,
            label=noise_type,
        )

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, label="No change (0 dB)")
    ax.set_title(f"True SNR Gain vs. α (Target Input SNR = {sweep_target_snr} dB)")
    ax.set_xlabel("Noise subtraction strength (α)")
    ax.set_ylabel("True SNR Gain (dB)")
    ax.set_xticks(np.arange(0.0, 5.1, 0.5))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        label="Download Alpha Sweep Data (CSV)",
        data=sweep_df.to_csv(index=False).encode("utf-8"),
        file_name="spectral_subtraction_alpha_sweep.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
