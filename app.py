"""Science Fair Audio Noise Canceller — Minimal Single-Screen Dashboard.

Records audio from a selected microphone at its native sample rate, converts it
to 16 kHz mono via simple resampling (or accepts a WAV upload backup), removes
steady background noise using pure NumPy spectral subtraction, and visualizes
Original vs. Cleaned audio side-by-side via a single Web Audio HTML component.
"""

import base64
from datetime import datetime
import io
import json
import queue
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile  # Used ONLY to read/write WAV file bytes (no DSP).
try:
    import sounddevice as sd
except Exception:
    # Cloud hosts (e.g., Streamlit Community Cloud) may lack PortAudio / a microphone.
    sd = None
import streamlit as st
import streamlit.components.v1 as components

from spectral_subtraction import compute_metrics, mean_power, spectral_subtract

TARGET_SAMPLE_RATE = 16000  # Standard 16 kHz mono rate after simple resampling


def load_wav_bytes(wav_bytes):
    """Read WAV bytes into a mono float32 NumPy array in [-1, 1]."""
    sample_rate, data = wavfile.read(io.BytesIO(wav_bytes))

    if data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    elif data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    else:
        audio = data.astype(np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return int(sample_rate), np.clip(audio, -1.0, 1.0)


def to_wav_bytes(audio, sample_rate):
    """Encode a mono float array in [-1, 1] as 16-bit PCM WAV bytes."""
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    buffer = io.BytesIO()
    wavfile.write(buffer, int(sample_rate), pcm16)
    return buffer.getvalue()


def format_db(value, signed=False):
    """Format a decibel metric, or return 'Not measurable' when None."""
    if value is None:
        return "Not measurable"
    return f"{value:+.2f} dB" if signed else f"{value:.2f} dB"


def to_db_spectrum(magnitude):
    """Convert a linear magnitude spectrum to decibels for plotting."""
    return 20.0 * np.log10(np.maximum(magnitude, 1e-8))


def downsample_peaks(audio, max_points=360):
    """Return compact [min, max] amplitude envelope for the static overview waveform."""
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = len(data)
    if n == 0:
        return []
    bins = min(max_points, n)
    edges = np.linspace(0, n, bins + 1, dtype=int)
    mins = []
    maxs = []
    for i in range(bins):
        seg = data[edges[i] : max(edges[i + 1], edges[i] + 1)]
        mins.append(round(float(np.min(seg)), 4))
        maxs.append(round(float(np.max(seg)), 4))
    return [mins, maxs]


def get_input_devices():
    """Return input-capable audio devices formatted as 'name (driver)'."""
    if sd is None:
        return [], []
    try:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception:
        return [], []

    try:
        default_in = sd.default.device[0]
        default_in = int(default_in) if default_in is not None else -1
    except Exception:
        default_in = -1

    input_devices = []
    driver_names = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        hostapi_idx = int(dev.get("hostapi", 0))
        driver = hostapis[hostapi_idx]["name"] if hostapi_idx < len(hostapis) else "Unknown"
        if driver not in driver_names:
            driver_names.append(driver)

        raw_rate = dev.get("default_samplerate", TARGET_SAMPLE_RATE)
        native_rate = int(round(raw_rate)) if raw_rate and raw_rate > 0 else TARGET_SAMPLE_RATE
        input_devices.append(
            {
                "index": idx,
                "name": dev["name"],
                "driver": driver,
                "label": f"{dev['name']} ({driver})",
                "default_samplerate": native_rate,
                "max_input_channels": int(dev["max_input_channels"]),
                "is_default": idx == default_in,
            }
        )

    return input_devices, driver_names


def resample_to_16k_mono(recording, native_rate, target_rate=TARGET_SAMPLE_RATE):
    """Convert a recording to mono and resample to 16 kHz using linear interpolation.

    Note: Resampling only changes the number of samples per second to 16 kHz.
    It is NOT noise reduction and does not remove background noise.
    """
    data = np.asarray(recording, dtype=np.float32)
    if data.ndim > 1:
        mono = np.mean(data, axis=1).astype(np.float32)
    else:
        mono = data.reshape(-1).astype(np.float32)

    if len(mono) == 0 or native_rate == target_rate:
        return np.clip(mono, -1.0, 1.0)

    duration = len(mono) / float(native_rate)
    new_length = max(1, int(round(duration * target_rate)))
    old_times = np.linspace(0.0, duration, num=len(mono), endpoint=False)
    new_times = np.linspace(0.0, duration, num=new_length, endpoint=False)
    resampled = np.interp(new_times, old_times, mono).astype(np.float32)
    return np.clip(resampled, -1.0, 1.0)


def record_from_device(device_info, duration_seconds):
    """Record audio at the selected device's native default sample rate."""
    native_rate = device_info["default_samplerate"]
    num_frames = int(round(duration_seconds * native_rate))
    channels = 1
    try:
        sd.check_input_settings(
            device=device_info["index"],
            channels=1,
            samplerate=native_rate,
        )
    except Exception:
        if device_info["max_input_channels"] > 1:
            channels = device_info["max_input_channels"]

    recording = sd.rec(
        num_frames,
        samplerate=native_rate,
        channels=channels,
        dtype="float32",
        device=device_info["index"],
    )
    sd.wait()
    return recording, native_rate


def render_level_meter(placeholder, peak, rms):
    """Render a lightweight HTML volume bar that turns red when peak > 0.95."""
    db_rms = 20.0 * np.log10(max(rms, 1e-6))
    level_pct = int(round(np.clip((db_rms + 60.0) / 60.0, 0.0, 1.0) * 100))
    clipping = peak > 0.95
    bar_color = "#e03131" if clipping else "#2ecc71"
    clip_tag = " — CLIPPING!" if clipping else ""
    placeholder.markdown(
        f"""
        <div style="font-size:0.82rem;margin-bottom:3px;color:#e6edf3;">
            <strong>Level:</strong> {level_pct}% ({db_rms:.1f} dBFS, peak {peak:.2f}){clip_tag}
        </div>
        <div style="width:100%;height:14px;background:#21262d;border-radius:6px;overflow:hidden;">
            <div style="width:{level_pct}%;height:100%;background:{bar_color};transition:width 0.08s linear;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def record_live_with_visuals(device_info, duration_seconds, noise_duration):
    """Record using sounddevice.InputStream callback with live ~10 Hz visuals."""
    native_rate = device_info["default_samplerate"]
    channels = 1
    try:
        sd.check_input_settings(
            device=device_info["index"],
            channels=1,
            samplerate=native_rate,
        )
    except Exception:
        if device_info["max_input_channels"] > 1:
            channels = device_info["max_input_channels"]

    audio_queue = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        audio_queue.put(indata.copy())

    window_samples = int(round(2.0 * native_rate))
    rolling = np.zeros(window_samples, dtype=np.float32)
    recorded_chunks = []
    fft_size = 512
    fft_window = np.hanning(fft_size)
    fft_norm = max(float(np.sum(fft_window)) / 2.0, 1.0)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / native_rate)

    status_placeholder = st.empty()
    level_placeholder = st.empty()
    plot_placeholder = st.empty()

    fig_live, (ax_wave, ax_spec) = plt.subplots(1, 2, figsize=(10, 2.5))
    fig_live.patch.set_facecolor("#0f1117")
    for ax in (ax_wave, ax_spec):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    max_points = 400
    t_placeholder = np.linspace(-2.0, 0.0, max_points)
    wave_line, = ax_wave.plot(t_placeholder, np.zeros(max_points), color="#4dabf7", linewidth=1.0)
    ax_wave.set_title("Live Waveform (last 2 s)", color="#e6edf3", fontsize=10)
    ax_wave.set_xlim(-2.0, 0.0)
    ax_wave.set_ylim(-1.0, 1.0)
    ax_wave.grid(color="#30363d", alpha=0.5)

    spec_line, = ax_spec.plot(freqs, np.full_like(freqs, -100.0), color="#ff922b", linewidth=1.0)
    ax_spec.set_title("Live Spectrum (latest 512 samples)", color="#e6edf3", fontsize=10)
    ax_spec.set_xlim(0.0, float(freqs[-1]))
    ax_spec.set_ylim(-100.0, 0.0)
    ax_spec.grid(color="#30363d", alpha=0.5)
    fig_live.tight_layout()

    start_time = time.monotonic()
    stream = sd.InputStream(
        samplerate=native_rate,
        channels=channels,
        dtype="float32",
        device=device_info["index"],
        callback=audio_callback,
    )
    try:
        with stream:
            while True:
                elapsed = time.monotonic() - start_time
                if elapsed >= duration_seconds:
                    break

                recent_blocks = []
                while not audio_queue.empty():
                    block = audio_queue.get_nowait()
                    recorded_chunks.append(block)
                    mono_block = np.mean(block, axis=1) if block.ndim > 1 else block.reshape(-1)
                    recent_blocks.append(mono_block.astype(np.float32))

                if recent_blocks:
                    new_data = np.concatenate(recent_blocks)
                    if len(new_data) >= window_samples:
                        rolling[:] = new_data[-window_samples:]
                    else:
                        shift = len(new_data)
                        rolling[:-shift] = rolling[shift:]
                        rolling[-shift:] = new_data
                    meter_chunk = new_data
                else:
                    meter_chunk = rolling[-max(1, int(0.1 * native_rate)) :]

                if elapsed < noise_duration:
                    remaining_noise = max(0.0, noise_duration - elapsed)
                    status_placeholder.warning(
                        f"Stay quiet: learning noise ({remaining_noise:.1f} s left)"
                    )
                else:
                    remaining_total = max(0.0, duration_seconds - elapsed)
                    status_placeholder.success(
                        f"Speak now ({remaining_total:.1f} s left)"
                    )

                peak = float(np.max(np.abs(meter_chunk))) if len(meter_chunk) > 0 else 0.0
                rms = (
                    float(np.sqrt(np.mean(np.square(meter_chunk, dtype=np.float64))))
                    if len(meter_chunk) > 0
                    else 0.0
                )
                render_level_meter(level_placeholder, peak, rms)

                step = max(1, len(rolling) // max_points)
                wave_ds = rolling[::step]
                t_ds = np.linspace(-2.0, 0.0, len(wave_ds))
                wave_line.set_data(t_ds, wave_ds)

                latest_512 = rolling[-fft_size:]
                mag = np.abs(np.fft.rfft(latest_512 * fft_window)) / fft_norm
                mag_db = 20.0 * np.log10(np.maximum(mag, 1e-5))
                spec_line.set_data(freqs, mag_db)

                plot_placeholder.pyplot(fig_live)
                time.sleep(0.1)

        while not audio_queue.empty():
            recorded_chunks.append(audio_queue.get_nowait())
    finally:
        plt.close(fig_live)
        status_placeholder.empty()
        level_placeholder.empty()
        plot_placeholder.empty()

    if recorded_chunks:
        full_recording = np.concatenate(recorded_chunks, axis=0)
    else:
        full_recording = np.zeros((0, 1), dtype=np.float32)

    return full_recording, native_rate


def format_recording_error(exc, device_info):
    """Return a clear, beginner-friendly error message suggesting the WAV backup."""
    msg = str(exc)
    lower = msg.lower()
    rate = device_info["default_samplerate"]
    label = device_info["label"]

    if "sample rate" in lower or "invalid samplerate" in lower:
        reason = (
            f"Unsupported sample rate ({rate} Hz) on **{label}**. "
            "Try switching the audio driver filter (e.g., MME or DirectSound) "
            "or picking another microphone."
        )
    elif any(
        term in lower
        for term in ("busy", "unavailable", "in use", "access", "host error", "device")
    ):
        reason = (
            f"Microphone **{label}** appears busy or unavailable "
            "(another app may be using it, or microphone permission is blocked). "
            "Close other apps using the mic, try another driver, or pick another device."
        )
    else:
        reason = f"Could not record from **{label}** ({msg})."

    return f"{reason} As a backup, open **Controls** and upload a `.wav` file."


def compute_playback_gain(
    original,
    cleaned,
    sample_rate,
    noise_duration,
    max_peak=0.95,
    max_gain_db=12.0,
):
    """Compute loudness-matching gain for cleaned playback and WAV download only.

    Uses RMS after the noise-sample section. Limits the gain so peak <= 0.95
    and caps it at +12 dB. Returns 1.0 if either speech RMS is zero.
    """
    orig = np.asarray(original, dtype=np.float64).reshape(-1)
    cln = np.asarray(cleaned, dtype=np.float64).reshape(-1)
    noise_samples = min(int(round(noise_duration * sample_rate)), len(orig), len(cln))
    orig_speech = orig[noise_samples:]
    cln_speech = cln[noise_samples:]

    orig_rms = float(np.sqrt(np.mean(np.square(orig_speech)))) if len(orig_speech) > 0 else 0.0
    cln_rms = float(np.sqrt(np.mean(np.square(cln_speech)))) if len(cln_speech) > 0 else 0.0
    cln_peak = float(np.max(np.abs(cln))) if len(cln) > 0 else 0.0

    if orig_rms <= 0.0 or cln_rms <= 0.0 or cln_peak <= 0.0:
        return 1.0

    raw_gain = orig_rms / cln_rms
    max_linear_from_db = 10.0 ** (max_gain_db / 20.0)
    max_linear_from_peak = max_peak / cln_peak
    return float(min(raw_gain, max_linear_from_db, max_linear_from_peak))


def build_dual_player_html(
    orig_wav_bytes,
    clean_wav_bytes,
    orig_audio,
    clean_audio,
    sample_rate,
    noise_duration,
    clean_playback_gain=1.0,
):
    """Build ONE self-contained Web Audio AnalyserNode dual-panel HTML component.

    Note: The Cleaned panel connects AnalyserNode BEFORE GainNode so that
    loudness matching boosts playback audio without changing the graphs.
    """
    orig_b64 = base64.b64encode(orig_wav_bytes).decode("ascii")
    clean_b64 = base64.b64encode(clean_wav_bytes).decode("ascii")
    duration = len(orig_audio) / float(sample_rate)
    noise_frac = float(np.clip(noise_duration / max(duration, 1e-6), 0.0, 1.0))

    # Fixed identical y-axis chosen ONCE from the ORIGINAL recording's peak.
    orig_peak = float(np.max(np.abs(orig_audio))) if len(orig_audio) > 0 else 0.05
    y_lim = max(orig_peak, 0.05) * 1.1

    orig_env = downsample_peaks(orig_audio, max_points=360)
    clean_env = downsample_peaks(clean_audio, max_points=360)
    payload_json = json.dumps(
        {
            "duration": duration,
            "sampleRate": int(sample_rate),
            "noiseFrac": noise_frac,
            "yLim": y_lim,
            "origEnv": orig_env,
            "cleanEnv": clean_env,
            "cleanPlaybackGain": float(clean_playback_gain),
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0f1117;
    color: #e6edf3;
    overflow: hidden;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    padding: 2px;
  }}
  .panel {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .panel.orig {{ border-top: 3px solid #4dabf7; }}
  .panel.clean {{ border-top: 3px solid #2ecc71; }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .title {{
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.2px;
  }}
  .panel.orig .title {{ color: #4dabf7; }}
  .panel.clean .title {{ color: #2ecc71; }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  button.play-btn {{
    border: none;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    color: #0b0e14;
    min-width: 78px;
    transition: opacity 0.12s ease;
  }}
  button.play-btn:hover {{ opacity: 0.88; }}
  .panel.orig button.play-btn {{ background: #4dabf7; }}
  .panel.clean button.play-btn {{ background: #2ecc71; }}
  .time-readout {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: #8b949e;
  }}
  .canvas-label {{
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #8b949e;
    margin-bottom: -4px;
  }}
  canvas {{
    width: 100%;
    display: block;
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 6px;
  }}
  canvas.live-wave {{ height: 118px; }}
  canvas.live-spec {{ height: 118px; }}
  canvas.overview {{ height: 52px; cursor: pointer; }}
</style>
</head>
<body>
<div class="grid">
  <div class="panel orig" id="panel-orig">
    <div class="header">
      <div class="title">Original (with noise)</div>
      <div class="controls">
        <span class="time-readout" id="time-orig">0.00 / {duration:.2f} s</span>
        <button class="play-btn" id="btn-orig">Play</button>
      </div>
    </div>
    <div class="canvas-label">
      <span>Live Waveform (last 2 s)</span>
      <span>±{y_lim:.2f}</span>
    </div>
    <canvas class="live-wave" id="wave-orig"></canvas>
    <div class="canvas-label">
      <span>Live Frequency Spectrum (fftSize 1024)</span>
      <span>-100 to 0 dB</span>
    </div>
    <canvas class="live-spec" id="spec-orig"></canvas>
    <div class="canvas-label">
      <span>Full Waveform Overview (shaded = noise sample)</span>
      <span>Click to seek</span>
    </div>
    <canvas class="overview" id="ov-orig"></canvas>
    <audio id="audio-orig" preload="auto" src="data:audio/wav;base64,{orig_b64}"></audio>
  </div>

  <div class="panel clean" id="panel-clean">
    <div class="header">
      <div class="title">Cleaned</div>
      <div class="controls">
        <span class="time-readout" id="time-clean">0.00 / {duration:.2f} s</span>
        <button class="play-btn" id="btn-clean">Play</button>
      </div>
    </div>
    <div class="canvas-label">
      <span>Live Waveform (last 2 s)</span>
      <span>±{y_lim:.2f}</span>
    </div>
    <canvas class="live-wave" id="wave-clean"></canvas>
    <div class="canvas-label">
      <span>Live Frequency Spectrum (fftSize 1024)</span>
      <span>-100 to 0 dB</span>
    </div>
    <canvas class="live-spec" id="spec-clean"></canvas>
    <div class="canvas-label">
      <span>Full Waveform Overview (shaded = noise sample)</span>
      <span>Click to seek</span>
    </div>
    <canvas class="overview" id="ov-clean"></canvas>
    <audio id="audio-clean" preload="auto" src="data:audio/wav;base64,{clean_b64}"></audio>
  </div>
</div>

<script>
const CFG = {payload_json};
const FFT_SIZE = 1024;
const SCROLL_SECONDS = 2.0;
const SCROLL_POINTS = 240; // ~2 s scrolling history updated by requestAnimationFrame

function fitCanvas(canvas) {{
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(100, Math.round(rect.width * dpr));
  const h = Math.max(40, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {{
    canvas.width = w;
    canvas.height = h;
  }}
  return {{ w, h, dpr }};
}}

function createPanel(key, color, envData) {{
  const audio = document.getElementById("audio-" + key);
  const btn = document.getElementById("btn-" + key);
  const timeEl = document.getElementById("time-" + key);
  const waveCanvas = document.getElementById("wave-" + key);
  const specCanvas = document.getElementById("spec-" + key);
  const ovCanvas = document.getElementById("ov-" + key);

  const panel = {{
    key,
    color,
    envData,
    audio,
    btn,
    timeEl,
    waveCanvas,
    specCanvas,
    ovCanvas,
    ctx: null,
    analyser: null,
    timeBuf: new Float32Array(FFT_SIZE),
    freqBuf: new Float32Array(FFT_SIZE / 2),
    history: new Float32Array(SCROLL_POINTS),
    lastPushMs: 0,
    isConnected: false,
  }};

  panel.ensureAudio = async function () {{
    if (!panel.ctx) {{
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      panel.ctx = new AudioCtx();
    }}
    if (panel.ctx.state === "suspended") {{
      await panel.ctx.resume();
    }}
    if (!panel.isConnected) {{
      const src = panel.ctx.createMediaElementSource(panel.audio);
      const analyser = panel.ctx.createAnalyser();
      analyser.fftSize = FFT_SIZE;
      analyser.minDecibels = -100;
      analyser.maxDecibels = 0;
      analyser.smoothingTimeConstant = 0.72;
      src.connect(analyser);
      // Connect GainNode AFTER AnalyserNode so loudness matching only affects
      // speaker playback, keeping the live waveform & spectrum unboosted.
      if (panel.key === "clean") {{
        const gainNode = panel.ctx.createGain();
        gainNode.gain.value = CFG.cleanPlaybackGain;
        analyser.connect(gainNode);
        gainNode.connect(panel.ctx.destination);
        panel.gainNode = gainNode;
      }} else {{
        analyser.connect(panel.ctx.destination);
      }}
      panel.analyser = analyser;
      panel.isConnected = true;
    }}
  }};

  panel.drawLiveWave = function () {{
    const {{ w, h, dpr }} = fitCanvas(panel.waveCanvas);
    const ctx = panel.waveCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    // Zero line and subtle ±50% grid lines
    ctx.strokeStyle = "#21262d";
    ctx.lineWidth = Math.max(1, dpr * 0.8);
    [0.25, 0.5, 0.75].forEach((f) => {{
      const y = f * h;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }});

    const hist = panel.history;
    const mid = h / 2;
    const scale = (h / 2) * 0.92 / CFG.yLim;

    ctx.strokeStyle = panel.color;
    ctx.lineWidth = Math.max(1.2, 1.5 * dpr);
    ctx.beginPath();
    for (let i = 0; i < hist.length; i++) {{
      const x = (i / (hist.length - 1)) * w;
      const val = Math.max(-CFG.yLim, Math.min(CFG.yLim, hist[i]));
      const y = mid - val * scale;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }}
    ctx.stroke();
  }};

  panel.drawLiveSpec = function () {{
    const {{ w, h, dpr }} = fitCanvas(panel.specCanvas);
    const ctx = panel.specCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    // Fixed -100 to 0 dB grid lines (-25, -50, -75 dB)
    ctx.strokeStyle = "#21262d";
    ctx.lineWidth = Math.max(1, dpr * 0.8);
    [-25, -50, -75].forEach((db) => {{
      const y = ((-db) / 100) * h;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }});

    if (!panel.analyser) return;
    const fb = panel.freqBuf;
    const bins = fb.length;
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let i = 0; i < bins; i++) {{
      const db = Math.max(-100, Math.min(0, Number.isFinite(fb[i]) ? fb[i] : -100));
      const x = (i / (bins - 1)) * w;
      const y = ((-db) / 100) * h;
      ctx.lineTo(x, y);
    }}
    ctx.lineTo(w, h);
    ctx.closePath();

    ctx.globalAlpha = 0.22;
    ctx.fillStyle = panel.color;
    ctx.fill();
    ctx.globalAlpha = 1.0;

    ctx.beginPath();
    for (let i = 0; i < bins; i++) {{
      const db = Math.max(-100, Math.min(0, Number.isFinite(fb[i]) ? fb[i] : -100));
      const x = (i / (bins - 1)) * w;
      const y = ((-db) / 100) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }}
    ctx.strokeStyle = panel.color;
    ctx.lineWidth = Math.max(1.2, 1.4 * dpr);
    ctx.stroke();
  }};

  panel.drawOverview = function () {{
    const {{ w, h, dpr }} = fitCanvas(panel.ovCanvas);
    const ctx = panel.ovCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    // Noise-sample shaded region
    const noiseW = CFG.noiseFrac * w;
    ctx.fillStyle = "rgba(255, 169, 77, 0.22)";
    ctx.fillRect(0, 0, noiseW, h);

    const mins = panel.envData[0] || [];
    const maxs = panel.envData[1] || [];
    const mid = h / 2;
    const scale = (h / 2) * 0.92 / CFG.yLim;

    ctx.strokeStyle = panel.color;
    ctx.lineWidth = Math.max(1, dpr * 0.9);
    for (let i = 0; i < mins.length; i++) {{
      const x = (i / Math.max(1, mins.length - 1)) * w;
      const yMin = mid - Math.max(-CFG.yLim, Math.min(CFG.yLim, mins[i])) * scale;
      const yMax = mid - Math.max(-CFG.yLim, Math.min(CFG.yLim, maxs[i])) * scale;
      ctx.beginPath();
      ctx.moveTo(x, yMin);
      ctx.lineTo(x, yMax);
      ctx.stroke();
    }}

    // Moving playhead
    const dur = Number.isFinite(panel.audio.duration) && panel.audio.duration > 0
      ? panel.audio.duration
      : CFG.duration;
    const frac = dur > 0 ? Math.max(0, Math.min(1, panel.audio.currentTime / dur)) : 0;
    const px = frac * w;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = Math.max(1.5, 2 * dpr);
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }};

  panel.ovCanvas.addEventListener("click", (e) => {{
    const rect = panel.ovCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const dur = Number.isFinite(panel.audio.duration) && panel.audio.duration > 0
      ? panel.audio.duration
      : CFG.duration;
    panel.audio.currentTime = frac * dur;
    panel.drawOverview();
    panel.timeEl.textContent = `${{panel.audio.currentTime.toFixed(2)}} / ${{dur.toFixed(2)}} s`;
  }});

  panel.audio.addEventListener("ended", () => {{
    panel.btn.textContent = "Play";
  }});

  return panel;
}}

const origPanel = createPanel("orig", "#4dabf7", CFG.origEnv);
const cleanPanel = createPanel("clean", "#2ecc71", CFG.cleanEnv);
const panels = [origPanel, cleanPanel];

function togglePlay(active, other) {{
  active.btn.addEventListener("click", async () => {{
    try {{
      await active.ensureAudio();
    }} catch (err) {{
      console.error("AudioContext error:", err);
    }}
    if (active.audio.paused) {{
      if (!other.audio.paused) {{
        other.audio.pause();
        other.btn.textContent = "Play";
      }}
      if (active.audio.ended || active.audio.currentTime >= (active.audio.duration || CFG.duration)) {{
        active.audio.currentTime = 0;
        active.history.fill(0);
      }}
      try {{
        await active.audio.play();
        active.btn.textContent = "Pause";
      }} catch (err) {{
        console.error("Play error:", err);
      }}
    }} else {{
      active.audio.pause();
      active.btn.textContent = "Play";
    }}
  }});
}}

togglePlay(origPanel, cleanPanel);
togglePlay(cleanPanel, origPanel);

function frame(nowMs) {{
  panels.forEach((p) => {{
    const playing = !p.audio.paused && !p.audio.ended;
    if (playing && p.analyser) {{
      p.analyser.getFloatTimeDomainData(p.timeBuf);
      p.analyser.getFloatFrequencyData(p.freqBuf);

      // Push ~1 sample per ~8.3 ms to scroll smoothly across 2 seconds (240 points)
      if (nowMs - p.lastPushMs >= (SCROLL_SECONDS * 1000) / SCROLL_POINTS) {{
        p.lastPushMs = nowMs;
        // Take peak-preserving representative value from latest window slice
        let sample = 0;
        let maxAbs = -1;
        const start = Math.max(0, p.timeBuf.length - 128);
        for (let i = start; i < p.timeBuf.length; i++) {{
          const a = Math.abs(p.timeBuf[i]);
          if (a > maxAbs) {{
            maxAbs = a;
            sample = p.timeBuf[i];
          }}
        }}
        p.history.copyWithin(0, 1);
        p.history[p.history.length - 1] = sample;
      }}
    }}
    const dur = Number.isFinite(p.audio.duration) && p.audio.duration > 0
      ? p.audio.duration
      : CFG.duration;
    p.timeEl.textContent = `${{p.audio.currentTime.toFixed(2)}} / ${{dur.toFixed(2)}} s`;
    p.drawLiveWave();
    p.drawLiveSpec();
    p.drawOverview();
  }});
  requestAnimationFrame(frame);
}}

window.addEventListener("resize", () => {{
  panels.forEach((p) => {{
    p.drawLiveWave();
    p.drawLiveSpec();
    p.drawOverview();
  }});
}});

requestAnimationFrame(frame);
</script>
</body>
</html>"""


def render_experiment_tab():
    """Render the Experiment benchmark directly inside the Experiment tab."""
    import pandas as pd
    from pages.Experiment import (
        NOISE_TYPES,
        TARGET_SNRS_DB,
        run_alpha_sweep,
        run_snr_table_experiment,
    )

    st.caption(
        "Upload one clean speech WAV file to mix with synthetic steady noises at "
        "0, 5, 10, and 15 dB true SNR and sweep α from 0.0 to 5.0 (step 0.25)."
    )

    exp_c1, exp_c2, exp_c3 = st.columns([2, 1, 1])
    with exp_c1:
        uploaded_clean = st.file_uploader(
            "Upload clean speech WAV",
            type=["wav"],
            key="exp_tab_clean_wav",
        )
    with exp_c2:
        sweep_target_snr = st.selectbox(
            "Target SNR for α sweep (dB)",
            options=TARGET_SNRS_DB,
            index=1,
            key="exp_tab_sweep_snr",
        )
    with exp_c3:
        prepend_silence = st.checkbox(
            "Prepend quiet intro",
            value=True,
            key="exp_tab_prepend",
            help="Adds noise-sample silence before speech.",
        )

    with st.popover("Experiment settings"):
        selected_noises = st.multiselect(
            "Noise types",
            options=NOISE_TYPES,
            default=NOISE_TYPES,
            key="exp_tab_noises",
        )
        exp_noise_dur = st.slider(
            "Noise sample duration (s)", 0.2, 2.0, 0.7, 0.1, key="exp_tab_ndur"
        )
        exp_alpha = st.slider(
            "Table α", 0.0, 5.0, 1.5, 0.1, key="exp_tab_alpha"
        )
        exp_beta = st.slider(
            "Spectral floor (β)", 0.00, 0.25, 0.05, 0.01, key="exp_tab_beta"
        )
        exp_frame = st.selectbox(
            "Frame size", [256, 512, 1024, 2048], index=1, key="exp_tab_frame"
        )

    if uploaded_clean is None:
        st.info("Upload a clean speech `.wav` file above to run the experiment.")
        return
    if not selected_noises:
        st.warning("Select at least one noise type in Experiment settings.")
        return

    try:
        sr, clean_audio = load_wav_bytes(uploaded_clean.getvalue())
    except Exception as exc:
        st.error(f"Could not read the uploaded WAV file ({exc}).")
        return

    clean_f64 = clean_audio.astype(np.float64)
    noise_samples = int(round(exp_noise_dur * sr))
    if prepend_silence:
        if len(clean_f64) < int(round(0.5 * sr)):
            st.warning("Please upload a clean speech clip at least 0.5 seconds long.")
            return
        clean_full = np.concatenate([np.zeros(noise_samples, dtype=np.float64), clean_f64])
        speech_start_idx = noise_samples
    else:
        if len(clean_f64) <= int(round((exp_noise_dur + 1.0) * sr)):
            st.warning(f"Without a prepended intro, the WAV must be longer than {exp_noise_dur + 1.0:.2f} s.")
            return
        clean_full = clean_f64
        speech_start_idx = noise_samples

    if mean_power(clean_full[speech_start_idx:]) <= 0.0:
        st.warning("The speech portion of the uploaded WAV is silent.")
        return

    with st.spinner("Running spectral subtraction experiment..."):
        table_df = run_snr_table_experiment(
            clean_full, speech_start_idx, sr, selected_noises,
            exp_noise_dur, exp_alpha, exp_beta, exp_frame,
        )
        sweep_df = run_alpha_sweep(
            clean_full, speech_start_idx, sr, selected_noises,
            sweep_target_snr, exp_noise_dur, exp_beta, exp_frame,
        )

    c_tbl, c_plt = st.columns([1.05, 1.0])
    with c_tbl:
        st.markdown(f"**True SNR Table (α = {exp_alpha:.1f}, β = {exp_beta:.2f})**")
        st.dataframe(table_df, width="stretch", hide_index=True, height=310)
        st.download_button(
            "Download SNR Table (CSV)",
            data=table_df.to_csv(index=False).encode("utf-8"),
            file_name="spectral_subtraction_snr_results.csv",
            mime="text/csv",
            key="exp_tab_dl_tbl",
        )

    with c_plt:
        st.markdown(f"**True SNR Gain vs. α (Target {sweep_target_snr} dB)**")
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        fig.patch.set_facecolor("#0f1117")
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        for noise_type in selected_noises:
            sub = sweep_df[sweep_df["Noise Type"] == noise_type]
            ax.plot(
                sub["Alpha"],
                sub["True SNR Gain (dB)"],
                marker="o",
                markersize=3.5,
                linewidth=1.6,
                label=noise_type,
            )
        ax.axhline(0.0, color="#8b949e", linestyle="--", linewidth=0.9)
        ax.set_xlabel("α", color="#e6edf3", fontsize=9)
        ax.set_ylabel("True SNR Gain (dB)", color="#e6edf3", fontsize=9)
        ax.set_xticks(np.arange(0.0, 5.1, 0.5))
        ax.grid(color="#30363d", alpha=0.5)
        ax.legend(fontsize=7, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.download_button(
            "Download Alpha Sweep (CSV)",
            data=sweep_df.to_csv(index=False).encode("utf-8"),
            file_name="spectral_subtraction_alpha_sweep.csv",
            mime="text/csv",
            key="exp_tab_dl_sweep",
        )


def main():
    st.set_page_config(
        page_title="Audio Noise Canceller",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Compact dark styling so the main Dashboard fits on one 1080p screen without scrolling.
    st.markdown(
        """
        <style>
          header[data-testid="stHeader"] {
            height: 2.6rem !important;
            background: transparent !important;
          }
          .block-container {
            padding-top: 3.1rem !important;
            padding-bottom: 0.6rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            max-width: 100% !important;
          }
          h1 {
            font-size: 1.55rem !important;
            padding-top: 0 !important;
            margin-top: 0 !important;
            margin-bottom: 0.15rem !important;
            line-height: 1.25 !important;
          }
          div[data-testid="stMetric"] {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 8px 12px !important;
          }
          div[data-testid="stMetricLabel"] p { font-size: 0.78rem !important; }
          div[data-testid="stMetricValue"] { font-size: 1.25rem !important; }
          div[data-testid="stTabs"] button { padding-top: 0.3rem; padding-bottom: 0.3rem; }
          iframe { border: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "active_audio" not in st.session_state:
        st.session_state["active_audio"] = None
        st.session_state["active_sample_rate"] = None
        st.session_state["active_source_name"] = None
        st.session_state["active_device_info"] = None
        st.session_state["last_upload_token"] = None
        st.session_state["last_browser_audio_token"] = None
        st.session_state["mic_test_result"] = None

    input_devices, driver_names = get_input_devices()

    # Compact top bar: title + popover controls (no sidebar clutter)
    hdr_left, hdr_right = st.columns([3.5, 1.0], vertical_alignment="center")
    with hdr_left:
        st.title("Audio Noise Canceller — Spectral Subtraction")
    with hdr_right:
        with st.popover("⚙ Controls", use_container_width=True):
            selected_device = None
            if not input_devices:
                st.warning("No microphones found. Upload a WAV file below.")
            else:
                driver_options = ["All drivers"] + driver_names
                default_driver_idx = (
                    driver_options.index("MME")
                    if sys.platform.startswith("win") and "MME" in driver_names
                    else 0
                )
                selected_driver = st.selectbox(
                    "Audio driver filter",
                    options=driver_options,
                    index=default_driver_idx,
                    help="On Windows, MME avoids duplicate driver entries.",
                )
                filtered_devices = (
                    input_devices
                    if selected_driver == "All drivers"
                    else [d for d in input_devices if d["driver"] == selected_driver]
                )
                default_mic_idx = next(
                    (i for i, d in enumerate(filtered_devices) if d["is_default"]), 0
                )
                selected_label = st.selectbox(
                    "Input device",
                    options=[d["label"] for d in filtered_devices],
                    index=default_mic_idx,
                    help="Only input-capable devices (max_input_channels > 0).",
                )
                selected_device = next(
                    d for d in filtered_devices if d["label"] == selected_label
                )
                st.caption(
                    f"Native rate: {selected_device['default_samplerate']} Hz "
                    "(resampled to 16 kHz mono; not noise reduction)"
                )

            c_p1, c_p2 = st.columns(2)
            with c_p1:
                record_duration = st.slider("Record duration (s)", 2, 15, 5, 1)
                alpha = st.slider("Strength (α)", 0.0, 5.0, 1.5, 0.1)
                frame_size = st.selectbox("Frame size", [256, 512, 1024, 2048], index=1)
            with c_p2:
                noise_duration = st.slider("Noise sample (s)", 0.2, 2.0, 0.7, 0.1)
                beta = st.slider("Spectral floor (β)", 0.00, 0.25, 0.05, 0.01)
                test_clicked = st.button(
                    "Test mic (2s)",
                    disabled=selected_device is None,
                    use_container_width=True,
                )

            match_loudness = st.toggle(
                "Match loudness",
                value=True,
                help=(
                    "Boosts cleaned playback & download audio to match original speech RMS "
                    "(capped at +12 dB, peak <= 0.95). Graphs and metrics stay unboosted."
                ),
            )
            uploaded_file = st.file_uploader("Upload WAV backup", type=["wav"])

    # Handle backup WAV upload (newest input wins)
    if uploaded_file is not None:
        file_id = getattr(uploaded_file, "file_id", None)
        upload_token = (file_id, uploaded_file.name, uploaded_file.size)
        if upload_token != st.session_state["last_upload_token"]:
            try:
                sr, data = load_wav_bytes(uploaded_file.getvalue())
                st.session_state["active_audio"] = data
                st.session_state["active_sample_rate"] = sr
                st.session_state["active_source_name"] = f"Uploaded WAV: {uploaded_file.name}"
                st.session_state["active_device_info"] = None
                st.session_state["last_upload_token"] = upload_token
            except Exception as exc:
                st.error(f"Could not read the uploaded WAV file ({exc}).")
    else:
        st.session_state["last_upload_token"] = None

    # Three main tabs
    tab_dash, tab_details, tab_exp = st.tabs(["Dashboard", "Details", "Experiment"])

    # --- Compute active processing once if audio exists and passes length guard ---
    audio = st.session_state["active_audio"]
    sample_rate = st.session_state["active_sample_rate"]
    source_name = st.session_state["active_source_name"]
    device_info_line = st.session_state["active_device_info"]

    result = None
    cleaned = None
    metrics = None
    after_wav = None
    download_wav = None
    before_wav = None
    applied_gain = 1.0
    applied_gain_db = 0.0
    too_short_msg = None

    with tab_dash:
        # Action row: Record button (local) or Browser recorder (cloud) + status + Download
        act_rec, act_status, act_dl = st.columns([1.6 if selected_device is None else 1.2, 3.2 if selected_device is None else 3.6, 1.2], vertical_alignment="center")
        record_clicked = False
        browser_audio = None
        with act_rec:
            if selected_device is not None:
                record_clicked = st.button(
                    f"● Record Audio ({record_duration}s)",
                    type="primary",
                    use_container_width=True,
                )
            else:
                browser_audio = st.audio_input(
                    "Record in browser",
                    label_visibility="collapsed",
                )

        # Handle browser recording (Streamlit Cloud / no local sounddevice mic)
        if browser_audio is not None:
            b_file_id = getattr(browser_audio, "file_id", None)
            browser_token = (b_file_id, browser_audio.name, browser_audio.size)
            if browser_token != st.session_state["last_browser_audio_token"]:
                try:
                    sr, data = load_wav_bytes(browser_audio.getvalue())
                    resampled = resample_to_16k_mono(data, sr, TARGET_SAMPLE_RATE)
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    st.session_state["active_audio"] = resampled
                    st.session_state["active_sample_rate"] = TARGET_SAMPLE_RATE
                    st.session_state["active_source_name"] = f"Browser recording (16 kHz mono at {timestamp})"
                    st.session_state["active_device_info"] = "Recorded with: Browser microphone"
                    st.session_state["last_browser_audio_token"] = browser_token
                    audio = st.session_state["active_audio"]
                    sample_rate = st.session_state["active_sample_rate"]
                    source_name = st.session_state["active_source_name"]
                    device_info_line = st.session_state["active_device_info"]
                except Exception as exc:
                    st.error(f"Could not read the browser recording ({exc}).")
        else:
            st.session_state["last_browser_audio_token"] = None

        # Handle mic test result display
        if test_clicked and selected_device is not None:
            try:
                with st.spinner(f"Testing {selected_device['name']} (2s)..."):
                    test_rec, native_rate = record_from_device(selected_device, 2.0)
                test_mono = resample_to_16k_mono(test_rec, native_rate, TARGET_SAMPLE_RATE)
                rms = float(np.sqrt(np.mean(np.square(test_mono, dtype=np.float64))))
                peak = float(np.max(np.abs(test_mono))) if len(test_mono) > 0 else 0.0
                db_rms = 20.0 * np.log10(max(rms, 1e-6))
                level = float(np.clip((db_rms + 60.0) / 60.0, 0.0, 1.0))
                st.session_state["mic_test_result"] = {
                    "device": selected_device["label"],
                    "native_rate": native_rate,
                    "level": level,
                    "db_rms": db_rms,
                    "peak": peak,
                }
            except Exception as exc:
                st.session_state["mic_test_result"] = None
                st.error(format_recording_error(exc, selected_device))

        if record_clicked and selected_device is not None:
            try:
                raw_recording, native_rate = record_live_with_visuals(
                    selected_device, record_duration, noise_duration
                )
                resampled_mono = resample_to_16k_mono(
                    raw_recording, native_rate, TARGET_SAMPLE_RATE
                )
                timestamp = datetime.now().strftime("%H:%M:%S")
                st.session_state["active_audio"] = resampled_mono
                st.session_state["active_sample_rate"] = TARGET_SAMPLE_RATE
                st.session_state["active_source_name"] = (
                    f"Microphone recording ({record_duration}s, 16 kHz mono at {timestamp})"
                )
                st.session_state["active_device_info"] = (
                    f"Recorded with: {selected_device['name']}, {native_rate} Hz"
                )
                audio = st.session_state["active_audio"]
                sample_rate = st.session_state["active_sample_rate"]
                source_name = st.session_state["active_source_name"]
                device_info_line = st.session_state["active_device_info"]
            except Exception as exc:
                st.error(format_recording_error(exc, selected_device))

        if st.session_state["mic_test_result"] is not None:
            tr = st.session_state["mic_test_result"]
            st.progress(
                tr["level"],
                text=(
                    f"Mic test ({tr['device']}, {tr['native_rate']} Hz): "
                    f"{int(round(tr['level'] * 100))}% ({tr['db_rms']:.1f} dBFS, peak {tr['peak']:.2f})"
                ),
            )

        if audio is not None:
            clip_duration = len(audio) / sample_rate
            min_req = noise_duration + 1.0
            if clip_duration <= min_req:
                too_short_msg = (
                    f"Clip is {clip_duration:.2f} s long. It must be longer than "
                    f"{min_req:.2f} s (noise sample {noise_duration:.1f} s + 1.0 s speech) "
                    "to process."
                )
            else:
                result = spectral_subtract(
                    audio=audio,
                    sample_rate=sample_rate,
                    noise_duration=noise_duration,
                    alpha=alpha,
                    beta=beta,
                    frame_size=frame_size,
                )
                cleaned = result["cleaned"]
                metrics = compute_metrics(audio, cleaned, sample_rate, noise_duration)
                applied_gain = (
                    compute_playback_gain(audio, cleaned, sample_rate, noise_duration)
                    if match_loudness
                    else 1.0
                )
                applied_gain_db = float(20.0 * np.log10(max(applied_gain, 1e-12)))
                before_wav = to_wav_bytes(audio, sample_rate)
                # Keep unboosted cleaned WAV for the player's <audio> element (AnalyserNode is pre-gain).
                after_wav = to_wav_bytes(cleaned, sample_rate)
                # Apply loudness-matching gain only to the downloaded WAV.
                download_wav = to_wav_bytes(
                    np.clip(cleaned * applied_gain, -1.0, 1.0), sample_rate
                )

        with act_status:
            if audio is None:
                st.caption("No audio loaded. Click **Record Audio** or upload a `.wav` in **Controls**.")
            else:
                status_text = f"**Active:** {source_name} ({len(audio) / sample_rate:.2f} s @ {sample_rate} Hz)"
                if device_info_line:
                    status_text += f"  |  **{device_info_line}**"
                st.markdown(
                    f"<div style='font-size:0.86rem;color:#c9d1d9;'>{status_text}</div>",
                    unsafe_allow_html=True,
                )

        with act_dl:
            st.download_button(
                "↓ Download WAV",
                data=download_wav if download_wav is not None else b"",
                file_name="cleaned_audio.wav",
                mime="audio/wav",
                disabled=download_wav is None,
                use_container_width=True,
            )

        # Dual-panel Web Audio AnalyserNode playback component
        if audio is None:
            st.info(
                "Click **Record Audio** (stay quiet for ~1 s, then speak) or open "
                "**⚙ Controls** to pick a microphone or upload a `.wav` file."
            )
        elif too_short_msg:
            st.warning(too_short_msg)
            st.audio(to_wav_bytes(audio, sample_rate), format="audio/wav")
        else:
            player_html = build_dual_player_html(
                orig_wav_bytes=before_wav,
                clean_wav_bytes=after_wav,
                orig_audio=audio,
                clean_audio=cleaned,
                sample_rate=sample_rate,
                noise_duration=noise_duration,
                clean_playback_gain=applied_gain,
            )
            components.html(player_html, height=425, scrolling=False)

            # Metrics row under the panels
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Noise Section Drop", format_db(metrics["noise_drop_db"]))
            m2.metric("Estimated SNR Before", format_db(metrics["snr_before_db"]))
            m3.metric("Estimated SNR After", format_db(metrics["snr_after_db"]))
            m4.metric("SNR Improvement", format_db(metrics["snr_gain_db"], signed=True))
            loudness_note = (
                f"Playback loudness gain (Cleaned): **{applied_gain_db:+.2f} dB**"
                + (" (Match loudness ON — graphs & metrics use unboosted audio)." if match_loudness else " (Match loudness OFF).")
            )
            st.caption(
                f"{loudness_note}  SNR is estimated as 10·log10((speech-section power − noise-section power) "
                "/ noise-section power); shows 'Not measurable' when subtracted signal power is not positive."
            )

    with tab_details:
        if result is None:
            st.info("Record or upload a valid clip on the **Dashboard** tab to view waveforms, spectrograms, and average spectra.")
        else:
            # Shared axis ranges
            time_axis = np.arange(len(audio)) / sample_rate
            x_wave_max = float(time_axis[-1]) if len(time_axis) > 0 else 1.0
            y_limit = max(float(np.max(np.abs(audio))), float(np.max(np.abs(cleaned))), 0.05) * 1.1

            # 1. Optional waveform overlay plot
            if st.checkbox("Overlay original and cleaned waveforms in one plot", value=False):
                fig_ov, ax_ov = plt.subplots(figsize=(12, 2.8))
                ax_ov.plot(time_axis, audio, color="#4dabf7", linewidth=0.7, alpha=0.65, label="Original")
                ax_ov.plot(time_axis, cleaned, color="#2ecc71", linewidth=0.7, alpha=0.85, label="Cleaned")
                ax_ov.axvspan(0, noise_duration, color="#ff922b", alpha=0.18, label="Noise sample")
                ax_ov.set_xlim(0.0, x_wave_max)
                ax_ov.set_ylim(-y_limit, y_limit)
                ax_ov.set_xlabel("Time (s)")
                ax_ov.set_ylabel("Amplitude")
                ax_ov.legend(loc="upper right")
                ax_ov.grid(alpha=0.25)
                fig_ov.tight_layout()
                st.pyplot(fig_ov)
                plt.close(fig_ov)

        # 2. How Spectral Subtraction Works (expanded by default)
        with st.expander("How Spectral Subtraction Works", expanded=True):
            st.markdown(
                """
1. **Capture the noise profile:** Average the frequency magnitudes (`np.fft.rfft`) of the quiet opening of the **unpadded** recording.
2. **Pad both ends:** Zero-pad the start and end by one full frame (`frame_size`) so every sample receives full overlapping window coverage.
3. **Slice into overlapping frames:** Break the signal into 50%-overlapping Hann-windowed frames (default 512 samples = 32 ms at 16 kHz).
4. **Subtract noise in frequency space:**
                """
            )
            st.latex(r"|\hat{S}(f)| = \max\big(|X(f)| - \alpha \cdot |N(f)|,\; \beta \cdot |X(f)|\big)")
            st.markdown(
                """
5. **Rebuild & trim:** Reuse the original phase, run `np.fft.irfft`, overlap-add back together, and trim off the one-frame padding.

- **Resampling note:** Recording at the microphone's native rate and converting to 16 kHz mono via `np.interp` only standardizes the sample rate — it is **not** noise reduction.
- **α (strength):** `0.0` leaves the audio unchanged; higher values subtract more noise.
- **β (spectral floor):** Prevents quiet bins from dropping abruptly to zero, reducing watery "musical noise."
                """
            )

        if result is not None:
            # 3. Frequency Spectrograms (shared dB color scale)
            st.subheader("Frequency Spectrograms")
            nfft = frame_size
            noverlap = frame_size // 2
            spec_b, _, _, _ = plt.specgram(audio, NFFT=nfft, Fs=sample_rate, noverlap=noverlap)
            plt.close()
            spec_a, _, _, _ = plt.specgram(cleaned, NFFT=nfft, Fs=sample_rate, noverlap=noverlap)
            plt.close()

            combined_db = 10.0 * np.log10(
                np.maximum(np.concatenate([spec_b.ravel(), spec_a.ravel()]), 1e-12)
            )
            vmax = float(np.max(combined_db))
            vmin = max(float(np.percentile(combined_db, 5)), vmax - 80.0)

            fig_spec, axes_spec = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True)
            axes_spec[0].specgram(
                audio, NFFT=nfft, Fs=sample_rate, noverlap=noverlap, cmap="magma", vmin=vmin, vmax=vmax
            )
            axes_spec[0].set_title("Original (with noise)")
            axes_spec[0].set_xlabel("Time (s)")
            axes_spec[0].set_ylabel("Frequency (Hz)")
            _, _, _, img1 = axes_spec[1].specgram(
                cleaned, NFFT=nfft, Fs=sample_rate, noverlap=noverlap, cmap="magma", vmin=vmin, vmax=vmax
            )
            axes_spec[1].set_title("Cleaned")
            axes_spec[1].set_xlabel("Time (s)")
            fig_spec.colorbar(img1, ax=axes_spec.ravel().tolist(), label="Power (dB)")
            st.pyplot(fig_spec)
            plt.close(fig_spec)

            # 4. Average Frequency Spectrum
            st.subheader("Average Frequency Spectrum")
            fig_fft, ax_fft = plt.subplots(figsize=(12, 3.0))
            ax_fft.plot(
                result["freqs"], to_db_spectrum(result["before_avg_mag"]),
                color="#4dabf7", label="Original (with noise)", alpha=0.9,
            )
            ax_fft.plot(
                result["freqs"], to_db_spectrum(result["after_avg_mag"]),
                color="#2ecc71", label="Cleaned", alpha=0.9,
            )
            ax_fft.plot(
                result["freqs"], to_db_spectrum(result["noise_mag"]),
                color="#ff922b", linestyle="--", label="Estimated noise profile",
            )
            ax_fft.set_xlabel("Frequency (Hz)")
            ax_fft.set_ylabel("Magnitude (dB)")
            ax_fft.legend()
            ax_fft.grid(alpha=0.25)
            fig_fft.tight_layout()
            st.pyplot(fig_fft)
            plt.close(fig_fft)

    with tab_exp:
        render_experiment_tab()


if __name__ == "__main__":
    main()
