# Science Fair Audio Noise Canceller

A beginner-friendly Python + Streamlit app that records **16 kHz mono** audio with `sounddevice` (or accepts a `.wav` upload backup), removes steady background noise using **pure NumPy spectral subtraction**, and plots honest before-and-after comparisons.

No noise-reduction libraries are used. All FFTs, windowing, overlap-add, spectral subtraction, and SNR calculations live in `spectral_subtraction.py` using only `numpy`. (`scipy.io.wavfile` is used only inside `app.py` to read/write WAV file bytes.)

## Project Files
- `spectral_subtraction.py` — Pure NumPy spectral subtraction and SNR/noise-drop metrics.
- `app.py` — Streamlit UI, microphone recording, WAV backup, playback, metrics, and Matplotlib graphs.
- `test_spectral_subtraction.py` — Standalone automated checks (`alpha = 0` identity test, synthetic clip true-SNR test, and edge-case tests).
- `requirements.txt` — Python dependencies (`streamlit>=1.56.0`, `numpy`, `matplotlib`, `scipy`, `sounddevice`).

## Setup & Run
```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated Tests
```powershell
python test_spectral_subtraction.py
```

## Live Science Fair Demo Tips
1. Turn on a steady background noise (such as a small fan or computer hum).
2. Click **Record Audio**, stay quiet for about **1 second**, and then speak clearly.
3. Point out the **shaded noise sample** on the Before waveform, the faded noise band on the **Spectrogram**, and the dashed **Estimated Noise Profile** on the Average Frequency Spectrum.
4. Drag **Noise subtraction strength (α)** to `0.0` to show judges the bypass check, then increase it to `1.5–2.5` to hear and see the noise drop in real time.

## Beginner Talking Points
- *Time vs. Frequency:* Sound is recorded as air-pressure waves over time. The Fast Fourier Transform (`np.fft.rfft`) splits each short slice into frequencies.
- *Noise subtraction:* Because steady background noise stays similar over time, we measure it during the quiet opening and subtract it from every later frame.
- *Why keep phase and a floor (β)?* Keeping the original phase preserves natural sound direction/timing, and the small floor `β` avoids harsh watery artifacts.
- *Why pad both ends by one frame?* Zero-padding the start and end ensures every original sample is covered evenly by overlapping Hann windows, then trimming restores the exact original length.
