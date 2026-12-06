"""
Cardiac Rhythm & Dysrhythmia Signal Classification Pipeline
Author: Anaya Sethi
Description:
    End-to-end ECG signal processing workflow for baseline-wander filtering,
    QRS complex (R-peak) detection, R-R interval variability extraction, and
    statistical anomaly classification across common cardiac rhythms.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt


@dataclass
class RhythmReport:
    record_name: str
    duration_sec: float
    num_beats: int
    mean_hr_bpm: float
    mean_rr_ms: float
    sdnn_ms: float
    rmssd_ms: float
    rr_cv: float
    pvc_count: int
    predicted_rhythm: str


def generate_synthetic_ecg(
    rhythm_type: str = "normal",
    duration_sec: float = 10.0,
    fs: int = 360,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic synthetic single-lead ECG waveforms with baseline wander
    and measurement noise for reproducible testing when offline.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_sec, 1.0 / fs)
    ecg = np.zeros_like(t)

    # Determine R-peak timestamps based on rhythm type
    if rhythm_type == "normal":
        rr_intervals = rng.normal(0.80, 0.025, size=int(duration_sec / 0.7))  # ~75 BPM
    elif rhythm_type == "bradycardia":
        rr_intervals = rng.normal(1.25, 0.03, size=int(duration_sec / 1.1))   # ~48 BPM
    elif rhythm_type == "tachycardia":
        rr_intervals = rng.normal(0.46, 0.015, size=int(duration_sec / 0.4))  # ~130 BPM
    elif rhythm_type == "afib":
        # Irregularly irregular R-R intervals
        rr_intervals = rng.uniform(0.42, 1.05, size=int(duration_sec / 0.5))
    elif rhythm_type == "pvc":
        rr_intervals = np.full(int(duration_sec / 0.75), 0.80)
        # Insert two premature beats followed by compensatory pauses
        if len(rr_intervals) > 6:
            rr_intervals[3] = 0.45
            rr_intervals[4] = 1.15
            rr_intervals[7] = 0.44
            rr_intervals[8] = 1.16
    else:
        raise ValueError(f"Unsupported rhythm_type: {rhythm_type}")

    r_times = np.cumsum(rr_intervals)
    r_times = r_times[r_times < (duration_sec - 0.3)]

    # Synthesize P-QRS-T morphology around each R-peak
    for idx, r_t in enumerate(r_times):
        is_pvc_beat = rhythm_type == "pvc" and idx in (3, 7)
        qrs_width = 0.035 if is_pvc_beat else 0.014
        r_amp = 1.35 if is_pvc_beat else 1.05

        # P-wave (absent in AFib and ectopic PVCs)
        if rhythm_type != "afib" and not is_pvc_beat:
            ecg += 0.12 * np.exp(-0.5 * ((t - (r_t - 0.16)) / 0.025) ** 2)

        # Q, R, S waves
        ecg -= 0.15 * np.exp(-0.5 * ((t - (r_t - 0.025)) / 0.010) ** 2)
        ecg += r_amp * np.exp(-0.5 * ((t - r_t) / qrs_width) ** 2)
        ecg -= 0.28 * np.exp(-0.5 * ((t - (r_t + 0.030)) / 0.012) ** 2)

        # T-wave (inverted on PVC beats)
        t_amp = -0.25 if is_pvc_beat else 0.28
        ecg += t_amp * np.exp(-0.5 * ((t - (r_t + 0.22)) / 0.045) ** 2)

    # Add realistic low-frequency respiratory baseline wander + high-frequency artifact
    baseline_wander = 0.35 * np.sin(2 * np.pi * 0.25 * t) + 0.15 * np.cos(2 * np.pi * 0.1 * t)
    motion_noise = rng.normal(0, 0.04, size=len(t))
    raw_ecg = ecg + baseline_wander + motion_noise

    return t, raw_ecg


def load_mitbih_record(record_id: str = "100", seconds: int = 10) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Optional helper to stream real ECG records directly from PhysioNet's
    MIT-BIH Arrhythmia Database (requires internet connection).
    """
    import wfdb

    fs = 360
    record = wfdb.rdrecord(record_id, pn_dir="mitdb", sampfrom=0, sampto=seconds * fs)
    signal = record.p_signal[:, 0]
    t = np.arange(len(signal)) / fs
    return t, signal, fs


def bandpass_filter(signal: np.ndarray, fs: int, lowcut: float = 0.5, highcut: float = 40.0, order: int = 3) -> np.ndarray:
    """
    Apply a zero-phase Butterworth bandpass filter to remove baseline wander (<0.5 Hz)
    and high-frequency EMG/motion artifact (>40 Hz).
    """
    nyquist = 0.5 * fs
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype="band")
    return filtfilt(b, a, signal)


def detect_qrs_peaks(filtered_ecg: np.ndarray, fs: int) -> np.ndarray:
    """
    Detect R-peaks using squared-derivative energy enhancement and adaptive
    statistical amplitude thresholding with a 250 ms refractory window.
    """
    # Emphasize steep QRS slopes
    diff_sq = np.diff(filtered_ecg, prepend=filtered_ecg[0]) ** 2
    window = max(1, int(0.08 * fs))
    integrated = np.convolve(diff_sq, np.ones(window) / window, mode="same")

    # Robust threshold via median + scaled MAD
    med = np.median(integrated)
    mad = np.median(np.abs(integrated - med)) + 1e-8
    threshold = med + 6.0 * mad

    min_distance = int(0.25 * fs)  # 250 ms physiological refractory period
    candidate_peaks, _ = find_peaks(integrated, height=threshold, distance=min_distance)

    # Refine each peak to the local maximum in the filtered ECG signal
    search_radius = int(0.05 * fs)
    refined_peaks = []
    for p in candidate_peaks:
        start = max(0, p - search_radius)
        end = min(len(filtered_ecg), p + search_radius)
        local_max = start + int(np.argmax(filtered_ecg[start:end]))
        refined_peaks.append(local_max)

    return np.unique(refined_peaks)


def analyze_rhythm(record_name: str, t: np.ndarray, raw_ecg: np.ndarray, fs: int) -> Tuple[np.ndarray, np.ndarray, RhythmReport]:
    """
    Filter ECG, detect QRS complexes, extract R-R interval variability features,
    and classify dysrhythmias using statistical anomaly thresholds.
    """
    filtered = bandpass_filter(raw_ecg, fs=fs)
    r_peaks = detect_qrs_peaks(filtered, fs=fs)

    if len(r_peaks) < 3:
        raise RuntimeError(f"Insufficient QRS complexes detected in {record_name}.")

    rr_sec = np.diff(t[r_peaks])
    rr_ms = rr_sec * 1000.0
    mean_rr_ms = float(np.mean(rr_ms))
    mean_hr_bpm = 60000.0 / mean_rr_ms

    # Time-domain Heart Rate Variability (HRV) metrics
    sdnn_ms = float(np.std(rr_ms, ddof=1))
    rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))
    rr_cv = sdnn_ms / mean_rr_ms

    # Detect premature beats (PVCs) via modified z-score on R-R intervals
    median_rr = np.median(rr_ms)
    mad_rr = np.median(np.abs(rr_ms - median_rr)) + 1e-6
    mod_z = 0.6745 * (rr_ms - median_rr) / mad_rr
    premature_indices = np.where(mod_z < -3.0)[0]
    pvc_count = int(len(premature_indices))

    # Rule + anomaly-threshold rhythm classification
    if rr_cv > 0.16 and rmssd_ms > 90.0 and pvc_count == 0:
        rhythm_label = "Atrial Fibrillation (Irregularly Irregular)"
    elif pvc_count >= 1 and rr_cv <= 0.25:
        rhythm_label = f"Sinus Rhythm with PVCs ({pvc_count} premature beat{'s' if pvc_count > 1 else ''})"
    elif mean_hr_bpm < 60.0:
        rhythm_label = "Sinus Bradycardia (< 60 BPM)"
    elif mean_hr_bpm > 100.0:
        rhythm_label = "Sinus Tachycardia (> 100 BPM)"
    else:
        rhythm_label = "Normal Sinus Rhythm"

    report = RhythmReport(
        record_name=record_name,
        duration_sec=float(t[-1] - t[0]),
        num_beats=int(len(r_peaks)),
        mean_hr_bpm=round(mean_hr_bpm, 1),
        mean_rr_ms=round(mean_rr_ms, 1),
        sdnn_ms=round(sdnn_ms, 1),
        rmssd_ms=round(rmssd_ms, 1),
        rr_cv=round(rr_cv, 3),
        pvc_count=pvc_count,
        predicted_rhythm=rhythm_label,
    )
    return filtered, r_peaks, report


def plot_pipeline_summary(results: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, RhythmReport]], out_path: str = "ecg_analysis_summary.png") -> None:
    """
    Generate a clean diagnostic figure comparing raw vs. filtered signals,
    detected R-peaks, and R-R variability classifications across strips.
    """
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.7 * n), gridspec_kw={"width_ratios": [2.4, 1.0]})
    if n == 1:
        axes = np.array([axes])

    for row, (label, t, raw_ecg, filtered, r_peaks, rep) in enumerate(results):
        # Left panel: Filtered ECG + R-peak detections
        ax_ecg = axes[row, 0]
        ax_ecg.plot(t, raw_ecg, color="#cbd5e1", linewidth=0.9, label="Raw ECG (with drift)")
        ax_ecg.plot(t, filtered, color="#1d4ed8", linewidth=1.2, label="Filtered (0.5–40 Hz)")
        ax_ecg.scatter(t[r_peaks], filtered[r_peaks], color="#dc2626", s=28, zorder=4, label="Detected R-peaks")
        ax_ecg.set_title(f"{label}  |  Classified: {rep.predicted_rhythm}", fontsize=10, fontweight="bold", loc="left")
        ax_ecg.set_ylabel("mV")
        ax_ecg.grid(True, alpha=0.25)
        if row == 0:
            ax_ecg.legend(loc="upper right", fontsize=8, frameon=True)
        if row == n - 1:
            ax_ecg.set_xlabel("Time (seconds)")

        # Right panel: R-R tachogram
        ax_rr = axes[row, 1]
        rr_ms = np.diff(t[r_peaks]) * 1000.0
        ax_rr.plot(range(1, len(rr_ms) + 1), rr_ms, marker="o", markersize=4, color="#0f766e", linewidth=1.2)
        ax_rr.axhline(rep.mean_rr_ms, color="#64748b", linestyle="--", linewidth=0.9)
        ax_rr.set_title(f"HR: {rep.mean_hr_bpm} BPM | RMSSD: {rep.rmssd_ms} ms", fontsize=9.5)
        ax_rr.set_ylabel("R-R (ms)")
        ax_rr.set_ylim(300, 1450)
        ax_rr.grid(True, alpha=0.25)
        if row == n - 1:
            ax_rr.set_xlabel("Beat Interval #")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved summary diagnostic chart to: {out_path}")


def main() -> None:
    fs = 360
    strips = [
        ("Strip A (Normal Baseline)", "normal", 10),
        ("Strip B (Bradycardia)", "bradycardia", 14),
        ("Strip C (Tachycardia)", "tachycardia", 21),
        ("Strip D (Atrial Fibrillation)", "afib", 33),
        ("Strip E (Ectopic PVCs)", "pvc", 55),
    ]

    summary_rows: List[Dict] = []
    plot_bundle = []

    for title, r_type, seed in strips:
        t, raw_ecg = generate_synthetic_ecg(rhythm_type=r_type, duration_sec=10.0, fs=fs, seed=seed)
        filtered, r_peaks, report = analyze_rhythm(title, t, raw_ecg, fs=fs)
        summary_rows.append(report.__dict__)
        plot_bundle.append((title, t, raw_ecg, filtered, r_peaks, report))

    df = pd.DataFrame(summary_rows)
    print("\n=== Cardiac Rhythm & Dysrhythmia Classification Summary ===")
    print(df.to_string(index=False))
    df.to_csv("ecg_classification_results.csv", index=False)
    plot_pipeline_summary(plot_bundle, out_path="ecg_analysis_summary.png")


if __name__ == "__main__":
    main()