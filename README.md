# Cardiac Rhythm & Dysrhythmia Signal Classification Pipeline

An end-to-end Python workflow for processing single-lead ECG waveforms, filtering baseline wander and motion artifact, detecting QRS complexes, extracting R-R interval variability metrics, and flagging cardiac dysrhythmias using statistical anomaly thresholds.

## Features

- Loads streaming MIT-BIH records through `wfdb`, or generates a deterministic synthetic ECG for offline use.
- Removes baseline wander and high-frequency noise with a 3rd-order Butterworth bandpass filter (`0.5-40 Hz`).
- Detects QRS complexes using squared-derivative energy integration, Median Absolute Deviation thresholding, and a `250 ms` refractory period.
- Reports heart rate, mean R-R interval, SDNN, RMSSD, and R-R coefficient of variation.
- Flags sinus bradycardia, sinus tachycardia, atrial fibrillation-like variability, and likely premature ventricular contractions.

> **Clinical disclaimer:** This project is for educational and research use only. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Quickstart

Generate and analyze 60 seconds of synthetic ECG at 75 BPM:

```bash
python ecg_pipeline.py --mode synthetic --duration 60 --bpm 75
```

Generate irregular rhythm data for atrial-fibrillation-like testing:

```bash
python ecg_pipeline.py --mode synthetic --duration 60 --bpm 90 --rr-irregularity 0.25
```

Analyze a PhysioNet MIT-BIH record (the record is downloaded automatically when available):

```bash
python ecg_pipeline.py --mode physionet --record 100 --duration 60
```

Use custom PVC timing and deterministic noise:

```bash
python ecg_pipeline.py --mode synthetic --duration 120 --bpm 78 --pvc-times 30 60 90 --seed 7
```

## Output

The CLI prints the filtered beat count and a JSON report containing:

- `heart_rate_bpm`
- `mean_rr_ms`
- `sdnn_ms`
- `rmssd_ms`
- `cv_rr`
- `qrs_sample_indices`
- `detections` (bradycardia, tachycardia, atrial fibrillation-like variability, PVC)

Use `--json` to emit only machine-readable JSON.