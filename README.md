# NeuroRAN: AI-Native 5G NR OFDM Neural Receiver
[![Live 5G Simulator](https://img.shields.io/badge/Live_Demo-NeuroRAN_5G_Simulator-10b981?style=for-the-badge&logo=streamlit)](https://neuroran-5g.streamlit.app/)

Interactive 5G NR physical-layer receiver simulator powered by a **299.1K-parameter 2D ResNet** (`PyTorch` + `NVIDIA Sionna`), achieving **~2.0 dB coding gain**, **up to 7× lower BLER** in zero-shot 100 km/h `TDL-C` highway Doppler tests, and **0.335 ms/slot** GPU inference latency.

**NeuroRAN** replaces classical 5G physical-layer receiver blocks (**Least-Squares Channel Estimation**, **LMMSE Equalization**, and **APP QAM Demapping**) with a unified, end-to-end **Dilated 2D Residual Convolutional Network** (`299,140` parameters) trained directly on 3GPP TR 38.901 multipath fading channels using **PyTorch** and **NVIDIA Sionna**.

## System Architecture & 5G NR Testbed
* **Waveform & Frame:** 3GPP 5G NR OFDM, `3.5 GHz` (n78 band), `30 kHz` subcarrier spacing (`0.5000 ms` slot duration), `14` OFDM symbols × `76` subcarriers, `16-QAM` (`4 bits/symbol`), rate-`0.5` 5G LDPC coding, Kronecker DMRS pilots at symbols `[2, 11]`.
* **Neural Receiver (`NeuroRANReceiver`):** Takes a 5-channel time-frequency tensor `[Re(Y), Im(Y), Re(Pilot), Im(Pilot), log10(N0)]`, processes it through 4 dilated `GroupNorm` 2D residual blocks, and outputs calibrated soft bit LLRs directly to the 5G LDPC decoder.
* **Real-Time Inference Latency:** **`0.3350 ms / slot`** (`21.443 ms` per batch of 64 slots) on an NVIDIA GeForce RTX 2050 Laptop GPU—meeting the `0.5000 ms` 5G NR slot deadline.

## Benchmark Results (Classical 5G vs. NeuroRAN AI)

| Channel Scenario | Eb/N0 | Classical 5G BLER | NeuroRAN AI BLER | Error Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **TDL-A (Pedestrian, 3 m/s — Seen)** | 6.0 dB | `1.00000` | **`0.30500`** | **3.3x fewer drops (~2 dB gain)** |
| **TDL-A (Pedestrian, 3 m/s — Seen)** | 8.0 dB | `0.29625` | **`0.06062`** | **4.9x fewer drops** |
| **TDL-B (Urban, 30 km/h — Zero-Shot)** | 8.0 dB | `0.63984` | **`0.14375`** | **4.4x fewer drops** |
| **TDL-C (Highway, 100 km/h — Zero-Shot)** | 10.0 dB | `0.26172` | **`0.06172`** | **4.2x fewer drops** |
| **TDL-C (Highway, 100 km/h — Zero-Shot)** | 14.0 dB | `0.07109` | **`0.01016`** | **7.0x fewer drops (breaks Doppler floor)** |

### 1. In-Distribution 5G Link Performance (3GPP TDL-A)
![Phase 2 Comparison](results/phase2_comparison.png)

### 2. Zero-Shot High-Speed Mobility Generalization (30 km/h & 100 km/h)
![Phase 3 Mobility Comparison](results/phase3_mobility_comparison.png)

## How to Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/phase1_5g_baseline.py
python src/phase2_neural_rx.py
python src/phase3_mobility_benchmark.py

```
