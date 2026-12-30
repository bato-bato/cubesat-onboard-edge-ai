# cubesat-onboard-edge-ai

**Pre-flight CubeSat On-board Edge AI Simulator for L1C 4-band Cloud Screening, INT8 Quantization & Downlink Trade-off Analysis *(Digital Twin-ready Architecture)*.**

Inspired by ESA's **PhiSat-1 / PhiSat-2** missions, this project studies the engineering trade-offs of running lightweight cloud-screening neural networks onboard a 3U CubeSat before transmitting imagery to a ground station in **Hanoi, Vietnam**.

---

## Scope, Honesty & Explicit Non-Goals

* **What this IS:** A **pre-flight mission simulator** with real L1C satellite imagery (`CloudSEN12+ L1C` and seasonal Vietnam `Sentinel-2 L1C`), a real trained & quantized 4-band Edge AI model (`PyTorch` → `ONNX Runtime INT8`), and a deterministic 14-day LEO orbital pass & buffer simulator (`skyfield`/`sgp4`).
* **Digital Twin vs. Simulator distinction:** Because there is no physical CubeSat streaming live telemetry into this loop, this repository is honestly framed as a **Pre-flight Simulator (Digital Twin-ready)** rather than a live operational Digital Twin. The exact telemetry inputs needed to calibrate and synchronize this simulator with an operational spacecraft are formally specified in [`schemas/telemetry_calibration.schema.json`](schemas/telemetry_calibration.schema.json).
* **Explicit Non-Goals:**
  * We do **not** claim that a resource-capped x86 Docker container is hardware-equivalent to a flight On-Board Computer (OBC) or space-qualified VPU.
  * We do **not** fabricate `mWh` spacecraft energy numbers from laptop CPU measurements. Instead, we report **hardware-agnostic complexity** (`Params`, `FLOPs/MACs`, weight size in `MB`) alongside **CPU-only resource-capped relative speedups** (`FP32` vs `INT8` latency and `Peak RSS`).
  * We do **not** leak Sentinel-2 SWIR/Cirrus bands (`B09–B12`) — inputs are strictly restricted to **4 bands (`B02, B03, B04, B08` — RGB+NIR)** at **Level-1C (TOA)** and stress-tested under simulated CubeSat optical/sensor degradation.

---

## Architecture Overview

```mermaid
flowchart LR
    A["CloudSEN12+ L1C (4-band RGB+NIR)"] --> B["CubeSat Degradation Suite (PSF/GSD/Noise)"]
    B --> C["Heuristic Baseline vs Tiny-UNet (FP32 / INT8 ONNX)"]
    C --> D["Resource-Capped CPU Benchmark (Docker 1 CPU / 512 MB)"]
    E["14-Day 550 km SSO Orbit (skyfield)"] --> F["Hanoi Ground-Pass Windows (>10 deg)"]
    G["Vietnam Sentinel-2 L1C Replay (STAC)"] --> H["Onboard Buffer & Priority Downlink Policies"]
    C --> H
    F --> H
    H --> I["Pareto Analysis (FDR vs Useful Goodput) & Streamlit What-If UI"]
    H --> J["Space-to-Ground Handoff JSON -> vietflood-sar-optical (SAR Fallback)"]
```

## Path from Pre-flight Simulator to Operational Digital Twin

To evolve this pre-flight simulator into a live Operational Digital Twin, the system consumes versioned [`TelemetryCalibrationPacket`](src/cubesat_edge/schemas/telemetry.py) records across three subsystems:
1. **Orbital State (`OrbitalTelemetry`):** Live NORAD TLE / GPS ephemeris to update Hanoi pass timing and eclipse intervals.
2. **RF Downlink (`RFLinkTelemetry`):** Measured SNR, RSSI, packet loss, and actual ground-station goodput to calibrate link budgets.
3. **OBC & EPS Health (`OBCEPSHealthTelemetry`):** Real onboard buffer occupancy, OBC temperature/load, and battery SoC/voltage to enforce safe-mode and duty-cycle constraints.

---

## Roadmap (Tracked via GitHub Issues)

- [x] **Issue #1:** Repository scaffold, typed configs & Telemetry Calibration / Handoff schemas
- [ ] **Issue #2:** CloudSEN12+ L1C 4-band loader & CubeSat sensor degradation suite
- [ ] **Issue #3:** RGB–NIR heuristic cloud baseline & trade-off metrics (`FDR`, `Useful Goodput`)
- [ ] **Issue #4:** Lightweight 4-band L1C cloud screening model training & degradation evaluation
- [ ] **Issue #5:** ONNX export, INT8 quantization & resource-capped CPU Docker benchmark
- [ ] **Issue #6:** 14-day LEO CubeSat orbit & Hanoi ground-station pass simulator
- [ ] **Issue #7:** Onboard buffer, priority downlink queue & Vietnam Sentinel-2 L1C replay
- [ ] **Issue #8:** Interactive Streamlit What-If dashboard & complete verified benchmark report

---

## Quickstart

```bash
uv venv --python 3.12 .venv
# Install PyTorch (CUDA or CPU) and package
uv pip install -e ".[dev]"
pytest
ruff check src scripts tests
```
