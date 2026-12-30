# cubesat-onboard-edge-ai

**Pre-flight CubeSat On-board Edge AI Simulator for Level-1C 4-band Cloud Screening, ONNX FP16/INT8 Quantization & 14-Day Hanoi Downlink Trade-off Analysis *(Digital Twin-ready Architecture)*.**

Inspired by ESA's **PhiSat-1 / PhiSat-2** missions, this project quantifies the end-to-end systems trade-offs of running a `< 2.2 MB` cloud-screening neural network onboard a 3U CubeSat operating over Vietnam — strictly under realistic 4-band optical payload limits (`B02, B03, B04, B08` at Level-1C TOA), finite onboard flash buffers, and scarce Hanoi ground-station contact windows.

---

## Scope, Scientific Honesty & Explicit Non-Goals

* **Pre-flight Simulator vs. Operational Digital Twin:** Because no physical CubeSat is streaming live telemetry into this loop, this repository is honestly scoped as a **Pre-flight Mission Simulator (Digital Twin-ready)** rather than a live operational Digital Twin. The versioned telemetry contract required to calibrate and synchronize this simulator with an on-orbit spacecraft (`OrbitalTelemetry`, `RFLinkTelemetry`, `OBCEPSHealthTelemetry`) is formally defined in [`schemas/telemetry_calibration.schema.json`](schemas/telemetry_calibration.schema.json).
* **Explicit Non-Goals & Caveats:**
  * **No hardware equivalence claims:** Our Docker benchmark (`--cpus=1.0 --memory=512m`, x86_64 CPU-only) measures **relative ONNX/INT8 latency speedup and Peak RSS memory footprint only** — it is **not** hardware-equivalent to a flight OBC or space-qualified VPU.
  * **No fabricated energy numbers:** We intentionally do **not** fabricate `mWh` spacecraft energy numbers from laptop x86 CPU measurements. Hardware feasibility is reported through **hardware-agnostic complexity** (`562,860 Params`, `0.479 GMACs`, `0.958 GFLOPs`, `MB` footprint).
  * **No SWIR/Cirrus band leakage:** Sentinel-2 SWIR/Cirrus bands (`B09–B12`) are rejected by schema validation and unit tests. Only **4 Level-1C (TOA) optical bands (`B02, B03, B04, B08` — RGB+NIR)** matching typical 3U CubeSat imagers are used, and models are stress-tested under simulated CubeSat optical/sensor degradation.
  * **No trivial "bandwidth saved" vanity metrics:** Every policy is benchmarked against a validation-tuned **RGB–NIR Heuristic Baseline (`0.78 ms`)** using **False Discard Rate (FDR)** (usable clear scenes mistakenly deleted forever), **Buffer Overflow Drop Rate**, and **Useful Goodput (usable scenes delivered per 100 MB)**.

---

## System Architecture

```mermaid
flowchart LR
    A["CloudSEN12+ L1C (4-band RGB+NIR, 450 scenes)"] --> B["CubeSat Degradation Suite (PSF / GSD / Noise / Gain)"]
    B --> C["Calibrated RGB-NIR Heuristic vs MobileNetV2-LiteUNet (0.56M)"]
    C --> D["ONNX Export & FP16 / Dynamic INT8 / Static INT8 QDQ"]
    D --> E["Resource-Capped Docker Benchmark (1 CPU / 512 MB)"]
    F["14-Day 550 km SSO Orbit (skyfield / sgp4)"] --> G["37 Hanoi Ground Passes (>10 deg elev)"]
    H["70 Held-Out Vietnam L1C Scenes + 240 STAC Audit"] --> I["Onboard Flash Buffer & Clear-Scene Priority Queue"]
    D --> I
    G --> I
    I --> J["Pareto Trade-off Analysis & Streamlit What-If UI"]
    I --> K["Space-to-Ground Handoff JSON -> vietflood-sar-optical (SAR Fallback)"]
```

---

## Verified Experimental Results

All metrics below are reproduced end-to-end from real **CloudSEN12+ L1C** imagery (strictly holding out all **70 Vietnam ROIs** from training/validation/test for zero geographic leakage) and real **2026 Sentinel-2 L1C Vietnam STAC** cloud statistics.

### 1. Global Held-Out Test Set (80 L1C 4-Band Scenes) & Hard-Case Slice Audit
Model complexity (`MobileNetV2-LiteUNet`): **`562,860` params (`0.563M`) | `0.479 GMACs` | `0.958 GFLOPs` | `2.151 MB` FP32** (trained on NVIDIA GTX 1650).

| Detector | Cloud IoU ↑ | Cloud F1 ↑ | Cloud % MAE ↓ | **Filter FDR (t=0.60)** ↓ | False Retain ↓ | Useful Goodput (/100 MB) ↑ | Bright Clear Surface FDR ↓ | Thin Cloud IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `No Filter` | 0.0000 | 0.0000 | 0.4367 | 0.00% | 100.0% | 3.33 | — | 0.0000 |
| `RGB-NIR Heuristic` (`0.78 ms`) | 0.4301 | 0.6015 | 0.3209 | **31.25%** | 68.75% | 3.33 | **81.82%** | 0.2595 |
| **`MobileNetV2-LiteUNet (FP32)`** | **0.7273** | **0.8421** | **0.1085** | **6.25%** | **41.67%** | **5.00 (+50%)** | **18.18%** | **0.6600** |

* **Key Insight:** Although the tuned RGB–NIR heuristic trims downlink volume by `31.25%`, it mistakenly deletes **81.8% of bright clear-surface scenes** (coastal sand, roofs, bare soil) and misses **80% of thin-cloud-dominant scenes**, yielding **zero Useful Goodput gain** over `No Filter` (`3.33` vs `3.33` usable scenes/100 MB). Spatial-context Edge AI cuts FDR **5×** (`31.25% → 6.25%`) and boosts Useful Goodput by **+50%**.

![Hard-Case Comparison: Heuristic vs Edge AI](reports/figures/model_vs_heuristic_hardcases.png)

### 2. CubeSat Sensor Degradation Robustness (Test Clean → Severe Optics/Noise)
Stress-testing Sentinel-2 L1C test patches under simulated CubeSat optical PSF blur, GSD downsampling (`1.5×–3.0×`), photon shot/readout noise, and radiometric gain drift (`±3%–10%`):

| Degradation Preset | Heuristic Cloud IoU | **Edge AI Cloud IoU** | Edge AI Cloud MAE | Edge AI FDR (`t=0.60`) |
|---|---:|---:|---:|---:|
| `clean` (10m S2 L1C) | 0.4301 | **0.7273** | 0.1085 | 6.25% |
| `mild` (PSF 0.8px, 1.5× GSD, ±3% gain) | 0.4301 | **0.6290** | 0.1944 | 25.00% |
| `moderate` (PSF 1.2px, 2.0× GSD, ±5% gain) | 0.4290 | **0.5805** | 0.2474 | 31.25% |
| `severe` (PSF 1.8px, 3.0× GSD, ±10% gain) | 0.4252 | **0.5214** | 0.2671 | 34.38% |

* **Engineering Takeaway:** Even under `severe` simulated CubeSat optics degradation, Edge AI maintains higher `Cloud IoU` (`0.5214`) than the clean Heuristic (`0.4301`), while revealing a clear operational lesson: under severe optical blur/gain drift, raising the onboard discard threshold (e.g., `t = 0.70–0.75`) or training with stronger sensor domain randomization is essential to protect FDR.

### 3. ONNX Quantization & Real Docker 1-CPU / 512 MB Benchmark
Executed inside [`Dockerfile.bench`](Dockerfile.bench) via `docker run --rm --cpus=1.0 --memory=512m` (Linux x86_64 CPU-only, `ONNX Runtime 1.32`, 1 intra-op thread, 10 warmup + 50 timed tiles; FP32 PyTorch→ONNX parity `max_abs_diff = 9e-6`, `100%` argmax agreement):

| ONNX Variant | Weight Size (MB) | Test Cloud IoU (Delta) | Test FDR | Docker p50 / p95 (ms) | Speedup vs FP32 | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `FP32` | 2.151 | 0.7273 (+0.0000) | 6.25% | 47.34 / 66.62 | 1.00× | 134.6 |
| **`FP16` (FP32 I/O)** | **1.106 (1.94× smaller)** | **0.7269 (-0.0004)** | **6.25%** | 44.01 / 67.77 | 1.08× | 134.4 |
| `Dynamic INT8` | 0.683 | 0.6860 (-0.0413) | 9.38% | 106.69 / 198.57 | 0.44× | 153.8 |
| **`Static INT8 (QDQ)`** | **0.776 (2.77× smaller)** | 0.6874 (-0.0399) | 12.50% | **36.72 / 60.21** | **1.29×** | **113.6** |

* **Systems Finding:** `Dynamic INT8` is **slower (`0.44×`)** on Conv-heavy segmentation backbones due to runtime activation quantization overhead, whereas **`Static INT8 (QDQ)`** (calibrated on 60 real `val` L1C scenes) cuts size **2.77×**, runs **1.29× faster (`36.7 ms/tile`)**, and minimizes Peak RSS to **113.6 MB**. **`FP16`** offers nearly lossless `1.94×` compression (`-0.0004` IoU) when accuracy/FDR is top priority; Quantization-Aware Training (QAT) is recommended next to recover the ~4% depthwise-conv PTQ drop in Static INT8.

### 4. 14-Day Vietnam Mission Replay (70 Held-Out Vietnam L1C Scenes & 37 Hanoi Passes)
* **Orbital Mechanics (`skyfield` / `sgp4`, 550 km SSO, 97.6° inc, Hanoi-GS `21.03°N, 105.85°E`, `elev > 10°`):** `37` contact passes over 14 days (`2.64 passes/day`, mean duration `377.9 s`, sunlit fraction `64.0%`, S-band 2 Mbps daily budget `212.2 MB/day`).
* **Live 2026 Vietnam Sentinel-2 L1C STAC Audit (`240` scenes across North/Central/South Vietnam):** overall mean cloud cover **`57.98%`** (**`69.93%`** monsoon May–Oct vs. **`56.96%`** dry Nov–Apr).
* **Constrained S-Band Mission Replay (`2 Mbps`, `256 MB` onboard flash buffer, `48 MB` raw strip size, `t = 0.60`, 70 never-seen Vietnam scenes containing 41 usable scenes):**

| Onboard Policy | Downlinked (of 70) | **Usable VN Delivered (of 41)** | **End-to-End Usable Yield** ↑ | **Filter FDR** ↓ | **Buffer Overflow Drops** ↓ | **Useful Goodput (/100 MB)** ↑ | **SAR Fallback Triggers** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `No Filter (FIFO)` | 43 / 70 | 23 / 41 | 56.1% | 0.0% | 31.4% | 1.11 | 0 |
| `RGB-NIR Heuristic` | 43 / 70 | 25 / 41 | 61.0% | 0.0% | 27.1% | 1.21 | 3 |
| **`Edge AI FP16 + Priority Queue`** | 43 / 70 | **38 / 41** | **92.7% (+36.6 pp)** | **0.0%** | **8.6%** | **1.84 (+66%)** | 17 |
| **`Edge AI Static INT8 + Priority Queue`** | 43 / 70 | **37 / 41** | **90.2% (+34.1 pp)** | **4.9%** | **1.4%** | **1.79 (+61%)** | 22 |

* **Why this is NOT a trivial "bandwidth saved" result:** All four policies saturate the S-band downlink and transmit the **exact same `2,064 MB` (43 scenes)** over 14 days — yet `Edge AI FP16 + Clear-Scene Priority Queue` delivers **+66% more usable Vietnam imagery per MB** (`38/41` vs `23/41`), slashes onboard buffer overflow drops **3.6×**, keeps **0.0% Filter FDR**, and emits schema-validated `sar_fallback` triggers in [`reports/vietnam_space_to_ground_handoff.json`](reports/vietnam_space_to_ground_handoff.json) for the ground-segment sister project [`vietflood-sar-optical`](https://github.com/bato-bato/vietflood-sar-optical).

![14-Day Vietnam Pareto Trade-off & Mission Outcomes](reports/figures/vietnam_pareto_tradeoff.png)

![14-Day Hanoi Ground-Station Pass Schedule](reports/figures/hanoi_14d_passes.png)

---

## Path from Pre-flight Simulator to Operational Digital Twin

To transition from this pre-flight simulator into a live Operational Digital Twin, spacecraft operations ingest versioned [`TelemetryCalibrationPacket`](src/cubesat_edge/schemas/telemetry.py) payloads (`schemas/telemetry_calibration.schema.json`):
1. **Orbital State (`OrbitalTelemetry`):** Live NORAD TLE / GPS ephemeris updating Hanoi pass timing and eclipse duty cycles.
2. **RF Link (`RFLinkTelemetry`):** Measured ground-station SNR, RSSI, packet loss, and real throughput calibrating downlink pass budgets.
3. **OBC & EPS Health (`OBCEPSHealthTelemetry`):** Live flash buffer occupancy, OBC load/temperature, and battery SoC/voltage gating safe-mode capture schedules.

---

## Quickstart & Reproducibility

```bash
# 1. Environment setup
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# 2. Launch the Interactive What-If Dashboard immediately (uses checked-in reports/)
.venv/Scripts/streamlit run app/dashboard.py

# 3. Run full test suite & linter
.venv/Scripts/pytest
.venv/Scripts/ruff check src scripts tests app

# 4. (Optional) Reproduce full data prep, GPU training, ONNX quantization, Docker benchmark & Vietnam replay
.venv/Scripts/python scripts/prepare_dataset.py --train-count 240 --val-count 60 --test-count 80 --workers 4
.venv/Scripts/python scripts/eval_baselines.py
.venv/Scripts/python scripts/train_cloud_model.py --config configs/train_l1c_4band.yaml
.venv/Scripts/python scripts/export_and_quantize.py
docker build -f Dockerfile.bench -t cubesat-onnx-bench .
docker run --rm --cpus=1.0 --memory=512m \
  -v "${PWD}/artifacts/onnx:/models:ro" -v "${PWD}/reports:/reports" \
  cubesat-onnx-bench --onnx-dir /models --out-json /reports/docker_cpu_benchmark.json
.venv/Scripts/python scripts/run_orbit_sim.py
.venv/Scripts/python scripts/run_mission_replay.py
```

---

## Repository Structure

```text
cubesat-onboard-edge-ai/
├── app/dashboard.py                  # Interactive Streamlit What-If mission trade-off dashboard
├── configs/                          # Typed YAML configs (default.yaml, train_l1c_4band.yaml)
├── schemas/                          # Versioned JSON Schemas (Telemetry Calibration & Space-to-Ground Handoff)
├── scripts/                          # End-to-end reproducible CLI pipelines & Docker CPU benchmark
├── src/cubesat_edge/
│   ├── data/                         # CloudSEN12+ L1C 4-band loader & CubeSat degradation suite
│   ├── edge/                         # ONNX export, FP16/Dynamic/Static INT8 quantization & ORT predictor
│   ├── eval/                         # Pixel IoU, FDR, Useful Goodput, Pareto sweeps & hard-case slices
│   ├── models/                       # RGB-NIR heuristic baseline, MobileNetV2-LiteUNet & FLOPs profiler
│   ├── schemas/                      # Pydantic v2 telemetry & handoff contracts
│   └── sim/                          # 14-day skyfield/sgp4 Hanoi orbit, Vietnam STAC & priority downlink queue
├── reports/                          # Verified JSON/CSV metrics, handoff payload & matplotlib figures
├── tests/                            # 24 automated unit & headless Streamlit smoke tests
└── Dockerfile.bench                  # Resource-capped 1-CPU / 512 MB ONNX Runtime benchmark container
```
