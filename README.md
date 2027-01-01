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

### 3. ONNX Quantization & Isolated Docker 1-CPU / 512 MB Benchmark
Executed inside [`Dockerfile.bench`](Dockerfile.bench) via `docker run --rm --cpus=1.0 --memory=512m` (Linux x86_64 CPU-only, `ONNX Runtime 1.32.0`, 1 intra-op thread, 10 warmup + 50 timed tiles, **fresh isolated subprocess per variant** with identical `~52.8 MB` baseline RSS to eliminate glibc allocator carryover; FP32 PyTorch→ONNX parity `max_abs_diff = 9e-6`, `100%` argmax agreement):

| ONNX Variant | Weight Size (MB) | Test Cloud IoU (`n=80`) | Test FDR | Docker p50 / p95 (ms) | Speedup vs FP32 | Isolated Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `FP32` | 2.151 | 0.7273 (+0.0000) | 6.25% | 19.06 / 21.33 | 1.00× | 163.2 |
| **`FP16` (FP32 I/O)** | **1.106 (1.94× smaller)** | **0.7269 (-0.0004)** | **6.25%** | 39.36 / 40.58 | 0.48× | 177.7 |
| `Dynamic INT8` | 0.683 | 0.6860 (-0.0413) | 9.38% | 59.11 / 61.52 | 0.32× | 150.4 |
| **`Static INT8 (QDQ)`** | **0.776 (2.77× smaller)** | 0.6874 (-0.0399) | 12.50% | **17.08 / 17.35** | **1.12×** | **109.8 (-33%)** |

* **Systems Finding:** Under strict per-process isolation on x86_64 CPU-only, **`Static INT8 (QDQ)`** (calibrated on 60 real `val` L1C scenes) is the **only** variant that beats `FP32` on **both** latency (`17.08 ms`, **1.12× faster**, tight `p95 = 17.35 ms`) and memory footprint (**109.8 MB Peak RSS**, `-33%` vs `FP32`) while shrinking weights **2.77×**. `Dynamic INT8` (`0.32×`) pays runtime activation quantization overhead on Conv-heavy graphs, and `FP16` (`0.48×` on CPU without native AVX-512 FP16) trades CPU cast overhead for near-lossless `1.94×` weight/uplink compression (`-0.0004` IoU) — making `FP16` ideal for FP16-capable VPUs/NPUs and `Static INT8` (+ QAT to recover the ~4% depthwise-conv PTQ drop) ideal for CPU-only OBCs.
* **Audit Note (`n=24` vs `n=70`):** Pixel-level `variants_vietnam_holdout` IoU in [`reports/quantization_eval.json`](reports/quantization_eval.json) covers the initial `n=24` pixel-audited Vietnam subset (`FP32 0.7704`, `FP16 0.7687`, `Static INT8 0.7269`), while the 14-day mission replay below evaluates all `n=70` held-out Vietnam L1C scenes (`vietnam_scene_screening_audit_70` in [`reports/vietnam_mission_replay.json`](reports/vietnam_mission_replay.json): `FP16 MAE 0.0549`, `Static INT8 MAE 0.0777`, `Heuristic MAE 0.1953`).

### 4. 14-Day Vietnam Mission Replay & 2×2 Ablation (70 Held-Out Vietnam L1C Scenes, 37 Hanoi Passes)
* **Orbital Mechanics (`skyfield` / `sgp4`, 550 km SSO, 97.6° inc, Hanoi-GS `21.03°N, 105.85°E`, `elev > 10°`):** `37` contact passes over 14 days (`2.64 passes/day`, mean duration `377.9 s`, sunlit fraction `64.0%`, S-band 2 Mbps daily budget `212.2 MB/day`).
* **Live 2026 Vietnam Sentinel-2 L1C STAC Audit (`240` scenes across North/Central/South Vietnam):** overall mean cloud cover **`57.98%`** (**`69.93%`** monsoon May–Oct vs. **`56.96%`** dry Nov–Apr).
* **Constrained S-Band Mission Replay (`2 Mbps`, `256 MB` onboard flash buffer, `48 MB` raw strip size, `t = 0.60`, sunlit daytime strip bursts at `10:30 ICT / 03:30 UTC` across 70 never-seen Vietnam scenes from 14 CloudSEN12+ ROIs containing 41 usable scenes):**

| Onboard Policy (2×2 Detector × Queue Ablation) | Downlinked (of 70) | **Usable VN Delivered (of 41)** | **End-to-End Usable Yield** ↑ | **Filter FDR** ↓ | **Buffer Overflow Drops** ↓ | **Pending in Buffer** | **Useful Goodput (/100 MB)** ↑ | **SAR Fallback Triggers** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `No Filter (FIFO)` | 42 / 70 | 23 / 41 | 56.1% | 0.0% | 34.3% | 4 | 1.14 | 0 |
| `RGB-NIR Heuristic (FIFO)` | 42 / 70 | 24 / 41 | 58.5% | 0.0% | 30.0% | 4 | 1.19 | 3 |
| `RGB-NIR Heuristic + Priority Queue` | 42 / 70 | 32 / 41 | 78.0% | 0.0% | 30.0% | 4 | 1.59 | 3 |
| `Edge AI FP16 (FIFO)` | 42 / 70 | 32 / 41 | 78.0% | 0.0% | 12.9% | 2 | 1.59 | 17 |
| **`Edge AI FP16 + Priority Queue`** | 42 / 70 | **38 / 41** | **92.7% (+36.6 pp)** | **0.0%** | **12.9%** | 2 | **1.88 (+65%)** | 17 |
| `Edge AI Static INT8 (FIFO)` | 42 / 70 | 33 / 41 | 80.5% | 4.9% | 5.7% | 2 | 1.64 | 22 |
| **`Edge AI Static INT8 + Priority Queue`** | 42 / 70 | **36 / 41** | **87.8% (+31.7 pp)** | **4.9%** | **5.7%** | 2 | **1.79 (+57%)** | 22 |

* **Why the 2×2 Ablation Matters (Disentangling Scheduling vs. Edge AI):**
  * **Queue scheduling alone helps:** Upgrading `RGB-NIR Heuristic` from FIFO to Clear-Scene Priority Queue lifts usable yield from `58.5% → 78.0%` (`+19.5 pp`), though buffer overflow stays high (`30.0%`) because the heuristic misses most thin/moderate clouds (`MAE = 0.1953`, discarding only 3/70 scenes).
  * **Edge AI still wins decisively at identical scheduling:** Holding the Priority Queue fixed, `Edge AI FP16 + PQ` outperforms `Heuristic + PQ` by **+14.7 pp** (`92.7%` vs `78.0%`, `38/41` vs `32/41` usable scenes), slashes buffer overflow drops **2.3×** (`30.0% → 12.9%`), keeps **0.0% Filter FDR**, and delivers **+65% higher Useful Goodput** than `No Filter` (`1.88` vs `1.14` usable scenes/100 MB) across the exact same `2,016 MB` (`42` scenes) S-band budget.
  * **Seasonal Caveat & Handoff Contract:** The 70 held-out CloudSEN12+ Vietnam scenes have a lower mean cloud fraction (`34.79%`) than real 2026 monsoon Vietnam STAC imagery (`69.93%`), making these onboard screening gains conservative for peak monsoon operations. Discarded scenes emit `sar_fallback`, overflow drops emit `retry_capture`, and end-of-window retained scenes cleanly emit `buffered_pending` (`pending_downlink`) in [`reports/vietnam_space_to_ground_handoff.json`](reports/vietnam_space_to_ground_handoff.json) for the sister ground-segment repository [`vietflood-sar-optical`](https://github.com/bato-bato/vietflood-sar-optical).

![14-Day Vietnam 2x2 Ablation & Pareto Trade-off](reports/figures/vietnam_pareto_tradeoff.png)

![14-Day Hanoi Ground-Station Pass Schedule](reports/figures/hanoi_14d_passes.png)

---

## Path from Pre-flight Simulator to Operational Digital Twin

To transition from this pre-flight simulator into a live Operational Digital Twin, spacecraft operations ingest versioned [`TelemetryCalibrationPacket`](src/cubesat_edge/schemas/telemetry.py) payloads (`schemas/telemetry_calibration.schema.json`):
1. **Orbital State (`OrbitalTelemetry`):** Live NORAD TLE / GPS ephemeris updating Hanoi pass timing and eclipse duty cycles.
2. **RF Link (`RFLinkTelemetry`):** Measured ground-station SNR, RSSI, packet loss, and real throughput calibrating downlink pass budgets.
3. **OBC & EPS Health (`OBCEPSHealthTelemetry`):** Live flash buffer occupancy, OBC load/temperature, and battery SoC/voltage gating safe-mode capture schedules.

---

## Quickstart & Reproducibility

> Commands below use Linux/macOS paths (`.venv/bin/...`). On Windows PowerShell, substitute `.venv/Scripts/...`.

```bash
# 1. Environment setup (CPU PyTorch for tests/inference; swap to /whl/cu124 for GPU training)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Launch the Interactive What-If Dashboard immediately (uses checked-in reports/)
.venv/bin/streamlit run app/dashboard.py

# 3. Run full test suite & linter (also enforced by .github/workflows/ci.yml)
.venv/bin/pytest
.venv/bin/ruff check src scripts tests app

# 4. Reproduce 14-day orbit & 2x2 Vietnam mission ablation offline (no GPU or raw rasters needed)
.venv/bin/python scripts/run_orbit_sim.py
.venv/bin/python scripts/run_mission_replay.py \
  --from-predictions-csv reports/vietnam_scene_predictions.csv --skip-stac

# 5. (Optional) Full end-to-end data prep, GPU training, ONNX quantization & Docker CPU benchmark
.venv/bin/python scripts/prepare_dataset.py --train-count 240 --val-count 60 --test-count 80 --workers 4
.venv/bin/python scripts/eval_baselines.py
.venv/bin/python scripts/train_cloud_model.py --config configs/train_l1c_4band.yaml
.venv/bin/python scripts/export_and_quantize.py
docker build -f Dockerfile.bench -t cubesat-onnx-bench .
docker run --rm --cpus=1.0 --memory=512m \
  -v "${PWD}/artifacts/onnx:/models:ro" -v "${PWD}/reports:/reports" \
  cubesat-onnx-bench --onnx-dir /models --out-json /reports/docker_cpu_benchmark.json
```

---

## Repository Structure

```text
cubesat-onboard-edge-ai/
├── .github/workflows/ci.yml          # Automated Ruff lint + Pytest CI on push/PR
├── app/dashboard.py                  # Interactive Streamlit What-If 2x2 ablation dashboard
├── configs/                          # Typed YAML configs (default.yaml, train_l1c_4band.yaml)
├── schemas/                          # Versioned JSON Schemas (Telemetry Calibration & Space-to-Ground Handoff)
├── scripts/                          # End-to-end reproducible CLI pipelines & isolated Docker CPU benchmark
├── src/cubesat_edge/
│   ├── data/                         # CloudSEN12+ L1C 4-band loader & CubeSat degradation suite
│   ├── edge/                         # ONNX export, FP16/Dynamic/Static INT8 quantization & ORT predictor
│   ├── eval/                         # Pixel IoU, FDR, Useful Goodput, Pareto sweeps & hard-case slices
│   ├── models/                       # RGB-NIR heuristic baseline, MobileNetV2-LiteUNet & FLOPs profiler
│   ├── schemas/                      # Pydantic v2 telemetry & handoff contracts
│   └── sim/                          # 14-day skyfield/sgp4 Hanoi orbit, Vietnam STAC & 2x2 priority downlink queue
├── reports/                          # Verified JSON/CSV metrics, handoff payload & matplotlib figures
├── tests/                            # 28 automated unit & headless Streamlit smoke tests
└── Dockerfile.bench                  # Resource-capped 1-CPU / 512 MB isolated-subprocess ONNX benchmark container
```
