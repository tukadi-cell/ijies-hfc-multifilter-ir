# Multi-day controlled experiment (Sections 2.8, 2.9, and 3.8; Table 10)

Scripts for the additional experiment recorded on 20–22 November 2026 with the same MLX90640 apparatus at 5 m.
Code comments are in Indonesian; the settings at the top of each script are explained below.

## Design

| Item | Setting |
|---|---|
| Days | 3 (20, 21, 22 November 2026), 6 sessions per day |
| Optical configurations | L0 (filters in original position), NF (filter assembly removed), R180 (holder rotated 180° in its own plane: F1↔F4, F2↔F3) |
| Conditions per session | BG (background, start) → C (clean air), H (R-134a release), S (non-target gas: LPG on day 1, isobutane on days 2–3) in randomized order → BGE (background, end) |
| Recording | 60 s per condition, ~1.96 frames/s (117–118 frames), at least 2 min between recordings |
| Stored per frame | raw temperatures (°C, 24×32) and 8-bit frames (fixed 25–50 °C mapping) |

The randomized schedule used for the three days is the `JADWAL` table in `record_multiday_gui.py`.

## Files

| File | Purpose |
|---|---|
| `record_multiday_gui.py` | Acquisition GUI (ESP32 + MLX90640 over serial). Saves raw temperatures, 8-bit CSV frames, per-frame timestamps, and a logbook per session. |
| `analyze_multiday.py` | Quality control, drift-corrected region temperature changes (BG→BGE interpolation), L0/R180 mapping check, frozen-model test, and leave-one-day-out CNN evaluation (same architecture, training-only augmentation, and fixed four-epoch schedule as the main study; seeds 42, 7, 123; threshold 0.5). |
| `compare_noncnn_multiday.py` | Same leave-one-day-out protocol with a random forest on all pixels and a logistic regression on five region means (F1–F4 and the area outside them). |

## Data and model

The recorded data are provided to the reviewers through the controlled link given in the response letter
(folder *Multi-day experiment (Sections 2.8–3.8)*). Extract them so that the folder layout is:

```
data/multiday/                 # recordings (one folder per day and session)
models/final_model_devonly_reference.keras    # final model (scripts/09_holdout_devonly_reference.py)
models/background_reference_devonly.csv       # development-only background reference (script 09)
```

Paths can be changed in the `PENGATURAN` (settings) block at the top of each script:
`DATA_ROOT`, `MODEL_PATH`, `REF_DEV_CSV`, and `BASE_DIR` for the recorder.

## Running

```
pip install numpy pandas scikit-learn tensorflow opencv-python matplotlib openpyxl pyserial
python analyze_multiday.py          # writes results to data/multiday/_hasil_analisis/
python compare_noncnn_multiday.py   # adds the random-forest and logistic-regression results
```

Key settings: `SEEDS = [42, 7, 123]`, `FINAL_EPOCHS = 4`, `SKALA_ANALISIS = (20.0, 50.0)` (8-bit range regenerated
from raw temperatures for the new analyses, fixed before analysis), and the region masks
`F1 (2:11, 2:14)`, `F2 (2:11, 18:30)`, `F3 (13:22, 2:14)`, `F4 (13:22, 18:30)` (0-based, end-exclusive).
The frozen model is always evaluated with the original 25–50 °C mapping.

## Main outputs (in `_hasil_analisis/`)

| File | Content |
|---|---|
| `delta_terhadap_background.csv` | Drift-corrected temperature change per region, condition, configuration, and day |
| `pola_konfigurasi.csv`, `pola_respons_HFC_R180.csv` | L0/R180 background and HFC-response mapping checks |
| `model_beku_metrik.xlsx` | Frozen-model results with both background references |
| `lodo_per_konfigurasi_prediksi.csv`, `lodo_prediksi.csv` | Per-frame CNN predictions (same-configuration and cross-configuration) |
| `pembanding_prediksi.csv` | Per-frame random-forest and logistic-regression predictions |
