# Multi-Filter Infrared Pattern Classification for HFC Refrigerant Leakage Detection

Code accompanying the manuscript *Multi-Filter Infrared Pattern Classification for HFC Refrigerant Leakage Detection Using CNN under Outdoor Conditions* (Tukadi, M. Rivai, and T. Mujiono, Institut Teknologi Sepuluh Nopember).

## Contents

| File | Purpose | Manuscript |
| --- | --- | --- |
| `notebooks/01_main_session_grouped_pipeline.ipynb` | Session-grouped five-fold cross-validation, region ablation and spatial controls, final fixed-epoch model, independent-session holdout | Sections 2.3–2.6, 3.2–3.4 |
| `notebooks/02_classifier_baselines.ipynb` | Fourteen comparator classifiers under the identical grouped protocol, session-level bootstrap | Section 3.7, Table 8 |
| `notebooks/03_no_filter_control.ipynb` | Physical no-filter control (development and holdout) | Section 2.7, Table 4 |
| `scripts/04_lamp_response_test.py` | Qualitative detector response to a broadband source through each optical element | Section 2.1, Fig. 3 |
| `scripts/05_model_size_latency.py` | Model size and single-frame latency | Section 3.7, Table 8 |
| `scripts/06_cnn_int8_holdout.py` | Holdout accuracy after int8 weight quantization | Section 3.7 |
| `scripts/07_no_filter_holdout_check.py` | Verification of the no-filter holdout archives | Response to reviewers |
| `scripts/08_reviewer_round2_analyses.py` | Random-forest region ablation, session-level uncertainty, early-stopping and augmentation-order controls, operating threshold | Sections 3.2–3.4 |
| `scripts/foldref/` | Final revision: all cross-validation analyses with fold-specific background references (`run_foldref.py`) and Figure 8 | Sections 3.2, 3.3, 3.7; Tables 4–6, 8; Fig. 8 |
| `scripts/09_holdout_devonly_reference.py` | Background-reference overlap check; final model retrained and holdout recomputed with a reference built from the 700 development clean-air files (T1–T7); thresholds, int8, extra seeds, holdout comparators | Sections 2.2, 3.4, 3.7 (final revision) |
| `scripts/10_figure9_holdout.py` | Figure 9 (holdout confusion matrix and per-class metrics) from the predictions of script 09 | Section 3.4, Fig. 9 |
| `multiday/` | Three-day controlled experiment: acquisition GUI, leave-one-day-out CNN evaluation, random-forest and region-mean logistic comparators (see `multiday/README.md`) | Sections 2.8, 2.9, 3.8, Table 10 |

## Requirements

See `requirements.txt` (Python 3.11.8, TensorFlow 2.21.0, scikit-learn 1.8.0). All analyses run on CPU.

## Usage

1. Place the data folders (`X_learning5`, `X_testing5`, and the no-filter archives) on the local computer.
2. Edit the paths in the settings block at the top of each notebook or script.
3. Run the notebooks in order (01 → 03); the scripts in `scripts/` use the outputs of notebook 01 or 03.

Fold assignments are read from `source_fold_manifest.csv` produced by notebook 01, so all analyses use identical session-grouped partitions. Random seeds are fixed at 42.

## Background reference (final revision)

The 118 frames in `X_learning5/Background` are identical to the first 118 clean-air holdout frames (session T8 and the start of T9) and are no longer used. All reported results were recomputed with references built from training sessions only:

1. `scripts/foldref/run_foldref.py` (stages `cv`, `t3`, `cd`, `comp`, `A`, `summary`): every cross-validation analysis — CNN (Tables 4–6, Fig. 8, Section 3.3), the 14 comparators of Table 8, and the random forest region ablation (Section 3.2) — with a fold-specific reference (mean of the clean-air frames of the fold's training sessions). The median fold-specific best epoch (3) sets the final schedule.
2. `scripts/09_holdout_devonly_reference.py`: final CNN (3 epochs, seed 42) with the reference of all 700 development clean-air frames (T1–T7); holdout metrics, thresholds selected on the fold-specific cross-validation predictions, int8, seeds 7 and 123, holdout comparators.
3. `scripts/10_figure9_holdout.py` and `scripts/foldref/figure8_cv.py`: Figures 9 and 8.
4. `multiday/analyze_multiday.py`: frozen-model test with the files produced in step 2.

The earlier notebooks and scripts 02–08 document the original analyses and are kept for reference.

## Data availability

The thermal frames (including the raw temperatures of the three-day experiment), background references, fold manifests, trained model weights, and per-sample predictions are not included in this repository. They were provided to the reviewers and are available from the corresponding author upon reasonable request.

## Citation

If you use this code, please cite the article above (citation details will be added after publication).
