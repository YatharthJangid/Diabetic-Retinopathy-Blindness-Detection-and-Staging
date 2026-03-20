# Diabetic Retinopathy Grading with a Calibrated Multi-Backbone Ensemble

This repository contains the current research pipeline for five-class diabetic retinopathy grading from retinal fundus images. The project is built around a unified multi-dataset benchmark, two-phase transfer learning, and a validation-calibrated ensemble of four convolutional backbones.

The repository also includes a Flask demo app for image and video inference, but the paper results and benchmark metrics come from the offline training and evaluation pipeline under `train/` and `tools/`, not from the web demo path.

## Current benchmark result

The best held-out ensemble result from the current project run is:

| Metric | Value |
|---|---:|
| Accuracy | 76.05% |
| Quadratic Weighted Kappa | 0.8925 |
| Macro AUC | 0.9444 |
| Weighted Precision | 0.7676 |
| Weighted Recall | 0.7605 |
| Weighted F1-score | 0.7618 |

These numbers correspond to a held-out test split of 1,937 images using the four-model ensemble over `efficientnetb4`, `convnext_small`, `efficientnetv2s`, and `densenet169`.

Per-model test accuracy and QWK from that run were:

| Model | Accuracy | QWK |
|---|---:|---:|
| EfficientNetB4 | 71.35% | 0.8617 |
| ConvNeXt-Small | 70.37% | 0.8568 |
| EfficientNetV2-S | 72.33% | 0.8685 |
| DenseNet169 | 68.66% | 0.8360 |

Per-class performance from the same evaluation:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No DR | 0.828 | 0.808 | 0.818 | 375 |
| Mild | 0.698 | 0.721 | 0.710 | 420 |
| Moderate | 0.771 | 0.711 | 0.740 | 450 |
| Severe | 0.656 | 0.819 | 0.728 | 293 |
| Proliferative | 0.862 | 0.769 | 0.813 | 399 |

## What the current project actually does

- Merges multiple public DR datasets into one five-class benchmark.
- Uses fundus-specific preprocessing with circular cropping, illumination normalization, and CLAHE.
- Trains four ImageNet-initialized backbones: `efficientnetb4`, `convnext_small`, `efficientnetv2s`, and `densenet169`.
- Uses a shared attention-pooling head on top of each backbone.
- Trains with a two-phase schedule: frozen-backbone head training at 380 px, then full fine-tuning at 512 px.
- Evaluates with test-time augmentation and a validation-calibrated weighted ensemble plus optimized ordinal thresholds.
- Generates paper-ready plots and metrics under `results/`.

## Datasets

The current experimental run uses:

- APTOS 2019
- EyePACS
- Messidor-2
- IDRiD
- DDR

The codebase also includes dataset hooks for:

- DeepDRiD
- FGADR

The current preprocessed benchmark in `data/preprocessed_splits/` contains:

| Split | Images |
|---|---:|
| Train | 9,034 |
| Validation | 1,936 |
| Test | 1,937 |
| Total | 12,907 |

Source-wise composition of the current benchmark:

| Source | Images |
|---|---:|
| EyePACS | 5,306 |
| DDR | 4,905 |
| APTOS 2019 | 1,679 |
| Messidor-2 | 730 |
| IDRiD | 287 |

## Model pipeline

### Preprocessing

The current preprocessing pipeline in [train/preprocessing.py](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/train/preprocessing.py) includes:

- Circular fundus crop
- Resize to target resolution
- Ben Graham-style illumination normalization
- CLAHE-based local contrast enhancement
- Optional green-channel enhancement support
- Training-time augmentation with flips, rotation, zoom, color jitter, and grid masking

### Backbones

The current backbone set in [train/models.py](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/train/models.py) is:

- EfficientNetB4
- ConvNeXt-Small
- EfficientNetV2-S
- DenseNet169

Each backbone feeds an attention-pooling head with dropout and dense layers before the final five-class softmax.

### Ensemble and calibration

The main reported benchmark above is the plain attention ensemble evaluation over the four trained backbones.

The evaluation pipeline in [train/evaluate.py](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/train/evaluate.py) also supports optional validation-based calibration to:

- gather per-model probabilities on the validation split,
- optimize ensemble weights,
- optimize four ordinal decision thresholds,
- compare calibrated and uncalibrated fusion.

In practice, calibration should be treated as a separate experiment because it may improve or reduce final test accuracy depending on the run. For clean reporting, keep calibrated and uncalibrated outputs in separate folders.

## Installation

### Environment

The project is primarily set up for WSL plus TensorFlow GPU training.

Basic setup:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The current dependency set is defined in [requirements.txt](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/requirements.txt), including TensorFlow 2.15, OpenCV, pandas, scikit-learn, matplotlib, seaborn, and Flask.

### Data locations

The default training configuration in [train/config.py](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/train/config.py) expects:

- raw datasets under `~/dr_data`
- checkpoints under `~/dr_checkpoints`
- logs under `~/dr_logs`

## Research workflow

### 1. Build or refresh preprocessed splits

Use:

```bash
python tools/preprocess_all_offline.py
```

This generates:

- `data/preprocessed_splits/train_split.csv`
- `data/preprocessed_splits/val_split.csv`
- `data/preprocessed_splits/test_split.csv`

### 2. Train models from preprocessed CSVs

Use:

```bash
python tools/train_from_preprocessed_csv.py \
  --models efficientnetb4 convnext_small efficientnetv2s densenet169
```

For a smoke test:

```bash
python tools/train_from_preprocessed_csv.py --dry-run --models efficientnetb4
```

### 3. Evaluate the ensemble

Use:

```bash
python train/evaluate.py \
  --checkpoints model/checkpoints.json \
  --test-csv data/preprocessed_splits/test_split.csv \
  --output-dir results_best_uncalibrated
```

If you want to run the validation-calibrated variant as a separate experiment:

```bash
python train/evaluate.py \
  --checkpoints model/checkpoints.json \
  --test-csv data/preprocessed_splits/test_split.csv \
  --val-csv data/preprocessed_splits/val_split.csv \
  --calibrate-ensemble \
  --weight-trials 5000 \
  --output-dir results_calibrated
```

The `--output-dir` option is important because it prevents one evaluation run from overwriting another run's plots and metrics.

## Demo app

The demo entry point is [app.py](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/app.py).

Start it with:

```bash
python app.py
```

Important caveat:

- The Flask app is meant for demonstration and deployment experiments.
- It tries to load `model/ensemble_best.keras`, then falls back to other available checkpoints.
- The paper metrics are produced by the offline evaluation pipeline, not by clicking through the web app.

## Results and plots

The current `results/` folder contains:

- `metrics.json`
- `confusion_matrix.png`
- `roc_curves.png`
- `training_curves.png`
- `class_distribution.png`
- `source_distribution.png`
- `per_class_metrics.png`
- `ensemble_weights.png`
- `calibration_thresholds.png`

These files are used directly by the paper draft in [paper/ieee_dr_paper.tex](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/paper/ieee_dr_paper.tex).

## Paper

The current IEEE-style paper draft is:

- [paper/ieee_dr_paper.tex](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/paper/ieee_dr_paper.tex)
- [paper/references.bib](C:/Users/jangi/OneDrive/Documents/SEM%206/ML_labb/Diabetic-Retinopathy-Blindness-Detection-and-Staging/paper/references.bib)

Compile from the `paper` directory:

```bash
pdflatex ieee_dr_paper.tex
bibtex ieee_dr_paper
pdflatex ieee_dr_paper.tex
pdflatex ieee_dr_paper.tex
```

The paper source is already aligned with the current benchmark and uses placeholders for figures that have not been added yet, such as preprocessing examples, failure-case galleries, and Grad-CAM visualizations.

## Repository structure

```text
app.py
data/
  preprocessed_splits/
model/
  checkpoints.json
  checkpoints_preprocessed.json
paper/
  ieee_dr_paper.tex
  references.bib
results/
tools/
  preprocess_all_offline.py
  estimate_offline_size.py
  train_from_preprocessed_csv.py
train/
  config.py
  dataset.py
  evaluate.py
  ensemble.py
  models.py
  preprocessing.py
  train.py
README.md
```

## Notes on claims and reporting

- Older versions of this repository described a different model family and much higher metrics. Those descriptions are not representative of the current code or current benchmark.
- Evaluation artifacts can be overwritten if multiple runs write into the same folder. Keep separate output directories for separate experiments.
- The benchmark values reported in this README correspond to the best uncalibrated ensemble evaluation from the current project run.
- If you re-run training or calibration, update the README and paper figures accordingly.
