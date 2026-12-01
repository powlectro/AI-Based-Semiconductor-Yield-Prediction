# AI-Based Semiconductor Yield Prediction with RTL Hardware Implementation

#### ECE 8803 AI for Semiconductors (Fall 2026)

## Table of Contents

- [Overview](#overview)
- [Repository Layout](#repository-layout)
- [Setup and Environment](#setup-and-environment)
- [Notebooks](#notebooks)
- [Step 1: Dataset Audit](#step-1-dataset-audit)
- [Step 2: Leakage-safe Preprocessing](#step-2-leakage-safe-preprocessing)
- [Step 3: Model Comparison](#step-3-model-comparison)
- [Step 4: Fixed-point Export and RTL Simulation](#step-4-fixed-point-export-and-rtl-simulation)
- [Step 5: Clocked Wrapper and Yosys Area/Timing](#step-5-clocked-wrapper-and-yosys-areatiming)
- [Frozen Classifier and Held-out Test](#frozen-classifier-and-held-out-test)
- [Sequential MAC](#sequential-mac)
- [Design-space Dashboard](#design-space-dashboard)
- [Tests](#tests)
- [Results](#results)
- [Gradio Demo](#gradio-demo)
- [Deploying to Hugging Face Spaces](#deploying-to-hugging-face-spaces)
- [Limitations and Future Work](#limitations-and-future-work)

## Overview

### Motivation

Fabs log hundreds of sensor readings per wafer, but failures are rare (it is around 6.6% in SECOM). We wanted a screen that catches failing wafers without flagging so many good ones that the inspection cost blows up. If that screen is small enough, it could sit next to the tool as hardware instead of running on a server. This project is intended to be both halves: the model, and a fixed-point hardware version of it.

### Project Question

Can we predict a rare fab failure from a small number of process measurements, then implement a compact classifier in synthesizable fixed-point SystemVerilog?

### Objectives

1. Leakage-free preprocessing and a compact feature subset (8, 16, or 32 sensors), fit on training rows only
2. Compare logistic regression, random forest, and a small neural network on validation, using recall, false-positive rate, PR-AUC, and an illustrative escape/false-alarm cost
3. Quantize one classifier to 8, 12, and 16 bits and implement it in SystemVerilog (parallel and sequential), checked bit-exactly against a Python implementation
4. Estimate area, timing, latency, and throughput with Yosys synthesis (open soruce, doesn't need any proprietary tools)
5. Freeze the design on validation data and then score the held-out test split once

All five goals are done. The held-out test was scored once, which happened after the freeze.

### Labels and Data Source

- Original UCI labels: -1 = pass; +1 = fail
- Our code encodes: 0 = pass; 1 = fail in `src/secom_io.py`
- Files are from the UCI SECOM dataset, 2008, CC BY 4.0
- Citation: McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
- https://archive.ics.uci.edu/dataset/179/secom
- The `secom.data` file has 590 sensor columns. Some UCI overview text says 591 features. We trust the file we parsed

### Plan and Course Connection

- Module 2 | FDC: PCA, anomaly scoring, ROC curves
- Module 3 | Classification: Logistic regression, random forest, neural network
- Module 5 | SPC: variation, Feature drift, and monitoring
- Module 6 | Virtual Metrology: Validation strategy, data leakage prevention
- Module 7 | Qualification: False alarms/overkill vs missed failures/escapes
- CRISP-DM, Reproducibility, Gradio walkthrough and demo

We started with this list: leakage-safe preprocessing; proper held-out tests; compact feature subset; ML baselines; threshold/cost analysis; quantization; parameter export; SystemVerilog inference; Python/RTL equivalence; synthesis; demo.
Steps 1–7 below are that mapped out list we mentioned, through a Nangate45 estimate of area and timing.
Place-and-route and power were not in the proposal, and wasn't fully considered for this project. They are under [Limitations and Future Work](#limitations-and-future-work).

### Guardrails

- Feature names are generic (`sensor_000`, ...). The archive has no mapping to physical sensor types, no lot IDs, and no chamber IDs
- We do not claim a causal process story, or lot-grouped validation, from this archive
- We do not use test rows to fit an imputer, a standardizer, a feature selector, a threshold, a class rebalance, or a model
- The audit is not a model we would put on a tool. Later yield and cost numbers are scenario estimates, not actual fab savings
- ANOVA-F picks sensors that correlate with the training labels. That is not the same as a physical cause. False negatives and false positives are errors on SECOM labels. We cannot turn them into money without a real fab cost
- We only load joblib files we generated ourselves

## Repository Layout

| Path | Role |
| --- | --- |
| `src/secom_io.py` | Load the UCI zip. Map labels. No fitting |
| `src/preprocessing.py` | Train-only split, impute, scale, and ANOVA-F selection |
| `src/model_evaluation.py` | Recall, false-positive rate, screening cost, threshold choice, train-only oversampling |
| `src/fixed_point.py` | Bit-accurate signed fixed-point linear inference |
| `scripts/01_data_audit.py` ... `08_design_space.py` | One script per pipeline stage |
| `experiments/` | Development-only cross-validation, chronological split, and feature-stability checks |
| `hardware/linear_classifier.sv` | Combinational fixed-point classifier |
| `hardware/classifier_tb.sv` | Combinational RTL vs Python vectors |
| `hardware/linear_classifier_top.sv` | 1-cycle clocked wrapper. Does not change the combinational classifier |
| `hardware/classifier_top_tb.sv` | Wrapper vs the same `vectors.mem` files |
| `hardware/linear_classifier_seq.sv` | One-multiplier sequential MAC. Latency is N cycles |
| `hardware/classifier_seq_tb.sv` | Back-to-back sequential MAC vs the same vectors |
| `scripts/06_freeze_classifier.py` | Refit logistic models and write `reports/freeze.json` if validation matches |
| `scripts/06_final_test.py` | One-shot held-out score of the frozen classifier |
| `scripts/07_sequential_mac.py` | Equivalence, area, timing, latency, and throughput vs the parallel wrapper |
| `scripts/08_design_space.py` | Validation accuracy-versus-cost dashboard |
| `dashboard/design_space.html` | The generated dashboard |
| `environment.yml` | Pinned Python 3.13.5, scikit-learn 1.8.0, Yosys 0.71, Icarus Verilog 12.0 |
| `notebooks/` | Saved walkthroughs: data audit, preprocessing, and the final project walkthrough |
| `dashboard/app.py` | Gradio demo on validation rows. Also the Hugging Face Space entry point |
| `tests/` | Python unit tests |
| `data/raw/secom.zip` | UCI archive |
| `reports/` | CSV, JSON, Markdown reports (Steps 5–7, `freeze.json`), and figures |
| `artifacts/*.joblib` | Local trained models. These are gitignored |
| `hardware/generated/` | Exported constants and vectors. These are gitignored |
| `hardware/lib/*.lib` | Downloaded Nangate45 liberty file. These are gitignored |
| `hardware/synth/` | Yosys logs and netlists. These are gitignored |

Generated RTL vectors and trained `.joblib` files are intentionally gitignored (to reduce clutter on this repo). We commit source code and reports, nothing machine-specific binary related.

## Setup and Environment

We developed and tested everything on Linux (Ubuntu under WSL2 and macOS works too), so we strongly recommend running it in a Linux environment with bash. Windows Powershell is possible, but it is not verified so proceed with caution if you are using any sort of environment like that.

For the best results, use Python 3.13 (3.12 is the minimum, because SciPy 1.18.1 and NumPy 2.3.5 do not install on older versions). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Without activating the venv:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

`requirements.txt` covers NumPy, pandas, SciPy, Matplotlib, scikit-learn, joblib, ipykernel, and Gradio (note that Gradio is only used by the demo). Yosys is not a Python package (its for synthesis related stuff). In the course conda environment:

```bash
conda install -c conda-forge yosys
```

RTL simulation needs `iverilog` and `vvp` on `PATH`. Its best to install Icarus Verilog locally, or use a machine that already has it (i.e. ECE research servers).

`requirements.txt` pins NumPy 2.3.5, pandas 2.2.3, SciPy 1.18.1, scikit-learn 1.8.0, joblib 1.5.3, and Gradio 6.32.0. `environment.yml` also pins Python 3.13.5, Yosys 0.71, and Icarus Verilog 12.0. A newer scikit-learn can change the fitted coefficients and the validation threshold we picked. Don't compare figures from different library versions without saying which version you used. `reports/software_environment.json` is the stack from the run that wrote the saved reports. `reports/freeze.json` is the later check that this pinned stack reproduced the published logistic validation rows (it also records the SciPy version).

Yosys and Icarus Verilog are only needed to re-run the RTL simulation and synthesis scripts. The notebooks, unit tests, and Gradio demo can run without them.

## Notebooks

We committed all three notebooks with their outputs saved, so you can read them on GitHub without running anything (for convienence).

| Notebook | Contents |
| --- | --- |
| `notebooks/01_secom_data_understanding.ipynb` | Step 1 Data Audit: class imbalance, missing values, constant sensors |
| `notebooks/02_feature_preprocessing.ipynb` | Step 2 Split, train-only feature selection, and the always-pass vs logistic baseline |
| `notebooks/03_final_project_walkthrough.ipynb` | Everything After That: model comparison, threshold choice, why logistic regression went to hardware, quantization, RTL, verification, synthesis, the historical test result, screening cost, and limitations |

Notebooks 02 and 03 only read files in `reports/` and `hardware/`. They do not train models, need the `artifacts/` folder, score the test split, or call Yosys/Icarus. To open them, select the `.venv` interpreter as the kernel in VS Code (`ipykernel` is in `requirements.txt`), or install Jupyter separately:

```bash
python -m pip install notebook
jupyter notebook notebooks/
```

## Step 1: Dataset Audit

Exploratory only. This script does not fit a model or a scaler.

```bash
.venv/bin/python scripts/01_data_audit.py
```

Inspect `reports/data_audit.json`, `reports/feature_statistics.csv`, and the PNG plots under `reports/figures/`. Open `notebooks/01_secom_data_understanding.ipynb` for the saved walkthrough.

Published audit: 1,567 samples, 590 sensors, 1,463 pass, 104 fail (6.637% failures), 4.538% of cells missing, timestamps from 2008-07-19 to 2008-10-17.

## Step 2: Leakage-safe Preprocessing

This adds files to the Step 1 tree. It does not replace those files. Only train rows fit the preprocessors and models. Validation is for comparison. Test stays sealed.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/02_prepare_features.py
.venv/bin/python -m unittest discover -s tests -v
```

### Data Methodology

- Random, stratified 60% train / 20% validation / 20% test, seed `42`
- SECOM has no lot or chamber labels. The random split is a starting point, not evidence the model would hold up in a fab. A forward-in-time check is in [Step 4](#sensitivity-and-feature-stability)
- For each `k` in `{8, 16, 32}`, use training rows only to drop sensors with >=50% missing data and train-constant sensors; median impute; remove remaining zero-variance sensors; z-score scale; select the top k ANOVA-F sensors based on training labels
- Transformation of validation rows uses only training-fitted statistics and selections
- Test rows are not used to pick features, models, or thresholds, or to judge how an iteration went. They stay sealed for one final score
- Because failures are rare, we compare logistic regression (`class_weight="balanced"`) with a naive always-pass model on validation only. Step 2 fixes the prediction threshold at `0.50`. Step 3 widens the model set and sweeps cost-aware thresholds on validation only

### Generated Output

| Output file | Purpose |
| --- | --- |
| `reports/split_assignments.csv` | Original row index, assigned split, and timestamp. Reuse these assignments in later stages |
| `reports/split_summary.json` | Class counts per partition |
| `reports/preprocessing_summary.json` | Drop counts and selected sensor order for each k |
| `reports/selected_features.csv` | Sensor name, model-input order, training-only ANOVA-F score, train missingness |
| `reports/validation_baseline_metrics.csv` | Validation accuracy, recall, false-positive rate, PR-AUC, confusion counts |
| `reports/figures/validation_recall_vs_false_alarms.png` | Recall versus false alarms |
| `artifacts/logistic_k08.joblib`, `logistic_k16.joblib`, `logistic_k32.joblib` | Preprocessing, logistic model, and threshold (local only, will be gitignored) |
| `notebooks/02_feature_preprocessing.ipynb` | Notebook walkthrough. Run it after the script stuff |

On this split the sizes are 939 / 314 / 314 rows, with 62 / 21 / 21 failures. At the fixed 0.50 threshold, always-pass validation accuracy is around 0.933 with zero failure recall. Logistic regression at 16 features has failure recall 0.571 and false-positive rate 0.290 (9 missed failures, 85 false alarms).

### Class Concepts

- Module 2 (FDC): high-dimensional cleaning and feature selection before fault classification
- Module 5 (SPC): training-only sample statistics and variance. This scaling is not an SPC control chart or a process-capability study
- Module 6 (Virtual Metrology): leakage, high-dimensional modeling, limited labels, and a need for temporal validation
- Module 7 (Test and Qualification): failure recall versus unnecessary rejection. "Escape" here means model-predicted pass for a failing label, not a proven fab escape
- Hardware: feature counts 8, 16, and 32 are how many inputs, and how many multiply-accumulate terms, the linear classifier has. That count is not an area or timing result. Step 5 measures those

Step 3 compares logistic regression, random forest, and a small neural network on the same fixed splits, using average precision, recall, false-positive rate, and scenario cost, then picks a candidate for fixed-point export.

## Step 3: Model Comparison

Three models, each at 8, 16, and 32 features (there are nine experiments):

- Logistic Regression
- Random Forest
- Small Neural Network (with one hidden layer, 16 units)

We used the same stratified 60/20/20 split as Step 2.

- Training: Fit preprocessing and models
- Validation: Compare models and choose thresholds
- Test: Held out

Class imbalance uses class weights for logistic regression and the forest, and training-only oversampling for the network.

Metrics: accuracy, failure precision and recall, false-positive rate, F1, precision-recall AUC (average precision), ROC-AUC, confusion matrices, and an illustrative screening cost.

Screening cost = 10 x escaped failures + 1 x false alarms.

These weights are hypothetical. They study the tradeoff between catching bad samples and rejecting good ones. They are not actual fab prices in this case.

```bash
.venv/bin/python scripts/03_train_compare.py
.venv/bin/python -m unittest discover -s tests -v
```

Report File Paths:

- `reports/step3_validation_results.csv`
- `reports/step3_threshold_sweep.csv`
- `reports/step3_selection.json`

Figure File Paths:

- `reports/figures/step3_precision_recall.png`
- `reports/figures/step3_roc_curves.png`
- `reports/figures/step3_best_confusion_matrix.png`

Trained bundles are saved under `artifacts/` as `step3_<model>_k<features>.joblib`.

There are two different "best" models here, and its easy to mix them up:

- Best software model by validation cost => The 32-feature random forest (cost 172). This is what `reports/step3_selection.json` reports as `best_validation_model`
- Hardware classifier we kept => 16-feature logistic regression (cost 175). It is the best logistic row, and its inference is just a weighted sum and a threshold, which is what the RTL implements. The forest stays a software-only comparison

The 3-point gap is smaller than the effect of one missed failure (10 points), so we did not treat the forest as clearly better. Do not compare these tables with runs from other library versions without checking `reports/software_environment.json`.

A published validation snapshot under the illustrative cost:

| Model | Features | Failure recall | False alarms | Cost |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 32 | 71.4% | 112 | 172 |
| Logistic regression | 16 | 57.1% | 85 | 175 |
| Logistic regression | 8 | 42.9% | 58 | 178 |

SECOM has few failing samples, so we do not trust the validation numbers very far. Picking the model and the threshold on the same validation set can make the result look better than it actually is. The test set stays untouched. The class-weighted and oversampled scores are not necessarily calibrated probabilities. All nine models train. The network can hit its iteration cap (`ConvergenceWarning` at `max_iter=300`) and still write a score. We did not wait for it to finish converging.

## Step 4: Fixed-point Export and RTL Simulation

### What This Stage Adds

| Addition | Files | What it does |
| --- | --- | --- |
| Fixed-point reference | `src/fixed_point.py` | Signed integers, rounding, clipping, and an integer linear decision |
| Model export | `scripts/04_export_fixed_point.py` | Writes 8-, 12-, and 16-bit logistic coefficients, config, and validation vectors |
| Combinational RTL | `hardware/linear_classifier.sv` | Integer weighted sum and compare. Sensors are already preprocessed |
| RTL testbench | `hardware/classifier_tb.sv` | Checks RTL against the Python fixed-point vectors in Icarus Verilog |
| Quantization table | `reports/step4_quantization.csv` | Agreement with floating point, recall, false alarms, and screening cost |
| Sensitivity | `experiments/validation_sensitivity.py` | Five-fold stratified CV and a chronological split, development rows only |
| Feature stability | `experiments/feature_stability.py` | How often each of 16 sensors is selected across five training folds |
| Demo | `dashboard/app.py` | Gradio page for validation examples (see [Gradio demo](#gradio-demo)) |
| Tests | `tests/test_fixed_point.py` | Integer encoding, saturation, and the decision boundary |

The Python reference model and the RTL both see train-median-imputed, standardized, selected sensors, not raw wafer measurements. The sensor input order is recorded in `reports/preprocessing_summary.json` and `reports/freeze.json`. The preprocessing stays outside the hardware for our project.

Please run Step 3 before Step 4 (skipping steps or doing them out of order can yield unexpected/broken results). The export reads the saved split and `artifacts/step3_logistic_k16.joblib`. It does not fit another model and it does not inspect the test partition.

```bash
python scripts/03_train_compare.py
python scripts/04_export_fixed_point.py --features 16 --bits 8 12 16
python experiments/validation_sensitivity.py
python experiments/feature_stability.py
```

Outputs for the default 16-feature export:

- `hardware/generated/k16_b08/`, `k16_b12/`, and `k16_b16/` (it is gitignored)
- `model_constants.svh`: signed quantized coefficients and the comparison offset
- `vectors.mem`: validation vectors and the bit-accurate expected prediction. The expected bit is the MSB. Sensor zero occupies the LSB
- `config.json`: input and weight fractional bits, ordered sensor names, and the threshold
- `reports/step4_quantization.csv`: precision versus floating-point agreement, recall, false positives, and illustrative screening cost

Other feature counts use the same script: `--features 8` or `--features 32`. Each run replaces `reports/step4_quantization.csv` with that invocation only. Step 5 then writes the full grid and then restores this file.

### RTL Simulation

```bash
python scripts/04_export_fixed_point.py --features 16 --bits 8 12 16 --simulate
```

The script compiles `hardware/linear_classifier.sv` and `hardware/classifier_tb.sv` once per bit width, with that width's generated header and vectors on the include path. The testbench checks every validation vector and returns a nonzero status on the first compile or simulate failure. A manual 16-bit run, from the generated directory (314 validation rows):

```bash
cd hardware/generated/k16_b16
iverilog -g2012 -s classifier_tb -DBITS=16 -DN=16 -DSAMPLES=314 -I . -o classifier_sim ../../linear_classifier.sv ../../classifier_tb.sv
vvp classifier_sim
```

You should expect `PASS: 314 Python/RTL vector comparisons`. These vectors are validation rows, not the held-out test rows. Simulation only checks that the bits match, and it does not give area or timing.

We only call the RTL a match after this command prints `PASS` on the environments we used. Also, on a environment where Icarus Verilog 12.0 is installed, the 16-feature export matched all 314 vectors at 8, 12, and 16 bits.

### Quantization Results (16 Features, 314 Validation Rows)

| Precision | Agreement with floating-point predictions | Failure recall | Illustrative screening cost |
| --- | ---: | ---: | ---: |
| 8-bit | 98.41% | 57.14% | 176 |
| 12-bit | **100.00%** | 57.14% | **175** |
| 16-bit | 99.68% | 57.14% | 176 |

Twelve-bit matching every floating-point decision, while 16-bit flips one boundary row, is a rounding effect. This wasn't a sign that more bits failed to synthesize (it was something that can be expected).

### Sensitivity and Feature Stability

```bash
python experiments/validation_sensitivity.py
python experiments/feature_stability.py
```

Both use development rows only, and neither refits the saved classifier or scores the test set.

The chronological development split had 38.10% failure recall at a fixed 0.50 threshold. That is the split moving the answer and it wasn't a number we would ship. Five-fold failure recall on development data spanned about 37.5% to 58.8%.

Feature stability: `sensor_059`, `sensor_103`, and `sensor_510` were selected in all five folds.

## Step 5: Clocked Wrapper and Yosys Area/Timing

`hardware/linear_classifier_top.sv` registers the feature word and the failure bit around the combinational classifier, which we did not change. The latency is 1 clock cycle: inputs are captured on one rising edge, and the failure bit is captured on the next. `hardware/classifier_top_tb.sv` checks that registered bit against the same `vectors.mem` packing as Step 4.

```bash
conda install -c conda-forge yosys   # once, inside the course environment
python scripts/05_hardware_cost.py
```

Note that Yosys and Icarus Verilog must be on `PATH`. The script, for every pair in {8, 12, 16} bits x {8, 16, 32} features:

1. Calls `scripts/04_export_fixed_point.py` for that one pair
2. Simulates the clocked wrapper with Icarus
3. Synthesizes the wrapper with Yosys

The Nangate45 typical liberty file is downloaded on first use into `hardware/lib/` (gitignored). Scratch logs and netlists go to `hardware/synth/` (gitignored). Summaries are written to `reports/step5_hardware_cost.csv` and `reports/step5_hardware_cost.md`.

Area is the sum of Nangate45 cell areas (µm²). The critical path is the longest ABC path between flip-flops, plus DFF_X1 clock-to-Q and setup taken from the middle of those liberty tables. The ABC endpoint load is the DFF_X1 D-pin capacitance (1.14029 fF). Mapping uses ABC's direct `map` command after `synth -noabc`. In our case, we did not run Yosys's slower resizer. A longer optimizer run could shrink area or delay a bit. There is no wire-load model, no clock tree, and no power estimate; these are logic-synthesis estimates. There is no placement, routing, or parasitic extraction, so we do not treat them as measured silicon in our case. The script restores `reports/step4_quantization.csv` when it finishes, and it does not score the test set.

You can expect nine lines of `PASS: 314 Python/RTL vector comparisons, latency_cycles=1`, then a line `Recommended: 16 features, 12 bits.` Under the published sweep that row matches every floating-point validation decision, has screening cost 175, about 10,847 cells, 193 flip-flops, about 11,628 µm², a critical path near 2.39 ns, and an estimated fmax near 418 MHz. The full grid is in `reports/step5_hardware_cost.md`.

## Frozen Classifier and Held-out Test

The hardware classifier is logistic regression with 16 features, 12-bit coefficients, and threshold 0.50. A 32-feature random forest has a slightly lower illustrative validation cost (172 versus 175). We left it as a software comparison, because it is not the weighted sum in the RTL.

`scripts/06_freeze_classifier.py` refits the logistic models on the saved split under the pinned stack. It writes `reports/freeze.json` only when the 8-, 16-, and 32-feature validation confusion counts match `reports/step3_validation_results.csv`. It also does not score the test set. The run that produced the freeze file matched those rows, including the 16-feature result of 12 caught failures, 9 escapes, 85 false alarms, and screening cost 175.

`scripts/06_final_test.py` then scores the 314 held-out rows once. It does not refit and it does not change the threshold.

### Reproducibility Status of the Frozen Classifier

We used the frozen classifier parameters in `reports/frozen_model_params.json`. The JSON contains the selected features, imputation and scaling values, coefficients, intercept, and threshold. `src/frozen_model.py` checks its coefficient SHA-256 against `reports/freeze.json` before using it. Our Gradio demo loads these verified parameters without fitting a new model.

A fresh-clone refit under the recorded package versions produced the same validation confusion counts but a different coefficient hash, and the archived JSON avoids that refit mismatch for the frozen 16-feature classifier.

The held-out test results below are the recorded project results. The Gradio demo only uses validation rows and does not rerun the held-out test or RTL. `scripts/06_final_test.py` supports loading the frozen JSON parameters for a separate verification run.

Historical held-out test result (this is from `reports/step6_test_results.json`):

| Decision | Failure recall | False-positive rate | Escapes | False alarms | Screening cost | Agreement with float |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Floating point | 0.571 | 0.242 | 9 | 71 | 161 | 1.000 |
| 12-bit, both RTLs | 0.571 | 0.242 | 9 | 71 | 161 | 1.000 |

Floating-point average precision on the test rows is 0.157 and ROC-AUC is 0.725. Both the parallel wrapper and the sequential MAC matched all 314 test vectors. The validation screening cost was 175; the test cost is 161 because there were 71 false alarms instead of 85. With 21 test failures, one wafer moves recall by about 4.8%. You are also able for refer to `reports/step6_test_results.md` for more information.

These commands show the original freeze and test workflow. The freeze refit may stop at the coefficient hash check; use the verified JSON parameters when checking the frozen classifier:

```bash
conda env create -f environment.yml   # once
conda activate secom-freeze
python scripts/06_freeze_classifier.py
python scripts/06_final_test.py
```

## Sequential MAC

`hardware/linear_classifier_seq.sv` uses one multiplier. Accepting a sample loads the features and the constant weights into shift registers. Each later cycle multiplies the least-significant lane and shifts the next lane in. The failure bit is registered N cycles later, and a new sample can be accepted on that same edge, so throughput is fmax / N.

`scripts/07_sequential_mac.py` checks every validation vector at 8, 16, and 32 features and at 8, 12, and 16 bits, then synthesizes the sequential unit with the Step 5 Nangate45 script. It also re-synthesizes the parallel 16x12 wrapper. That re-synthesis matches the published area, 11,627.7 µm², and the published critical path, 2.391 ns.

At the frozen 16x12 point:

| Architecture | Area (µm²) | Critical path (ns) | fmax (MHz) | Latency (cycles) | Throughput (Msamples/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parallel | 11627.7 | 2.391 | 418.2 | 1 | 418.2 |
| Sequential MAC | 9550.7 | 11.095 | 90.1 | 16 | 5.6 |

The parallel design is 1.22x the sequential area and about 74x the sequential throughput. The decisions match, so validation recall and screening cost match too. The sequential critical path grows with the shift-register width. This mapper does not rebuffer the select on those registers, so some of that delay is just fanout on the control net. The parallel numbers came from the same unbuffered script. The table for every point is `reports/step7_sequential_mac.md`.

```bash
python scripts/07_sequential_mac.py
```

## Design-space Dashboard

`scripts/08_design_space.py` reads the Step 7 table and writes:

- `dashboard/design_space.html`
- `reports/figures/design_space_recall_vs_area.png`
- `reports/figures/design_space_cost_vs_area.png`
- `reports/figures/design_space_throughput_vs_area.png`

Recall, false-positive rate, and screening cost on those plots are validation numbers. They are the numbers that were allowed to choose the feature count and the bit width. The held-out score appears once, next to the frozen 16x12 point, and its not a point that can be selected. You can open the HTML file in a browser, and hover a marker for that design's counts.

```bash
python scripts/08_design_space.py
```

## Tests

From the repository root, after installing `requirements.txt`:

```bash
python -m unittest discover -s tests -v
```

The suite covers SECOM loading, the split, train-only scaling, the screening-cost helper, and fixed-point rounding, saturation, the decision boundary, and agreement between the parallel dot product and the one-product sequential MAC. The frozen-environment run reported 16 tests, which was all passing.

This is what we checked, as well as what we didn't:

- Python integer quantization, the decision boundary, clipping, and vector packing are covered by `unittest`
- `scripts/04_export_fixed_point.py --simulate` marks RTL-versus-Python agreement `passed` only when Icarus exits successfully
- Step 5 checks the clocked wrapper the same way and adds a Nangate45 area/timing estimate. That estimate is not a bitstream and it is not a finished chip
- Step 7 adds the sequential MAC RTL, verifies bit-exact equivalence against the same vectors, and compares area, timing, latency, and throughput under the same Nangate45 flow. No power number is claimed
- Note that the cost `10 x missed failures + 1 x false alarms` is illustrative only
- The chronological experiment uses development rows only. It checks how sensitive the result is to the split and it is not a study of a real fab over time

## Results

The validation, held-out test, and hardware numbers we quote. Full tables are in the step sections, in `reports/`, and in `notebooks/03_final_project_walkthrough.ipynb`.

- Data: 1,567 rows, 590 sensors, 104 failures (6.6%). Split 939 / 314 / 314 with 62 / 21 / 21 failures
- Always-pass Baseline: About 93.3% validation accuracy and no failures caught
- Best Software Model: 32-feature random forest, threshold 0.15: recall 71.4%, 112 false alarms, validation cost 172
- Hardware Classifier We Kept: 16-feature logistic regression, threshold 0.50: failure recall 57.1% (12 of 21), 85 false alarms, validation cost 175. We kept it because it maps to a multiply-accumulate datapath, and the 3-point cost gap is within one missed failure
- Quantization, 16 features: 12-bit agrees with every floating-point validation decision (cost 175). 8-bit agrees on 98.41% (cost 176). 16-bit agrees on 99.68% (cost 176)
- Stability: Chronological development recall 38.10%. Sensors `sensor_059`, `sensor_103`, and `sensor_510` are selected in 5 of 5 folds
- RTL Check: The RTL matched the Python fixed-point model on every validation vector at every recorded features/bits point (Steps 4, 5, and 7), and both RTLs matched on the test vectors in Step 6
- Hardware (Synthesis Estimate): 1-cycle latency at every parallel width. The point we kept: 16 features, 12 bits, about 11,600 µm² and about 420 MHz on Nangate45 typical, with the caveats in [Step 5](#step-5-clocked-wrapper-and-yosys-areatiming)
- Sequential MAC (Synthesis Estimate): Same 16x12 decision in 16 cycles: about 9,550 µm², critical path about 11.1 ns, about 5.6 million samples/s. The parallel wrapper is about 1.22x the area and about 74x the throughput
- Held-out Test (historical, please see [reproducibility status](#reproducibility-status-of-the-frozen-classifier)): The original frozen 16x12 logistic model, threshold 0.50: failure recall 0.571 (12 of 21), 71 false alarms, illustrative cost 161. The 12-bit decision matched every floating-point test decision, and both RTLs matched those bits

### Illustrative Screening Cost vs Always-pass

With cost = 10 x escaped failures + 1 x false alarms, an always-pass screen costs 10 x 21 = 210 on both validation and test, since every failure escapes.

| Split | Always-pass cost | Frozen 16x12 logistic cost | Reduction |
| --- | ---: | ---: | ---: |
| Validation (where the design was chosen) | 210 | 175 | 16.7% |
| Test (historical) | 210 | 161 | 23.3% |

These percentages will depend completely on the assumed 10:1 ratio, which we made up to represent "a missed failure is much worse than a false alarm". Note that they are not fab savings. The model catches 12 failures at the price of 85 false alarms on validation, so it only beats always-pass when a missed failure costs more than about 7 false alarms (85 / 12). Below that ratio, always-pass is cheaper. With only 21 failures per split, one wafer changes the cost by 10 points.

## Gradio Demo

After the setup steps above (Gradio is already in `requirements.txt`):

```bash
python dashboard/app.py
```

You should then open http://127.0.0.1:7860. The demo has four tabs:

- **Sample Prediction:** Filter validation rows by actual label, pick a sample, and adjust the threshold to update the prediction (or click Predict). The result card shows the predicted label, failure score, and threshold. Compare float and fixed-point decisions and inspect the selected sensor inputs
- **Validation PPerformance:** Move the threshold to see recall, false alarms, screening cost, the confusion matrix, and a threshold trade-off plot for the original frozen classifier. The plot uses validation scores, and the saved ROC and precision-recall figures are shown separately
- **Hardware Comparison:** Compare area, throughput, latency and float agreement for parallel and sequential MAC designs using the saved Step 7 results
- **About:** A short summary of the data split and classifier pipeline

- The demo only uses validation rows. Test rows are never shown
- The threshold slider only changes the floating-point prediction. The fixed-point predictions always use the frozen 0.50 threshold, and the page says so
- Fixed-point results come from the bit-accurate Python integer model in `src/fixed_point.py`, not from running the RTL. RTL agreement is what Steps 4–7 recorded
- The dashboard loads `reports/frozen_model_params.json` with `src/frozen_model.py` and checks the coefficient SHA-256 against `reports/freeze.json`. The original `.joblib` file is not required
- The filter updates the sample dropdown and its prediction together. The threshold slider only changes the floating-point decision, not the frozen hardware threshold
- The dashboard runs on the validation split and does not run the held-out test or RTL simulation
- This is mainly intended to be a class demo, it is fairly simple but does the job

## Deploying to Hugging Face Spaces

Note that the Space is Gradio 6.32.0 on Python 3.13, with `app_file: dashboard/app.py`. It installs `requirements.txt`. If you want to deploy...

1. Commit and push everything to GitHub
2. Create a new Space at https://huggingface.co/new-space with SDK Gradio, template Blank, hardware CPU basic, visibility Public
3. Then upload a clean clone of the repo with the Hugging Face CLI (using a clean clone keeps untracked local files out of the Space):

   ```bash
   git clone https://github.com/<github-user>/<repo>.git secom-space
   cd secom-space
   python -m pip install -U huggingface_hub
   hf auth login        # paste a token with write access from huggingface.co/settings/tokens
   hf upload <hf-user>/<space-name> . . --repo-type space
   ```

4. Wait for the Space to build, then open `https://huggingface.co/spaces/<hf-user>/<space-name>` and try a few samples

We used `hf upload` instead of `git push` because Hugging Face for some reason rejects plain git pushes of binary files like `data/raw/secom.zip` and the report PNGs unless they are tracked with Xet/LFS.

## Limitations and Future Work

Current Limitations

- Frozen classifier. The original `.joblib` artifact is unavailable, but the exact frozen parameters are stored in `reports/frozen_model_params.json` and verified by coefficient hash. The Gradio demo uses these parameters. The held-out test is not rerun as part of the demo
- Few Failures: Validation and test each have 21 failures. One wafer moves recall by about 4.8% and the cost by 10. We picked the model and the threshold on the same validation set, which can make the score look better than it is
- Split: The main split is random and stratified. There are no lot or chamber IDs, so we could not group by lot, and the one chronological check gave lower recall (38.1%). We did not really test process drift
- Anonymous Sensors: A selected sensor is a statistical association, not a physical cause we can point to
- Cost: The 10:1 escape/false-alarm cost is something we assumed, not a fab price. Class-weighted and oversampled scores are not calibrated probabilities
- Preprocessing Stays in Software: The RTL receives already imputed, standardized, and selected features
- Hardware Numbers are Synthesis Estimates: Nangate45 typical corner, ABC `map`, no wire-load model, no clock tree, no placement or routing, and no power. The sequential critical path includes unbuffered control-net fanout
- RTL match comes from the recorded Icarus Verilog 12.0 `PASS` runs in Steps 4–7. We did not re-run it for the final cleanup

The test score must not be used to retune the feature count, bit width, or threshold.

Potential Future Work (beyond the original project proposal and overall goal)

- Place-and-route and power analysis of the 16x12 design (e.g. with OpenROAD), plus a wire-load model or extracted parasitics for timing
- Rebuffering the sequential MAC control path
- Moving imputation and scaling into hardware, or at least estimating their cost
- Recording the full fitting environment (or committing the fitted coefficients) so a frozen model can be rebuilt exactly
